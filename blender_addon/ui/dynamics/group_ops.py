# File: group_ops.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
import bpy  # pyright: ignore

from bpy.types import Operator  # pyright: ignore
from ...i18n.text import iface_

from ...models.collection_utils import index_after_removal
from ...models.groups import get_addon_data
from ..state import (
    N_MAX_GROUPS,
    ObjectGroup,
    assign_display_indices,
    find_available_group_slot,
    iterate_active_object_groups,
)
from .removed_pins import OBJECT_OT_DismissRemovedPins
from .utils import (
    dialog_target_changed,
    group_key_refusal,
    cleanup_unmigrated_references,
    assigned_resolver,
    cleanup_group_references_for_object,
    cleanup_group_references_for_objects,
    get_group_from_index,
    reset_object_display,
    unregister_classes,
)
from ...core.op_reports import told
from ...core.availability import refuse_when_unavailable
from ...core.deferred import is_pending, once
from ...core.selection import selected_objects
from ...core.stepped_op import SteppedOperator


# [node] group
# [feature] op:object.create_group
class OBJECT_OT_CreateGroup(Operator):
    """Create a new dynamics group"""

    bl_idname = "object.create_group"
    bl_label = "Create Group"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        scene = context.scene
        slot_index = find_available_group_slot(scene)
        if slot_index is None:
            # [feature] msg:OBJECT_OT_CreateGroup.maximum_number_of_groups_reached
            self.report({"WARNING"}, iface_("Maximum number of groups reached"))
            return {"CANCELLED"}

        prop_name = f"object_group_{slot_index}"
        group: ObjectGroup = getattr(get_addon_data(scene), prop_name)
        refusal = group_key_refusal(scene, [group])
        if refusal:
            self.report({"ERROR"}, refusal)
            return {"CANCELLED"}
        group.reset_to_defaults()
        group.active = True
        group.ensure_uuid()
        # Don't set name - leave it empty so UI shows "Group N" dynamically

        # Publish which group this call created. Callers cannot recover it by
        # scanning: the slot allocated is the lowest free one, so once any
        # group has been deleted it is no longer the highest active slot, and
        # a scan would hand back some other group to be renamed and configured.
        get_addon_data(scene).state.current_group_uuid = group.uuid

        assign_display_indices(scene)

        # Update overlays when creating a new group
        from .overlay import apply_object_overlays

        apply_object_overlays()

        return {"FINISHED"}


# [node] group
# [feature] op:object.delete_group
class OBJECT_OT_DeleteGroup(Operator):
    """Delete the active group"""

    bl_idname = "object.delete_group"
    bl_label = "Delete Group"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_DeleteGroup.opened_for
    opened_for: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})  # pyright: ignore
    # [feature] prop:OBJECT_OT_DeleteGroup.group_index
    group_index: bpy.props.IntProperty(options={'HIDDEN'})  # pyright: ignore

    def invoke(self, context, event):
        group = get_group_from_index(context.scene, self.group_index)
        if group and len(group.assigned_objects) > 0:
            self.opened_for = group.uuid
            return context.window_manager.invoke_confirm(self, event)
        return self.execute(context)

    def execute(self, context):
        from .overlay import apply_object_overlays, batched_overlays

        scene = context.scene
        group = get_group_from_index(scene, self.group_index)
        if group is None:
            # [feature] msg:OBJECT_OT_DeleteGroup.group_not_found_or_not_active
            self.report({"ERROR"}, iface_("Group not found or not active"))
            return {"CANCELLED"}
        if dialog_target_changed(self, group.uuid):
            return {"CANCELLED"}
        refusal = group_key_refusal(scene, [group])
        if refusal:
            self.report({"ERROR"}, refusal)
            return {"CANCELLED"}

        # Reset object display properties, except an object another group
        # (of another scene) still holds
        from ...core.pc2 import group_pointers, held_outside, uuids_held_outside
        from ...core.uuid_registry import object_index, resolve_assigned
        mine = group_pointers([group])
        held = uuids_held_outside(mine)
        # One walk of the file for every member: a lookup by UUID scans it, so
        # 3000 members took 320 ms, and 5 s when the groups held records of
        # objects since deleted. Only a color is written here.
        with object_index():
            for obj_ref in group.assigned_objects:
                # A record with no UUID names nothing that can be looked up.
                obj = resolve_assigned(obj_ref) if obj_ref.uuid else None
                if obj and not held_outside(obj_ref.uuid, mine, held):
                    reset_object_display(obj)

        # Delete the group by resetting to defaults (which now sets active=False)
        with batched_overlays():
            group.reset_to_defaults()
            assign_display_indices(scene)
            apply_object_overlays()

        return {"FINISHED"}


# [node] group
# [feature] op:object.duplicate_group
class OBJECT_OT_DuplicateGroup(Operator):
    """Duplicate a dynamics group (material params only, no objects or pins)"""

    bl_idname = "object.duplicate_group"
    bl_label = "Duplicate Group"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_DuplicateGroup.group_index
    group_index: bpy.props.IntProperty(options={'HIDDEN'})  # pyright: ignore

    @staticmethod
    def _next_name(name: str) -> str:
        """Generate incremented name: foo -> foo-1, foo-1 -> foo-2."""
        import re

        m = re.match(r"^(.*)-(\d+)$", name)
        if m:
            return f"{m.group(1)}-{int(m.group(2)) + 1}"
        return f"{name}-1" if name else ""

    def execute(self, context):
        from ...core.profile import apply_material_profile, read_material_profile
        from .overlay import apply_object_overlays, batched_overlays

        scene = context.scene
        src = get_group_from_index(scene, self.group_index)
        if src is None:
            # [feature] msg:OBJECT_OT_DuplicateGroup.source_group_not_found
            self.report({"ERROR"}, iface_("Source group not found"))
            return {"CANCELLED"}

        slot_index = find_available_group_slot(scene)
        if slot_index is None:
            # [feature] msg:OBJECT_OT_DuplicateGroup.maximum_number_of_groups_reached
            self.report({"WARNING"}, iface_("Maximum number of groups reached"))
            return {"CANCELLED"}

        addon_data = get_addon_data(scene)
        dst = getattr(addon_data, f"object_group_{slot_index}")
        refusal = group_key_refusal(scene, [dst])
        if refusal:
            self.report({"ERROR"}, refusal)
            return {"CANCELLED"}
        # The overlays the writes ask for are applied once, at the end.
        with batched_overlays():
            dst.reset_to_defaults()
            dst.active = True
            dst.ensure_uuid()
            dst.name = self._next_name(src.name)

            # Copy material params only
            mat_data = read_material_profile(src)
            apply_material_profile(mat_data, dst)

            assign_display_indices(scene)
            apply_object_overlays()
        return {"FINISHED"}


# [node] group
# [feature] op:object.delete_all_groups
@refuse_when_unavailable
class OBJECT_OT_DeleteAllGroups(Operator):
    """Delete all groups"""

    bl_idname = "object.delete_all_groups"
    bl_label = "Delete All Groups"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        # iterate_active_object_groups already yields only active groups,
        # so poll is True iff it yields at least one.
        return next(iterate_active_object_groups(context.scene), None) is not None

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        from .overlay import apply_object_overlays, batched_overlays

        scene = context.scene

        from ...core.pc2 import group_pointers, held_outside, uuids_held_outside
        from ...core.uuid_registry import object_index, resolve_assigned
        from ...models.groups import iterate_object_groups
        refusal = group_key_refusal(
            scene, list(iterate_active_object_groups(scene)))
        if refusal:
            self.report({"ERROR"}, refusal)
            return {"CANCELLED"}
        mine = group_pointers(iterate_object_groups(scene))
        held = uuids_held_outside(mine)
        # The overlays the resets ask for are applied once, at the end.
        with batched_overlays():
            for i in range(N_MAX_GROUPS):
                prop_name = f"object_group_{i}"
                group: ObjectGroup | None = getattr(get_addon_data(scene), prop_name, None)
                if group and group.active:
                    # One walk of the file for the group's members, as in
                    # Delete Group. The index is closed before the reset, which
                    # may touch objects.
                    with object_index():
                        for obj_ref in group.assigned_objects:
                            obj = resolve_assigned(obj_ref) if obj_ref.uuid else None
                            # Not an object a group of another scene still holds
                            if obj and not held_outside(obj_ref.uuid, mine, held):
                                reset_object_display(obj)

                    group.reset_to_defaults()

            get_addon_data(scene).state.current_group_uuid = ""
            apply_object_overlays()

        return {"FINISHED"}


def _apply_hair_curves_defaults(group, obj, obj_uuid, is_first_object) -> list:
    """Set what a Hair Curves object joining a Rod group implies, and return
    one line per setting made so the operator can report it.

    Three things about hair are already said by the object itself, so the
    artist is not asked to say them again:

    - Hair attached to a surface (``Curves.surface``) is held at its roots.
      The ``Roots`` pin joins the pin list, where it can be removed.
    - A groom is the shape the hair rests in. A group this object is the
      first member of takes its rest angle from the initial geometry, so the
      strands do not straighten.
    - A strand is far thinner than anything a contact offset is meant to
      describe. A group this object is the first member of takes a zero
      contact offset, so the contact gap alone keeps a strand off the scalp
      and off its neighbors. The offset a new Rod group starts with is the
      radius of a rope, and hair combed closer to the head than that would
      start inside it. A padlocked offset keeps its value.

    A group that already holds objects keeps the settings chosen for them.
    """
    from ...core.hair_curves import ROOTS_PIN_NAME
    from ...core.uuid_registry import compute_vg_hash
    from ...models.groups import encode_vertex_group_identifier
    from ...models.material_locks import unlocked_values
    from .pin_ops import pin_already_exists

    made = []
    if obj.data.surface is not None and not pin_already_exists(
        group, obj_uuid, ROOTS_PIN_NAME,
    ):
        pin = group.pin_vertex_groups.add()
        pin.name = encode_vertex_group_identifier(obj.name, ROOTS_PIN_NAME)
        pin.object_uuid = obj_uuid
        pin.vg_hash = str(compute_vg_hash(obj, ROOTS_PIN_NAME))
        made.append(
            iface_(
                "'{name}' is attached to '{surface}', so its roots are pinned"
            ).format(name=obj.name, surface=obj.data.surface.name)
        )
    if is_first_object and group.bend_rest_angle_source == "FLAT":
        group.bend_rest_angle_source = "FROM_GEOMETRY"
        made.append(
            iface_(
                "Rest Angle set to From Initial Geometry so '{name}' keeps "
                "its groom"
            ).format(name=obj.name)
        )
    # Written like a preset's values: a padlocked offset keeps what the artist
    # set.
    offsets = unlocked_values(
        {"contact_offset": 0.0, "contact_offset_rat": 0.0}, group,
    ) if is_first_object else {}
    if any(getattr(group, prop) != value for prop, value in offsets.items()):
        for prop, value in offsets.items():
            setattr(group, prop, value)
        made.append(
            iface_(
                "Contact Offset set to zero: a strand of '{name}' is held "
                "off other surfaces by the Contact Gap alone"
            ).format(name=obj.name)
        )
    return made


def assignment_refusal_text(obj, refusal) -> str:
    """What the panel says of a refusal of ``core.utils.assignment_refusal``."""
    kind, value = refusal
    if kind == "finished_view":
        return iface_("Object '{name}' is the finished view of sewn pieces, not cloth. Add the pieces instead.").format(name=obj.name)
    if kind == "fastened":
        return iface_("Object '{name}' is fastened to a piece and is never simulated. Unfasten it first.").format(name=obj.name)
    if kind == "not_particle_mesh":
        return iface_("Object '{name}' is not a particle mesh. Convert to particle mesh first.").format(name=obj.name)
    if kind == "linked_duplicate":
        return iface_("Object '{name}' is a Linked Duplicate (shares mesh data with {sibling!r}). Make it single-user (Object > Relations > Make Single User > Object & Data) before assigning.").format(name=obj.name, sibling=value)
    return iface_("Object '{name}' has {count} duplicate face(s) (two triangles sharing the same three vertices), usually from doubled geometry. Select the mesh in Edit Mode and run Mesh > Merge > By Distance (or delete the duplicate faces) before assigning.").format(name=obj.name, count=value)


# [node] group.objects
# [feature] op:object.add_objects_to_group
@refuse_when_unavailable
class OBJECT_OT_AddObjectsToGroup(SteppedOperator, Operator):
    """Add selected objects to the active group"""

    bl_idname = "object.add_objects_to_group"
    bl_label = "Add Selected Objects"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_AddObjectsToGroup.group_index
    group_index: bpy.props.IntProperty(options={'HIDDEN'})  # pyright: ignore

    @classmethod
    def poll(cls, context):
        return len(selected_objects(context)) > 0

    def steps(self, context, job):
        from .overlay import apply_object_overlays

        scene = context.scene
        group = get_group_from_index(scene, self.group_index)
        if group is None:
            # [feature] msg:OBJECT_OT_AddObjectsToGroup.group_not_found
            self.report({"ERROR"}, iface_("Group not found"))
            return {"CANCELLED"}

        from ...core.uuid_registry import get_or_create_object_uuid
        existing_uuids = {a.uuid for a in group.assigned_objects if a.uuid}
        group_uuid = group.ensure_uuid()

        from ...core.utils import accepts_object_type, assignment_refusal_steps
        # The members of the other active groups, read once for every
        # selected object, on the first one that gets that far.
        other_members = None
        selected = list(selected_objects(context))
        # Cameras, lights and empties swept up beside meshes are left out in
        # silence; said when the click added nothing.
        not_meshes = []
        # Each object is assigned whole in one step, so a canceled run leaves
        # the ones before it in the group and the rest as they were.
        try:
            for index, obj in enumerate(selected):
                job.progress = index / len(selected)
                yield
                is_acceptable = accepts_object_type(obj, group.object_type)
                obj_uid = get_or_create_object_uuid(obj)
                # A linked object keeps nothing written on it (its solve's
                # cache modifier included), whatever identifier it came with.
                if obj.library is not None or not obj_uid:
                    # [feature] msg:OBJECT_OT_AddObjectsToGroup.object_is_library_linked_and_cannot
                    told(self).report(
                        {"WARNING"},
                        iface_("Object '{name}' is library-linked and cannot be assigned").format(name=obj.name),
                    )
                    continue
                if not is_acceptable:
                    if obj.type in ("CURVE", "CURVES"):
                        # [feature] msg:OBJECT_OT_AddObjectsToGroup.object_was_not_added_curves_go
                        told(self).report(
                            {"WARNING"},
                            iface_("Object '{name}' was not added: curves go in a Rod group").format(name=obj.name),
                        )
                    else:
                        not_meshes.append(obj)
                    continue
                if obj_uid in existing_uuids:
                    continue

                # A SAND group accepts ONLY a committed particle mesh (a
                # faceless cloud of grain centers stamped ``particle_mesh``);
                # convert a solid mesh first. A Linked Duplicate is refused
                # because shared mesh data would let the encoder ship
                # inconsistent coordinates for two assigned objects and
                # corrupt PC2 playback; the user makes it single-user. Doubled
                # geometry (two triangles on the same three vertices) gives
                # the solver a degenerate bending element it aborts on; the
                # user merges it rather than having faces silently dropped.
                refusal = yield from assignment_refusal_steps(obj, group.object_type)
                if refusal is not None:
                    self.report({"ERROR"}, assignment_refusal_text(obj, refusal))
                    continue

                if other_members is None:
                    other_members = {
                        a.uuid
                        for other_group in iterate_active_object_groups(scene)
                        if other_group.ensure_uuid() != group_uuid
                        for a in other_group.assigned_objects
                        if a.uuid
                    }
                if obj_uid in other_members:
                    # [feature] msg:OBJECT_OT_AddObjectsToGroup.object_is_already_in_another_group
                    told(self).report(
                        {"WARNING"},
                        iface_("Object '{name}' is already in another group").format(name=obj.name),
                    )
                    continue

                is_first_object = len(group.assigned_objects) == 0
                item = group.assigned_objects.add()
                item.name = obj.name
                item.uuid = get_or_create_object_uuid(obj)
                if obj.type == "CURVES":
                    for line in _apply_hair_curves_defaults(
                        group, obj, item.uuid, is_first_object,
                    ):
                        told(self).report({"INFO"}, line)
                # The Wireframe and All Edges viewport overlays belong to
                # the user: assignment and removal leave them as they are.
                if obj.type == "MESH" and group.object_type == "ROD":
                    # A Wireframe draws the edges of faces and nothing else:
                    # on an edge mesh, the usual way to model a rope, it
                    # leaves no vertex at all and the rod disappears, and it
                    # hides any loose edge of a mesh that has faces too.
                    faces_only = bool(obj.data.polygons) and not any(
                        e.is_loose for e in obj.data.edges
                    )
                    if faces_only and not any(
                        m.type == "WIREFRAME" for m in obj.modifiers
                    ):
                        wire = obj.modifiers.new(name="Wireframe", type="WIREFRAME")
                        # Even-offset compensates sharp dihedrals by extruding
                        # further; rod simulations fold/crease faces freely
                        # (only edge length is constrained), and that turns
                        # into wild visual jumps in the wireframe geometry.
                        # Uniform thickness keeps the visualization stable.
                        wire.use_even_offset = False
                        new_idx = len(obj.modifiers) - 1
                        if new_idx > 0:
                            obj.modifiers.move(new_idx, 0)
                # Set object color to group color if overlay is enabled
                if group.show_overlay_color:
                    obj.color = group.color
                job.wrote = True
            if not job.wrote:
                for obj in not_meshes:
                    # [feature] msg:OBJECT_OT_AddObjectsToGroup.object_was_not_added_it_is
                    told(self).report(
                        {"WARNING"},
                        iface_("Object '{name}' was not added: it is not a mesh").format(name=obj.name),
                    )
        finally:
            # A canceled or failed run shows what it had assigned by then.
            if not job.stale:
                apply_object_overlays()
                _show_group_tint(group)

        return {"FINISHED"}


def _show_group_tint(group) -> None:
    """Show the per-object tint the group's assignment wrote.

    It only renders when the Solid shading sub-mode is OBJECT. The user signed
    up for the tint by clicking Add, so flip every Solid VIEW_3D's color
    sub-mode to OBJECT as a one-shot here. We do not touch non-SOLID modes
    (Material / Rendered previews use materials anyway), and we never re-flip
    on every redraw / undo: that was the prior bug fixed in overlay.py. See
    feedback_narrow_user_owned_state_writes for the rule: writes to user-owned
    viewport state are allowed inside an explicit user-invoked operator.
    """
    if not group.show_overlay_color:
        return
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type != "VIEW_3D":
                continue
            for sp in area.spaces:
                if sp.type != "VIEW_3D":
                    continue
                if sp.shading.type == "SOLID":
                    sp.shading.color_type = "OBJECT"


def group_removal_refusal() -> str:
    """Why no object can be taken out of its group now, or "".

    Taking an object out of its group deletes its playback cache. Render
    Animation plays the caches frame by frame and does not look at group
    membership, so a removal under it would delete a solve it is rendering
    and the render would finish and report "finished" without it. The jobs
    that do read membership on every tick stay open to a removal: a bake and
    the two captures stop, naming the object, without writing; a staged
    encode stops when the groups change between its stages; and a frame
    being applied skips an object that has left its groups. The Remove
    button's poll, the MCP tools remove_object_from_group and
    remove_all_objects_from_group, and the scripting API's ``group.remove``
    read this one function, and so do Remove Stale Cache and its MCP tool,
    which delete the caches of objects in no group, which the render plays
    too.
    """
    from ..debug_ops import is_render_anim_running

    if is_render_anim_running():
        return iface_("Render Animation is in progress; wait for it to finish")
    return ""


def remove_assigned_object(group, index: int, held=None) -> None:
    """Take the object at *index* of *group*'s list out of the group.

    *held* is ``uuids_held_outside(group_pointers([group]))`` when the caller
    removes many objects of one group and has read it once.

    The Remove button and the MCP removal tools both run this, so an object
    leaves with the same state either way: its tint and playback cache are
    taken off it while it is still a member, and every group reference naming
    it (pins, allowance entries, merge pairs) goes with the assignment.
    """
    obj_uuid = _take_out(group, index, held)
    if obj_uuid:
        cleanup_group_references_for_object(group, obj_uuid)
    group.assigned_objects_index = index_after_removal(
        group.assigned_objects_index, [index], len(group.assigned_objects)
    )


def remove_all_assigned_objects(group) -> None:
    """:func:`remove_assigned_object` for every object of *group*, the last
    first, with what names them dropped in one pass: dropped per object, each
    pass walked every pin of the group. One that raises leaves the objects
    before it out of the group, and nothing on the group naming them."""
    from ...core.pc2 import group_pointers, uuids_held_outside
    from ...core.uuid_registry import object_index

    held = uuids_held_outside(group_pointers([group]))
    gone, removed = set(), []
    try:
        with object_index():
            while group.assigned_objects:
                index = len(group.assigned_objects) - 1
                gone.add(_take_out(group, index, held))
                removed.append(index)
    finally:
        cleanup_group_references_for_objects(group, gone - {""})
        group.assigned_objects_index = index_after_removal(
            group.assigned_objects_index, removed, len(group.assigned_objects)
        )


def _take_out(group, index: int, held) -> str:
    """Take the row at *index* out of *group*'s list, with the tint and the
    playback cache of its object, and return its UUID. What else on the group
    names it is the caller's to drop, except for a row without a UUID."""
    from ...core.pc2 import cleanup_mesh_cache
    from ...core.uuid_registry import resolve_assigned

    assigned = group.assigned_objects[index]
    obj_uuid = assigned.uuid
    obj_name = assigned.name
    obj = resolve_assigned(assigned) if obj_uuid else None
    from ...core.pc2 import group_pointers, held_outside

    # A group of another scene (a Linked Copy shares its objects) may still
    # hold the object: its cache and tint are that group's to keep playing.
    if obj and not held_outside(obj_uuid, group_pointers([group]), held):
        # First, so a cache file that cannot be deleted leaves the object
        # untouched in its group.
        cleanup_mesh_cache(obj)
        reset_object_display(obj)

    group.assigned_objects.remove(index)
    if not obj_uuid:
        cleanup_unmigrated_references(group, obj_name)
    return obj_uuid


# [node] group.objects
# [feature] op:object.remove_object_from_group
@refuse_when_unavailable
class OBJECT_OT_RemoveObjectFromGroup(Operator):
    """Remove the selected object from the group"""

    bl_idname = "object.remove_object_from_group"
    bl_label = "Remove Object"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_RemoveObjectFromGroup.group_index
    group_index: bpy.props.IntProperty(options={'HIDDEN'})  # pyright: ignore

    @classmethod
    def poll(cls, _context):
        refusal = group_removal_refusal()
        if refusal:
            cls.poll_message_set(refusal)
            return False
        return True

    def execute(self, context):
        from .overlay import apply_object_overlays

        scene = context.scene
        group = get_group_from_index(scene, self.group_index)
        if group is not None:
            index = group.assigned_objects_index
            if 0 <= index < len(group.assigned_objects):
                remove_assigned_object(group, index)

            apply_object_overlays()
            return {"FINISHED"}

        # [feature] msg:OBJECT_OT_RemoveObjectFromGroup.group_not_found
        self.report({"ERROR"}, iface_("Group not found"))
        return {"CANCELLED"}


_cleanup_scheduled = False
# The pass that waits for a job to end, when there is one.
_cleanup_retry = None


def _scene_objects() -> set:
    """``session_uid`` of every object some scene of the file shows."""
    return {obj.session_uid for scene in bpy.data.scenes for obj in scene.objects}


def _apply_cleanup():
    """Deferred cleanup body — runs from a timer, outside depsgraph context.

    Blender 5.x forbids ID writes (collection mutation, obj.color) from
    depsgraph_update_post. This timer tick fires after the depsgraph
    evaluation completes, so the writes are allowed.

    An object deleted from the scene stays in the file while something else
    names it (the finished view of sewn pieces, a modifier, a constraint). It
    leaves its group too, once no scene has it, but not under a job, which
    reads the groups: the pass then comes back when the job has ended. Undoing
    the deletion brings back the row and the seams with the object.
    """
    global _cleanup_scheduled, _cleanup_retry
    _cleanup_scheduled = False

    from ...mesh_ops.cleaning_ops import mesh_edit_refusal
    from .overlay import apply_object_overlays
    from .removed_pins import note_removed_pins

    scene = bpy.context.scene
    if scene is None:
        return None
    changed = False
    resolve = assigned_resolver()
    shown = busy = None

    for group in iterate_active_object_groups(scene):
        indices_to_remove = []
        # Walked in order: indexing a collection property walks to the index.
        for i, assigned in enumerate(group.assigned_objects):
            # resolve_assigned() also calls _sync_all_names() when
            # assigned.name drifts from obj.name, so every downstream
            # reference (pin_items, merge_pairs, saved keyframes) is kept
            # coherent through the single reconciler in core/uuid_registry.
            # Do NOT write assigned.name directly here: it would skip siblings.
            obj = resolve(assigned)
            if obj is None:
                indices_to_remove.append(i)
                continue
            if shown is None:
                shown = _scene_objects()
            if obj.session_uid not in shown:
                if busy is None:
                    busy = bool(mesh_edit_refusal())
                if not busy:
                    indices_to_remove.append(i)
        removed = set()
        if indices_to_remove:
            rows = [group.assigned_objects[i] for i in indices_to_remove]
            note_removed_pins(scene, group, {row.uuid: row.name for row in rows if row.uuid})
        for i in reversed(indices_to_remove):
            removed.add(group.assigned_objects[i].uuid)
            group.assigned_objects.remove(i)
            changed = True
        cleanup_group_references_for_objects(group, removed)
        if indices_to_remove:
            group.assigned_objects_index = index_after_removal(
                group.assigned_objects_index, indices_to_remove,
                len(group.assigned_objects),
            )

    # ``obj.color`` is NOT touched here. The add-on writes a display color
    # only on an object that is in a group, and clears it while that object
    # is still a member, at the point membership ends: every operator that
    # disowns an object calls ``reset_object_display`` before dropping the
    # assignment. An object that is not in a group is the user's, so a
    # scene-wide pass has nothing it is allowed to write. Scanning for a
    # stray tint instead of clearing it at the source is what made the
    # Object Properties color field unsettable on every mesh in the file,
    # since a non-member and a never-tinted object are indistinguishable
    # from here.
    #
    # A copy made with Duplicate inherits the color of the member it was
    # copied from and belongs to no group. It is not found by scanning here:
    # the pass that takes the UUID it shares with the member knows it is a
    # copy and gives it the default color (``_drop_copied_tints``).

    # Merge pairs are not scanned here. A pair ends with its object's
    # membership, which the loop above ends through
    # ``cleanup_group_references_for_object`` for a deleted object. A pair
    # whose object sits in a DEACTIVATED group is the artist's, kept for when
    # the group is switched back on, and Transfer refuses it by name meanwhile
    # (``merge_pair_problem``).

    if busy and not is_pending(_cleanup_retry):
        _cleanup_retry = once(_apply_cleanup, 1.0)
    if changed:
        apply_object_overlays()
    return None


@bpy.app.handlers.persistent
def _cleanup_deleted_objects(scene, depsgraph):
    """Schedule deferred cleanup of stale group references.

    Blender 5.x disallows ID writes from depsgraph handlers, so we only
    mark that cleanup is needed and let a one-shot timer run the actual
    mutations from a permissive context.
    """
    global _cleanup_scheduled
    if _cleanup_scheduled:
        return
    _cleanup_scheduled = True
    once(_apply_cleanup)


classes = (
    OBJECT_OT_CreateGroup,
    OBJECT_OT_DeleteGroup,
    OBJECT_OT_DuplicateGroup,
    OBJECT_OT_DeleteAllGroups,
    OBJECT_OT_AddObjectsToGroup,
    OBJECT_OT_RemoveObjectFromGroup,
    OBJECT_OT_DismissRemovedPins,
)


@bpy.app.handlers.persistent
def _reset_cleanup_flag_on_load(*_args):
    """Clear the single-shot guard when a new .blend loads.

    If a file is saved mid-cycle (flag True), then reopened, the stale
    flag would suppress the next legitimate cleanup scheduling.
    """
    global _cleanup_scheduled
    _cleanup_scheduled = False


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.app.handlers.depsgraph_update_post.append(_cleanup_deleted_objects)
    for h in list(bpy.app.handlers.load_post):
        if getattr(h, "__name__", "") == "_reset_cleanup_flag_on_load":
            bpy.app.handlers.load_post.remove(h)
    bpy.app.handlers.load_post.append(_reset_cleanup_flag_on_load)


def unregister():
    # Remove all instances (handles reload where function identity changes)
    handlers = bpy.app.handlers.depsgraph_update_post
    for h in list(handlers):
        if getattr(h, "__name__", "") == "_cleanup_deleted_objects":
            handlers.remove(h)
    for h in list(bpy.app.handlers.load_post):
        if getattr(h, "__name__", "") == "_reset_cleanup_flag_on_load":
            bpy.app.handlers.load_post.remove(h)
    # The add-on's own unregister took the pending tick away
    # (``core.deferred.cancel_all``); the guard that says one is waiting
    # must not outlive it.
    global _cleanup_scheduled
    _cleanup_scheduled = False
    # Ends a run in slices first: Blender frees a modal operator of an
    # unregistered class without calling its cancel().
    unregister_classes(classes)
