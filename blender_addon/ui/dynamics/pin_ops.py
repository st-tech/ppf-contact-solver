# File: pin_ops.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
import json
import re

import numpy as np

import bpy  # pyright: ignore

from bpy.types import Operator  # pyright: ignore

from ...i18n.text import iface_

from ...core.pin_follow import other_motion_refusal
from ...core.pin_keys import renumbered_keys_refusal, stamp_keyed_vertices
from ...core.op_reports import told
from ...core.edit_modes import objects_sharing_mode, reenter_mode
from ...core.selection import active_object, mode as context_mode, edit_object as context_edit_object, set_mode
from ...core.utils import get_vertices_in_group, redraw_all_areas
from ...models.collection_utils import safe_update_index
from ...models.enum_props import EnumProperty
from ...models.groups import (
    RIGID_PIN_OP_TYPES,
    rigid_pin_refusal,
    static_pin_refusal,
)
from ..state import iterate_active_object_groups
from .utils import get_group_from_index, unregister_classes, dialog_target_changed
from ...core.availability import refuse_when_unavailable
from ...core.stepped_op import SteppedOperator
from ...core.linked_data import (
    linked_data_action_refusal,
    linked_data_refusal,
    linked_key_removal_refusal,
)


def pin_already_exists(group, obj_uuid: str, vg_name: str) -> bool:
    """Return True when *group* already holds a pin for (obj_uuid, vg_name).

    Identity is keyed on the object UUID plus the decoded vertex-group
    name, never on the raw encoded identifier. The identifier embeds the
    object's display name, so an object (or content-hashed vertex group)
    rename changes the stored string while the logical pin is unchanged.
    Keying on UUID + decoded name keeps this consistent with
    _raw_create_pin and the MCP handler add_pin_vertex_group.
    """
    from ...models.groups import decode_vertex_group_identifier

    for item in group.pin_vertex_groups:
        if item.object_uuid != obj_uuid:
            continue
        _, item_vg = decode_vertex_group_identifier(item.name)
        if item_vg == vg_name:
            return True
    return False


def refresh_pin_hashes(obj, vg_name: str, vg_hash=None) -> None:
    """Restate the content hash of every pin naming *vg_name* on *obj*, in
    every scene.

    Called after the membership is rewritten. The hash is what follows a later
    rename, and what tells the encoder the pinned vertices changed. A vertex
    group belongs to the object, and an object linked into two scenes is
    pinned by the groups of both, so the scene shown is not the only one whose
    pins the rewrite changed.

    *vg_hash* is the hash when the caller has it, else it is taken once.
    """
    from ...core.uuid_registry import compute_vg_hash, get_object_uuid
    from ...models.groups import decode_vertex_group_identifier, has_addon_data

    obj_uuid = get_object_uuid(obj)
    for scene in bpy.data.scenes:
        if not has_addon_data(scene):
            continue
        for group in iterate_active_object_groups(scene):
            for pin in group.pin_vertex_groups:
                if pin.object_uuid != obj_uuid:
                    continue
                if decode_vertex_group_identifier(pin.name)[1] == vg_name:
                    if vg_hash is None:
                        vg_hash = compute_vg_hash(obj, vg_name)
                    pin.vg_hash = str(vg_hash)


def edit_selection(obj):
    """The Edit Mode selection of a mesh, curve or Hair Curves object, as the
    Create button pins it: ``(indices, weights)``.

    ``weights`` holds one weight for every point of a Hair Curves object whose
    selection carries them (painted in Sculpt Mode), and is None otherwise.
    """
    if obj.type == "MESH":
        import bmesh

        bm = bmesh.from_edit_mesh(obj.data)
        return [i for i, v in enumerate(bm.verts) if v.select], None
    if obj.type == "CURVES":
        from ...core.hair_curves import (
            selected_point_mask,
            selected_point_weights,
        )

        indices = [int(i) for i in selected_point_mask(obj).nonzero()[0]]
        return indices, selected_point_weights(obj)
    selected = []
    index = 0
    for spline in obj.data.splines:
        if spline.type == "BEZIER":
            flags = [p.select_control_point for p in spline.bezier_points]
        else:
            flags = [p.select for p in spline.points]
        selected.extend(index + i for i, flag in enumerate(flags) if flag)
        index += len(flags)
    return selected, None


# [node] pin.selection
# [feature] op:object.create_pin_vertex_group
@refuse_when_unavailable
class OBJECT_OT_CreatePinVertexGroup(Operator):
    """Create a vertex group from selected vertices and add it to the pin list"""

    bl_idname = "object.create_pin_vertex_group"
    bl_label = "Create"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_CreatePinVertexGroup.opened_for
    opened_for: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})  # pyright: ignore
    # [feature] prop:OBJECT_OT_CreatePinVertexGroup.group_index
    group_index: bpy.props.IntProperty(options={'HIDDEN'})  # pyright: ignore
    # [feature] prop:OBJECT_OT_CreatePinVertexGroup.vg_name
    vg_name: bpy.props.StringProperty(  # pyright: ignore
        name="Vertex Group Name",
        default="pin",
        description="Name for the new vertex group",
    )

    @classmethod
    def poll(cls, context):
        if context_mode(context) == "EDIT_MESH":
            obj = context_edit_object(context)
            if obj is None or obj.type != "MESH":
                return False
            # The edit mesh's own count of selected vertices: a walk over
            # every vertex per redraw cost 5.6 ms on 160k vertices with none
            # selected.
            if obj.data.total_vert_sel == 0:
                return False
        elif context_mode(context) == "EDIT_CURVE":
            obj = context_edit_object(context)
            if obj is None or obj.type != "CURVE":
                return False
            # Check if any control points are selected
            has_selected = False
            for s in obj.data.splines:
                if s.type == "BEZIER":
                    if any(bp.select_control_point for bp in s.bezier_points):
                        has_selected = True
                        break
                elif s.type in ("NURBS", "POLY"):
                    if any(p.select for p in s.points):
                        has_selected = True
                        break
            if not has_selected:
                return False
        elif context_mode(context) == "EDIT_CURVES":
            obj = context_edit_object(context)
            if obj is None or obj.type != "CURVES":
                return False
            from ...core.hair_curves import selected_point_mask
            if not selected_point_mask(obj).any():
                return False
        else:
            return False
        obj = context_edit_object(context)
        # Check the object belongs to at least one active group
        from ...core.uuid_registry import get_object_uuid
        obj_uuid = get_object_uuid(obj)
        if not obj_uuid:
            return False
        scene = context.scene
        for group in iterate_active_object_groups(scene):
            if group.object_type == "STATIC":
                continue
            for assigned in group.assigned_objects:
                if assigned.uuid == obj_uuid:
                    return True
        return False

    def invoke(self, context, event):
        self.opened_for = self._picked(context)
        return context.window_manager.invoke_props_dialog(self)

    def _picked(self, context) -> str:
        """The edited object and the group the pin goes to."""
        obj = context_edit_object(context)
        group = get_group_from_index(context.scene, self.group_index)
        return f"{obj.session_uid if obj else ''}\n{group.uuid if group else ''}"

    def draw(self, context):
        self.layout.prop(self, "vg_name")

    def execute(self, context):
        from .overlay import apply_object_overlays

        if dialog_target_changed(self, self._picked(context)):
            return {"CANCELLED"}
        obj = context_edit_object(context)
        if obj is None:
            # [feature] msg:OBJECT_OT_CreatePinVertexGroup.no_active_edit_object
            self.report({"ERROR"}, iface_("No active edit object"))
            return {"CANCELLED"}

        scene = context.scene
        group = get_group_from_index(scene, self.group_index)
        if group is None:
            # [feature] msg:OBJECT_OT_CreatePinVertexGroup.group_not_found
            self.report({"ERROR"}, iface_("Group not found"))
            return {"CANCELLED"}
        refusal = static_pin_refusal(group)
        if refusal:
            self.report({"ERROR"}, refusal)
            return {"CANCELLED"}

        # Check this object is in the group (UUID comparison)
        from ...core.uuid_registry import get_object_uuid as _get_uuid
        _obj_uid = _get_uuid(obj)
        if not _obj_uid or not any(a.uuid == _obj_uid for a in group.assigned_objects):
            # [feature] msg:OBJECT_OT_CreatePinVertexGroup.is_not_in_this_group
            self.report({"ERROR"}, iface_("'{name}' is not in this group").format(name=obj.name))
            return {"CANCELLED"}

        name = self.vg_name.strip()
        if not name:
            # [feature] msg:OBJECT_OT_CreatePinVertexGroup.name_cannot_be_empty
            self.report({"ERROR"}, iface_("Name cannot be empty"))
            return {"CANCELLED"}
        from ...core.pin_rename import pin_name_refusal
        refusal = pin_name_refusal(name)
        if refusal:
            self.report({"ERROR"}, refusal)
            return {"CANCELLED"}
        stored = (
            obj.vertex_groups.get(name) is not None if obj.type == "MESH"
            else obj.data.attributes.get(name) is not None if obj.type == "CURVES"
            else f"_pin_{name}" in obj
        )
        if not stored:
            # A new name, held to the rule every route that names a pin uses.
            from ...core.display_names import name_text_refusal
            refusal = name_text_refusal(iface_("The pin name"), name)
            if refusal:
                self.report({"ERROR"}, refusal)
                return {"CANCELLED"}

        selected, hair_weights = edit_selection(obj)

        if not selected:
            # [feature] msg:OBJECT_OT_CreatePinVertexGroup.no_vertices_selected
            self.report({"ERROR"}, iface_("No vertices selected"))
            return {"CANCELLED"}

        # Switch to object mode, which takes every object of the Edit Mode
        # session out of it; every one goes back below.
        sharing = objects_sharing_mode(obj)
        set_mode(mode="OBJECT")

        if obj.type == "MESH":
            # Use Blender vertex groups for meshes
            vg = obj.vertex_groups.get(name)
            if vg is None:
                vg = obj.vertex_groups.new(name=name)
            else:
                # vg.add(..., "REPLACE") only overwrites weights for the
                # listed indices, so clear stale membership first.
                #
                # Credit: recappingdude-code reported pin vertices that could
                # not be removed (GitHub issue #42).
                vg.remove(list(range(len(obj.data.vertices))))
            vg.add(selected, 1.0, "REPLACE")
        elif obj.type == "CURVE":
            # Store as custom property for curves (no native vertex group support)
            key = f"_pin_{name}"
            obj[key] = json.dumps(selected)
        elif obj.type == "CURVES":
            # A Hair Curves pin is a point attribute, which Blender carries
            # through edits to the groom the way it carries a vertex group
            # through edits to a mesh: a boolean one for a plain selection,
            # a float one for a selection that carries weights.
            from ...core.hair_curves import store_pin, store_pin_weights
            try:
                if hair_weights is not None:
                    store_pin_weights(obj, name, hair_weights)
                else:
                    hair_mask = np.zeros(len(obj.data.points), dtype=bool)
                    hair_mask[selected] = True
                    store_pin(obj, name, hair_mask)
            except ValueError as e:
                reenter_mode(sharing, "EDIT")
                self.report({"ERROR"}, str(e))
                return {"CANCELLED"}

        # Add to pin list
        from ...core.uuid_registry import (
            compute_vg_hash, get_or_create_object_uuid, hash_indices)
        from ...models.groups import encode_vertex_group_identifier
        obj_uuid = get_or_create_object_uuid(obj)
        if not obj_uuid:
            reenter_mode(sharing, "EDIT")
            # [feature] msg:OBJECT_OT_CreatePinVertexGroup.is_not_writable_library_linked
            self.report({"ERROR"}, iface_("'{name}' is not writable (library-linked)").format(name=obj.name))
            return {"CANCELLED"}
        # A mesh's group was made or emptied above, so it holds the selection
        # and nothing else: reading that back is a Python step per vertex.
        new_hash = (hash_indices(selected) if obj.type == "MESH"
                    else compute_vg_hash(obj, name))
        # Duplicate check by UUID + vg_name — consistent with _raw_create_pin
        # and MCP handler add_pin_vertex_group.
        if not pin_already_exists(group, obj_uuid, name):
            identifier = encode_vertex_group_identifier(obj.name, name)
            item = group.pin_vertex_groups.add()
            item.name = identifier
            item.object_uuid = obj_uuid
            item.vg_hash = str(new_hash)
        refresh_pin_hashes(obj, name, new_hash)

        reenter_mode(sharing, "EDIT")
        apply_object_overlays()
        # [feature] msg:OBJECT_OT_CreatePinVertexGroup.created_pin_with_points
        self.report({"INFO"}, iface_("Created pin '{name}' with {count} points").format(name=name, count=len(selected)))
        return {"FINISHED"}


# [node] pin.vertex_group
# [feature] op:object.add_pin_vertex_group
class OBJECT_OT_AddPinVertexGroup(Operator):
    """Add selected vertex group to pin list"""

    bl_idname = "object.add_pin_vertex_group"
    bl_label = "Add"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_AddPinVertexGroup.group_index
    group_index: bpy.props.IntProperty(options={'HIDDEN'})  # pyright: ignore

    def execute(self, context):
        from .overlay import apply_object_overlays

        scene = context.scene
        group = get_group_from_index(scene, self.group_index)
        if group is None:
            # [feature] msg:OBJECT_OT_AddPinVertexGroup.group_not_found
            self.report({"ERROR"}, iface_("Group not found"))
            return {"CANCELLED"}
        refusal = static_pin_refusal(group)
        if refusal:
            self.report({"ERROR"}, refusal)
            return {"CANCELLED"}

        identifier = group.pin_vertex_group_items
        if identifier == "NONE":
            return {"CANCELLED"}

        from ...models.groups import decode_vertex_group_identifier, encode_vertex_group_identifier
        from ...core.uuid_registry import get_or_create_object_uuid, compute_vg_hash, get_object_by_uuid, object_index

        obj_name, vg_name = decode_vertex_group_identifier(identifier)
        with object_index():
            members = [get_object_by_uuid(a.uuid) if a.uuid else None
                       for a in group.assigned_objects]
        # A vertex group name holding "][" decodes as another pair, so it is
        # read from the identifier by the object's own name.
        from ...core.pin_rename import pin_name_refusal
        for candidate in members:
            prefix = f"[{candidate.name}][" if candidate is not None else ""
            if prefix and identifier.startswith(prefix):
                refusal = pin_name_refusal(identifier[len(prefix):-1])
                if refusal:
                    self.report({"ERROR"}, refusal)
                    return {"CANCELLED"}
        # The identifier came from the UUID-keyed vertex-group dropdown
        # (get_vertex_group_items).  Resolve by iterating assigned
        # objects purely by UUID + vertex-group existence.
        # The decoded obj_name is a display label only — never the
        # identity gate.
        obj = None
        if obj_name and vg_name:
            for assigned, candidate in zip(group.assigned_objects, members):
                if not assigned.uuid:
                    raise ValueError(
                        f"pin_ops: assigned object has empty UUID"
                        f" (name={getattr(assigned, 'name', '?')})"
                    )
                if candidate is None:
                    continue
                # Curves store pins as custom properties, not vertex groups
                if candidate.type == "CURVE":
                    has_vg = f"_pin_{vg_name}" in candidate
                elif candidate.type == "CURVES":
                    from ...core.hair_curves import pin_exists
                    has_vg = pin_exists(candidate, vg_name)
                else:
                    has_vg = (
                        hasattr(candidate, "vertex_groups")
                        and vg_name in (vg.name for vg in candidate.vertex_groups)
                    )
                if has_vg:
                    obj = candidate
                    if candidate.name == obj_name:
                        break  # exact name still matches — prefer it
        if not obj:
            # [feature] msg:OBJECT_OT_AddPinVertexGroup.could_not_resolve_pin_object_by
            self.report({"ERROR"}, iface_("Could not resolve pin object by UUID"))
            return {"CANCELLED"}

        resolved_uuid = get_or_create_object_uuid(obj)
        if not resolved_uuid:
            # [feature] msg:OBJECT_OT_AddPinVertexGroup.is_not_writable_library_linked
            self.report({"ERROR"}, iface_("'{name}' is not writable (library-linked)").format(name=obj.name))
            return {"CANCELLED"}

        # Duplicate check by (resolved UUID, vg_name) — consistent with
        # CreatePinVertexGroup, _raw_create_pin, and the MCP handler. The
        # stored identifier embeds the display object name, so a raw
        # string compare would let a rename slip the same logical pin past
        # this guard and add it twice.
        if not pin_already_exists(group, resolved_uuid, vg_name):
            item = group.pin_vertex_groups.add()
            item.name = encode_vertex_group_identifier(obj.name, vg_name)
            item.object_uuid = resolved_uuid
            if vg_name:
                item.vg_hash = str(compute_vg_hash(obj, vg_name))

        apply_object_overlays()
        return {"FINISHED"}


# [node] pin
# [feature] op:object.remove_pin_vertex_group
class OBJECT_OT_RemovePinVertexGroup(Operator):
    """Remove selected vertex group from pin list"""

    bl_idname = "object.remove_pin_vertex_group"
    bl_label = "Remove"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_RemovePinVertexGroup.group_index
    group_index: bpy.props.IntProperty(options={'HIDDEN'})  # pyright: ignore

    def execute(self, context):
        from .overlay import apply_object_overlays

        scene = context.scene
        group = get_group_from_index(scene, self.group_index)
        if group is None:
            # [feature] msg:OBJECT_OT_RemovePinVertexGroup.group_not_found
            self.report({"ERROR"}, iface_("Group not found"))
            return {"CANCELLED"}

        index = group.pin_vertex_groups_index
        if 0 <= index < len(group.pin_vertex_groups):
            group.pin_vertex_groups.remove(index)
            group.pin_vertex_groups_index = safe_update_index(index, len(group.pin_vertex_groups))

        apply_object_overlays()
        return {"FINISHED"}


# [node] action.move_pin_vertex_group
# [feature] op:object.move_pin_vertex_group
@refuse_when_unavailable
class OBJECT_OT_MovePinVertexGroup(Operator):
    """Move the selected pin up or down in the list.

    Pin order matters: when pins overlap (share vertices), the pin lower
    in the list takes precedence for the shared vertices.
    """

    bl_idname = "object.move_pin_vertex_group"
    bl_label = "Move Pin"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_MovePinVertexGroup.group_index
    group_index: bpy.props.IntProperty(options={'HIDDEN'})  # pyright: ignore
    # [feature] prop:OBJECT_OT_MovePinVertexGroup.direction
    direction: bpy.props.IntProperty()  # pyright: ignore  # -1 = up, 1 = down

    @classmethod
    def poll(cls, context):
        from .list_buttons import pin_group_rows, some_row_acts

        return some_row_acts(context.scene, pin_group_rows, move=True)

    def execute(self, context):
        scene = context.scene
        group = get_group_from_index(scene, self.group_index)
        if group is None:
            return {"CANCELLED"}
        idx = group.pin_vertex_groups_index
        n = len(group.pin_vertex_groups)
        new_idx = idx + self.direction
        if idx < 0 or idx >= n or new_idx < 0 or new_idx >= n:
            return {"CANCELLED"}
        group.pin_vertex_groups.move(idx, new_idx)
        group.pin_vertex_groups_index = new_idx
        return {"FINISHED"}


# [node] action.rename_pin_vertex_group
# [feature] op:object.rename_pin_vertex_group
class OBJECT_OT_RenamePinVertexGroup(Operator):
    """Rename a pin vertex group"""

    bl_idname = "object.rename_pin_vertex_group"
    bl_label = "Rename Pin"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_RenamePinVertexGroup.opened_for
    opened_for: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})  # pyright: ignore
    # [feature] prop:OBJECT_OT_RenamePinVertexGroup.group_index
    group_index: bpy.props.IntProperty(options={'HIDDEN'})  # pyright: ignore
    # [feature] prop:OBJECT_OT_RenamePinVertexGroup.new_name
    new_name: bpy.props.StringProperty(name="New Name")  # pyright: ignore

    def invoke(self, context, event):
        scene = context.scene
        group = get_group_from_index(scene, self.group_index)
        if group is None:
            return {"CANCELLED"}
        idx = group.pin_vertex_groups_index
        if idx < 0 or idx >= len(group.pin_vertex_groups):
            return {"CANCELLED"}
        from ...core.uuid_registry import resolve_pin
        pin_item = group.pin_vertex_groups[idx]
        resolve_pin(pin_item)
        from ...models.groups import decode_vertex_group_identifier
        _, vg_name = decode_vertex_group_identifier(pin_item.name)
        self.new_name = vg_name or ""
        self.opened_for = f"{group.uuid}\n{pin_item.name}"
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        from .overlay import apply_object_overlays
        from ...models.groups import decode_vertex_group_identifier
        from ...core.uuid_registry import resolve_pin, compute_vg_hash

        scene = context.scene
        group = get_group_from_index(scene, self.group_index)
        if group is None:
            # [feature] msg:OBJECT_OT_RenamePinVertexGroup.group_not_found
            self.report({"ERROR"}, iface_("Group not found"))
            return {"CANCELLED"}

        idx = group.pin_vertex_groups_index
        if idx < 0 or idx >= len(group.pin_vertex_groups):
            # [feature] msg:OBJECT_OT_RenamePinVertexGroup.no_pin_vertex_group_selected
            self.report({"WARNING"}, iface_("No pin vertex group selected"))
            return {"CANCELLED"}

        pin_item = group.pin_vertex_groups[idx]
        if dialog_target_changed(self, f"{group.uuid}\n{pin_item.name}"):
            return {"CANCELLED"}
        obj = resolve_pin(pin_item)
        obj_name, old_vg = decode_vertex_group_identifier(pin_item.name)
        if not obj or not old_vg:
            # [feature] msg:OBJECT_OT_RenamePinVertexGroup.cannot_resolve_pin
            self.report({"ERROR"}, iface_("Cannot resolve pin"))
            return {"CANCELLED"}

        new_vg = self.new_name.strip()
        if not new_vg or new_vg == old_vg:
            return {"CANCELLED"}

        from ...core.pin_rename import rename_target_refusal
        refusal = rename_target_refusal(obj, old_vg, new_vg)
        if refusal:
            self.report({"ERROR"}, refusal)
            return {"CANCELLED"}

        # Rename the actual vertex group or curve custom property
        if obj.type == "MESH":
            obj.vertex_groups[old_vg].name = new_vg
        elif obj.type == "CURVE":
            key_old = f"_pin_{old_vg}"
            if key_old in obj:
                obj[f"_pin_{new_vg}"] = obj[key_old]
                del obj[key_old]
        elif obj.type == "CURVES":
            from ...core.hair_curves import rename_pin
            try:
                rename_pin(obj, old_vg, new_vg)
            except ValueError as e:
                self.report({"ERROR"}, str(e))
                return {"CANCELLED"}

        if obj.type in ("MESH", "CURVES"):
            from ...core.hair_curves import rename_pin
            from ...core.pc2 import move_pin_anim_pc2
            try:
                move_pin_anim_pc2(obj, old_vg, new_vg)
            except OSError as e:
                # The capture file is held (Windows): the name goes back, so
                # the pin and its motion stay under one name.
                if obj.type == "MESH":
                    obj.vertex_groups[new_vg].name = old_vg
                else:
                    rename_pin(obj, new_vg, old_vg)
                # [feature] msg:OBJECT_OT_RenamePinVertexGroup.the_pin_s_captured_motion_could
                self.report({"ERROR"}, iface_("The pin's captured motion could not be moved, so the rename was undone: {error}").format(error=e))
                return {"CANCELLED"}

        # Update pin identifier and hash.
        from ...models.groups import encode_vertex_group_identifier
        pin_item.name = encode_vertex_group_identifier(obj.name, new_vg)
        pin_item.vg_hash = str(compute_vg_hash(obj, new_vg))

        # The pins of other groups and scenes that name the same group.
        from ...core.uuid_registry import sync_pins_of_object
        sync_pins_of_object(pin_item.object_uuid)

        apply_object_overlays()
        self.report({"INFO"}, iface_("Renamed '{old_name}' to '{new_name}'").format(old_name=old_vg, new_name=new_vg))
        return {"FINISHED"}


def pin_member_indices(obj, vg_name: str) -> set[int] | None:
    """The vertices (control points of a curve, points of Hair Curves) the pin
    *vg_name* of *obj* holds, or None for a mesh with no such vertex group."""
    if obj.type == "CURVE":
        raw = obj.get(f"_pin_{vg_name}")
        return set(json.loads(raw)) if raw else set()
    if obj.type == "CURVES":
        from ...core.hair_curves import pin_indices
        return set(pin_indices(obj, vg_name))
    vg = obj.vertex_groups.get(vg_name)
    if not vg:
        return None
    return set(get_vertices_in_group(obj, vg))


def _edit_mesh_members(bm, vg_index: int) -> list:
    """The vertices of the edit mesh *bm* that vertex group *vg_index* holds.
    They last as long as the caller keeps *bm*."""
    layer = bm.verts.layers.deform.active
    if layer is None:
        return []
    return [vert for vert in bm.verts if vg_index in vert[layer]]


def _pin_select(operator, context, select):
    """Select or deselect pin vertices in edit mode (like Blender's built-in)."""
    import bmesh

    from ...models.groups import decode_vertex_group_identifier

    scene = context.scene
    group = get_group_from_index(scene, operator.group_index)
    if group is None:
        # [feature] msg:_pin_select.group_not_found
        operator.report({"ERROR"}, iface_("Group not found"))
        return {"CANCELLED"}

    idx = group.pin_vertex_groups_index
    if idx < 0 or idx >= len(group.pin_vertex_groups):
        # [feature] msg:_pin_select.no_pin_vertex_group_selected
        told(operator).report({"WARNING"}, iface_("No pin vertex group selected"))
        return {"CANCELLED"}

    from ...core.uuid_registry import resolve_pin, get_object_uuid, get_object_by_uuid
    pin_item = group.pin_vertex_groups[idx]
    resolve_pin(pin_item)
    _, vg_name = decode_vertex_group_identifier(pin_item.name)
    if not pin_item.object_uuid or not vg_name:
        # [feature] msg:_pin_select.invalid_pin_identifier
        operator.report({"ERROR"}, iface_("Invalid pin identifier"))
        return {"CANCELLED"}

    obj = context_edit_object(context)
    if obj is None or get_object_uuid(obj) != pin_item.object_uuid:
        expected = get_object_by_uuid(pin_item.object_uuid)
        expected_name = expected.name if expected else "<unknown>"
        # [feature] msg:_pin_select.edit_object_must_be
        operator.report({"ERROR"}, iface_("Edit object must be '{name}'").format(name=expected_name))
        return {"CANCELLED"}

    if obj.type == "MESH":
        # A vertex group edited in this Edit Mode session (Ctrl+G, Assign)
        # lives in the edit mesh only, so the members are read there.
        vg = obj.vertex_groups.get(vg_name)
        bm = bmesh.from_edit_mesh(obj.data)
        pin_indices = None if vg is None else _edit_mesh_members(bm, vg.index)
    else:
        pin_indices = pin_member_indices(obj, vg_name)
    if pin_indices is None:
        # [feature] msg:_pin_select.vertex_group_not_found
        operator.report({"ERROR"}, iface_("Vertex group '{name}' not found").format(name=vg_name))
        return {"CANCELLED"}

    if not pin_indices:
        # [feature] msg:_pin_select.no_pin_vertices_found
        told(operator).report({"WARNING"}, iface_("No pin vertices found"))
        return {"CANCELLED"}

    count = 0
    if obj.type == "CURVE":
        idx = 0
        for s in obj.data.splines:
            if s.type == "BEZIER":
                for bp in s.bezier_points:
                    if idx in pin_indices:
                        bp.select_control_point = select
                        count += 1
                    idx += 1
            elif s.type in ("NURBS", "POLY"):
                for p in s.points:
                    if idx in pin_indices:
                        p.select = select
                        count += 1
                    idx += 1
    elif obj.type == "CURVES":
        from ...core.hair_curves import set_point_selection
        count = set_point_selection(obj, pin_indices, select)
    else:
        for vert in pin_indices:
            vert.select = select
        count = len(pin_indices)
        bm.select_flush_mode()
        bmesh.update_edit_mesh(obj.data)

    action = iface_("Selected") if select else iface_("Deselected")
    told(operator).report({"INFO"}, iface_("{action} {count} points").format(action=action, count=count))
    return {"FINISHED"}


# [node] action.select_pin_vertices
# [feature] op:object.select_pin_vertices
@refuse_when_unavailable
class OBJECT_OT_SelectPinVertices(Operator):
    """Select vertices in the active pin vertex group"""

    bl_idname = "object.select_pin_vertices"
    bl_label = "Select"

    # [feature] prop:OBJECT_OT_SelectPinVertices.group_index
    group_index: bpy.props.IntProperty(options={'HIDDEN'})  # pyright: ignore

    @classmethod
    def poll(cls, context):
        return context_mode(context) in ("EDIT_MESH", "EDIT_CURVE", "EDIT_CURVES")

    def execute(self, context):
        return _pin_select(self, context, select=True)


# [node] action.select_pin_vertices
# [feature] op:object.deselect_pin_vertices
@refuse_when_unavailable
class OBJECT_OT_DeselectPinVertices(Operator):
    """Deselect vertices in the active pin vertex group"""

    bl_idname = "object.deselect_pin_vertices"
    bl_label = "Deselect"

    # [feature] prop:OBJECT_OT_DeselectPinVertices.group_index
    group_index: bpy.props.IntProperty(options={'HIDDEN'})  # pyright: ignore

    @classmethod
    def poll(cls, context):
        return context_mode(context) in ("EDIT_MESH", "EDIT_CURVE", "EDIT_CURVES")

    def execute(self, context):
        return _pin_select(self, context, select=False)


# [node] action.add_pin_keyframe
# [feature] op:object.make_pin_keyframe
@refuse_when_unavailable
class OBJECT_OT_MakePinKeyframe(SteppedOperator, Operator):
    """Insert a positional keyframe for vertices in the selected pin vertex group"""

    bl_idname = "object.make_pin_keyframe"
    bl_label = "Make Keyframe"
    bl_options = {"UNDO"}

    # [feature] prop:OBJECT_OT_MakePinKeyframe.group_index
    group_index: bpy.props.IntProperty(options={'HIDDEN'})  # pyright: ignore

    @classmethod
    def poll(cls, context):
        # A capture, a bake or Render Animation walks the current frame, so a
        # key made now would land on a frame nobody chose; a pin's own capture
        # would also end up beside the manual keys it refuses to start over.
        from .static_deform_ops import poll_timeline_idle

        return poll_timeline_idle(cls)

    def steps(self, context, job):
        from ...models.groups import decode_vertex_group_identifier

        scene = context.scene
        group = get_group_from_index(scene, self.group_index)
        if group is None:
            # [feature] msg:OBJECT_OT_MakePinKeyframe.group_not_found
            told(self).report({"ERROR"}, iface_("Group not found"))
            return {"CANCELLED"}

        idx = group.pin_vertex_groups_index
        if idx < 0 or idx >= len(group.pin_vertex_groups):
            # [feature] msg:OBJECT_OT_MakePinKeyframe.no_pin_vertex_group_selected
            told(self).report({"WARNING"}, iface_("No pin vertex group selected"))
            return {"CANCELLED"}

        from ...core.uuid_registry import resolve_pin, get_object_by_uuid
        refusal = (static_pin_refusal(group)
                   or rigid_pin_refusal(group, iface_("keyframed motion")))
        if refusal:
            told(self).report({"ERROR"}, refusal)
            return {"CANCELLED"}
        pin_item = group.pin_vertex_groups[idx]
        following = other_motion_refusal(pin_item)
        if following:
            told(self).report({"ERROR"}, following)
            return {"CANCELLED"}
        resolve_pin(pin_item)
        _, vg_name = decode_vertex_group_identifier(pin_item.name)
        if not pin_item.object_uuid or not vg_name:
            # [feature] msg:OBJECT_OT_MakePinKeyframe.invalid_pin_identifier
            told(self).report({"ERROR"}, iface_("Invalid pin identifier"))
            return {"CANCELLED"}

        obj = get_object_by_uuid(pin_item.object_uuid)
        if not obj or obj.type not in ("MESH", "CURVE", "CURVES"):
            # [feature] msg:OBJECT_OT_MakePinKeyframe.pin_object_not_found
            told(self).report({"ERROR"}, iface_("Pin object not found"))
            return {"CANCELLED"}

        if obj.type in ("CURVE", "CURVES"):
            # [feature] msg:OBJECT_OT_MakePinKeyframe.keyframing_not_supported_for_curve_pins
            told(self).report({"INFO"}, iface_("Keyframing not supported for curve pins"))
            return {"FINISHED"}

        vg = obj.vertex_groups.get(vg_name)
        if not vg:
            # [feature] msg:OBJECT_OT_MakePinKeyframe.vertex_group_not_found
            told(self).report({"ERROR"}, iface_("Vertex group '{name}' not found").format(name=vg_name))
            return {"CANCELLED"}

        linked = linked_data_refusal([obj]) or linked_data_action_refusal(obj)
        if linked:
            told(self).report({"ERROR"}, linked)
            return {"CANCELLED"}

        # Keys added beside curves that drive the wrong vertices would move
        # both sets.
        moved = renumbered_keys_refusal(obj)
        if moved:
            told(self).report({"ERROR"}, moved)
            return {"CANCELLED"}

        # Reject if any non-EMBEDDED_MOVE op exists. EMBEDDED_MOVE is
        # the sentinel we add ourselves, so re-pressing Make Keyframe
        # at another frame finds it there and must NOT bail.
        non_embedded = [
            op for op in pin_item.operations
            if op.op_type != "EMBEDDED_MOVE"
        ]
        if non_embedded:
            # [feature] msg:OBJECT_OT_MakePinKeyframe.pin_has_move_spin_scale_torque
            told(self).report(
                {"ERROR"},
                iface_(
                    "Pin has Move/Spin/Scale/Torque operations; keyframed "
                    "animation cannot be combined with them"
                ),
            )
            return {"CANCELLED"}

        # Reject if this pin currently owns a captured-deformation
        # cache. PC2 wins over fcurves in the encoder, so manual
        # keyframes added on top would be silently ignored; force
        # the user to Clear the capture first to avoid that confusion.
        if getattr(pin_item, "has_captured_anim", False):
            # [feature] msg:OBJECT_OT_MakePinKeyframe.pin_is_captured_from_the_depsgraph
            told(self).report(
                {"ERROR"},
                iface_(
                    "Pin is captured from the depsgraph; press Clear "
                    "Deformation Cache first before adding manual keyframes"
                ),
            )
            return {"CANCELLED"}

        # Flush edit-mode edits to mesh data before sampling positions.
        sharing = []
        if active_object(context) and active_object(context).mode == "EDIT":
            sharing = objects_sharing_mode(active_object(context))
            set_mode(mode="OBJECT")

        # Pin keyframes are stored as native vertex-co fcurves on the
        # mesh's action. The DopeSheet / Graph Editor surface them as
        # standard diamonds, drag to retime, X to delete, all owned by
        # Blender. Our role is just inserting the keys; playback flows
        # through Blender's animation system on each frame change.
        # Capture Deformation PC2 is a separate motion source and is
        # not written here.
        #
        # Call shape mirrors the pre-PC2 pub-main pattern:
        # ``vertex.keyframe_insert(data_path="co")`` (no ``index``, no
        # ``frame``) inserts on all three axes at the current scene
        # frame in a single call. The per-axis form crashes Blender
        # 5.x's animation evaluator on subsequent frame changes,
        # apparently because of a slot-binding edge case when fcurves
        # are added one array-index at a time.
        scene_frame = scene.frame_current
        # Use the shared membership helper so the keyframed vertex set
        # matches the set the solver pins, the overlay highlights, and
        # the encoder reads. A vertex group attached via Add Pin (rather
        # than Create Pin) can contain weight-0 members; filtering by
        # weight here would silently drop those boundary vertices from
        # the keyframed animation while the encoder still pins them.
        pin_indices = sorted(get_vertices_in_group(obj, vg))
        if not pin_indices:
            # Nothing to key: the pin would carry the keyframe marker with no
            # key behind it, and refuse every operation until cleared.
            if sharing:
                reenter_mode(sharing, "EDIT")
            # [feature] msg:OBJECT_OT_MakePinKeyframe.the_pin_s_vertex_group_has
            told(self).report({"ERROR"}, iface_("The pin's vertex group has no vertices to keyframe"))
            return {"CANCELLED"}
        # A run canceled or failed here puts the mesh's animation back: a pin
        # keyed on some of its vertices would move only those.
        inserted = 0
        kept = False
        before = AnimationBackup(obj.data)
        try:
            for i, vi in enumerate(pin_indices):
                if not i % _KEYS:
                    job.progress = i / len(pin_indices)
                    yield
                if obj.data.vertices[vi].keyframe_insert(data_path="co"):
                    inserted += 1
            job.progress = 0.99
            yield
            # Linear interpolation matches the solver's piecewise-linear
            # treatment of sparse pin_anim samples, and avoids the Bezier
            # default overshooting at the brackets.
            yield from _linear_fcurve_steps(obj)
            stamp_keyed_vertices(obj.data, pin_indices)
            # The encoder treats an ``EMBEDDED_MOVE`` op at index N as the
            # signal "this pin has keyframe animation; splice the per-
            # vertex pin_anim track in at index N". Ensure exactly one
            # EMBEDDED_MOVE op exists at the head so embedded_move_index
            # comes out as 0.
            _ensure_embedded_move_op(pin_item)
            kept = job.wrote = True
        finally:
            if not job.stale:
                if kept:
                    before.discard()
                else:
                    before.restore()
                if sharing:
                    reenter_mode(sharing, "EDIT")

        # [feature] msg:OBJECT_OT_MakePinKeyframe.inserted_keyframes_on_pin_vertices_at
        told(self).report(
            {"INFO"},
            iface_("Inserted keyframes on {count} pin vertices at frame {frame}").format(
                count=inserted, frame=scene_frame
            ),
        )
        from ...models.groups import invalidate_overlays
        invalidate_overlays()

        return {"FINISHED"}


# [node] action.delete_pin_keyframes
# [feature] op:object.delete_pin_keyframes
class OBJECT_OT_DeletePinKeyframes(SteppedOperator, Operator):
    """Delete all positional keyframes for vertices in the selected pin vertex group"""

    bl_idname = "object.delete_pin_keyframes"
    bl_label = "Delete All Keyframes"
    bl_options = {"UNDO"}

    # [feature] prop:OBJECT_OT_DeletePinKeyframes.group_index
    group_index: bpy.props.IntProperty(options={'HIDDEN'})  # pyright: ignore

    def steps(self, context, job):
        from ...models.groups import decode_vertex_group_identifier

        scene = context.scene
        group = get_group_from_index(scene, self.group_index)
        if group is None:
            # [feature] msg:OBJECT_OT_DeletePinKeyframes.group_not_found
            told(self).report({"ERROR"}, iface_("Group not found"))
            return {"CANCELLED"}

        idx = group.pin_vertex_groups_index
        if idx < 0 or idx >= len(group.pin_vertex_groups):
            # [feature] msg:OBJECT_OT_DeletePinKeyframes.no_pin_vertex_group_selected
            told(self).report({"WARNING"}, iface_("No pin vertex group selected"))
            return {"CANCELLED"}

        from ...core.uuid_registry import resolve_pin, get_object_by_uuid
        pin_item = group.pin_vertex_groups[idx]
        resolve_pin(pin_item)
        _, vg_name = decode_vertex_group_identifier(pin_item.name)
        if not pin_item.object_uuid or not vg_name:
            # [feature] msg:OBJECT_OT_DeletePinKeyframes.invalid_pin_identifier
            told(self).report({"ERROR"}, iface_("Invalid pin identifier"))
            return {"CANCELLED"}

        obj = get_object_by_uuid(pin_item.object_uuid)
        if not obj or obj.type not in ("MESH", "CURVE", "CURVES"):
            # [feature] msg:OBJECT_OT_DeletePinKeyframes.pin_object_not_found
            told(self).report({"ERROR"}, iface_("Pin object not found"))
            return {"CANCELLED"}

        if obj.type in ("CURVE", "CURVES"):
            # [feature] msg:OBJECT_OT_DeletePinKeyframes.keyframe_deletion_not_applicable_for_curve
            told(self).report({"INFO"}, iface_("Keyframe deletion not applicable for curve pins"))
            return {"FINISHED"}

        # A captured pin moves through the same EMBEDDED_MOVE row a keyframed
        # one does, and the encoder reads its capture only through that row,
        # so dropping it would keep the capture on the pin and stop it driving
        # anything. Clear Deformation Cache drops the cache and the row
        # together, as removing the row by hand and MCP delete_pin_keyframes
        # say when they refuse the same.
        from ...core.profile import captured_row_refusal

        refusal = captured_row_refusal(pin_item, ["EMBEDDED_MOVE"])
        if refusal is not None:
            told(self).report({"ERROR"}, iface_(refusal))
            return {"CANCELLED"}

        linked = linked_data_refusal([obj])
        if linked and obj.data.animation_data is not None \
                and obj.data.animation_data.action is not None:
            told(self).report({"ERROR"}, linked)
            return {"CANCELLED"}
        linked = linked_key_removal_refusal([(
            obj.name, obj.data,
            lambda fc: re.match(r"vertices\[\d+\]\.co$", fc.data_path))])
        if linked:
            told(self).report({"ERROR"}, linked)
            return {"CANCELLED"}
        # Only this pin's track goes. Vertex keys are stored per vertex on the
        # mesh's own action slot, and another pin on the same mesh keyed its
        # own vertices there: those stay, with that pin's keyframed row. A key
        # on a vertex no keyframed pin holds any more (a vertex taken out of
        # the group after it was keyed) goes too, as nothing reads it.
        # A run canceled or failed here puts the mesh's animation back: a
        # pin left with some of its vertex keys would move only those.
        kept = False
        before = AnimationBackup(obj.data)
        try:
            yield
            removed = yield from _remove_pin_vertex_co_fcurve_steps(
                obj, pin_item, vg_name)
            yield
            # Drop every EMBEDDED_MOVE op too. That op is the encoder's
            # "this pin has keyframe animation" sentinel; clearing the
            # fcurves without clearing it would leave the pin claiming
            # animation it no longer has.
            ops_removed = _remove_embedded_move_ops(pin_item)
            # A vertex this pin shares with another keyed pin lost its keys
            # with this one, so another pin can be left with no key at all;
            # its row goes as well, which frees it to take operations again.
            yield from _drop_unkeyed_markers(obj)
            kept = job.wrote = True
        finally:
            if not job.stale:
                if kept:
                    before.discard()
                else:
                    before.restore()

        # [feature] msg:OBJECT_OT_DeletePinKeyframes.removed_pin_vertex_fcurves_embedded_move
        told(self).report({"INFO"},
                    iface_("Removed {removed} pin-vertex fcurves, "
                           "{ops_removed} EMBEDDED_MOVE ops").format(
                        removed=removed, ops_removed=ops_removed))
        from ...models.groups import invalidate_overlays
        invalidate_overlays()

        return {"FINISHED"}


def _ensure_embedded_move_op(pin_item) -> None:
    """Ensure exactly one ``EMBEDDED_MOVE`` op exists at index 0 in
    ``pin_item.operations``. Adds one if absent, moves the first
    existing one to the head, and drops any duplicates.

    The encoder treats ``EMBEDDED_MOVE``'s index in this list as the
    insertion point for the per-vertex ``pin_anim`` track via
    ``embedded_move_index``. Pinning it to slot 0 keeps the splice
    deterministic and matches pub-main.
    """
    embedded_positions = [
        i for i, op in enumerate(pin_item.operations)
        if op.op_type == "EMBEDDED_MOVE"
    ]
    if not embedded_positions:
        op = pin_item.operations.add()
        op.op_type = "EMBEDDED_MOVE"
        # Newly added entries land at the end; move to head.
        last = len(pin_item.operations) - 1
        if last > 0:
            pin_item.operations.move(last, 0)
        return
    # Keep the first EMBEDDED_MOVE; drop the rest. Walk in reverse
    # so earlier indices remain valid as later entries are removed.
    keep = embedded_positions[0]
    for i in reversed(embedded_positions[1:]):
        pin_item.operations.remove(i)
    if keep != 0:
        pin_item.operations.move(keep, 0)


def _remove_embedded_move_ops(pin_item) -> int:
    """Drop every ``EMBEDDED_MOVE`` op from ``pin_item.operations``
    and return the count removed. Used by Delete All Keyframes so the
    sentinel doesn't outlive the fcurves it represents.
    """
    embedded_positions = [
        i for i, op in enumerate(pin_item.operations)
        if op.op_type == "EMBEDDED_MOVE"
    ]
    for i in reversed(embedded_positions):
        pin_item.operations.remove(i)
    if pin_item.operations_index >= len(pin_item.operations):
        pin_item.operations_index = max(-1, len(pin_item.operations) - 1)
    return len(embedded_positions)


# Vertices keyed between two yields.
_KEYS = 100


class AnimationBackup:
    """*mesh*'s animation as it was, to put back a run that did not finish.

    The action is copied before anything is written to it; ``restore`` puts
    the copy in its place for every user, under its name, and ``discard``
    drops it.
    """

    def __init__(self, mesh):
        ad = mesh.animation_data
        self._mesh = mesh
        self._had_data = ad is not None
        self._action = ad.action if ad is not None else None
        self._saved = self._action.copy() if self._action is not None else None

    def restore(self) -> None:
        if self._action is None:
            ad = self._mesh.animation_data
            made = ad.action if ad is not None else None
            if not self._had_data:
                self._mesh.animation_data_clear()
            elif ad is not None:
                ad.action = None
            if made is not None and made.users == 0:
                bpy.data.actions.remove(made)
            return
        name = self._action.name
        self._action.user_remap(self._saved)
        bpy.data.actions.remove(self._action)
        self._saved.name = name

    def discard(self) -> None:
        if self._saved is not None:
            bpy.data.actions.remove(self._saved)


def _linear_fcurve_steps(obj):
    """Set LINEAR interpolation on every vertex-co fcurve that animates
    *obj*'s mesh. The solver treats pin_anim samples as piecewise-linear, so
    matching that here keeps the viewport playback consistent with the
    eventual Transfer.

    Read from the slot that animates the mesh (``get_id_fcurves``): a shared
    action holds another mesh's curves under another slot, whose
    interpolation is that mesh's own.
    """
    from ...core.utils import get_id_fcurves, set_linear_keys

    rgx = re.compile(r"vertices\[\d+\]\.co$")
    for i, fc in enumerate(get_id_fcurves(obj.data)):
        if not i % (3 * _KEYS):
            yield
        if rgx.match(fc.data_path) is None:
            continue
        set_linear_keys(fc)


def _keyed_pins_of_mesh(obj):
    """``[(pin_item, vg_name, object)]`` for every pin on *obj*'s mesh whose motion is
    its vertex keyframes: it carries the EMBEDDED_MOVE row and holds no
    capture. Two objects sharing a mesh share its keys, so the pins of both
    are listed."""
    from ...core.uuid_registry import get_object_by_uuid
    from ...models.groups import decode_vertex_group_identifier

    found = []
    for group in iterate_active_object_groups(bpy.context.scene):
        for pin_item in group.pin_vertex_groups:
            if pin_item.has_captured_anim or not any(
                op.op_type == "EMBEDDED_MOVE" for op in pin_item.operations
            ):
                continue
            if not pin_item.object_uuid:
                continue
            other = get_object_by_uuid(pin_item.object_uuid)
            if other is None or other.type != "MESH" or other.data != obj.data:
                continue
            _, vg_name = decode_vertex_group_identifier(pin_item.name)
            if vg_name:
                found.append((pin_item, vg_name, other))
    return found


def _remove_pin_vertex_co_fcurve_steps(obj, pin_item, vg_name):
    """Remove the vertex position curves of *pin_item*'s track from *obj*'s
    mesh and return how many went.

    Read from the slot that animates the mesh (``get_id_fcurves``): a shared
    action holds another mesh's curves under another slot, and those are not
    this pin's. Every curve on a vertex of this pin goes, and so does one on
    a vertex no other keyframed pin of the mesh holds; a curve on a vertex
    only another keyed pin holds is that pin's track and stays.
    """
    from ...core.encoder.pin import _get_pin_indices
    from ...core.utils import remove_id_fcurve_steps

    mesh = obj.data
    ad = mesh.animation_data
    if ad is None or ad.action is None:
        return 0
    rgx = re.compile(r"vertices\[(\d+)\]\.co$")
    own = set(_get_pin_indices(obj, vg_name))
    others = set()
    for other_item, other_vg, other_obj in _keyed_pins_of_mesh(obj):
        if other_item != pin_item:
            others.update(_get_pin_indices(other_obj, other_vg))

    def doomed(fc) -> bool:
        m = rgx.match(fc.data_path)
        if m is None:
            return False
        vertex = int(m.group(1))
        return vertex in own or vertex not in others

    return (yield from remove_id_fcurve_steps(mesh, doomed))


def _drop_unkeyed_markers(obj):
    """Drop the EMBEDDED_MOVE row of every keyframed pin on *obj*'s mesh that
    has no vertex key left, and return how many pins lost it, as steps."""
    from ...core.encoder.pin import _collect_pin_vertex_fcurve_frames_steps

    dropped = 0
    for pin_item, vg_name, pin_obj in _keyed_pins_of_mesh(obj):
        frames, _lookup = yield from _collect_pin_vertex_fcurve_frames_steps(
            pin_obj, vg_name)
        if not frames:
            _remove_embedded_move_ops(pin_item)
            dropped += 1
    return dropped


# [node] pin_operation
# [feature] op:object.add_pin_operation
class OBJECT_OT_AddPinOperation(Operator):
    """Add an operation to the selected pin"""
    bl_idname = "object.add_pin_operation"
    bl_label = "Add Operation"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_AddPinOperation.group_index
    group_index: bpy.props.IntProperty(options={'HIDDEN'})  # pyright: ignore
    # [feature] prop:OBJECT_OT_AddPinOperation.op_type
    op_type: EnumProperty(
        items=[
            ("MOVE_BY", "Move By", "Move by delta"),
            ("SPIN", "Spin", "Rotate around axis"),
            ("SCALE", "Scale", "Scale from center"),
            ("TORQUE", "Torque", "Apply rotational force"),
        ],
    )  # pyright: ignore

    def execute(self, context):
        scene = context.scene
        group = get_group_from_index(scene, self.group_index)
        if group is None:
            return {"CANCELLED"}
        idx = group.pin_vertex_groups_index
        if idx < 0 or idx >= len(group.pin_vertex_groups):
            return {"CANCELLED"}
        pin_item = group.pin_vertex_groups[idx]
        refusal = static_pin_refusal(group)
        if not refusal and self.op_type not in RIGID_PIN_OP_TYPES:
            refusal = rigid_pin_refusal(
                group, iface_("{op_type} operation").format(op_type=self.op_type))
        refusal = refusal or other_motion_refusal(pin_item)
        if refusal:
            self.report({"ERROR"}, refusal)
            return {"CANCELLED"}
        # Reject if the pin already carries an EMBEDDED_MOVE sentinel
        # (Make Keyframe authored fcurve animation); the kinematic
        # ops would need to compose with that and pub-main's contract
        # is one-or-the-other on a pin.
        if any(op.op_type == "EMBEDDED_MOVE" for op in pin_item.operations):
            # [feature] msg:OBJECT_OT_AddPinOperation.pin_is_keyframed_remove_its_keyframed
            self.report(
                {"ERROR"},
                iface_(
                    "Pin is keyframed; remove its keyframed animation before "
                    "adding Move/Spin/Scale/Torque operations"
                ),
            )
            return {"CANCELLED"}
        # Torque cannot be mixed with other operation types
        existing_types = {o.op_type for o in pin_item.operations}
        if self.op_type == "TORQUE" and existing_types - {"TORQUE"}:
            # [feature] msg:OBJECT_OT_AddPinOperation.torque_cannot_be_mixed_with_move
            self.report({"ERROR"}, iface_("Torque cannot be mixed with Move/Spin/Scale operations"))
            return {"CANCELLED"}
        if self.op_type != "TORQUE" and "TORQUE" in existing_types:
            # [feature] msg:OBJECT_OT_AddPinOperation.cannot_add_move_spin_scale_to
            self.report({"ERROR"}, iface_("Cannot add Move/Spin/Scale to a pin that has Torque"))
            return {"CANCELLED"}
        op = pin_item.operations.add()
        op.op_type = self.op_type
        from ...core.encoder import seed_window_at_start
        from ...models.groups import get_addon_data
        seed_window_at_start(op, get_addon_data(context.scene).state)
        # Default center mode to CENTROID for scale and spin
        # (the solver computes the center from vertex positions at runtime)
        if self.op_type == "SCALE":
            op.scale_center_mode = "CENTROID"
        elif self.op_type == "SPIN":
            op.spin_center_mode = "CENTROID"
        elif self.op_type == "TORQUE":
            op.torque_axis_component = "PC3"
        # Insert at head
        pin_item.operations.move(len(pin_item.operations) - 1, 0)
        pin_item.operations_index = 0
        from ...models.groups import invalidate_overlays
        invalidate_overlays()
        redraw_all_areas(context)
        return {"FINISHED"}


# [node] pin_operation
# [feature] op:object.remove_pin_operation
@refuse_when_unavailable
class OBJECT_OT_RemovePinOperation(Operator):
    """Remove the selected operation from the pin"""
    bl_idname = "object.remove_pin_operation"
    bl_label = "Remove Operation"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_RemovePinOperation.group_index
    group_index: bpy.props.IntProperty(options={'HIDDEN'})  # pyright: ignore

    @classmethod
    def poll(cls, context):
        from .list_buttons import pin_operation_rows, some_row_acts

        return some_row_acts(context.scene, pin_operation_rows)

    def execute(self, context):
        scene = context.scene
        group = get_group_from_index(scene, self.group_index)
        if group is None:
            return {"CANCELLED"}
        idx = group.pin_vertex_groups_index
        if idx < 0 or idx >= len(group.pin_vertex_groups):
            return {"CANCELLED"}
        pin_item = group.pin_vertex_groups[idx]
        op_idx = pin_item.operations_index
        if op_idx < 0 or op_idx >= len(pin_item.operations):
            return {"CANCELLED"}
        from ...core.profile import captured_row_refusal

        refusal = captured_row_refusal(
            pin_item, [pin_item.operations[op_idx].op_type]
        )
        if refusal is not None:
            self.report({"ERROR"}, iface_(refusal))
            return {"CANCELLED"}
        pin_item.operations.remove(op_idx)
        pin_item.operations_index = safe_update_index(op_idx, len(pin_item.operations))
        from ...models.groups import invalidate_overlays
        invalidate_overlays()
        redraw_all_areas(context)
        return {"FINISHED"}


# [node] pin.operations
# [feature] op:object.move_pin_operation
@refuse_when_unavailable
class OBJECT_OT_MovePinOperation(Operator):
    """Move the selected operation up or down"""
    bl_idname = "object.move_pin_operation"
    bl_label = "Move Operation"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_MovePinOperation.group_index
    group_index: bpy.props.IntProperty(options={'HIDDEN'})  # pyright: ignore
    # [feature] prop:OBJECT_OT_MovePinOperation.direction
    direction: bpy.props.IntProperty()  # pyright: ignore  # -1 = up, 1 = down

    @classmethod
    def poll(cls, context):
        from .list_buttons import pin_operation_rows, some_row_acts

        return some_row_acts(context.scene, pin_operation_rows, move=True)

    def execute(self, context):
        scene = context.scene
        group = get_group_from_index(scene, self.group_index)
        if group is None:
            return {"CANCELLED"}
        idx = group.pin_vertex_groups_index
        if idx < 0 or idx >= len(group.pin_vertex_groups):
            return {"CANCELLED"}
        pin_item = group.pin_vertex_groups[idx]
        op_idx = pin_item.operations_index
        new_idx = op_idx + self.direction
        if op_idx < 0 or op_idx >= len(pin_item.operations):
            return {"CANCELLED"}
        if new_idx < 0 or new_idx >= len(pin_item.operations):
            return {"CANCELLED"}
        pin_item.operations.move(op_idx, new_idx)
        pin_item.operations_index = new_idx
        from ...models.groups import invalidate_overlays
        invalidate_overlays()
        redraw_all_areas(context)
        return {"FINISHED"}


def _selected_vertices(mesh):
    """The indices of the selected vertices of *mesh*, as an array."""
    import numpy as np

    chosen = np.empty(len(mesh.vertices), dtype=bool)
    mesh.vertices.foreach_get("select", chosen)
    return np.flatnonzero(chosen)


def _world_points(obj, indices):
    """``matrix_world @ co`` of the vertices *indices* of *obj*, rounded as
    mathutils rounds it."""
    import numpy as np

    co = np.empty(3 * len(obj.data.vertices), dtype=np.float32)
    obj.data.vertices.foreach_get("co", co)
    points = np.ones((len(indices), 1, 4), dtype=np.float32)
    points[:, 0, :3] = co.reshape(-1, 3)[indices]
    matrix = np.array(obj.matrix_world, dtype=np.float32)[:3]
    return (matrix * points).sum(axis=2, dtype=np.float64).astype(np.float32)


# [node] pin_operation.spin_center, pin_operation.scale_center
# [feature] op:object.pick_center_from_selected
@refuse_when_unavailable
class OBJECT_OT_PickCenterFromSelected(Operator):
    """Set the absolute center from the centroid of selected vertices"""

    bl_idname = "object.pick_center_from_selected"
    bl_label = "Pick from Selected"
    bl_options = {"UNDO"}

    # [feature] prop:OBJECT_OT_PickCenterFromSelected.group_index
    group_index: bpy.props.IntProperty(options={'HIDDEN'})  # pyright: ignore
    # [feature] prop:OBJECT_OT_PickCenterFromSelected.target
    target: bpy.props.StringProperty()  # pyright: ignore  # "spin" or "scale"

    @classmethod
    def poll(cls, context):
        obj = active_object(context)
        return (
            obj is not None
            and obj.type == "MESH"
            and obj.mode == "EDIT"
        )

    def execute(self, context):
        import numpy as np

        obj = active_object(context)
        sharing = objects_sharing_mode(obj)
        set_mode(mode="OBJECT")
        selected = _selected_vertices(obj.data)
        points = _world_points(obj, selected)
        reenter_mode(sharing, "EDIT")

        if not len(selected):
            # [feature] msg:OBJECT_OT_PickCenterFromSelected.no_vertices_selected
            self.report({"WARNING"}, iface_("No vertices selected"))
            return {"CANCELLED"}

        centroid = np.mean(points, axis=0, dtype=np.float64)

        scene = context.scene
        group = get_group_from_index(scene, self.group_index)
        if group is None:
            return {"CANCELLED"}
        refusal = (static_pin_refusal(group)
                   or rigid_pin_refusal(group, iface_("center position")))
        if refusal:
            self.report({"ERROR"}, refusal)
            return {"CANCELLED"}
        idx = group.pin_vertex_groups_index
        if idx < 0 or idx >= len(group.pin_vertex_groups):
            return {"CANCELLED"}
        pin_item = group.pin_vertex_groups[idx]
        op_idx = pin_item.operations_index
        if op_idx < 0 or op_idx >= len(pin_item.operations):
            return {"CANCELLED"}
        op = pin_item.operations[op_idx]

        if self.target == "spin":
            op.spin_center = tuple(centroid)
        elif self.target == "scale":
            op.scale_center = tuple(centroid)

        # [feature] msg:OBJECT_OT_PickCenterFromSelected.center_set_from_vertices
        self.report({"INFO"}, iface_("Center set from {count} vertices").format(count=len(selected)))
        return {"FINISHED"}


# [node] pin_operation.spin_center_vertex, pin_operation.scale_center_vertex
# [feature] op:object.pick_vertex_center
@refuse_when_unavailable
class OBJECT_OT_PickVertexCenter(Operator):
    """Set the center vertex from a single selected vertex in Edit Mode"""

    bl_idname = "object.pick_vertex_center"
    bl_label = "Pick Vertex"
    bl_options = {"UNDO"}

    # [feature] prop:OBJECT_OT_PickVertexCenter.group_index
    group_index: bpy.props.IntProperty(options={'HIDDEN'})  # pyright: ignore
    # [feature] prop:OBJECT_OT_PickVertexCenter.target
    target: bpy.props.StringProperty()  # pyright: ignore  # "spin" or "scale"

    @classmethod
    def poll(cls, context):
        obj = active_object(context)
        return (
            obj is not None
            and obj.type == "MESH"
            and obj.mode == "EDIT"
        )

    def execute(self, context):
        obj = active_object(context)
        sharing = objects_sharing_mode(obj)
        set_mode(mode="OBJECT")
        selected = _selected_vertices(obj.data)
        reenter_mode(sharing, "EDIT")

        if len(selected) != 1:
            # [feature] msg:OBJECT_OT_PickVertexCenter.select_exactly_one_vertex
            self.report({"WARNING"}, iface_("Select exactly one vertex"))
            return {"CANCELLED"}

        vi = int(selected[0])

        scene = context.scene
        group = get_group_from_index(scene, self.group_index)
        if group is None:
            return {"CANCELLED"}
        refusal = static_pin_refusal(group)
        if not refusal and self.target == "scale":
            refusal = rigid_pin_refusal(
                group, iface_("{op_type} operation").format(op_type="SCALE"))
        if refusal:
            self.report({"ERROR"}, refusal)
            return {"CANCELLED"}
        idx = group.pin_vertex_groups_index
        if idx < 0 or idx >= len(group.pin_vertex_groups):
            return {"CANCELLED"}
        pin_item = group.pin_vertex_groups[idx]
        # The index counts the vertices of the pin's own object; a vertex of
        # whatever else is in Edit Mode would name another point of it.
        from ...core.uuid_registry import get_object_by_uuid, get_object_uuid
        if get_object_uuid(obj) != pin_item.object_uuid:
            owner = get_object_by_uuid(pin_item.object_uuid)
            # [feature] msg:OBJECT_OT_PickVertexCenter.the_vertex_must_be_picked_on
            self.report({"ERROR"}, iface_(
                "The vertex must be picked on the pin's object '{name}': "
                "enter its Edit Mode"
            ).format(name=owner.name if owner else "<unknown>"))
            return {"CANCELLED"}
        op_idx = pin_item.operations_index
        if op_idx < 0 or op_idx >= len(pin_item.operations):
            return {"CANCELLED"}
        op = pin_item.operations[op_idx]

        if self.target == "spin":
            op.spin_center_vertex = vi
        elif self.target == "scale":
            op.scale_center_vertex = vi

        # [feature] msg:OBJECT_OT_PickVertexCenter.center_vertex_set_to
        self.report({"INFO"}, iface_("Center vertex set to {index}").format(index=vi))
        return {"FINISHED"}


classes = (
    OBJECT_OT_CreatePinVertexGroup,
    OBJECT_OT_AddPinVertexGroup,
    OBJECT_OT_RemovePinVertexGroup,
    OBJECT_OT_MovePinVertexGroup,
    OBJECT_OT_RenamePinVertexGroup,
    OBJECT_OT_SelectPinVertices,
    OBJECT_OT_DeselectPinVertices,
    OBJECT_OT_MakePinKeyframe,
    OBJECT_OT_DeletePinKeyframes,
    OBJECT_OT_AddPinOperation,
    OBJECT_OT_RemovePinOperation,
    OBJECT_OT_MovePinOperation,
    OBJECT_OT_PickCenterFromSelected,
    OBJECT_OT_PickVertexCenter,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    # Ends a run in slices first: Blender frees a modal operator of an
    # unregistered class without calling its cancel().
    unregister_classes(classes)
