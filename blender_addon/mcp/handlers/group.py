# License: GPL-3.0-or-later
"""Group management handlers (create, delete, objects, pins, materials)."""

import contextlib
import struct
from typing import Literal

import bpy  # pyright: ignore
from ...core.selection import set_mode
import mathutils  # pyright: ignore

from ...models.collection_utils import safe_update_index
from ...models.intersection_allowances import (
    INTERSECTION_ALLOWANCES,
    SAND_UNOFFERED_SWITCHES,
    SELF_ALLOWANCE,
    STATIC_SELF_ALWAYS_ALLOWED,
    allowance_by_key,
    allowance_fixed_on,
    allowance_offered,
    allowance_objects,
    allowed_object_uuids,
    unoffered_switch_stuck_on,
)
from ...models.groups import (
    assign_display_indices,
    decode_vertex_group_identifier,
    get_active_group_by_uuid,
    get_addon_data,
    get_group_slot_index,
    iterate_active_object_groups,
    iterate_object_groups,
    new_pin_refusal,
    pin_identifier,
)
from ...core.encoder.param_anim import keyable_material_props
from ...core.limits import MAX_VERTEX_ROWS
from ...models.material_locks import (
    LOCKABLE_MATERIAL_PROPS,
    is_locked,
    lock_name,
)
from ...core.selected_row import selected_row
from ..decorators import (
    MCPError,
    ValidationError,
    group_handler,
    integer_argument,
    refuse_long_name,
    refuse_unreadable_name,
)
from ..undo_steps import mark_written
from ...core.edit_modes import objects_sharing_mode, reenter_mode
from ._helpers import refuse_cancelled as _refuse_cancelled
from ._helpers import refuse_unshown as _refuse_unshown


def get_active_group_by_uuid_helper(group_uuid: str):
    """Helper function to get and validate active group by UUID."""
    scene = bpy.context.scene
    group = get_active_group_by_uuid(scene, group_uuid)

    if not group:
        raise ValidationError(f"Group with UUID '{group_uuid}' not found or not active")

    return group


def get_group_index_by_uuid(group_uuid: str):
    """Return the ``object_group_N`` slot of an active group, or raise.

    The UI operators take that slot as their ``group_index`` property. It is
    not ``ObjectGroup.index``, which numbers only the active groups for
    display and so disagrees with the slot once any group has been deleted,
    so the slot comes from ``models.groups.get_group_slot_index``, the one
    resolver for it. Used by the object_ops handlers; the handlers in this
    module resolve the slot at their call sites.
    """
    scene = bpy.context.scene
    slot = get_group_slot_index(scene, group_uuid)
    if slot is None or not get_active_group_by_uuid(scene, group_uuid):
        raise ValidationError(f"Active group with UUID {group_uuid} not found")
    return slot


def _unidentified_reason(object_name: str, group_uuid: str) -> str:
    """Why an object that carries no UUID cannot be in *group_uuid*: the add-on
    stamps one when it assigns the object, so none means it was never added to
    a group (or it is linked from another .blend and takes none)."""
    return (
        f"Object '{object_name}' has no UUID, so it is not in group "
        f"{group_uuid}: it was never added to a group (or is linked from "
        "another .blend)"
    )


def resolve_assigned_with_index(group_uuid: str, object_name: str):
    """Return (group, assigned, idx, obj_uuid) for an object in a group.

    Resolves the group by UUID, the object by name -> UUID, then locates the
    assigned-object row by a single scan. Raises MCPError if the group is
    unknown, the object is missing or was never added to a group, or it is
    not a member.
    """
    group = get_active_group_by_uuid_helper(group_uuid)
    from ...core.uuid_registry import get_object_uuid

    obj = bpy.data.objects.get(object_name)
    if not obj:
        raise MCPError(f"Object '{object_name}' not found in scene")
    obj_uuid = get_object_uuid(obj)
    if not obj_uuid:
        raise MCPError(_unidentified_reason(object_name, group_uuid))
    for i, assigned in enumerate(group.assigned_objects):
        if assigned.uuid == obj_uuid:
            return group, assigned, i, obj_uuid
    raise MCPError(f"Object '{object_name}' not in group {group_uuid}")


def assigned_object_of(assigned):
    """The object an assigned row names now, or None when it is in the file
    no longer: the row the panel draws as "(Missing)".

    Read from the UUID, writing nothing. The stored name follows a rename or
    a removal only at the next edit of the scene that holds the group, so
    one made while another scene was shown is still behind.
    """
    from ...core.uuid_registry import get_object_by_uuid

    return get_object_by_uuid(assigned.uuid) if assigned.uuid else None


def assigned_object_name(assigned) -> str:
    """The row's present object name, or the stored one for a missing row."""
    obj = assigned_object_of(assigned)
    return assigned.name if obj is None else obj.name


def _serialize_group(group) -> dict:
    """Return a stable MCP-facing representation of an active group."""
    return {
        "uuid": group.uuid or "",
        "name": group.name,
        "object_type": group.object_type,
        "active": group.active,
        "assigned_objects": [
            {
                "name": assigned_object_name(assigned),
                "uuid": assigned.uuid,
                "included": bool(assigned.included),
                "missing": assigned_object_of(assigned) is None,
            }
            for assigned in group.assigned_objects
        ],
        "object_count": len(group.assigned_objects),
        "pin_count": len(group.pin_vertex_groups),
        "show_overlay_color": bool(group.show_overlay_color),
        "color": [float(c) for c in group.color],
        "use_collision_windows": bool(group.use_collision_windows),
    }


def _list_groups() -> list[dict]:
    """Serialize every active group in display order.

    This does not normalize the stored display indices. Renumbering them
    would write to the scene, and `get_active_groups` is annotated
    readOnlyHint, which is a factual claim a client may act on. The order is
    the iteration order either way: renumbering assigns indices FROM that
    order rather than deriving it, and nothing serialized here reads an index.
    """
    scene = bpy.context.scene
    return [_serialize_group(group) for group in iterate_active_object_groups(scene)]


def _add_pin_vertex_group_impl(
    group_uuid: str,
    vertex_group_identifier: str,
    indices: list[int] | None,
    weights: list[float] | None = None,
) -> dict:
    """Shared implementation for mesh, curve and Hair Curves pin registration."""
    from ...core.uuid_registry import get_object_uuid

    group = get_active_group_by_uuid_helper(group_uuid)
    obj_name, vg_name = _parse_pin_identifier(vertex_group_identifier)
    # Before a curve's pin points are written below.
    refusal = new_pin_refusal(group, bpy.data.objects.get(obj_name))
    if refusal is not None:
        raise ValidationError(refusal)

    # Mirror the scripting API (ops/api/group.py::Group.create_pin): the only
    # handler-side responsibility is writing the curve's _pin_<vg> property when
    # indices are supplied. Existence/type/vertex-group/curve-pin validation is
    # owned by mutation.create_pin so the LLM sees one unified error text.
    obj = bpy.data.objects.get(obj_name)
    if weights is not None:
        if obj is None or obj.type != "CURVES":
            raise ValidationError(
                "'weights' is only valid for a Hair Curves object, whose pin "
                f"is a point attribute that can hold them; '{obj_name}' is "
                f"{obj.type if obj is not None else 'missing'}"
            )
        if indices is None:
            raise ValidationError(
                "'weights' gives one weight per entry of 'indices', and no "
                "indices were given"
            )
    if obj is not None and indices is not None:
        if obj.type not in ("CURVE", "CURVES"):
            raise ValidationError(
                f"'indices' is only valid for curve and Hair Curves objects; "
                f"'{obj_name}' is {obj.type}. A mesh pin names a vertex "
                "group that already holds the vertices: create it with "
                "create_vertex_group, then pin it by name."
            )
        try:
            encoded_indices = [
                integer_argument("indices", index) for index in indices
            ]
        except TypeError as exc:
            raise ValidationError(
                "indices must be a list of integers for curve pins"
            ) from exc
        stored = (
            obj.data.attributes.get(vg_name) is not None if obj.type == "CURVES"
            else f"_pin_{vg_name}" in obj
        )
        if not stored:
            # The call names a pin into being, as the panel's Create does.
            refuse_unreadable_name("the pin name", vg_name)
        if obj.type == "CURVES":
            # A Hair Curves pin is a point attribute of that name: a boolean
            # one, or a float one when the points carry weights.
            from ...core.hair_curves import store_pin_indices

            try:
                encoded_weights = (
                    None if weights is None
                    else [float(weight) for weight in weights]
                )
            except (TypeError, ValueError) as exc:
                raise ValidationError(
                    "weights must be a list of numbers for a Hair Curves pin"
                ) from exc
            try:
                store_pin_indices(
                    obj, vg_name, encoded_indices, encoded_weights,
                )
            except ValueError as exc:
                raise ValidationError(str(exc)) from exc
        else:
            from ...core.curve_rod import store_pin_indices as store_curve_pin

            try:
                store_curve_pin(obj, vg_name, encoded_indices)
            except ValueError as exc:
                raise ValidationError(str(exc)) from exc

    from ...core import mutation

    already = any(
        item.object_uuid == (get_object_uuid(obj) if obj else None)
        and decode_vertex_group_identifier(item.name)[1] == vg_name
        for item in group.pin_vertex_groups
    )
    if already and indices is None:
        raise MCPError(
            f"Nothing was added: '{pin_identifier(obj_name, vg_name)}' is already a pin of "
            f"group {group_uuid}"
        )
    try:
        result = mutation.create_pin(group_uuid, obj_name, vg_name)
    except mutation.MutationError as exc:
        raise MCPError(str(exc)) from exc
    if indices is not None:
        # The points were just rewritten, which a pin already naming them
        # has to be told.
        from ...ui.dynamics.pin_ops import refresh_pin_hashes

        refresh_pin_hashes(obj, vg_name)

    identifier = pin_identifier(obj_name, vg_name)
    return {
        "message": (
            f"Rewrote the points of pin '{identifier}' of group {group_uuid}"
            if already
            else f"Added pin '{identifier}' to group {group_uuid}"
        ),
        "group_uuid": group_uuid,
        "vertex_group_identifier": identifier,
        "object_name": obj_name,
        "object_uuid": result["object_uuid"],
        "vertex_group_name": vg_name,
        "pin_count": len(group.pin_vertex_groups),
    }


def _group_label(name: str) -> str:
    """A group's name for a message: the name in quotes, or a words for an
    unnamed group, which the panel draws as "Group N" (a bare ``''`` or an
    empty tail would read as a message cut short)."""
    return f"'{name}'" if name.strip() else "(unnamed; the panel shows it as Group N)"


@group_handler
def create_group(name: str = "", type: str = "SOLID"):
    """Create a new dynamics group.

    Args:
        name: Display name for the new group (optional). Refused when only
            spaces, or holding a line break, a control character or a
            bidirectional control, as the panel's field does.
        type: Group type (SOLID, SHELL, ROD, STATIC, PDRD, SAND)
    """
    valid_types = {"SOLID", "SHELL", "ROD", "STATIC", "PDRD", "SAND"}
    if type not in valid_types:
        raise ValidationError(
            f"Invalid type '{type}'. Valid types: {sorted(valid_types)}"
        )
    # Before the group is made: a refused name creates nothing.
    refuse_unreadable_name("name", name, allow_empty=True)

    from ...models.groups import N_MAX_GROUPS

    # Use UI operator instead of direct manipulation. With every slot taken
    # it creates nothing and leaves the handle below naming the group made
    # last, which would be renamed and retyped as if it were the new one.
    _refuse_cancelled(
        bpy.ops.object.create_group(),
        f"No group was created: all {N_MAX_GROUPS} group slots are in use. "
        "Delete a group first.",
    )

    # Get the newly created group info
    scene = bpy.context.scene

    # Assign display indices to ensure consistency
    assign_display_indices(scene)

    # The operator publishes the group it allocated. Read that rather than
    # scanning for the highest active slot: the allocated slot is the lowest
    # free one, so after any deletion the two are different groups and the
    # scan would rename and retype a bystander.
    group_uuid = get_addon_data(scene).state.current_group_uuid
    created = get_active_group_by_uuid(scene, group_uuid) if group_uuid else None

    if created:
        if name:
            created.name = name
        if type != "SOLID":
            created.object_type = type
        return {
            "message": f"Created group: {_group_label(created.name)}",
            "group": _serialize_group(created),
            "group_uuid": group_uuid,
        }

    raise MCPError("Failed to create group")


@group_handler
def delete_group(group_uuid: str):
    """Delete a specific group by UUID, with its material keyframes.

    Args:
        group_uuid: UUID of group to delete
    """
    scene = bpy.context.scene
    group = get_active_group_by_uuid(scene, group_uuid)
    if not group:
        raise MCPError(f"Group with UUID '{group_uuid}' not found or not active")

    # Use UI operator for group deletion. It addresses a group by its
    # object_group_N slot, so resolve the slot rather than passing the UUID
    # (which it has no property for) or ObjectGroup.index (which counts only
    # active groups and so drifts from the slot once one has been deleted).
    slot = get_group_slot_index(scene, group_uuid)
    if slot is None:
        raise MCPError(f"Group with UUID {group_uuid} has no slot")
    bpy.ops.object.delete_group(group_index=slot)

    return {
        "message": f"Deleted group with UUID {group_uuid}",
        "group_uuid": group_uuid,
    }


@group_handler
def delete_all_groups():
    """Delete all active groups, with their material keyframes.

    Refused when there is no group, where the button is greyed.
    """
    # Count active groups before deletion
    scene = bpy.context.scene
    deleted_count = len([g for g in iterate_object_groups(scene) if g.active])
    if not deleted_count:
        raise MCPError("There is no group to delete.")

    # Use UI operator for group deletion
    bpy.ops.object.delete_all_groups()

    return {
        "message": f"Deleted {deleted_count} groups",
        "deleted_count": deleted_count,
    }


@group_handler
def duplicate_group(group_uuid: str):
    """Duplicate a dynamics group (material params only, no objects or pins).

    Args:
        group_uuid: UUID of the source group to duplicate
    """
    scene = bpy.context.scene
    src = get_active_group_by_uuid_helper(group_uuid)
    src_name = src.name
    src_index = get_group_slot_index(scene, group_uuid)
    if src_index is None:
        raise MCPError(f"Group with UUID {group_uuid} has no slot")

    before_uuids = {
        g.uuid for g in iterate_active_object_groups(scene) if g.uuid
    }
    bpy.ops.object.duplicate_group(group_index=src_index)

    assign_display_indices(scene)
    new_group = None
    for g in iterate_active_object_groups(scene):
        if g.uuid and g.uuid not in before_uuids:
            new_group = g
            break
    if new_group is None:
        raise MCPError(f"Failed to duplicate group {group_uuid}")
    return {
        "message": f"Duplicated group '{src_name}' -> '{new_group.name}'",
        "source_group_uuid": group_uuid,
        "group_uuid": new_group.uuid,
        "group_name": new_group.name,
    }


@group_handler
def rename_group_object(group_uuid: str, object_name: str, new_name: str):
    """Rename an assigned object, as typing in its row of the group's object
    list does.

    The Blender object itself is renamed; the groups, pins and merge pairs
    that hold it follow. A name another object carries is refused, where
    Blender would add a numeric suffix.

    Args:
        group_uuid: UUID of a group holding the object
        object_name: Its present name
        new_name: The name to give it
    """
    from ...core.uuid_registry import resolve_assigned, resolve_pin

    group, assigned, _, obj_uuid = resolve_assigned_with_index(group_uuid, object_name)
    obj = resolve_assigned(assigned)
    if obj.library is not None:
        raise MCPError(f"'{object_name}' is library-linked and cannot be renamed")
    refuse_unreadable_name("new_name", new_name)
    if new_name != obj.name and bpy.data.objects.get(new_name) is not None:
        raise MCPError(f"Another object is already named '{new_name}'")
    refuse_long_name("new_name", new_name, "ID")
    obj.name = new_name
    # The stored display names follow on resolution, as the panel's next draw
    # brings them up to date.
    resolve_assigned(assigned)
    for pin_item in group.pin_vertex_groups:
        if pin_item.object_uuid == obj_uuid:
            resolve_pin(pin_item)
    return {
        "message": f"Renamed '{object_name}' to '{obj.name}'",
        "object_name": obj.name,
        "object_uuid": obj_uuid,
    }


@group_handler
def rename_group(group_uuid: str, name: str):
    """Rename a dynamics group.

    Args:
        group_uuid: UUID of group to rename
        name: New display name (an empty string leaves the group unnamed:
            the reply's name is empty and the panel draws it as 'Group N').
            Refused when only spaces, or holding a line break, a control
            character or a bidirectional control, as the panel's field does.
    """
    group = get_active_group_by_uuid_helper(group_uuid)
    refuse_unreadable_name("name", name, allow_empty=True)
    old_name = group.name
    group.name = name
    return {
        "message": f"Renamed group {_group_label(old_name)} -> "
                   f"{_group_label(group.name)}",
        "group_uuid": group_uuid,
        "name": group.name,
    }


@group_handler
def bake_group_animation(group_uuid: str, object_name: str):
    """Bake simulated animation for one object in a group to Blender keyframes.

    The call starts the bake, which runs after it returns: poll
    get_modal_job_status until ``bake`` is no longer running, and read how it
    ended in its last_outcomes. When it completes the object is removed from
    the group and keeps its baked animation. An object with no simulated
    animation is refused, as the greyed-out button is.
    So is one whose cache does not fit its mesh or curve (edited since the
    fetch) or cannot be read, and one whose mesh another object shares (a
    Linked Duplicate made after it was assigned), with nothing changed.
    Refused, with the reason, while another bake, a deformation capture, a
    scene encode, Render Animation or a Resolve Intersections run is going,
    as the button is greyed then, and while a fetch or a running
    simulation's frames are being applied.

    Args:
        group_uuid: UUID of group containing the object
        object_name: Name of the object to bake
    """
    group, _, idx, obj_uuid = resolve_assigned_with_index(group_uuid, object_name)
    group_index = get_group_slot_index(bpy.context.scene, group_uuid)
    if group_index is None:
        raise MCPError(f"Group with UUID {group_uuid} has no slot")
    from ...ui.dynamics.bake_ops import _bake_refusal

    refusal = _bake_refusal()
    if refusal:
        # The reason as the button's tooltip gives it, not bpy.ops' own text.
        raise MCPError(refusal)
    with selected_row(group, "assigned_objects_index", idx):
        _refuse_cancelled(
            bpy.ops.object.bake_animation("EXEC_DEFAULT", group_index=group_index),
            f"Bake did not start for '{object_name}': it needs the fetched "
            "simulation of a mesh or a curve (a Hair Curves object takes no "
            "keyframes).",
        )
    return {
        "message": (
            f"Started baking the animation of '{object_name}'; poll "
            "get_modal_job_status until the bake ends"
        ),
        "group_uuid": group_uuid,
        "object_name": object_name,
        "object_uuid": obj_uuid,
    }


@group_handler
def bake_group_single_frame(group_uuid: str, object_name: str):
    """Bake the current frame as frame 1 for one object and drop it from the group.

    A mesh takes the solve's pose at the current frame, without the modifiers
    below its simulation cache, which stay on it; before the Starting Frame it
    takes the pose its own animation shows. Refused, with nothing changed, for
    a mesh with shape keys besides Basis, and before the Starting Frame for
    one disabled in viewports. Refused too for a cache that does not fit the
    object or cannot be read, and for a mesh another object shares.
    Refused, with the reason, while another bake, a deformation capture, a
    scene encode, Render Animation or a Resolve Intersections run is going,
    as the button is greyed then, and while a fetch or a running
    simulation's frames are being applied.

    Args:
        group_uuid: UUID of group containing the object
        object_name: Name of the object to bake
    """
    group, _, idx, obj_uuid = resolve_assigned_with_index(group_uuid, object_name)
    group_index = get_group_slot_index(bpy.context.scene, group_uuid)
    if group_index is None:
        raise MCPError(f"Group with UUID {group_uuid} has no slot")
    from ...ui.dynamics.bake_ops import _bake_refusal

    refusal = _bake_refusal()
    if refusal:
        # The reason as the button's tooltip gives it, not bpy.ops' own text.
        raise MCPError(refusal)
    with selected_row(group, "assigned_objects_index", idx):
        _refuse_cancelled(
            bpy.ops.object.bake_single_frame("EXEC_DEFAULT", group_index=group_index),
            f"Nothing was baked: '{object_name}' carries no simulated animation "
            "to bake. Run and fetch the simulation first.",
        )
    return {
        "message": f"Baked single frame for '{object_name}'",
        "group_uuid": group_uuid,
        "object_name": object_name,
        "object_uuid": obj_uuid,
    }


@group_handler
def set_object_included(group_uuid: str, object_name: str, included: bool):
    """Toggle whether an assigned object is included in the simulation.

    Args:
        group_uuid: UUID of the group
        object_name: Name of the assigned object
        included: True to include, False to mute
    """
    group = get_active_group_by_uuid_helper(group_uuid)
    from ...core.uuid_registry import get_object_uuid
    obj = bpy.data.objects.get(object_name)
    if not obj:
        raise MCPError(f"Object '{object_name}' not found in scene")
    obj_uuid = get_object_uuid(obj)
    if not obj_uuid:
        raise MCPError(_unidentified_reason(object_name, group_uuid))

    for assigned in group.assigned_objects:
        if assigned.uuid == obj_uuid:
            assigned.included = bool(included)
            return {
                "message": f"Set '{object_name}' included={included}",
                "group_uuid": group_uuid,
                "object_name": object_name,
                "object_uuid": obj_uuid,
                "included": bool(included),
            }
    raise MCPError(f"Object '{object_name}' not in group {group_uuid}")


@group_handler
def get_group(group_uuid: str):
    """Get one active group by UUID.

    An assigned object flagged "missing" is one whose object has been deleted,
    which the panel draws as "(Missing)"; remove_object_from_group takes the
    row out by the name given here.

    Args:
        group_uuid: UUID of group
    """
    group = get_active_group_by_uuid_helper(group_uuid)
    return {"group": _serialize_group(group)}


@group_handler
def get_active_groups():
    """Get list of all active groups with their properties.

    An assigned object flagged "missing" is one whose object has been deleted,
    as get_group describes.
    """
    groups = _list_groups()
    return {"groups": groups, "group_count": len(groups)}


def _assignment_refusal(obj, group) -> str | None:
    """The Add Objects operator's refusal of *obj* for *group*, worded for
    an MCP client, or None."""
    from ...core.utils import assignment_refusal

    refusal = assignment_refusal(obj, group.object_type)
    if refusal is None:
        return None
    kind, value = refusal
    if kind == "not_particle_mesh":
        return (
            f"Object '{obj.name}' is not a particle mesh. Convert it with "
            "convert_to_particle_mesh before adding it to a SAND group."
        )
    if kind == "linked_duplicate":
        return (
            f"Object '{obj.name}' is a Linked Duplicate (shares mesh data "
            f"with {value!r}). Make it single-user (Object > Relations "
            "> Make Single User > Object & Data) before assigning."
        )
    return (
        f"Object '{obj.name}' has {value} duplicate face(s) (two "
        "triangles sharing the same three vertices), usually from "
        "doubled geometry. Merge by Distance, or delete the duplicate "
        "faces, before assigning."
    )


def _check_selectable(objects) -> None:
    """Refuse objects Add Selected Objects could never be pressed on."""
    view_layer = bpy.context.view_layer
    # An object linked earlier in this same tick has no base until the view
    # layer resyncs, and would read as outside it.
    view_layer.update()
    refused = [
        obj.name for obj in objects
        if obj.name not in view_layer.objects
        or obj.hide_select
        or not obj.visible_get(view_layer=view_layer)
    ]
    if refused:
        raise MCPError(
            f"Object(s) not selectable in the active view layer: "
            f"{', '.join(refused)}. An object outside the view layer, hidden "
            "in the viewport, hidden by its collection or carrying Disable "
            "Selection cannot be added from the panel; nothing was added."
        )


@group_handler
def add_objects_to_group(group_uuid: str, object_names: list[str]):
    """Add objects to a dynamics group.

    Every group type takes MESH objects. A ROD group also takes CURVE
    objects and Hair Curves objects (type CURVES), both simulated as rods;
    any other pairing is reported as a warning and the object is left out,
    as is one already in a group. A name that matches no object refuses the
    whole call, and so does a call that would add nothing, unless every
    object it names is already in this group.
    An object the panel refuses to assign (a Linked Duplicate, a mesh with
    duplicate faces, or for a SAND group anything but a particle mesh)
    refuses the whole call, and nothing is added. So does an object the panel
    cannot select: one outside the active view layer, hidden in the viewport
    or carrying Disable Selection. The viewport selection is left as it is.
    An object linked from another .blend, or a library override, refuses the
    call too: Blender would not keep what the add-on records on it.

    A Hair Curves point is a rod vertex, so point i of the object is vertex
    i everywhere a pin or a result names one. Every curve needs at least two
    points and has to be Catmull Rom or Poly; a Bezier or NURBS curve is
    refused at transfer. When hair is the first object of its group the
    group's Rest Angle becomes From Initial Geometry, so the groom keeps its
    shape, and its Contact Offset becomes zero, so a strand is held off
    other surfaces by the Contact Gap alone. Hair attached to a surface gets
    a pin named "Roots" that holds the first segment of every curve. When
    that surface moves, run capture_pin_deformation on the pin so the roots
    follow it. A stack that generates children is simulated at its guides:
    the solve is played back in front of the first modifier that changes the
    point count, and that modifier builds the children from the result.

    Args:
        group_uuid: UUID of target group
        object_names: List of object names to add
    """
    scene = bpy.context.scene
    from ...core.uuid_registry import (
        get_object_by_uuid,
        get_object_uuid,
        get_or_create_object_uuid,
    )

    # Validate the target group up front so we don't partially
    # mutate selection/state before discovering the UUID is bad.
    target_group = get_active_group_by_uuid(scene, group_uuid)
    if not target_group:
        raise MCPError(f"Group with UUID '{group_uuid}' not found or not active")
    if not object_names:
        raise MCPError("object_names must name at least one object")
    unknown = [name for name in object_names if bpy.data.objects.get(name) is None]
    if unknown:
        raise MCPError(
            f"No such object(s): {', '.join(repr(n) for n in unknown)}. Nothing was added."
        )

    # Build UUID-based assignment set so rename-after-assign does not
    # cause spurious "not assigned" or duplicate-assign errors.
    all_assigned_uuids = {
        obj.uuid
        for grp in iterate_active_object_groups(scene)
        for obj in grp.assigned_objects
        if obj.uuid
    }

    valid_objects = []
    to_add = []
    warnings = []
    listed_uuids = set()

    # Resolve each caller-supplied name to its UUID, then work off UUID.
    for obj_name in object_names:
        obj = bpy.data.objects.get(obj_name)

        from ...core.utils import accepts_object_type

        if not accepts_object_type(obj, target_group.object_type):
            warnings.append(
                f"Object '{obj_name}' has type {obj.type!r} which is not "
                f"accepted by a {target_group.object_type} group"
            )
            continue

        obj_uuid = get_or_create_object_uuid(obj)
        if obj.library is not None or not obj_uuid:
            raise MCPError(
                f"Object '{obj_name}' is linked from another .blend (or is a "
                "library override), so what the add-on records on it would be "
                "lost when the file is reopened. Make it local first (Object > "
                "Relations > Make Local > Selected Objects and Data). Nothing "
                "was added."
            )
        # Re-resolve via UUID so subsequent ops don't rely on name identity.
        obj = get_object_by_uuid(obj_uuid) or obj

        if obj_uuid in all_assigned_uuids:
            warnings.append(
                f"Object '{obj.name}' (uuid={obj_uuid}) already assigned to a group"
            )
            continue
        # A name given twice is assigned once by the operator, so the reply
        # lists it once.
        if obj_uuid in listed_uuids:
            warnings.append(
                f"Object '{obj.name}' is listed more than once; it is added once"
            )
            continue
        listed_uuids.add(obj_uuid)

        # The UI operator refuses these with an error but still assigns the
        # rest of the selection, so the call would answer with an error
        # after changing the group. They are refused here, before anything
        # is written, with the operator's own reasons.
        refusal = _assignment_refusal(obj, target_group)
        if refusal is not None:
            raise MCPError(refusal)

        to_add.append(obj)
        valid_objects.append({"name": obj.name, "uuid": obj_uuid})

    held_here = {item.uuid for item in target_group.assigned_objects}
    if not to_add and not all(
        get_object_uuid(bpy.data.objects[name]) in held_here
        for name in object_names
    ):
        raise MCPError("Nothing was added: " + "; ".join(warnings))

    if to_add:
        _check_selectable(to_add)
        # Resolve UUID to the object_group_N slot the operator addresses
        group_index = get_group_slot_index(scene, group_uuid)
        if group_index is None:
            raise MCPError(f"Group with UUID {group_uuid} has no slot")

        # Use the UI operator, handing it exactly these objects as the
        # selection it reads, so neither the viewport selection nor the
        # current mode decides which of them it sees.
        with bpy.context.temp_override(selected_objects=to_add):
            _refuse_cancelled(
                bpy.ops.object.add_objects_to_group(group_index=group_index),
                "The objects could not be added",
            )
        held = {item.uuid for item in target_group.assigned_objects}
        missing = [o["name"] for o in valid_objects if o["uuid"] not in held]
        if missing:
            if len(missing) < len(valid_objects):
                # The others were assigned, and stay so with this answer.
                mark_written()
            raise MCPError(
                f"The group did not take {', '.join(missing)}; the Blender "
                "console holds the reason"
            )

    return {
        "message": f"Added {len(valid_objects)} objects to group {group_uuid}",
        "added_objects": valid_objects,
        "warnings": warnings,
        "group_uuid": group_uuid,
    }


@group_handler
def remove_object_from_group(group_uuid: str, object_name: str):
    """Remove an object from a dynamics group, as the Remove button does.

    The object's pins, intersection allowance entries and merge pairs in the
    scene go with it, and so does its playback cache of simulated frames.
    A row whose object has been deleted ("missing" in get_group) is removed
    by the name that row reports. Refused, as the Remove button is, while
    Render Animation runs (get_render_animation_status), since it plays that
    cache; a bake or a capture of the object stops instead, writing nothing.
    The cache file is deleted for good: Ctrl+Z brings the object back into the
    group without it, since no undo step brings a file back.

    Args:
        group_uuid: UUID of group
        object_name: Name of object to remove
    """
    from ...ui.dynamics.group_ops import group_removal_refusal

    # Verify object exists in group and get its index
    group = get_active_group_by_uuid_helper(group_uuid)
    refusal = group_removal_refusal()
    if refusal:
        raise MCPError(f"Cannot remove '{object_name}' from its group: {refusal}")
    from ...core.uuid_registry import get_object_uuid, get_object_by_uuid
    obj = bpy.data.objects.get(object_name)
    obj_uuid = get_object_uuid(obj) if obj else ""

    object_index = next(
        (
            i for i, assigned in enumerate(group.assigned_objects)
            if obj_uuid and assigned.uuid == obj_uuid
        ),
        None,
    )
    if object_index is None:
        # A deleted object has no data-block to look up: its row is named by
        # what the group stored, whoever has taken the name since.
        object_index = next(
            (
                i for i, assigned in enumerate(group.assigned_objects)
                if assigned.name == object_name
                and assigned_object_of(assigned) is None
            ),
            None,
        )
    if object_index is None:
        if not obj:
            raise MCPError(f"Object '{object_name}' not found in scene")
        if not obj_uuid:
            raise MCPError(_unidentified_reason(object_name, group_uuid))
        raise MCPError(
            f"Object '{object_name}' (uuid={obj_uuid}) not found in group {group_uuid}"
        )

    obj_uuid = group.assigned_objects[object_index].uuid
    live = get_object_by_uuid(obj_uuid) if obj_uuid else None
    name = group.assigned_objects[object_index].name if live is None else live.name

    from ...ui.dynamics import apply_object_overlays
    from ...ui.dynamics.group_ops import remove_assigned_object

    remove_assigned_object(group, object_index)
    apply_object_overlays()

    return {
        "message": f"Removed object '{name}' from group {group_uuid}",
        "object_name": name,
        "object_uuid": obj_uuid,
        "group_uuid": group_uuid,
    }


@group_handler
def remove_all_objects_from_group(group_uuid: str):
    """Remove all objects from a dynamics group.

    Each one leaves as remove_object_from_group takes it out: with its pins,
    intersection allowance entries, merge pairs and playback cache, and it is
    refused when that is: while Render Animation runs.

    Args:
        group_uuid: UUID of group to clear
    """
    from ...ui.dynamics.group_ops import group_removal_refusal

    # Verify group exists first
    group = get_active_group_by_uuid_helper(group_uuid)
    refusal = group_removal_refusal()
    if refusal and len(group.assigned_objects):
        raise MCPError(f"Cannot remove the objects of group {group_uuid}: {refusal}")

    # Check if there are objects to remove
    if len(group.assigned_objects) == 0:
        return {
            "message": f"Group {group_uuid} is already empty",
            "group_uuid": group_uuid,
            "objects_removed": 0,
        }

    # Store count before removal
    object_count = len(group.assigned_objects)

    from ...ui.dynamics import apply_object_overlays
    from ...ui.dynamics.group_ops import remove_assigned_object

    try:
        while group.assigned_objects:
            remove_assigned_object(group, len(group.assigned_objects) - 1)
    finally:
        # A cache file that cannot be deleted stops here, after the objects
        # before it have left; their removal keeps its undo step.
        if len(group.assigned_objects) != object_count:
            mark_written()
        apply_object_overlays()

    return {
        "message": f"Removed all {object_count} objects from group {group_uuid}",
        "group_uuid": group_uuid,
        "objects_removed": object_count,
    }


def _bend_reference(assigned) -> dict:
    """The per-object bending rest-angle reference, as a caller sees it.

    "source" says which stored reference is read: "OBJECT" (the reference
    object), "SHAPE_KEY" (one shape key of the object itself) or
    "SHAPE_KEY_MIX" (the object's whole shape-key mix, animated with it). The
    reference object is stored by UUID so it survives a rename, and the name
    beside it is only the label the panel last drew. The shape key is stored
    by name.
    """
    from ...core.uuid_registry import get_object_by_uuid

    object_uuid = assigned.bend_ref_uuid or ""
    # get_object_by_uuid raises on an empty UUID, which is what an object with
    # no reference picked yet carries.
    reference = get_object_by_uuid(object_uuid) if object_uuid else None
    return {
        "source": assigned.bend_ref_source,
        "object_uuid": object_uuid,
        "object_name": reference.name if reference is not None else None,
        "stored_name": assigned.bend_ref_name,
        "shape_key_name": assigned.bend_ref_shape_key,
    }


def _shape_key_names(obj) -> list[str]:
    """The names of a mesh's shape keys in the order Blender lists them,
    Basis first: the choices the panel's shape-key search field offers for
    the bending reference. Empty for an object without shape keys, and for a
    curve or Hair Curves object, which takes none."""
    if obj.type != "MESH" or obj.data.shape_keys is None:
        return []
    return [block.name for block in obj.data.shape_keys.key_blocks]


def _tet_settings(assigned) -> dict:
    """The per-object tetrahedralizer backend and the overrides switched on."""
    # Which flag switches on which value is set_object_tet_settings's own
    # table, so both tools read one source and cannot disagree about what an
    # override is.
    from .object_ops import _TET_OVERRIDE_FIELDS

    return {
        "backend": assigned.tet_backend,
        # Only the overrides that are on. A field absent here is left to the
        # backend's own default, whatever value the record still holds for it.
        "overrides": {
            field: getattr(assigned, field)
            for field, flag in _TET_OVERRIDE_FIELDS.items()
            if getattr(assigned, flag)
        },
    }


def _intersection_allowances(group, assigned) -> dict:
    """Which intersection allowances reach THIS object, and by which route.

    A group's allowance checkbox is one of two halves: the allowance covers
    every object of the group, or only the objects named in its subset. So a
    per-object answer cannot be read off the group's booleans alone, and
    "allowed" here is what the scene build will actually give this object,
    with "scope" saying whether that came from the group-wide switch or from
    the object being named. set_intersection_allowance_objects writes the
    subset; set_group_material_properties writes the two switches.
    """
    report = {}
    for spec in INTERSECTION_ALLOWANCES:
        allowed = allowed_object_uuids(group, spec)
        report[spec.key] = {
            "allowed": assigned.uuid in allowed,
            "scope": (
                "all_objects"
                if getattr(group, spec.all_objects_prop)
                else "listed_objects"
            ),
        }
    return report


def _serialize_assigned_object(group, assigned, obj) -> dict:
    """One assigned object, with the per-object state the object tools write.

    The lock field names are the ones set_object_locks takes, and pca_axis is
    the one set_pdrd_hinge takes, so a value read here can be passed straight
    back to the tool that writes it.
    """
    from ...ui.dynamics import status_notes

    notes = (
        status_notes.translation_lock_note(assigned),
        status_notes.rotation_lock_note(assigned),
        status_notes.rest_shape_note(group, assigned),
        status_notes.bend_reference_note(group, assigned),
    )
    return {
        "notes": [status_notes.note_dict(n) for n in notes if n is not None],
        "name": obj.name,
        "uuid": assigned.uuid,
        "type": obj.type,
        "vertex_count": len(obj.data.vertices) if obj.type == "MESH" else 0,
        "face_count": len(obj.data.polygons) if obj.type == "MESH" else 0,
        "included": bool(assigned.included),
        "missing": False,
        "locks": {
            "lock_translation_enable": bool(assigned.lock_translation_enable),
            "lock_translation_all": bool(assigned.lock_translation_all),
            "lock_translation_axis": [
                float(component) for component in assigned.lock_translation_axis
            ],
            "lock_rotation_enable": bool(assigned.lock_rotation_enable),
            "lock_rotation_all": bool(assigned.lock_rotation_all),
            "lock_rotation_axis": [
                float(component) for component in assigned.lock_rotation_axis
            ],
            "lock_rotation_prohibit_axis": bool(
                assigned.lock_rotation_prohibit_axis
            ),
        },
        "pdrd_hinge": {
            "enabled": bool(assigned.pdrd_hinge_enable),
            "pca_axis": int(assigned.pdrd_hinge_axis),
        },
        "shape_keys": _shape_key_names(obj),
        "bend_reference": _bend_reference(assigned),
        "rest_shape_source": assigned.rest_shape_source,
        "intersection_allowances": _intersection_allowances(group, assigned),
        "tet": _tet_settings(assigned),
        "static_op_count": len(assigned.static_ops),
        "velocity_keyframe_count": len(assigned.velocity_keyframes),
        "collision_window_count": len(assigned.collision_windows),
    }


@group_handler
def get_group_objects(group_uuid: str):
    """Get the objects assigned to a dynamics group, with their own state.

    Every per-object field the object tools write is reported: "included"
    from set_object_included, "locks" from set_object_locks, "pdrd_hinge"
    from set_pdrd_hinge, "tet" from set_object_tet_settings and
    "rest_shape_source" from set_rest_shape_source. The three
    counts say how many rows each per-object list holds; read the rows with
    list_static_ops, list_velocity_keyframes and list_collision_windows.
    "notes" are the status lines the panel draws about the object's locks,
    rest shape and bending reference; one of level "error" names what the
    transfer or build will refuse.

    A row whose object has been deleted, which the panel draws as
    "(Missing)", reports "missing" true with its stored "name", "uuid" and
    "included" and nothing else; remove_object_from_group takes it out.

    Material parameters are per GROUP, not per object, and are reported by
    get_group_material_properties instead.

    A field is stored on every assigned object whatever the group type, and
    the scene build reads it only where it applies: a hinge on PDRD, a
    tetrahedralizer setting on SOLID, a bending reference on SHELL and ROD.
    So a value reported for a type that does not use it is stored and unread.

    "shape_keys" lists the object's own shape keys, Basis first, which are the
    names set_bend_reference_shape_key takes (the choices the panel's shape-key
    search field offers); it is empty for an object with none.

    "bend_reference" is this object's own bending rest angle reference,
    which the scene build reads only while the group's
    bend_rest_angle_source is FROM_REFERENCE. Its "source" says which
    reference is read: "OBJECT", "SHAPE_KEY" (the object's own shape key
    named by "shape_key_name") or "SHAPE_KEY_MIX" (its whole shape-key mix,
    followed over time when animated). Its object is stored by UUID:
    "object_name" is what that UUID resolves to in the scene now, and is null
    when it resolves to nothing, which is a reference whose object has left
    the scene.

    Args:
        group_uuid: UUID of group
    """
    group = get_active_group_by_uuid_helper(group_uuid)
    objects = []

    for assigned in group.assigned_objects:
        obj = assigned_object_of(assigned)
        if obj is None:
            objects.append({
                "name": assigned.name,
                "uuid": assigned.uuid,
                "included": bool(assigned.included),
                "missing": True,
            })
            continue
        objects.append(_serialize_assigned_object(group, assigned, obj))

    return {
        "group_uuid": group_uuid,
        "group_type": group.object_type,
        "objects": objects,
        "object_count": len(objects),
    }


@group_handler
def set_intersection_allowance_objects(
    group_uuid: str,
    allowance: str,
    object_names: list[str],
):
    """Narrow one intersection allowance to named objects of a group.

    An allowance ("allow_self_intersection",
    "allow_inter_object_intersection", "allow_inter_group_intersection" or
    "allow_existing_intersection", all set by set_group_material_properties)
    reaches every object of its group while the matching "..._all_objects" switch is on. This tool writes
    the subset the allowance reaches instead, and turns that switch OFF, so the
    allowance covers exactly the objects named here and no others. Pass an
    empty list to clear the subset, which leaves the allowance reaching
    nothing; turn "..._all_objects" back on with
    set_group_material_properties to go back to covering the whole group.

    The list is refused while the allowance itself is off, as the panel draws
    none then; set_group_material_properties turns it on.
    get_group_objects reports, per object, whether an allowance reaches it
    and by which of the two routes.

    Every name must be an object currently assigned to this group. A name
    that is not is refused and nothing is written, because an allowance
    stored for a non-member would reach no vertex at build time while this
    call reported success.

    Args:
        group_uuid: UUID of group
        allowance: "self", "inter_object", "inter_group" or "existing"
            ("existing" is refused on a SAND group)
        object_names: Objects of this group the allowance is narrowed to
    """
    group = get_active_group_by_uuid_helper(group_uuid)
    try:
        spec = allowance_by_key(allowance)
    except ValueError as exc:
        raise ValidationError(str(exc)) from exc
    if not allowance_offered(group, spec):
        raise ValidationError(
            f"{spec.label} is not supported on a {group.object_type} group"
        )
    if allowance_fixed_on(group, spec):
        raise ValidationError(
            f"{spec.label} cannot be narrowed on a {group.object_type} group: "
            f"{STATIC_SELF_ALWAYS_ALLOWED}."
        )

    if not getattr(group, spec.enable_prop):
        _refuse_unshown(
            [f"the {spec.key} object list"], f"while {spec.enable_prop} is on",
            "turn it on with set_group_material_properties first",
        )

    if not isinstance(object_names, list):
        raise ValidationError(
            "object_names must be a list of object names, "
            f"not {type(object_names).__name__}"
        )

    from ...core.uuid_registry import resolve_assigned

    # Resolve names through the group's own membership, not through
    # bpy.data, so the one refusal below covers an object that is missing
    # and one that is present but belongs to another group.
    member_uuid_by_name = {}
    for assigned in group.assigned_objects:
        member = resolve_assigned(assigned)
        if member is not None:
            member_uuid_by_name[member.name] = assigned.uuid

    resolved: list[tuple[str, str]] = []
    outsiders: list[str] = []
    seen: set[str] = set()
    for name in object_names:
        obj_uuid = member_uuid_by_name.get(name)
        if obj_uuid is None:
            outsiders.append(name)
            continue
        if obj_uuid in seen:
            continue
        seen.add(obj_uuid)
        resolved.append((name, obj_uuid))

    if outsiders:
        raise ValidationError(
            f"Not assigned to group {group_uuid}: {sorted(outsiders)}. "
            f"Its members are {sorted(member_uuid_by_name)}"
        )

    collection = allowance_objects(group, spec)
    collection.clear()
    for name, obj_uuid in resolved:
        item = collection.add()
        item.name = name
        item.uuid = obj_uuid
    setattr(group, spec.index_prop, len(collection) - 1)
    setattr(group, spec.all_objects_prop, False)

    return {
        "message": (
            f"Narrowed {spec.enable_prop} on group {group_uuid} to "
            f"{len(resolved)} object(s)"
        ),
        "group_uuid": group_uuid,
        "allowance": spec.key,
        "enabled": bool(getattr(group, spec.enable_prop)),
        "applies_to_all_objects": False,
        "object_names": [name for name, _uuid in resolved],
        "object_uuids": [obj_uuid for _name, obj_uuid in resolved],
    }


@group_handler
def set_group_type(group_uuid: str, type: str):
    """Set the type of a dynamics group.

    Args:
        group_uuid: UUID of group
        type: Group type (SOLID, SHELL, ROD, STATIC, PDRD, SAND)
    """
    valid_types = ["SOLID", "SHELL", "ROD", "STATIC", "PDRD", "SAND"]
    if type not in valid_types:
        raise ValidationError(f"Invalid type '{type}'. Valid types: {valid_types}")

    group = get_active_group_by_uuid_helper(group_uuid)
    # Blender runs the type's update on every assignment, the unchanged one
    # too, and it resets the group's color and (for a rod) its tuned values to
    # the type's defaults: a call that only makes sure of the type undid them.
    if group.object_type == type:
        return {
            "message": f"Group {group_uuid} is already of type {type}; nothing changed",
            "group_uuid": group_uuid,
            "type": type,
        }
    group.object_type = type

    return {
        "message": f"Set group {group_uuid} type to {type}",
        "group_uuid": group_uuid,
        "type": type,
    }


# ---------------------------------------------------------------------------
# Blender vertex groups (the membership a mesh pin names)
# ---------------------------------------------------------------------------


def _resolve_mesh_object(object_name: str):
    """Return the named object, raising unless it exists and is a MESH.

    Vertex groups are a mesh property. A curve carries its pinned control
    points in a ``_pin_<name>`` custom property instead, and a Hair Curves
    object its pinned points in a boolean or float point attribute, both
    written by add_pin_vertex_group's ``indices`` argument.
    """
    obj = bpy.data.objects.get(object_name)
    if obj is None:
        raise MCPError(f"Object '{object_name}' not found in scene")
    if obj.type != "MESH":
        raise MCPError(
            f"Object '{object_name}' is type {obj.type}; only a MESH carries "
            "vertex groups. A curve pins control points and a Hair Curves "
            "object pins points instead: pass 'indices' to "
            "add_pin_vertex_group."
        )
    return obj


@contextlib.contextmanager
def _object_mode(obj):
    """Hold *obj* in Object Mode for the body, then return it to its own mode.

    ``VertexGroups.add`` refuses an object that is in Edit Mode, and an Edit
    Mode session holds its geometry and its weights in a BMesh that
    ``obj.data.vertices`` does not reflect until the mode is left, so both the
    index range checked against the mesh and the write itself require Object
    Mode. Leaving Edit Mode writes the session back to the mesh, so the edit
    the caller made is what the indices then address.

    ``mode_set`` acts on the active object, so *obj* is made active for the
    switch when another object (or none) is, and the active object is put
    back afterwards.
    """
    saved_mode = obj.mode
    if saved_mode == "OBJECT":
        yield
        return
    # Leaving the mode takes every object that shares it out of it (the
    # selected meshes of one Edit Mode session), so all of them go back.
    sharing = objects_sharing_mode(obj)
    # mode_set acts on the ACTIVE object. An object left in Edit Mode while
    # another object (or none) is active is not covered by it, so *obj* is
    # made active for the switch and the active object is put back after.
    view_layer = bpy.context.view_layer
    saved_active = view_layer.objects.active
    if saved_active is not obj:
        if obj.name not in view_layer.objects:
            raise MCPError(
                f"'{obj.name}' is in {saved_mode} mode but is not in the "
                "active view layer, so it cannot be taken out of that mode."
            )
        view_layer.objects.active = obj

    def _restore_active():
        if saved_active is not obj:
            view_layer.objects.active = saved_active

    try:
        set_mode(mode="OBJECT")
    except RuntimeError as exc:
        _restore_active()
        raise MCPError(
            f"Could not leave {saved_mode} mode on '{obj.name}': {exc}"
        ) from exc
    if obj.mode != "OBJECT":
        _restore_active()
        raise MCPError(
            f"'{obj.name}' is still in {obj.mode} mode after leaving it; "
            "no vertex group was written."
        )
    completed = False
    try:
        yield
        completed = True
    finally:
        try:
            reenter_mode(sharing, saved_mode)
        except RuntimeError as exc:
            # Only reportable when the body succeeded. Raising here after a
            # failed body would replace the error the caller has to act on.
            if completed:
                raise MCPError(
                    f"'{obj.name}' was left in Object Mode: returning it to "
                    f"{saved_mode} mode failed ({exc}). The work it was taken "
                    "out of that mode for did complete."
                ) from exc
        finally:
            _restore_active()


def _vertex_group_counts(obj) -> dict[int, int]:
    """Assigned vertex count per vertex-group index, in one pass over the mesh.

    A vertex counts toward every group that lists it, at whatever weight,
    which is the membership ``core.utils.get_vertices_in_group`` reports for a
    single group and the membership a pin's content hash is built from. The
    counts are read from ``obj.data``, so the object has to be out of Edit
    Mode for them to describe what the caller sees.
    """
    counts = dict.fromkeys(range(len(obj.vertex_groups)), 0)
    for vertex in obj.data.vertices:
        for element in vertex.groups:
            # A group index the mesh holds but the object does not own is a
            # broken datablock; let the KeyError surface it.
            counts[element.group] += 1
    return counts


def _create_mesh_vertex_group(
    obj, name: str, indices: list[int], weight: float, replace: bool
) -> dict:
    """Create a vertex group on *obj* holding *indices* at *weight*.

    Every check that does not need the mesh runs before the mode is touched,
    so a rejected call leaves Blender exactly as it was found.
    """
    from ...ui.dynamics.pin_ops import refresh_pin_hashes

    vg_name = name.strip()
    if not vg_name:
        raise MCPError("Vertex group name cannot be empty")
    if obj.vertex_groups.get(vg_name) is None:
        # A new name; an existing group is named as it already is.
        refuse_unreadable_name("name", vg_name)
    refuse_long_name("name", vg_name, "VertexGroup")
    # The panel's Create button starts from the object being edited in the
    # shown view layer, and the mesh-repair tools refuse an object outside it.
    # An object of another scene, or one its collection excludes, is the same
    # case: the panel could not have made this group.
    view_layer = bpy.context.view_layer
    # An object linked earlier in this same tick has no base until the view
    # layer resyncs, and would read as outside it.
    view_layer.update()
    if obj.name not in view_layer.objects:
        raise MCPError(
            f"Object '{obj.name}' is not in the active view layer, so the "
            "panel's Create button cannot reach it. Show its scene, or "
            "include its collection, then call again."
        )
    if obj.library is not None or obj.data.library is not None:
        raise MCPError(
            f"Object '{obj.name}' is library-linked, so its vertex groups and "
            "weights cannot be written. Make it local first."
        )
    if obj.vertex_groups.get(vg_name) is not None and not replace:
        raise MCPError(
            f"Object '{obj.name}' already has a vertex group named '{vg_name}'. "
            "An existing group can be driven by an armature or a modifier, so "
            "it is overwritten only with replace=true; otherwise pick another "
            "name."
        )
    if replace and obj.vertex_groups.get(vg_name) is None:
        raise MCPError(
            f"Object '{obj.name}' has no vertex group named '{vg_name}' to "
            "replace; leave replace out to create it."
        )
    if not indices:
        raise MCPError(
            f"No vertex indices given for vertex group '{vg_name}'. An empty "
            "group pins nothing, so the indices to assign are required."
        )
    if not 0.0 <= weight <= 1.0:
        raise MCPError(f"weight must be in [0, 1]; got {weight}")
    try:
        wanted = sorted({integer_argument("indices", index) for index in indices})
    except TypeError as exc:
        raise MCPError(f"indices must be a list of integers: {exc}") from exc

    with _object_mode(obj):
        vertex_count = len(obj.data.vertices)
        out_of_range = [index for index in wanted if not 0 <= index < vertex_count]
        if out_of_range:
            shown = ", ".join(str(index) for index in out_of_range[:10])
            if len(out_of_range) > 10:
                shown += f", and {len(out_of_range) - 10} more"
            bounds = (
                "The mesh has no vertices."
                if vertex_count == 0
                else f"The mesh has {vertex_count} vertices, so valid indices "
                f"are 0 to {vertex_count - 1}."
            )
            raise MCPError(
                f"Vertex index out of range for '{obj.name}': {shown}. {bounds}"
            )
        vertex_group = obj.vertex_groups.get(vg_name)
        if vertex_group is None:
            vertex_group = obj.vertex_groups.new(name=vg_name)
        else:
            # "REPLACE" only overwrites the listed vertices, so clear the old
            # membership first.
            vertex_group.remove(list(range(vertex_count)))
        vertex_group.add(wanted, weight, "REPLACE")
        refresh_pin_hashes(obj, vertex_group.name)
        # Report the name Blender kept and the membership it recorded, which
        # is what a pin then names and hashes.
        created = {
            "object_name": obj.name,
            "vertex_group_name": vertex_group.name,
            "vertex_group_index": vertex_group.index,
            "vertex_count": _vertex_group_counts(obj)[vertex_group.index],
            "weight": float(weight),
        }
    return created


@group_handler
def list_vertex_groups(object_name: str):
    """List what a pin can name on an object, and how many vertices each holds.

    For a mesh these are its vertex groups: the names add_pin_vertex_group
    accepts and create_vertex_group will refuse as duplicates.
    ``vertex_count`` counts the vertices assigned to the group at any weight;
    a group holding zero vertices pins nothing.

    For Hair Curves (object type CURVES) these are the names the panel's pin
    pulldown offers: its boolean and float point attributes, and "Roots".
    ``weighted`` marks a float attribute, whose values weigh the pull.

    A curve's pinned control points live on the curve object and are reported
    by list_pins once they are pinned, so a CURVE is refused.

    Refuses an object that is in Edit Mode. That session holds the geometry
    and the weights in a BMesh the mesh datablock does not receive until the
    mode is left, so the counts would describe the mesh as it stood before the
    session. Leave Edit Mode and call again.

    Args:
        object_name: Name of the mesh or Hair Curves object to inspect.
    """
    obj = bpy.data.objects.get(object_name)
    hair = obj is not None and obj.type == "CURVES"
    if not hair:
        obj = _resolve_mesh_object(object_name)
    if obj.mode == "EDIT":
        raise MCPError(
            f"Object '{object_name}' is in Edit Mode; its vertex counts are "
            "only readable in Object Mode. Leave Edit Mode and call again."
        )
    if hair:
        from ...core.hair_curves import pin_indices, pin_is_weighted, pin_names

        names = pin_names(obj)
        return {
            "object_name": obj.name,
            "vertex_groups": [
                {
                    "name": name,
                    "index": index,
                    "vertex_count": len(pin_indices(obj, name)),
                    "weighted": pin_is_weighted(obj, name),
                }
                for index, name in enumerate(names)
            ],
            "vertex_group_count": len(names),
            "mesh_vertex_count": len(obj.data.points),
        }
    counts = _vertex_group_counts(obj)
    vertex_groups = [
        {
            "name": vertex_group.name,
            "index": vertex_group.index,
            "vertex_count": counts[vertex_group.index],
        }
        for vertex_group in obj.vertex_groups
    ]
    return {
        "object_name": obj.name,
        "vertex_groups": vertex_groups,
        "vertex_group_count": len(vertex_groups),
        "mesh_vertex_count": len(obj.data.vertices),
    }


def _point_positions(obj):
    """World positions of an object's vertices, control points or hair points,
    in the index order the pins use, as an ``(N, 3)`` float32 array.

    One bulk read and one matrix product: a million-vertex mesh costs
    milliseconds, where a Python loop over its vertices took seconds of
    Blender's main thread on every call.
    """
    import numpy as np

    matrix = np.array(obj.matrix_world, dtype=np.float64)
    if obj.type == "MESH":
        if obj.mode == "EDIT":
            # In Edit Mode the mesh holds what it held on entering it.
            obj.update_from_editmode()
        mesh = obj.data
        local = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", local)
        local = local.reshape(-1, 3)
    elif obj.type == "CURVES":
        from ...core.hair_curves import local_positions

        local = local_positions(obj)
    else:
        rows = []
        for spline in obj.data.splines:
            if spline.type == "BEZIER":
                rows.extend(tuple(p.co) for p in spline.bezier_points)
            else:
                rows.extend(tuple(p.co.to_3d()) for p in spline.points)
        local = np.array(rows, dtype=np.float32).reshape(-1, 3)
    world = local.astype(np.float64) @ matrix[:3, :3].T + matrix[:3, 3]
    return world.astype(np.float32)


@group_handler
def get_object_vertices(
    object_name: str,
    vertex_group: str | None = None,
    selected: bool = False,
    indices: list[int] | None = None,
    offset: int = 0,
    limit: int = 200,
):
    """Read vertex indices and world positions of an object, with their centroid.

    This is what the viewport shows an artist: which vertices a pin holds
    (name its vertex group), which are selected in Edit Mode, and where they
    are. The selection is what the panel's Create button pins: for a mesh pass
    it to create_vertex_group, for a curve or Hair Curves object to
    add_pin_vertex_group as indices, with the rows' ``weight`` as weights when
    a hair selection carries them. The centroid is what Pick from Selected writes as a pin operation's
    center, and an index is what Pick Vertex writes; set both with
    set_pin_operation. Name at most one of vertex_group, selected and indices;
    with none, every vertex is read.

    Args:
        object_name: A mesh, curve or Hair Curves object
        vertex_group: Read the vertices of this vertex group (mesh), pin
            property (curve) or point attribute pin (Hair Curves)
        selected: Read the vertices, control points or hair points selected
            in the object's Edit Mode session
        indices: Read these vertex indices, in this order; a vertex named
            twice is listed and counted once
        offset: First row of the matching vertices to list
        limit: Most rows to list, 0 to list none, at most 10000; count and
            centroid always cover every matching vertex. Read a larger set page
            by page, advancing offset
    """
    obj = bpy.data.objects.get(object_name)
    if obj is None or obj.type not in ("MESH", "CURVE", "CURVES"):
        raise MCPError(
            f"'{object_name}' is not a mesh, curve or Hair Curves object in this file"
        )
    if sum((vertex_group is not None, selected, indices is not None)) > 1:
        raise MCPError("Name at most one of vertex_group, selected and indices")
    if offset < 0 or limit < 0:
        raise MCPError(
            f"offset and limit cannot be negative, got offset={offset}, limit={limit}")
    if limit > MAX_VERTEX_ROWS:
        raise MCPError(
            f"limit is {limit}, and one call lists at most {MAX_VERTEX_ROWS} "
            "rows; read the rest by calling again with offset advanced by the "
            "rows already read (count says how many there are)")
    import numpy as np

    positions = _point_positions(obj)
    weights = None
    if selected:
        if obj.mode != "EDIT":
            raise MCPError(
                f"'{object_name}' is not in Edit Mode, so it has no "
                "vertex selection to read"
            )
        from ...ui.dynamics.pin_ops import edit_selection

        wanted, weights = edit_selection(obj)
    elif vertex_group is not None:
        from ...ui.dynamics.pin_ops import pin_member_indices

        if obj.type == "MESH" and obj.mode == "EDIT":
            raise MCPError(
                f"'{object_name}' is in Edit Mode; leave it to read a vertex group"
            )
        found = pin_member_indices(obj, vertex_group)
        if found is None or (obj.type != "MESH" and not found):
            raise MCPError(f"'{object_name}' has no vertex group or pin '{vertex_group}'")
        wanted = sorted(found)
    elif indices is not None:
        # A vertex named twice is one vertex: listed once, where it first
        # appears, and counted once in count and the centroid.
        wanted = list(dict.fromkeys(integer_argument("indices", i) for i in indices))
        beyond = [i for i in wanted if not 0 <= i < len(positions)]
        if beyond:
            raise MCPError(
                f"'{object_name}' has {len(positions)} vertices, so vertex "
                f"{beyond[0]} does not exist"
            )
    else:
        wanted = None

    # ``wanted`` None is every vertex, which is never listed out as a million
    # Python integers: only the rows on this page are ever made.
    count = len(positions) if wanted is None else len(wanted)
    centroid = None
    if count:
        chosen = positions if wanted is None else positions[
            np.asarray(wanted, dtype=np.int64)]
        centroid = (chosen.astype(np.float64).sum(axis=0) / count).tolist()
    if wanted is None:
        page = range(offset, min(offset + limit, count))
    else:
        page = wanted[offset:offset + limit]
    rows = positions[np.asarray(page, dtype=np.int64)].tolist() if len(page) else []
    return {
        "object_name": obj.name,
        "count": count,
        "centroid": centroid,
        "offset": offset,
        "vertices": [
            {
                "index": int(i),
                "position": [float(c) for c in position],
                **({} if weights is None else {"weight": float(weights[i])}),
            }
            for i, position in zip(page, rows)
        ],
    }


@group_handler
def select_pin_vertices(
    group_uuid: str, vertex_group_identifier: str, select: bool = True,
):
    """Select or deselect a pin's vertices, as the pin list's Select and
    Deselect buttons do.

    Like them it works on an Edit Mode session of the pin's object, and adds
    to or removes from the selection already there.

    Args:
        group_uuid: UUID of the group holding the pin
        vertex_group_identifier: Pin id in 'object::vertex_group' form, as list_pins reports it ('[object][vertex_group]' when a name holds '::')
        select: False deselects
    """
    group = get_active_group_by_uuid_helper(group_uuid)
    index = _find_pin(group, group_uuid, vertex_group_identifier)[0]
    slot = get_group_slot_index(bpy.context.scene, group_uuid)
    operator = (
        bpy.ops.object.select_pin_vertices
        if select
        else bpy.ops.object.deselect_pin_vertices
    )
    with selected_row(group, "pin_vertex_groups_index", index):
        if not operator.poll():
            raise MCPError(
                "Select and Deselect work in Edit Mode of the pin's object; "
                "enter it first"
            )
        _refuse_cancelled(
            operator("EXEC_DEFAULT", group_index=slot),
            f"Nothing was {'selected' if select else 'deselected'}",
        )
    return {
        "message": (
            f"{'Selected' if select else 'Deselected'} the vertices of "
            f"{vertex_group_identifier}"
        ),
    }


@group_handler
def create_vertex_group(
    object_name: str,
    name: str,
    indices: list[int],
    weight: float = 1.0,
    replace: bool = False,
):
    """Create a vertex group on a mesh and assign the given vertices to it.

    This is the membership a mesh pin names: create the group here, then pass
    "object_name::name" to add_pin_vertex_group to pin it. Call
    list_vertex_groups first to see which names the object already carries.

    The object does not have to be the active one and Blender can be in any
    mode. An object in Edit Mode is taken to Object Mode for the write and put
    back, which also writes the edit session to the mesh, so the indices below
    address the geometry the caller can see.

    Fails before creating anything, leaving Blender as it was found, when the
    object is not a MESH, when it is not in the active view layer (it belongs
    to another scene, or its collection is excluded), when it is library-linked, when indices is empty,
    when any index is outside the mesh, or when the object already carries a
    group of that name. An existing group can be driven by an armature or a
    modifier, so it is overwritten only with replace=true, which gives it
    exactly these vertices, as the panel's Create button does for a name
    already in use. That is how the vertices of an existing pin are changed.

    Args:
        object_name: Name of the mesh object to create the vertex group on.
        name: Name for the new vertex group; must not already exist on the object.
        indices: Vertex indices to assign, each in 0 to vertex_count - 1.
            Repeated indices are assigned once.
        weight: Weight for every assigned vertex, in [0, 1]. Defaults to 1.0,
            which is what the panel's Create button assigns.
        replace: Rewrite the membership of the group of that name, which has
            to exist.
    """
    obj = _resolve_mesh_object(object_name)
    created = _create_mesh_vertex_group(obj, name, indices, weight, replace)
    assigned = created["vertex_count"]
    return {
        "message": (
            f"Created vertex group '{created['vertex_group_name']}' on "
            f"'{created['object_name']}' with {assigned} "
            f"{'vertex' if assigned == 1 else 'vertices'} assigned"
        ),
        **created,
    }


def _parse_pin_identifier(vertex_group_identifier: str) -> tuple[str, str]:
    from ...models.groups import parse_pin_identifier
    return parse_pin_identifier(vertex_group_identifier, ValidationError)


@group_handler
def add_pin_vertex_group(
    group_uuid: str,
    vertex_group_identifier: str,
    indices: list[int] | None = None,
    weights: list[float] | None = None,
):
    """Add a vertex group to the pin list of a dynamics group.

    For a MESH, the vertex group the identifier names has to exist on the
    object already: create it with create_vertex_group, or read what the
    object carries with list_vertex_groups. Passing 'indices' for a mesh is
    refused, because the vertex group holds the membership, not this call.

    A pin the group already holds is refused as nothing to add, unless
    'indices' rewrites its points.

    For a CURVE, which has no vertex groups, 'indices' is how the pinned
    control points are defined: they are written onto the curve as
    "_pin_<vertex_group_name>" and pinned in the same call. Points are
    numbered across the splines in order, and an index the curve does not
    have is refused.

    For Hair Curves (object type CURVES), which has no vertex groups either,
    a pin is a point attribute of that name: a boolean one holds the points
    it marks, a float one every point with a weight above zero. 'indices'
    writes one from point indices, where point i is the i-th point over all
    curves in order, and pins it in the same call. Without 'indices' the name
    has to be an attribute the object already carries, or "Roots", which
    holds the first segment of every curve (its first two points) and is
    derived from the curves each time it is read, so it follows a groom
    through any edit. Roots keeps a strand on the scalp but does not fix the
    direction it leaves in: a rod does not resist bending at a point that is
    held exactly, so a strand turns about its second point. Hair attached to
    a surface gets its Roots pin when it joins the group.

    'weights' makes a Hair Curves pin a weighted one: one weight per entry of
    'indices', each above 0 and at most 1. Once the pin pulls (use_pull on
    set_pin_settings), each point is pulled with pull_strength times its own
    weight, so a pull can fade along a strand. A pin that holds exactly holds
    every listed point alike. Where two pins share a point the later pin in
    the list wins it, so list a pin that holds the roots exactly AFTER a
    weighted pin that covers them (move_pin_vertex_group reorders).

    Args:
        group_uuid: UUID of group
        vertex_group_identifier: Pin id in 'object::vertex_group' form, as list_pins reports it ('[object][vertex_group]' when a name holds '::')
        indices: Control-point indices of a CURVE, or point indices of a
            Hair Curves object; refused for a mesh
        weights: One weight per entry of indices, above 0 and at most 1,
            for a Hair Curves object; refused for anything else
    """
    return _add_pin_vertex_group_impl(
        group_uuid, vertex_group_identifier, indices, weights,
    )


def _sync_pin_names(group) -> None:
    """Bring the group's pins up to date with their objects' present names.

    A vertex group renamed outside the add-on, or by another scene's pin
    rename, leaves the stored name behind until the panel next draws; a reader
    that never draws (these tools) follows the object here, as the panel does.
    """
    from ...core.uuid_registry import resolve_pin

    for pin_item in group.pin_vertex_groups:
        if pin_item.object_uuid:
            resolve_pin(pin_item)


def _find_deleted_pin(group, obj_name: str, vg_name: str):
    """(index, item) of the pin whose object has been deleted and whose stored
    name is ``obj_name``/``vg_name``, or None."""
    from ...core.uuid_registry import get_object_by_uuid

    for index, item in enumerate(group.pin_vertex_groups):
        if decode_vertex_group_identifier(item.name) != (obj_name, vg_name):
            continue
        if not item.object_uuid or get_object_by_uuid(item.object_uuid) is None:
            return index, item
    return None


def _find_pin(group, group_uuid: str, vertex_group_identifier: str):
    """Locate one pin in a group's pin list.

    Returns (index, pin_item, object_name, object_uuid, vertex_group_name).
    The object is resolved by name to its UUID and the pin is matched on that
    UUID plus the vertex group name, so a renamed object still resolves.
    """
    obj_name, vg_name = _parse_pin_identifier(vertex_group_identifier)
    from ...core.uuid_registry import get_object_uuid

    _sync_pin_names(group)
    obj = bpy.data.objects.get(obj_name)
    if obj is None:
        raise ValidationError(f"Object '{obj_name}' not found in scene")
    obj_uuid = get_object_uuid(obj)
    if not obj_uuid:
        raise ValidationError(_unidentified_reason(obj_name, group_uuid))

    for index, item in enumerate(group.pin_vertex_groups):
        if item.object_uuid != obj_uuid:
            continue
        _, item_vg = decode_vertex_group_identifier(item.name)
        if item_vg == vg_name:
            return index, item, obj_name, obj_uuid, vg_name

    raise ValidationError(
        f"Pin '{obj_name}::{vg_name}' (object_uuid={obj_uuid}) "
        f"not found in group {group_uuid}"
    )


def _pin_order(group) -> list[str]:
    """Every pin identifier in the group, in list order."""
    order = []
    for item in group.pin_vertex_groups:
        item_obj, item_vg = decode_vertex_group_identifier(item.name)
        order.append(pin_identifier(item_obj, item_vg))
    return order


@group_handler
def remove_pin_vertex_group(group_uuid: str, vertex_group_identifier: str):
    """Remove a vertex group from the pin list of a dynamics group.

    A pin whose object has been deleted is removed by the identifier
    list_pins reports for it.

    Args:
        group_uuid: UUID of group
        vertex_group_identifier: Pin id in 'object::vertex_group' form, as list_pins reports it ('[object][vertex_group]' when a name holds '::')
    """
    group = get_active_group_by_uuid_helper(group_uuid)
    try:
        pin_index, _pin_item, obj_name, obj_uuid, vg_name = _find_pin(
            group, group_uuid, vertex_group_identifier
        )
    except ValidationError:
        # No live object's pin goes by the identifier, so it may name the pin
        # of a deleted one, whoever has taken that object's name since.
        obj_name, vg_name = _parse_pin_identifier(vertex_group_identifier)
        deleted = _find_deleted_pin(group, obj_name, vg_name)
        if deleted is None:
            raise
        pin_index, obj_uuid = deleted[0], deleted[1].object_uuid

    group.pin_vertex_groups.remove(pin_index)
    group.pin_vertex_groups_index = safe_update_index(
        pin_index, len(group.pin_vertex_groups)
    )

    # Refresh viewport overlays (consistent with the UI operator)
    from ...ui.dynamics import apply_object_overlays

    apply_object_overlays()

    return {
        "message": f"Removed pin '{obj_name}::{vg_name}' from group {group_uuid}",
        "group_uuid": group_uuid,
        "object_name": obj_name,
        "object_uuid": obj_uuid,
        "vertex_group_name": vg_name,
        "pin_count": len(group.pin_vertex_groups),
    }


@group_handler
def list_pins(group_uuid: str):
    """List all pins in a dynamics group, in list order.

    Each pin carries every setting set_pin_settings writes, under the name
    that tool takes it by. Where two pins share a vertex the later one in
    this order wins it. A pin reported as ``weighted`` is a Hair Curves pin
    stored as a float point attribute: once it pulls, each point is pulled
    with ``pull_strength`` times its own weight. ``notes`` are the status
    lines the panel draws about the pin; one of level "error" names what the
    transfer will refuse.

    Args:
        group_uuid: UUID of group
    """
    from ..rna_bindings import written_values

    from ...ui.dynamics import status_notes

    group = get_active_group_by_uuid_helper(group_uuid)
    _sync_pin_names(group)
    pins = []
    for pin_index, pin_item in enumerate(group.pin_vertex_groups):
        obj_name, vg_name = decode_vertex_group_identifier(pin_item.name)
        pins.append(
            {
                "object_name": obj_name,
                "object_uuid": pin_item.object_uuid,
                "vertex_group_name": vg_name,
                "vertex_group_identifier": pin_identifier(obj_name, vg_name),
                # Every setting set_pin_settings writes, under its name there.
                **written_values("set_pin_settings", pin_item),
                "weighted": _pin_is_weighted(pin_item, vg_name),
                "operation_count": len(pin_item.operations),
                "notes": [
                    status_notes.note_dict(note)
                    for note in status_notes.pin_notes(group, pin_index, pin_item)
                ],
            }
        )
    return {"group_uuid": group_uuid, "pins": pins, "pin_count": len(pins)}


def _pin_is_weighted(pin_item, vg_name: str) -> bool:
    """Whether a pin carries a weight per point, which scales its pull.

    Only a Hair Curves pin stored as a float point attribute does. A mesh
    pin holds every vertex of its group alike, whatever weight it was
    painted with.
    """
    from ...core.hair_curves import is_hair_curves, pin_is_weighted
    from ...core.uuid_registry import get_object_by_uuid

    obj = get_object_by_uuid(pin_item.object_uuid) if pin_item.object_uuid else None
    return is_hair_curves(obj) and pin_is_weighted(obj, vg_name)


def _pin_membership_name(obj, vg_name: str) -> str:
    """Where a pin's vertices live on *obj*, named for an error message."""
    if obj.type == "CURVE":
        return f"custom property '_pin_{vg_name}'"
    if obj.type == "CURVES":
        return f"point attribute '{vg_name}'"
    return f"vertex group '{vg_name}'"


@group_handler
def rename_pin_vertex_group(
    group_uuid: str,
    vertex_group_identifier: str,
    new_name: str,
):
    """Rename the vertex group a pin names, on the object and in the pin list.

    This renames the membership as well as the pin entry: on a mesh the
    object's vertex group is renamed, on a curve the "_pin_<name>"
    property holding the pinned control points is, and on Hair Curves the
    point attribute storing the pin is. The derived "Roots" pin of a Hair Curves
    object has no stored membership and is refused. Anything else that names
    that vertex group, an armature or a modifier for instance, refers to it by
    name and stops finding it, so rename a group only the solver pin uses.

    The object keeps its name; only the vertex group half of the identifier
    changes. Refused before anything is renamed when the new name is empty,
    when it is the name the pin already has, when the object already carries
    a vertex group (on a curve, a pin property) under that name, or when the
    name is longer in UTF-8 bytes than a mesh vertex group name field holds,
    since Blender would in the last two cases store a name other than the one
    asked for.

    Args:
        group_uuid: UUID of the group holding the pin.
        vertex_group_identifier: Pin id in 'object::vertex_group' form, as list_pins reports it ('[object][vertex_group]' when a name holds '::')
        new_name: New name for the vertex group half of the identifier.
    """
    group = get_active_group_by_uuid_helper(group_uuid)
    index, _pin_item, obj_name, obj_uuid, vg_name = _find_pin(
        group, group_uuid, vertex_group_identifier
    )

    wanted = new_name.strip()
    if not wanted:
        raise MCPError(
            "new_name is empty; a pin has to name a vertex group, so pass the "
            "name the group is to take."
        )
    if wanted == vg_name:
        raise MCPError(
            f"Pin '{obj_name}::{vg_name}' already carries that name, and the "
            "rename operator declines a no-op rename."
        )

    from ...core.uuid_registry import get_object_by_uuid

    obj = get_object_by_uuid(obj_uuid)
    if obj is None:
        raise MCPError(
            f"Pin '{obj_name}::{vg_name}' names object_uuid={obj_uuid}, which "
            "resolves to no object in the scene; the object was deleted after "
            "the pin was made. Remove the pin with remove_pin_vertex_group."
        )
    from ...core.pin_rename import rename_target_refusal

    refusal = rename_target_refusal(obj, vg_name, wanted)
    if refusal:
        raise MCPError(refusal)

    slot = get_group_slot_index(bpy.context.scene, group_uuid)
    if slot is None:
        raise MCPError(f"Group with UUID {group_uuid} has no slot")

    # The operator renames whichever pin the group has selected, and asks for
    # the new name in a dialog when it is invoked, so select the pin first and
    # run it with "EXEC_DEFAULT", which runs execute and skips the dialog. The
    # selected row is the artist's own UI state and a rename is not a change of
    # selection, so put it back afterwards: a rename changes neither the length
    # of the list nor its order, so the saved row still names the pin it named
    # before.
    with selected_row(group, "pin_vertex_groups_index", index, keep=False):
        result = bpy.ops.object.rename_pin_vertex_group(
            "EXEC_DEFAULT", group_index=slot, new_name=wanted
        )
    if "FINISHED" not in result:
        raise MCPError(
            f"object.rename_pin_vertex_group returned {sorted(result)} for "
            f"'{obj_name}::{vg_name}', so the pin was not renamed."
        )

    # Report the name that was stored, and confirm the membership answers to
    # it: the pin entry and the object are written separately, so a name
    # Blender altered on the object would leave the pin naming nothing.
    _, kept = decode_vertex_group_identifier(group.pin_vertex_groups[index].name)
    if obj.type == "MESH":
        stored = obj.vertex_groups.get(kept) is not None
    elif obj.type == "CURVES":
        stored = obj.data.attributes.get(kept) is not None
    else:
        stored = f"_pin_{kept}" in obj
    if not stored:
        raise MCPError(
            f"Pin '{obj_name}::{kept}' was renamed, but '{obj_name}' has no "
            f"{_pin_membership_name(obj, kept)}, so the pin now names no "
            "vertices. Rename it to a name the object can store as written, "
            "before running the simulation."
        )

    return {
        "message": (
            f"Renamed pin '{obj_name}::{vg_name}' to '{obj_name}::{kept}'"
        ),
        "group_uuid": group_uuid,
        "object_name": obj_name,
        "object_uuid": obj_uuid,
        "previous_vertex_group_name": vg_name,
        "vertex_group_name": kept,
        "vertex_group_identifier": pin_identifier(obj_name, kept),
    }


@group_handler
def move_pin_vertex_group(
    group_uuid: str,
    vertex_group_identifier: str,
    direction: Literal["UP", "DOWN"],
):
    """Move a pin one place up or down its group's pin list.

    Pin order decides what two pins of one group do where they hold the same
    vertex: the scene build writes each pin's settings in list order, so for a
    shared vertex the pin lower in the list is the one whose duration, pull
    and operations that vertex takes. Order says nothing about pins that share
    no vertex.

    One place per call. list_pins reports the pins in list order, so the
    position of a pin in that array is the position this moves it from. A pin
    already at the top cannot move up and one already at the bottom cannot
    move down; either is refused rather than reported as a move that did
    nothing.

    Args:
        group_uuid: UUID of the group holding the pin.
        vertex_group_identifier: Pin id in 'object::vertex_group' form, as list_pins reports it ('[object][vertex_group]' when a name holds '::')
        direction: "UP" to move it one place toward the start of the list,
            "DOWN" to move it one place toward the end.
    """
    group = get_active_group_by_uuid_helper(group_uuid)
    index, _pin_item, obj_name, obj_uuid, vg_name = _find_pin(
        group, group_uuid, vertex_group_identifier
    )

    steps = {"UP": -1, "DOWN": 1}.get(direction.strip().upper())
    if steps is None:
        raise MCPError(
            f"direction must be 'UP' or 'DOWN', got {direction!r}."
        )

    count = len(group.pin_vertex_groups)
    target = index + steps
    if not 0 <= target < count:
        edge = "first" if steps < 0 else "last"
        raise MCPError(
            f"Pin '{obj_name}::{vg_name}' is already the {edge} of the "
            f"{count} pins in group {group_uuid}, so it cannot move "
            f"{direction.strip().upper()}."
        )

    slot = get_group_slot_index(bpy.context.scene, group_uuid)
    if slot is None:
        raise MCPError(f"Group with UUID {group_uuid} has no slot")

    # The operator moves whichever pin the group has selected, by one place in
    # the direction it is given (-1 up, 1 down). "EXEC_DEFAULT" runs execute
    # directly, which is the path a tool call takes.
    with selected_row(group, "pin_vertex_groups_index", index):
        result = bpy.ops.object.move_pin_vertex_group(
            "EXEC_DEFAULT", group_index=slot, direction=steps
        )
        if "FINISHED" not in result:
            raise MCPError(
                f"object.move_pin_vertex_group returned {sorted(result)} for "
                f"'{obj_name}::{vg_name}', so the pin was not moved."
            )

    moved, _item, _name, _uuid, _vg = _find_pin(
        group, group_uuid, vertex_group_identifier
    )
    return {
        "message": (
            f"Moved pin '{obj_name}::{vg_name}' from position {index} to "
            f"{moved} in group {group_uuid}"
        ),
        "group_uuid": group_uuid,
        "object_name": obj_name,
        "object_uuid": obj_uuid,
        "vertex_group_name": vg_name,
        "previous_index": index,
        "index": moved,
        "pin_order": _pin_order(group),
        "pin_count": count,
    }


@group_handler
def set_group_overlay_color(
    group_uuid: str,
    r: float,
    g: float,
    b: float,
    a: float = 1.0,
    show: bool = True,
):
    """Set the viewport overlay color for a dynamics group.

    The color tints every object of the group in the viewport while the
    group's Show Overlay Color checkbox is on, which show sets; show false
    keeps the color and turns the tint off. A channel outside [0, 1] is
    refused rather than clamped.

    Args:
        group_uuid: UUID of group
        r: Red channel in [0, 1]
        g: Green channel in [0, 1]
        b: Blue channel in [0, 1]
        a: Alpha channel in [0, 1]
        show: Draw the tint (the group's Show Overlay Color checkbox)
    """
    group = get_active_group_by_uuid_helper(group_uuid)
    from ..rna_bindings import value_refusal

    color = [float(r), float(g), float(b), float(a)]
    refusal = value_refusal(group.bl_rna.properties["color"], "r, g, b, a", color)
    if refusal is not None:
        raise ValidationError(refusal)
    group.color = color
    group.show_overlay_color = bool(show)

    from ...ui.dynamics.overlay import apply_object_overlays

    apply_object_overlays()
    return {
        "message": f"Updated overlay color for group {group_uuid}",
        "group_uuid": group_uuid,
        "color": [float(c) for c in group.color],
        "show_overlay_color": bool(group.show_overlay_color),
    }


# ---------------------------------------------------------------------------
# Group material parameters
# ---------------------------------------------------------------------------

# Which material parameters each group type carries. This is the one source
# for both directions: set_group_material_properties validates a write
# against the set for the group's own type, and get_group_material_properties
# reports that same set, so a parameter added for a type is offered and
# accepted in the same edit.
_MATERIAL_PROPERTIES_BY_TYPE: dict[str, set[str]] = {
    "SHELL": {
        "force_field_weight",
        "enable_strain_limit",
        "strain_limit_percent",
        "shell_density",
        "shell_young_modulus",
        "shell_poisson_ratio",
        "shell_model",
        "bend",
        "bend_warp",
        "bend_weft",
        "shrink_x",
        "shrink_y",
        "deformation_damping",
        "bending_damping",
        "young_mod_density_normalized",
        "friction",
        "enable_inflate",
        "inflate_pressure",
        "stitch_stiffness",
        "enable_plasticity",
        "plasticity",
        "plasticity_threshold",
        "enable_bend_plasticity",
        "bend_plasticity",
        "bend_plasticity_threshold",
        "bend_rest_angle_source",
        "allow_self_intersection",
        "allow_self_intersection_all_objects",
        "allow_inter_object_intersection",
        "allow_inter_object_intersection_all_objects",
        "allow_inter_group_intersection",
        "allow_inter_group_intersection_all_objects",
        "allow_existing_intersection",
        "allow_existing_intersection_all_objects",
        "allow_rest_proximity",
        "rest_proximity_distance",
        "contact_gap",
        "contact_offset",
        "contact_gap_rat",
        "contact_offset_rat",
        "contact_gap_limit_percent",
        "use_group_bounding_box_diagonal",
    },
    "SOLID": {
        "force_field_weight",
        "solid_density",
        "solid_young_modulus",
        "solid_poisson_ratio",
        "solid_model",
        "shrink",
        "deformation_damping",
        "young_mod_density_normalized",
        "friction",
        "stitch_stiffness",
        "enable_plasticity",
        "plasticity",
        "plasticity_threshold",
        "enable_skin",
        "skin_young_modulus",
        "skin_poisson_ratio",
        "allow_self_intersection",
        "allow_self_intersection_all_objects",
        "allow_inter_object_intersection",
        "allow_inter_object_intersection_all_objects",
        "allow_inter_group_intersection",
        "allow_inter_group_intersection_all_objects",
        "allow_existing_intersection",
        "allow_existing_intersection_all_objects",
        "allow_rest_proximity",
        "rest_proximity_distance",
        "contact_gap",
        "contact_offset",
        "contact_gap_rat",
        "contact_offset_rat",
        "contact_gap_limit_percent",
        "use_group_bounding_box_diagonal",
    },
    "ROD": {
        "force_field_weight",
        "rod_density",
        "rod_young_modulus",
        "rod_model",
        "deformation_damping",
        "bending_damping",
        "young_mod_density_normalized",
        "friction",
        "bend",
        "length_factor",
        "enable_strain_limit",
        "strain_limit_percent",
        "enable_bend_plasticity",
        "bend_plasticity",
        "bend_plasticity_threshold",
        "bend_rest_angle_source",
        "allow_self_intersection",
        "allow_self_intersection_all_objects",
        "allow_inter_object_intersection",
        "allow_inter_object_intersection_all_objects",
        "allow_inter_group_intersection",
        "allow_inter_group_intersection_all_objects",
        "allow_existing_intersection",
        "allow_existing_intersection_all_objects",
        "allow_rest_proximity",
        "rest_proximity_distance",
        # Absolute distances only: the panel draws no ratio pair and no mode
        # switch for a ROD, since the box around a strand says nothing about
        # how thick it is, and retyping a group to ROD turns the switch off.
        "contact_gap",
        "contact_offset",
        "contact_gap_limit_percent",
    },
    "STATIC": {
        "friction",
        "enable_soft_constraint",
        "soft_constraint_stiffness",
        # Reported as fixed on and refused as a write; see allowance_fixed_on.
        "allow_self_intersection",
        "allow_inter_object_intersection",
        "allow_inter_object_intersection_all_objects",
        "allow_inter_group_intersection",
        "allow_inter_group_intersection_all_objects",
        "allow_existing_intersection",
        "allow_existing_intersection_all_objects",
        "allow_rest_proximity",
        "rest_proximity_distance",
        "contact_gap",
        "contact_offset",
        "contact_gap_rat",
        "contact_offset_rat",
        "contact_gap_limit_percent",
        "use_group_bounding_box_diagonal",
    },
    "PDRD": {
        "force_field_weight",
        "pdrd_density",
        "pdrd_restitution",
        "friction",
        "allow_self_intersection",
        "allow_self_intersection_all_objects",
        "allow_inter_object_intersection",
        "allow_inter_object_intersection_all_objects",
        "allow_inter_group_intersection",
        "allow_inter_group_intersection_all_objects",
        "allow_existing_intersection",
        "allow_existing_intersection_all_objects",
        "allow_rest_proximity",
        "rest_proximity_distance",
        "contact_gap",
        "contact_offset",
        "contact_gap_rat",
        "contact_offset_rat",
        "contact_gap_limit_percent",
        "use_group_bounding_box_diagonal",
    },
    "SAND": {
        "force_field_weight",
        # Reported, and refused as a write: see _SAND_GRAIN_RADIUS.
        "sand_grain_radius",
        "sand_particle_mass",
        "sand_friction",
        "allow_self_intersection",
        "allow_self_intersection_all_objects",
        "allow_inter_object_intersection",
        "allow_inter_object_intersection_all_objects",
        "allow_inter_group_intersection",
        "allow_inter_group_intersection_all_objects",
        # The gap alone. A grain's contact offset IS its radius whatever the
        # group holds, so no offset, no ratio pair and no mode switch reaches
        # the solver for a SAND group, and the panel draws none of them.
        "contact_gap",
    },
}

# A SAND group's grain radius is fixed when its objects are converted:
# convert_to_particle_mesh seeds the grains at a spacing derived from it and
# stamps it on the object, and that stamped value is what the solver reads as
# the grains' contact offset. The panel draws it disabled. It is reported as
# the radius the group is solved at, with "fixed": true, and refused as a
# write, since a written value would reach nothing.
_SAND_GRAIN_RADIUS = "sand_grain_radius"
_SAND_GRAIN_RADIUS_FIXED = (
    "The grain radius the group is solved at, also the grains' contact "
    "offset. It is fixed by convert_to_particle_mesh, which seeds the grains "
    "at a spacing derived from it, so convert the mesh again to change it"
)

# The switch between the absolute and the ratio contact pair, for the types
# whose panel draws it.
_CONTACT_MODE_SWITCH = "use_group_bounding_box_diagonal"


def _material_property(group, name: str):
    """The RNA property a material parameter is stored in."""
    prop = group.bl_rna.properties.get(name)
    if prop is None:
        raise MCPError(
            f"The parameter table lists '{name}' for a {group.object_type} "
            "group, but a dynamics group carries no property of that name. "
            "The table and the group's own properties disagree, which is a "
            "defect in the add-on rather than something the call can correct."
        )
    return prop


def _offered_enum_identifiers(prop) -> list[str]:
    """The identifiers an enum property offers as a choice.

    An item whose UI name is empty is not one of them. ui/object_group.py
    registers a withdrawn identifier that way, with an explicit item number
    so a `.blend` holding it still loads as the same identifier, and an empty
    name is what suppresses the item from the panel's picker.
    core/encoder/params.py refuses a group holding it when the scene is
    encoded, so it is not a model a caller can ask the solver to run.
    """
    from ..rna_bindings import offered_enum_identifiers

    return offered_enum_identifiers(prop)


_STUCK_SWITCH_NOTE = (
    "A SAND group is never offered this checkbox and the build refuses a "
    "group that carries it on. It is on, which the panel draws so it can be "
    "turned off; only false is accepted."
)


def _stuck_switches(group) -> set[str]:
    """The checkboxes a SAND group is never offered that it holds on, which
    its report lists and a write may turn off (never on)."""
    return {
        name for name in SAND_UNOFFERED_SWITCHES
        if unoffered_switch_stuck_on(group, name)
    }


def _material_property_report(group, name: str) -> dict:
    """One material parameter as an MCP caller sees it.

    The current value, the add-on default, the description and the limits
    all come from the property's own registration on the group, which is
    also what set_group_material_properties holds a write to, so a caller
    reads the same limits a later write is subject to.
    """
    from ..rna_bindings import property_report

    prop = _material_property(group, name)
    report = property_report(group, prop)
    if report is None:
        raise MCPError(
            f"Material parameter '{name}' is a {prop.type} property, which "
            "this tool has no reporting rule for. A material parameter is a "
            "number, a boolean or an enum."
        )
    # The sliders the encoder samples for this group, which is exactly what
    # set_group_material_keyframe keys.
    report["animatable"] = name in keyable_material_props(group)
    report["animated"] = _material_fcurve(group, name) is not None
    if name in LOCKABLE_MATERIAL_PROPS:
        report["locked"] = is_locked(group, name)
    return report


def _material_fcurve(group, name: str):
    """The F-curve keying material parameter *name* of *group*, or None.

    The curve lives on the scene the group belongs to, under the parameter's
    path from it, which is the path the encoder samples.
    """
    from ...core.utils import get_id_fcurves

    # Built from the slot, as the encoder reads it: Blender's path_from_id
    # searches every collection of the add-on's state for the group, so with
    # thousands of merge pairs it took 70 ms a call, and the report asks for it
    # once per parameter (get_group_material_properties took 3 s).
    slot = get_group_slot_index(group.id_data, group.uuid)
    if slot is None:
        raise MCPError(
            f"Group '{group.name}' holds no slot of its scene, so it has no "
            "F-curve path")
    path = f"zozo_contact_solver.object_group_{slot}.{name}"
    for fcurve in get_id_fcurves(group.id_data):
        if fcurve.data_path == path:
            return fcurve
    return None


def _property_image(prop, value: float) -> float:
    """*value* in the property's own number type, before its range applies.

    A float property is a C float, and so are the bounds it reports, so a
    Python double is rounded to single precision on the way in and it is
    that image the range applies to. Comparing the double instead would
    refuse a value written exactly at a bound: a minimum registered as 0.001
    is stored as the nearest float, 0.0010000000474974513, which the double
    0.001 sits below. A magnitude too large for a float has no image, and
    its double value lies outside the range of any float property, so the
    comparison refuses it on that.
    """
    if prop.type == "INT":
        return float(value)
    try:
        return struct.unpack("f", struct.pack("f", value))[0]
    except OverflowError:
        return float(value)


def _material_value_taken(prop, value):
    """What the property takes, in words, when *value* is of a kind it cannot
    take, else None. A bool is not a number here, as it is for every number
    argument, and the assignment itself would read True as 1.0 and a number
    as a switch; a refusal from the assignment would name Blender's own
    struct and attribute instead of the parameter."""
    if prop.type == "FLOAT":
        ok = isinstance(value, (int, float)) and not isinstance(value, bool)
        return None if ok else "a number"
    if prop.type == "INT":
        ok = (isinstance(value, int) and not isinstance(value, bool)) or (
            isinstance(value, float) and value.is_integer())
        return None if ok else "a whole number"
    if prop.type == "BOOLEAN":
        ok = isinstance(value, bool) or (
            isinstance(value, int) and value in (0, 1))
        return None if ok else "true or false"
    if prop.type in ("ENUM", "STRING"):
        return None if isinstance(value, str) else "a string"
    return None


def _check_material_value(group, name: str, value) -> None:
    """Refuse a value the property itself would not store as written.

    Blender clamps a number written past a property's own minimum or
    maximum and keeps the clamp, and it keeps an enum identifier its picker
    does not offer, so either write would leave the group holding something
    other than what was asked for while the call reported success. Both are
    refused here, naming the property, the value and what the property
    takes. A value of the wrong Python type is left to the assignment
    itself, which names the type it cannot take.
    """
    from ..rna_bindings import float32_decimal

    prop = _material_property(group, name)
    taken = _material_value_taken(prop, value)
    if taken is not None:
        raise MCPError(
            f"Property '{name}' on a {group.object_type} group takes {taken}, "
            f"got {value!r}. Nothing was written."
        )
    if prop.type in ("FLOAT", "INT") and isinstance(value, (int, float)):
        low = float(prop.hard_min)
        high = float(prop.hard_max)
        if not low <= _property_image(prop, value) <= high:
            if prop.type == "FLOAT":
                # The decimals the property was registered with, not the
                # doubles its C floats widen to (0.001, not 0.00100000004...).
                low, high = float32_decimal(low), float32_decimal(high)
            raise MCPError(
                f"Property '{name}' on a {group.object_type} group holds "
                f"{low} to {high}, and {value} is outside it. Blender stores "
                "the nearest limit for a write past one, so the group would "
                "not carry the value asked for. Pass a value within the "
                "range, which get_group_material_properties reports as min "
                "and max."
            )
    elif prop.type == "ENUM" and isinstance(value, str):
        options = _offered_enum_identifiers(prop)
        if value not in options:
            registered = any(
                item.identifier == value for item in prop.enum_items
            )
            because = (
                "The property still stores that identifier, so a `.blend` "
                "holding it keeps loading, but the transfer refuses a group "
                "holding it."
                if registered
                else "It is not an identifier the property carries."
            )
            raise MCPError(
                f"Property '{name}' on a {group.object_type} group accepts "
                f"{', '.join(options)}, and '{value}' is not one of them. "
                f"{because} get_group_material_properties reports the "
                "accepted identifiers as options."
            )


@group_handler
def get_group_material_properties(group_uuid: str):
    """Report every material parameter a group accepts, with its value.

    Which parameters a group carries is decided by its object_type, and the
    set reported here is exactly the set set_group_material_properties
    accepts for this group, so a name absent from this report is refused by
    that tool. A parameter another type carries is reachable only by
    retyping the group with set_group_type first.

    Each entry carries the current value, the add-on default, the
    description the panel shows for it (or, where the property carries none,
    the descriptions its own options carry), and the limits the property
    enforces: min and max for a number, the accepted identifiers for an enum.
    set_group_material_properties refuses a value outside those limits
    instead of storing a clamp of it, so a value within them is one that tool
    stores as written.

    An enum reports only the identifiers its picker offers. A group loaded
    from a `.blend` holding a withdrawn identifier reports it as the value,
    with "value_withdrawn": true and the identifier absent from "options";
    the transfer refuses the group while it holds one, so set the parameter
    to one of the offered identifiers before transferring.

    The values are the authored ones, not what the solver derives from them.
    Contact distances in particular are stored as an absolute pair
    (contact_gap, contact_offset) and a relative pair (contact_gap_rat,
    contact_offset_rat), and both pairs are reported whichever one
    use_group_bounding_box_diagonal currently selects. The relative pair is a
    fraction of each assigned object's OWN bounding-box diagonal, so in that
    mode the objects of one group are solved at different distances.
    contact_gap_limit_percent (every type but SAND) then caps the gap the
    selected pair gives: an element is solved at the smaller of that gap and
    this percentage of the room between its mesh neighbors, so the gap an
    element is solved at can be below the authored one.

    A number whose stored value is in a unit carries "unit" (for example
    "radians" for bend_plasticity_threshold, which the panel shows in
    degrees, or "percent"). A parameter a padlock can guard carries "locked",
    which set_group_material_locks writes; a locked parameter is refused by
    set_group_material_properties, as the panel disables its field, and the
    material presets and paste skip it. "animatable" says whether the
    parameter can be keyframed (set_group_material_keyframe), and "animated"
    whether it is: the solve then follows the keyframes, and
    set_group_material_properties refuses a static value for it. On a SAND
    group sand_grain_radius is reported with "fixed": true as the radius the
    group is solved at, which convert_to_particle_mesh fixed, and it is
    refused as a write.

    "notes" are the status lines the panel draws for the group, and
    "has_loose_edge_stitches" says whether a SHELL or SOLID group holds the
    loose edges stitch_stiffness acts on (null for other types).

    Per-object state (inclusion, locks, hinge, bending reference,
    tetrahedralizer) is reported by get_group_objects, and a parameter driven
    across the surface by a weight map is reported by list_material_maps.

    Args:
        group_uuid: UUID of the group to report.
    """
    group = get_active_group_by_uuid_helper(group_uuid)
    names = _MATERIAL_PROPERTIES_BY_TYPE.get(group.object_type)
    if names is None:
        raise MCPError(
            f"Group '{group.name}' has object_type '{group.object_type}', "
            "which carries no material parameters. The types that do are "
            f"{', '.join(sorted(_MATERIAL_PROPERTIES_BY_TYPE))}."
        )
    names = names | _stuck_switches(group)

    properties = {
        name: _material_property_report(group, name) for name in sorted(names)
    }
    for name in _stuck_switches(group):
        properties[name]["description"] = _STUCK_SWITCH_NOTE
    for spec in INTERSECTION_ALLOWANCES:
        if allowance_fixed_on(group, spec) and spec.enable_prop in properties:
            report = properties[spec.enable_prop]
            report["value"] = True
            report["default"] = True
            report["fixed"] = True
            report["description"] = f"{STATIC_SELF_ALWAYS_ALLOWED}."
    if _SAND_GRAIN_RADIUS in properties:
        from ...models.groups import sand_seeded_radius

        report = properties[_SAND_GRAIN_RADIUS]
        report["value"] = float(sand_seeded_radius(group))
        report["fixed"] = True
        report["description"] = _SAND_GRAIN_RADIUS_FIXED
    from ...ui.dynamics import status_notes
    from ...ui.dynamics.panels import group_has_stitch

    notes = [status_notes.note_dict(n) for n in status_notes.group_notes(group)]
    has_stitches = None
    if group.object_type in ("SHELL", "SOLID"):
        has_stitches = group_has_stitch(group)
    return {
        "notes": notes,
        "has_loose_edge_stitches": has_stitches,
        "group_uuid": group_uuid,
        "group_name": group.name,
        "group_type": group.object_type,
        "properties": properties,
        "property_count": len(properties),
    }


# The material fields the panel draws only while a checkbox of the group is on.
_FIELDS_BEHIND_SWITCH = {
    "enable_strain_limit": ("strain_limit_percent",),
    "enable_inflate": ("inflate_pressure",),
    "enable_plasticity": ("plasticity", "plasticity_threshold"),
    "enable_skin": ("skin_young_modulus", "skin_poisson_ratio"),
    "enable_bend_plasticity": ("bend_plasticity", "bend_plasticity_threshold"),
    "enable_soft_constraint": ("soft_constraint_stiffness",),
    "allow_rest_proximity": ("rest_proximity_distance",),
}


def refuse_unshown_material(group, props: dict, *, stored_ok: bool = False) -> None:
    """Refuse a material value the group panel does not offer.

    *props* are the values one call writes, so a switch it turns on opens the
    fields behind it in the same call. Whole-group operations (a preset, a
    paste, a profile) are not asked: they write a group's values whether or
    not each one is shown, as their buttons do.

    *stored_ok* lets a value the group already holds through, since writing
    it changes nothing: the report of get_group_material_properties lists
    the parameters the panel hides beside the ones it shows, and a client
    that writes the report back is not asking for a change.
    """
    from ..rna_bindings import stored_equal

    def resulting(name):
        return props[name] if name in props else getattr(group, name)

    def given(names):
        return [
            name for name in names
            if name in props
            and not (stored_ok and stored_equal(group, name, props[name]))
        ]

    switches = dict(_FIELDS_BEHIND_SWITCH)
    for spec in INTERSECTION_ALLOWANCES:
        if allowance_offered(group, spec) and not allowance_fixed_on(group, spec):
            switches[spec.enable_prop] = (spec.all_objects_prop,)
        elif given([spec.all_objects_prop]):
            _refuse_unshown(
                [spec.all_objects_prop],
                f"where {spec.label} is a checkbox",
                f"a {group.object_type} group draws none",
            )
    offered = _MATERIAL_PROPERTIES_BY_TYPE.get(group.object_type, set())
    # Under From Reference Geometry the reference owns the rest angle, and
    # the Bend Plasticity box is not drawn at all.
    if "enable_bend_plasticity" in offered:
        written = given((
            "enable_bend_plasticity", "bend_plasticity",
            "bend_plasticity_threshold",
        ))
        if written and resulting("bend_rest_angle_source") == "FROM_REFERENCE":
            _refuse_unshown(
                written,
                "while bend_rest_angle_source is not FROM_REFERENCE",
                "pass another bend_rest_angle_source, which the same call may",
            )
    for switch, fields in switches.items():
        written = given(fields)
        if written and not resulting(switch):
            _refuse_unshown(
                written,
                f"while {switch} is on",
                f"pass {switch} true, which the same call may",
            )
    # The contact box draws one pair of distances, picked by its switch.
    if _CONTACT_MODE_SWITCH in offered:
        relative = resulting(_CONTACT_MODE_SWITCH)
        written = given(
            ("contact_gap", "contact_offset") if relative
            else ("contact_gap_rat", "contact_offset_rat")
        )
        _refuse_unshown(
            written,
            f"while {_CONTACT_MODE_SWITCH} is {'off' if relative else 'on'}",
            "set_group_material_properties switches it when given these distances",
        )
    # Stitch Stiffness is greyed out on a group with nothing it would act on.
    if given(["stitch_stiffness"]):
        from ...ui.dynamics.panels import group_has_stitch

        if not group_has_stitch(group):
            _refuse_unshown(
                ["stitch_stiffness"],
                "on a group with loose-edge stitches, and this one has none",
                "give an included object of the group a loose edge first",
            )


@group_handler
def set_group_material_properties(group_uuid: str, properties: dict):
    """Set material properties for a dynamics group.

    A value the property itself cannot hold is refused, and nothing is
    written when one is: a number past the property's own minimum or
    maximum, or an enum identifier its picker does not offer. Blender stores
    the nearest limit for the first and keeps the second for the scene build
    to substitute for, so either would leave the group holding something
    other than what was asked for while this call reported success.
    get_group_material_properties reports the range and the accepted
    identifiers of every parameter this tool takes. An enum value is read as
    in every enum argument: the identifier, or its letters in another case
    or with spaces around them.

    A value the panel hides or greys out is refused, judged on the state the
    call results in, so its switch can go in the same call: for example
    strain_limit_percent while enable_strain_limit is off, contact_gap while
    the bounding-box-diagonal ratio is used (and the ratio fields while it
    is not), bend plasticity under FROM_REFERENCE, and stitch_stiffness on a
    group with no stitches.

    The value a parameter already holds is not a change, so the whole
    "properties" report of get_group_material_properties can be written back
    as it is: a hidden parameter and the idle contact pair are taken at the
    value they hold, and so are sand_grain_radius on a SAND group and
    allow_self_intersection on a STATIC group, which are fixed. With both
    contact pairs in one call, use_group_bounding_box_diagonal names the pair
    that is read, and the other has to hold what it holds. Only a parameter
    that is locked or keyframed (reported as "locked" and "animated") is
    refused, as a change; its own value is taken like any other.

    Args:
        group_uuid: UUID of target group
        properties: Dict of property_name -> value mappings

    Supported properties by group type:

    - SHELL: enable_strain_limit, strain_limit_percent, shell_density, shell_young_modulus, shell_poisson_ratio, shell_model, bend, bend_warp, bend_weft, shrink_x, shrink_y, deformation_damping, bending_damping, young_mod_density_normalized, friction, enable_inflate, inflate_pressure, stitch_stiffness, enable_plasticity, plasticity, plasticity_threshold, bend_rest_angle_source, enable_bend_plasticity, bend_plasticity, bend_plasticity_threshold
    - SOLID: solid_density, solid_young_modulus, solid_poisson_ratio, solid_model, shrink, deformation_damping, young_mod_density_normalized, friction, stitch_stiffness, enable_plasticity, plasticity, plasticity_threshold, enable_skin, skin_young_modulus, skin_poisson_ratio
    - ROD: rod_density, rod_young_modulus, rod_model, deformation_damping, bending_damping, young_mod_density_normalized, friction, bend, length_factor, enable_strain_limit, strain_limit_percent, bend_rest_angle_source, enable_bend_plasticity, bend_plasticity, bend_plasticity_threshold
    - PDRD: pdrd_density, pdrd_restitution, friction (the hinge joint is per-object; use the set_pdrd_hinge tool)
    - SAND: sand_particle_mass, sand_friction (faceless granular body of loose grain-center vertices). Its grain radius is fixed by convert_to_particle_mesh and refused here; it is also the grains' contact offset, so a SAND group takes contact_gap and no other contact distance
    - STATIC: friction, enable_soft_constraint, soft_constraint_stiffness (a collider tracks its animation exactly unless soft constraints are on, which holds it with springs of that stiffness so contact can push it off its path)

    bend_rest_angle_source (Shell and Rod) is FLAT (a shell hinge rests flat,
    a rod joint straight), FROM_GEOMETRY (the starting pose) or
    FROM_REFERENCE. Under FROM_REFERENCE every object of the group reads its
    own reference, set with set_bend_reference, set_bend_reference_shape_key
    or set_bend_reference_shape_key_mix, and the scene build refuses an
    object that has none; Bend Plasticity does not apply there.
    enable_plasticity / plasticity / plasticity_threshold (Solid and Shell)
    let the rest shape creep toward the current one, and
    enable_bend_plasticity / bend_plasticity / bend_plasticity_threshold
    (Shell and Rod) do the same for the bending rest angle.

    force_field_weight (every type but STATIC) scales the scene's force fields
    and force-field script on the group's objects: 1.0 as authored, 0.0 leaves
    the group unaffected.

    Rayleigh damping (deformation_damping on Solid/Shell/Rod, bending_damping on
    Shell/Rod only) and young_mod_density_normalized (interpret Young's modulus
    as true pascals when False) are per-group. Solid has no bending term, so
    bending_damping is rejected for Solid. PDRD groups carry only density,
    restitution, friction, contact, intersection and force field settings.

    length_factor (Rod only) multiplies every rod edge's rest length, so below
    1.0 it tensions a pinned rod and above 1.0 it slackens it; mass is taken
    from the drawn length and does not move with it. Rod bending stiffness is
    normalized against that same rest length and varies as its inverse square,
    so halving length_factor also makes the rod about four times stiffer in
    bending.

    Intersection allowances (accepted on every group type: SOLID, SHELL, ROD,
    PDRD, SAND, STATIC, except allow_existing_intersection, which SAND does
    not accept). A SAND group that carries allow_existing_intersection or
    allow_rest_proximity on, from before it was switched to SAND or from a
    paste or an older file, lists it in get_group_material_properties and
    accepts false for it, which the build asks for; never true. Each reaches every object assigned to the group while
    its allow_self_intersection_all_objects /
    allow_inter_object_intersection_all_objects /
    allow_inter_group_intersection_all_objects /
    allow_existing_intersection_all_objects switch is on, and all four
    switches default on; set_intersection_allowance_objects narrows one to
    named objects and turns its switch off. Self versus inter-object is decided
    per Blender object, not per group, whichever way the allowance is narrowed:

    - allow_self_intersection: one object may pass through itself. Its
      elements get no contact force with each other, no CCD filter in the line
      search, and no intersection report. An overlap between two objects
      assigned to the same group is an inter-object pair, which this key does
      not cover.
    - allow_inter_object_intersection: the same for two different objects,
      including two objects of this group and a static collider mesh, but not
      the invisible walls and spheres. Either side is enough, so setting it on
      a garment also lets it pass through the body it is fitted to.
    - allow_inter_group_intersection: the same for two objects assigned to
      DIFFERENT groups, including a static collider (a group holds one type,
      so a collider never shares a group with a dynamic object), but not the
      invisible walls and spheres. Two objects of this same group still
      collide with each other, which is what separates it from
      allow_inter_object_intersection. Either side is enough.
    - allow_existing_intersection: names no pair by identity. The pairs this
      object STARTS the simulation intersecting with, or closer than their
      contact offsets, are found once by the scene-build check and exempted
      from contact for the whole run, together with the elements sharing a
      vertex with them; every other pair keeps full contact, and a new
      intersection still stops the run. Without it such a start is refused
      at build. It covers self, inter-object and static collider pairs, but
      not the invisible walls and spheres, and either side is enough. It does
      not untangle anything.
    - allow_rest_proximity and rest_proximity_distance (not SAND): the
      checkbox (default off) and the DISTANCE it applies while on, in Blender
      units (scaled by World Scaling, default 0.001), one value for the whole
      group. Pairs of elements that share no vertex and START closer than the
      distance are exempted from contact for the whole run, exactly as
      allow_existing_intersection exempts a tangled pair; every other pair
      keeps full contact. Between two objects with different distances the
      mean of the two is used, so one side alone covers a pair within half its
      distance. For dense fiber networks (a felt) whose fibers start nearly
      touching. A STATIC collider that is only a collision mesh counts as 0.0
      whatever its own group sets, so set it on the dynamic side.

    On a STATIC group allow_self_intersection is fixed on and refused as a
    write: no pair between two static elements is ever checked or contacted,
    so a static object's self-intersections, and its intersections with other
    static objects, are always allowed. The other three keys reach the solver
    for pairs with dynamic objects whenever the collider is
    part of the solved scene, which covers an animated collider, a
    soft-constrained one, and one named as a cross-stitch endpoint: each of
    those decodes to a pin shell whose vertices carry the policy. A collider
    that is none of them stays a contact-only collision mesh, its vertices
    carry no object id and an empty policy, and a pair involving it is
    tolerated only when the opposing dynamic side opts in.

    Contact properties (mutually exclusive modes):

    - Absolute mode: contact_gap, contact_offset (sets use_group_bounding_box_diagonal=False).
      One distance for every object of the group.
    - Relative mode: contact_gap_rat, contact_offset_rat (sets use_group_bounding_box_diagonal=True).
      Each is a fraction of an assigned object's OWN bounding-box diagonal, so
      every object of the group gets a distance in proportion to its own size.
      The box is the object's and never the one around the group, whatever
      the flag's name says: how far apart the objects of a group were placed
      does not enter.
    - A ROD group takes absolute mode only, and carries no switch: the box
      around a strand says nothing about how thick it is.
    - A use_group_bounding_box_diagonal passed beside the distances must be
      the mode that reads them; the other value is refused.

    A parameter whose padlock is on (set_group_material_locks), and one that
    carries keyframes (set_group_material_keyframe), is refused by name when
    the call would change it, and nothing from the call is written;
    get_group_material_properties reports
    both as "locked" and "animated".

    contact_gap_limit_percent (every type but SAND; 1 to 50, default 25)
    belongs to neither mode and combines with both. It caps each element's
    contact gap at that percentage of the room its own mesh leaves between
    neighbors: the smallest altitude among a triangle and the triangles
    sharing a vertex with it, or the shortest among a rod segment and the
    segments sharing a vertex with it, less twice the contact offset. A gap
    wider than that room starts the solve with mesh neighbors pressing on
    each other, which swells the mesh and stiffens it against bending, so the
    cap is what lets one gap serve a fine mesh and a coarse one. A STATIC
    collider and a PDRD body press no neighbors of their own, and there the
    cap keeps a gap taken from a large bounding box at the scale of the mesh.
    A SAND group has no mesh and takes no cap.

    Returns:
        Dict with success message and properties set
    """

    from ..rna_bindings import stored_equal

    def validate_contact_properties(props: dict):
        """Validate contact property combinations and resolve conflicts."""
        absolute_props = {"contact_gap", "contact_offset"}
        relative_props = {"contact_gap_rat", "contact_offset_rat"}

        has_absolute = any(prop in props for prop in absolute_props)
        has_relative = any(prop in props for prop in relative_props)

        # Both pairs come in one call when a client writes the report back,
        # which lists both. The switch then says which pair is the one asked
        # for, and the other has to hold what it holds already.
        offered_switch = _CONTACT_MODE_SWITCH in _MATERIAL_PROPERTIES_BY_TYPE.get(
            group.object_type, set())
        if has_absolute and has_relative and offered_switch and _CONTACT_MODE_SWITCH in props:
            idle = absolute_props if props[_CONTACT_MODE_SWITCH] else relative_props
            moved = sorted(
                n for n in idle
                if n in props and not stored_equal(group, n, props[n]))
            if not moved:
                for name in idle:
                    props.pop(name, None)
                has_absolute = any(prop in props for prop in absolute_props)
                has_relative = any(prop in props for prop in relative_props)

        if has_absolute and has_relative:
            raise ValidationError(
                "Cannot set both absolute (contact_gap/contact_offset) and "
                + "relative (contact_gap_rat/contact_offset_rat) properties simultaneously. "
                + "Use separate calls to switch contact modes."
            )

        # Auto-set the mode flag based on which properties are provided, on
        # a type that has the switch. A ROD and a SAND group author absolute
        # distances only and carry no switch, so the ratio pair is refused
        # for them below by name rather than turning a switch nobody sees.
        offered = _MATERIAL_PROPERTIES_BY_TYPE.get(group.object_type, set())
        if _CONTACT_MODE_SWITCH not in offered:
            return
        if not (has_absolute or has_relative):
            return
        # A switch the call states has to be the one its distances are read
        # under: overriding it would report success for the other mode.
        if _CONTACT_MODE_SWITCH in props and bool(props[_CONTACT_MODE_SWITCH]) != has_relative:
            raise ValidationError(
                f"{_CONTACT_MODE_SWITCH} {bool(props[_CONTACT_MODE_SWITCH])} does "
                "not read "
                + ("contact_gap/contact_offset" if has_absolute
                   else "contact_gap_rat/contact_offset_rat")
                + ": pass the pair that mode reads, or leave the switch out. "
                "Nothing was written."
            )
        props[_CONTACT_MODE_SWITCH] = has_relative

    def validate_properties_for_group_type(props: dict, object_type: str):
        """Validate that properties are appropriate for the group type."""
        valid_props = (
            _MATERIAL_PROPERTIES_BY_TYPE.get(object_type, set())
            | _stuck_switches(group)
        )
        # A parameter reported "fixed" is refused as a change; its own value,
        # as the report gives it, is not one.
        if object_type == "STATIC" and props.get(SELF_ALLOWANCE.enable_prop) is True:
            del props[SELF_ALLOWANCE.enable_prop]
        if object_type == "SAND" and _SAND_GRAIN_RADIUS in props:
            from ...core.float_text import decimal_floats
            from ...models.groups import sand_seeded_radius

            # The report states the radius as the decimal it was written
            # with (0.02), and a group nothing was converted in holds it
            # as the C float it widens to (0.019999999552965164): both
            # are the value the group is solved at.
            seeded = float(sand_seeded_radius(group))
            if props[_SAND_GRAIN_RADIUS] in (seeded, decimal_floats(seeded)):
                del props[_SAND_GRAIN_RADIUS]
        if object_type == "STATIC" and SELF_ALLOWANCE.enable_prop in props:
            raise ValidationError(
                f"{SELF_ALLOWANCE.enable_prop} cannot be set on a STATIC "
                f"group: {STATIC_SELF_ALWAYS_ALLOWED}."
            )
        if object_type == "SAND" and _SAND_GRAIN_RADIUS in props:
            raise ValidationError(
                f"{_SAND_GRAIN_RADIUS} cannot be set on a SAND group. "
                f"{_SAND_GRAIN_RADIUS_FIXED}."
            )
        turned_on = sorted(
            name for name in _stuck_switches(group) if props.get(name)
        )
        if turned_on:
            raise ValidationError(
                f"{', '.join(turned_on)} cannot be turned on for a "
                f"{object_type} group: {_STUCK_SWITCH_NOTE} Nothing was written."
            )
        invalid_props = set(props.keys()) - valid_props

        if invalid_props:
            raise ValidationError(
                f"Invalid properties for {object_type} group: {invalid_props}. "
                + f"Valid properties: {sorted(valid_props)}"
            )

    # Get and validate group
    group = get_active_group_by_uuid_helper(group_uuid)

    if not properties:
        raise ValidationError("Properties dictionary cannot be empty")

    # Create working copy for atomic updates
    props_to_set = properties.copy()

    # Validate contact property combinations
    validate_contact_properties(props_to_set)

    # Validate properties against group type
    validate_properties_for_group_type(props_to_set, group.object_type)

    # Validate that all properties exist on the ObjectGroup class
    invalid_attrs = []
    for prop_name in props_to_set:
        if not hasattr(group, prop_name):
            invalid_attrs.append(prop_name)

    if invalid_attrs:
        raise ValidationError(f"Invalid property names: {invalid_attrs}")

    # An enum value is read by the one rule of every enum argument: the
    # identifier, or its letters in another case or with spaces around them.
    from ..rna_bindings import canonical_property_value

    for prop_name, value in props_to_set.items():
        prop = _material_property(group, prop_name)
        value = canonical_property_value(prop, value)
        # JSON does not tell 3.0 from 3, so a whole number sent as a float is
        # that integer, as it is for every integer argument of every tool.
        if prop.type == "INT" and type(value) is float and value.is_integer():
            value = int(value)
        props_to_set[prop_name] = value

    # Refuse every value the properties would not store as written before
    # writing any of them, so a refused call leaves the group as it was.
    for prop_name, value in props_to_set.items():
        _check_material_value(group, prop_name, value)

    # A locked parameter's field is disabled in the panel, and a keyed one
    # takes its value from its keyframes, which overwrite a static value at
    # the next frame and are what the solve samples. Either write would be
    # reported as done and reach nothing, so both are refused by name.
    # The value the parameter holds is no change to it, so a report written
    # back whole is not refused for the padlock or the keyframes it names.
    locked = sorted(
        name for name, value in props_to_set.items()
        if is_locked(group, name) and not stored_equal(group, name, value)
    )
    if locked:
        raise ValidationError(
            f"Locked on group {group_uuid}: {', '.join(locked)}. The padlock "
            "guards the value, as the panel's disabled field does; unlock it "
            "with set_group_material_locks first."
        )
    keyed = sorted(
        name for name, value in props_to_set.items()
        if not stored_equal(group, name, value)
        and _material_fcurve(group, name) is not None
    )
    if keyed:
        raise ValidationError(
            f"Keyframed on group {group_uuid}: {', '.join(keyed)}. The solve "
            "follows the keyframes, which replace a static value at the next "
            "frame; change them with set_group_material_keyframe and "
            "remove_group_material_keyframe instead."
        )
    # The switch the contact distances turn on their own is in props_to_set,
    # and a name the caller never gave is not one to refuse.
    refuse_unshown_material(group, props_to_set, stored_ok=True)

    # Apply properties atomically. A value of a type its property cannot
    # take is refused by the assignment itself, after the parameters named
    # before it have landed, so those are put back before the refusal is
    # raised. Every material parameter is a scalar with no update callback,
    # so the value read before the write restores it exactly.
    from ..rna_bindings import float32_decimal

    previous = {name: getattr(group, name) for name in props_to_set}
    updated_props = []
    written = []
    for prop_name, value in props_to_set.items():
        try:
            setattr(group, prop_name, value)
        except Exception as e:
            for name in reversed(written):
                setattr(group, name, previous[name])
            raise ValidationError(
                f"Failed to set property '{prop_name}' to '{value}': {str(e)}"
            ) from e
        written.append(prop_name)
        # Report what the group now holds, read back from the property,
        # so the report is the stored value and not the requested one.
        # A float is shown as the decimal it was written with (0.3, not the
        # 0.30000001192092896 its C float widens to).
        shown = (float32_decimal if _material_property(group, prop_name).type
                 == "FLOAT" else (lambda v: v))
        updated_props.append(
            f"{prop_name}: {shown(previous[prop_name])} -> "
            f"{shown(getattr(group, prop_name))}"
        )

    return {
        "message": f"Updated {len(updated_props)} properties for group {group_uuid}",
        "group_uuid": group_uuid,
        "group_type": group.object_type,
        "properties_set": list(props_to_set.keys()),
        "updates": updated_props,
    }


# ---------------------------------------------------------------------------
# Material parameter locks and keyframes
# ---------------------------------------------------------------------------


@group_handler
def set_group_material_locks(group_uuid: str, locks: dict):
    """Lock or unlock material parameters of a group, as the panel's padlocks do.

    A lock guards a parameter's value against being changed: the panel
    disables a locked field, set_group_material_properties refuses it, and
    the tools that overwrite a whole group at once, apply_material_preset,
    paste_material_parameters and load_profile (MATERIAL), leave it as it is
    and name it under 'kept_locked'. A lock does not stop keyframes the
    parameter already carries, and a locked parameter can still be keyframed
    at its current value. get_group_material_properties reports each lockable parameter's
    lock as "locked".

    Only parameters the group's type carries and that have a padlock are
    accepted, and a call naming any other is refused with nothing written.

    Args:
        group_uuid: UUID of the group.
        locks: Dict of parameter name -> true to lock it, false to unlock it.
    """
    group = get_active_group_by_uuid_helper(group_uuid)
    if not locks:
        raise ValidationError("locks cannot be empty")
    offered = _MATERIAL_PROPERTIES_BY_TYPE.get(group.object_type, set())
    lockable = sorted(
        name for name in offered
        if name in LOCKABLE_MATERIAL_PROPS
        and group.bl_rna.properties.get(lock_name(name)) is not None
    )
    unknown = sorted(name for name in locks if name not in lockable)
    if unknown:
        raise ValidationError(
            f"No padlock on {', '.join(unknown)} for a {group.object_type} "
            f"group. The parameters it can lock are: {', '.join(lockable)}."
        )
    wrong_type = sorted(
        name for name, value in locks.items() if not isinstance(value, bool)
    )
    if wrong_type:
        raise ValidationError(
            f"A lock is true or false; got {', '.join(repr(locks[n]) for n in wrong_type)} "
            f"for {', '.join(wrong_type)}."
        )
    for name, value in locks.items():
        setattr(group, lock_name(name), value)
    return {
        "message": f"Updated {len(locks)} locks on group {group_uuid}",
        "group_uuid": group_uuid,
        "locks": {name: is_locked(group, name) for name in sorted(locks)},
        "locked": sorted(name for name in lockable if is_locked(group, name)),
    }
