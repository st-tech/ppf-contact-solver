# File: previews.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""The viewport preview toggles of the Dynamics and Scene panels.

The eye icons and Show checkboxes for velocity, locks, pins, operations and invisible colliders.
They change only what the viewport draws, and so what capture_viewport_image shows.
"""

from typing import Optional

import bpy  # pyright: ignore

from ...models.groups import get_addon_data, iterate_active_object_groups
from ..decorators import (
    MCPError,
    ValidationError,
    integer_argument,
    mcp_handler,
)
from .group import _find_pin, get_active_group_by_uuid_helper, resolve_assigned_with_index

# The group types whose panel draws each group-wide toggle.
_VELOCITY_TYPES = ("SOLID", "SHELL", "ROD", "PDRD")
_LOCK_TYPES = ("SOLID", "SHELL", "ROD", "PDRD", "SAND")


def _op_center_toggle(op) -> Optional[str]:
    """The Show Vertex or Show Max Towards property the panel draws beside
    this pin operation, or None when it draws neither."""
    kind = {"SPIN": "spin", "SCALE": "scale"}.get(op.op_type)
    if kind is None:
        return None
    mode = getattr(op, f"{kind}_center_mode")
    if mode == "VERTEX":
        return f"show_vertex_{kind}"
    if mode == "MAX_TOWARDS":
        return f"show_max_towards_{kind}"
    return None


def _group_report(group) -> dict:
    report = {"group_uuid": group.uuid, "name": group.name}
    if group.object_type in _VELOCITY_TYPES:
        report["velocity"] = bool(group.preview_velocity)
    if group.object_type in _LOCK_TYPES:
        report["lock_translation"] = bool(group.preview_lock_translation)
    if group.object_type == "PDRD":
        report["pdrd_hinge"] = bool(group.pdrd_hinge_visualize)
    if group.object_type == "STATIC":
        from ...core.uuid_registry import resolve_assigned

        static_ops = []
        for assigned in group.assigned_objects:
            obj = resolve_assigned(assigned)
            for index, op in enumerate(assigned.static_ops):
                static_ops.append({
                    "object_name": obj.name if obj else assigned.name,
                    "static_op_index": index,
                    "op_type": op.op_type,
                    "show": bool(op.show_overlay),
                })
        report["static_ops"] = static_ops
        return report
    report["pin_size"] = float(group.pin_overlay_size)
    pins = []
    for item in group.pin_vertex_groups:
        operations = []
        for index, op in enumerate(item.operations):
            # The captured or keyframed motion's row has no eye.
            if op.op_type == "EMBEDDED_MOVE":
                continue
            entry = {
                "operation_index": index,
                "op_type": op.op_type,
                "show": bool(op.show_overlay),
            }
            center = _op_center_toggle(op)
            if center is not None:
                entry["show_center"] = bool(getattr(op, center))
            operations.append(entry)
        pins.append({
            "vertex_group_identifier": _pin_identifier(item),
            "show": bool(item.show_overlay),
            "operations": operations,
        })
    report["pins"] = pins
    return report


def _pin_identifier(item) -> str:
    from ...core.uuid_registry import get_object_by_uuid
    from ...models.groups import decode_vertex_group_identifier, pin_identifier

    obj_name, vg_name = decode_vertex_group_identifier(item.name)
    obj = get_object_by_uuid(item.object_uuid) if item.object_uuid else None
    return pin_identifier(obj.name if obj else obj_name, vg_name)


# [node] none: a query; it changes nothing, so a step of it would do nothing
# [feature] tool:get_viewport_previews
@mcp_handler
def get_viewport_previews():
    """Report the viewport preview toggles of active groups and invisible colliders.

    Each group lists the toggles its panel draws:

    - `velocity`: the Velocity Overwrite eye.
    - `lock_translation`: the lock box eye.
    - `pdrd_hinge`: Visualize (PDRD).
    - `pin_size`, and each pin's eye with those of its operations.
    - `show_center`: Show Vertex or Show Max Towards of a spin or scale.
    - `static_ops`: a Static group's eyes.

    `colliders` lists each invisible collider's eye.
    `fluid_grid` tells whether Show Grid is on and which fluid simulator is picked in the panel's list, the one it draws.
    set_viewport_preview writes these; get_visualization_settings has the master switches.
    """
    scene = bpy.context.scene
    state = get_addon_data(scene).state
    from ...models.fluid_sims import active_sim

    picked = active_sim(state)
    return {
        "fluid_grid": {"show": bool(state.fluid_grid_show),
                       "fluid_sim": None if picked is None else picked.name},
        "groups": [_group_report(g) for g in iterate_active_object_groups(scene)],
        "colliders": [
            {"collider_index": index, "name": item.name, "show": bool(item.show_preview)}
            for index, item in enumerate(state.invisible_colliders)
        ],
    }


def _entry(collection, index: int, label: str):
    index = integer_argument(label, index)
    if not 0 <= index < len(collection):
        raise ValidationError(
            f"{label} {index} is out of range (there are {len(collection)})"
        )
    return collection[index]


# [feature] tool:set_viewport_preview
@mcp_handler
def set_viewport_preview(
    group_uuid: Optional[str] = None,
    velocity: Optional[bool] = None,
    lock_translation: Optional[bool] = None,
    pdrd_hinge: Optional[bool] = None,
    pin_size: Optional[float] = None,
    vertex_group_identifier: Optional[str] = None,
    operation_index: Optional[int] = None,
    object_name: Optional[str] = None,
    static_op_index: Optional[int] = None,
    collider_index: Optional[int] = None,
    fluid_sim: Optional[str] = None,
    show: Optional[bool] = None,
    show_center: Optional[bool] = None,
):
    """Set viewport preview toggles (eye icons and Show checkboxes).

    None reaches the solver.
    Address one thing per call:

    - A group: `group_uuid`, with `velocity`, `lock_translation`, `pdrd_hinge`, `pin_size`.
    - A pin: add `vertex_group_identifier`, with `show`.
    - A pin operation: add `operation_index`, with `show` and `show_center`.
    - A Static group's operation: `group_uuid`, `object_name` and `static_op_index`, with `show`.
    - An invisible collider: `collider_index`, with `show`.
    - A fluid simulator: `fluid_sim`, with `show`. Picks it in the Fluid Simulator panel's list and sets Show Grid, which draws the picked one.

    Only passed toggles are written.
    get_viewport_previews reports what there is.

    Args:
        group_uuid: UUID of the group.
        velocity: Show the Velocity Overwrite arrows at their keyframe.
        lock_translation: Show the translation and rotation lock glyphs.
        pdrd_hinge: Show the hinge axle of a PDRD group.
        pin_size: Size of the group's pin overlay circles.
        vertex_group_identifier: Pin id 'object::vertex_group', as list_pins reports it ('[object][vertex_group]' when a name holds '::').
        operation_index: Operation of that pin, as list_pin_operations numbers.
        object_name: Object of a Static group.
        static_op_index: Operation of that object, as list_static_ops numbers.
        collider_index: Invisible collider, as list_invisible_colliders numbers.
        fluid_sim: Name of a fluid simulator, as list_fluid_sims gives it.
        show: The eye icon of a pin, operation, static operation or collider. For a fluid simulator, its Show Grid switch.
        show_center: Show Vertex or Show Max Towards of a spin or scale.
    """
    group_wide = {
        "velocity": velocity,
        "lock_translation": lock_translation,
        "pdrd_hinge": pdrd_hinge,
        "pin_size": pin_size,
    }
    group_wide = {k: v for k, v in group_wide.items() if v is not None}
    element = {"show": show, "show_center": show_center}
    element = {k: v for k, v in element.items() if v is not None}
    if not group_wide and not element:
        raise MCPError("Nothing to set: pass at least one toggle")

    addressed = {
        "group_uuid": group_uuid,
        "vertex_group_identifier": vertex_group_identifier,
        "operation_index": operation_index,
        "object_name": object_name,
        "static_op_index": static_op_index,
        "collider_index": collider_index,
        "fluid_sim": fluid_sim,
    }
    given = frozenset(k for k, v in addressed.items() if v is not None)
    # Each address, and the toggles drawn there.
    targets = {
        frozenset({"collider_index"}): {"show"},
        frozenset({"fluid_sim"}): {"show"},
        frozenset({"group_uuid"}): {"velocity", "lock_translation", "pdrd_hinge", "pin_size"},
        frozenset({"group_uuid", "vertex_group_identifier"}): {"show"},
        frozenset({"group_uuid", "vertex_group_identifier", "operation_index"}):
            {"show", "show_center"},
        frozenset({"group_uuid", "object_name", "static_op_index"}): {"show"},
    }
    if given not in targets:
        raise ValidationError(
            f"{sorted(given)} addresses nothing: see the description for the "
            "addresses a call may take"
        )
    stray = sorted((set(group_wide) | set(element)) - targets[given])
    if stray:
        raise ValidationError(
            f"{stray} cannot be set at {sorted(given)}, which takes "
            f"{sorted(targets[given])}"
        )

    # (owner, property, value), all resolved before the first write.
    writes = []
    if fluid_sim is not None:
        state = get_addon_data(bpy.context.scene).state
        names = [sim.name for sim in state.fluid_sims]
        if fluid_sim not in names:
            raise MCPError(f"There is no fluid simulator '{fluid_sim}'. The scene has: "
                           f"{', '.join(map(repr, names)) or 'none'}.")
        writes.append((state, "fluid_sims_index", names.index(fluid_sim)))
        writes.append((state, "fluid_grid_show", show))
    elif collider_index is not None:
        state = get_addon_data(bpy.context.scene).state
        item = _entry(state.invisible_colliders, collider_index, "collider_index")
        writes.append((item, "show_preview", show))
    else:
        group = get_active_group_by_uuid_helper(group_uuid)
        kind = group.object_type
        if vertex_group_identifier is not None:
            if kind == "STATIC":
                raise ValidationError("A Static group has no pins")
            pin = _find_pin(group, group_uuid, vertex_group_identifier)[1]
            if operation_index is None:
                writes.append((pin, "show_overlay", show))
            else:
                op = _entry(pin.operations, operation_index, "operation_index")
                if op.op_type == "EMBEDDED_MOVE":
                    raise ValidationError("The captured motion's row has no preview")
                if show is not None:
                    writes.append((op, "show_overlay", show))
                if show_center is not None:
                    center = _op_center_toggle(op)
                    if center is None:
                        raise ValidationError(
                            "show_center is drawn only for a SPIN or SCALE whose "
                            "center mode is VERTEX or MAX_TOWARDS"
                        )
                    writes.append((op, center, show_center))
        elif object_name is not None:
            if kind != "STATIC":
                raise ValidationError("Only a Static group has static operations")
            assigned = resolve_assigned_with_index(group_uuid, object_name)[1]
            op = _entry(assigned.static_ops, static_op_index, "static_op_index")
            writes.append((op, "show_overlay", show))
        else:
            drawn = {
                "velocity": ("preview_velocity", kind in _VELOCITY_TYPES),
                "lock_translation": ("preview_lock_translation", kind in _LOCK_TYPES),
                "pdrd_hinge": ("pdrd_hinge_visualize", kind == "PDRD"),
                "pin_size": ("pin_overlay_size", kind != "STATIC"),
            }
            for name, value in group_wide.items():
                prop, offered = drawn[name]
                if not offered:
                    raise ValidationError(f"A {kind} group's panel has no {name} toggle")
                writes.append((group, prop, value))

    if not writes:
        raise MCPError(f"Nothing to set at {sorted(given)}: pass show")
    for owner, prop, value in writes:
        # The property's own update redraws the overlays, as a click does.
        setattr(owner, prop, value)
    return {
        "message": "Viewport preview updated",
        "set": {prop: getattr(owner, prop) for owner, prop, _ in writes},
    }
