# License: GPL-3.0-or-later
"""Dynamic scene parameter and invisible-collider keyframe handlers."""

from typing import Literal, Optional

import bpy  # pyright: ignore

from ...core.encoder.scene_anim import unused_list_entry_reason
from ...core.mutation import wall_normal_refusal
from ...models.collection_utils import collider_keyframe_states, index_range, safe_update_index, sort_keyframes_by_frame
from ...models.groups import get_addon_data
from ..decorators import MCPError, ValidationError, mcp_handler, refuse_unreadable_name
from ._helpers import holds, refuse_unshown as _refuse_unshown


_DYN_PARAM_TYPES = {
    "GRAVITY",
    "WIND",
    "AIR_DENSITY",
    "AIR_FRICTION",
    "VERTEX_AIR_DAMP",
}

# The same five as a type hint, so the keyframe tools' schemas offer them as
# add_dynamic_param's does.
DynParamType = Literal[
    "GRAVITY", "WIND", "AIR_DENSITY", "AIR_FRICTION", "VERTEX_AIR_DAMP"
]


from ._helpers import check_vec3_validation as _check_vec3


def _find_dyn_param(state, param_type: str):
    for i, item in enumerate(state.dyn_params):
        if item.param_type == param_type:
            return i, item
    return -1, None


def _require_used(state, param_type: str) -> None:
    """Refuse an entry the solve would not read."""
    reason = unused_list_entry_reason(bpy.context.scene, state, param_type)
    if reason is not None:
        raise MCPError(reason)


# ---------------------------------------------------------------------------
# Dynamic parameter entries
# ---------------------------------------------------------------------------


# [feature] tool:add_dynamic_param
@mcp_handler
def add_dynamic_param(param_type: str):
    """Add a dynamic (time-varying) scene parameter.

    Creates a keyframe at frame 1 from the current static scene value. This list is separate from the timeline, which set_scene_keyframe keys. Opening a saved file turns the list into timeline keyframes. Refused for a setting with timeline keyframes, and for GRAVITY under Take Gravity from Scene.

    Args:
        param_type: One of GRAVITY, WIND, AIR_DENSITY, AIR_FRICTION, VERTEX_AIR_DAMP.
    """
    if param_type not in _DYN_PARAM_TYPES:
        raise ValidationError(
            f"Invalid param_type '{param_type}'. Must be one of {sorted(_DYN_PARAM_TYPES)}"
        )
    state = get_addon_data(bpy.context.scene).state
    for item in state.dyn_params:
        if item.param_type == param_type:
            raise MCPError(f"{param_type} already added")
    _require_used(state, param_type)

    item = state.dyn_params.add()
    item.param_type = param_type
    kf = item.keyframes.add()
    kf.frame = 1
    # Seed the initial keyframe from the static state value so the LLM
    # doesn't silently zero-out the parameter on first add.
    if param_type == "GRAVITY":
        kf.gravity_value = tuple(state.gravity_3d)
    elif param_type == "WIND":
        kf.wind_direction_value = tuple(state.wind_direction)
        kf.wind_strength_value = state.wind_strength
    elif param_type == "AIR_DENSITY":
        kf.scalar_value = state.air_density
    elif param_type == "AIR_FRICTION":
        kf.scalar_value = state.air_friction
    elif param_type == "VERTEX_AIR_DAMP":
        kf.scalar_value = state.vertex_air_damp

    state.dyn_params_index = len(state.dyn_params) - 1
    return {
        "message": f"Added dynamic param {param_type}",
        "param_type": param_type,
        "index": state.dyn_params_index,
        "keyframe_count": len(item.keyframes),
    }


# [feature] tool:remove_dynamic_param
@mcp_handler
def remove_dynamic_param(param_type: str):
    """Remove a dynamic scene parameter entry.

    Args:
        param_type: One of GRAVITY, WIND, AIR_DENSITY, AIR_FRICTION, VERTEX_AIR_DAMP.
    """
    state = get_addon_data(bpy.context.scene).state
    idx, _ = _find_dyn_param(state, param_type)
    if idx < 0:
        raise MCPError(f"Dynamic param {param_type} not found")
    state.dyn_params.remove(idx)
    state.dyn_params_index = safe_update_index(idx, len(state.dyn_params))
    from ...models.groups import invalidate_overlays
    invalidate_overlays()
    return {
        "message": f"Removed dynamic param {param_type}",
        "param_type": param_type,
    }


# [feature] tool:list_dynamic_params
@mcp_handler
def list_dynamic_params():
    """List all dynamic scene parameters and their keyframes.

    `unused_reason` says why the solve ignores an entry: the setting has its own keyframes (list_scene_keyframes), or Take Gravity from Scene is on.

    Keyframe values are what the solve uses. The first ("initial": true) is the scene setting at the starting frame, whatever its frame number. One with use_hold repeats the previous value.
    """
    state = get_addon_data(bpy.context.scene).state
    out = []
    for item in state.dyn_params:
        keyframes = []
        held = {}
        for i, kf in enumerate(item.keyframes):
            if i == 0:
                # The panel edits this one through the scene settings.
                if item.param_type == "GRAVITY":
                    held = {"gravity": list(state.gravity_3d)}
                elif item.param_type == "WIND":
                    held = {"wind_direction": list(state.wind_direction),
                            "wind_strength": state.wind_strength}
                else:
                    held = {"value": getattr(state, item.param_type.lower())}
            elif not kf.use_hold:
                if item.param_type == "GRAVITY":
                    held = {"gravity": list(kf.gravity_value)}
                elif item.param_type == "WIND":
                    held = {"wind_direction": list(kf.wind_direction_value),
                            "wind_strength": kf.wind_strength_value}
                else:
                    held = {"value": kf.scalar_value}
            keyframes.append({"frame": kf.frame, "initial": i == 0,
                              "use_hold": kf.use_hold and i > 0, **held})
        out.append({
            "param_type": item.param_type,
            "keyframes": keyframes,
            "unused_reason": unused_list_entry_reason(
                bpy.context.scene, state, item.param_type),
        })
    return {"dynamic_params": out}


# [feature] tool:add_dynamic_param_keyframe
@mcp_handler
def add_dynamic_param_keyframe(
    param_type: DynParamType,
    frame: int,
    gravity: Optional[list[float]] = None,
    wind_direction: Optional[list[float]] = None,
    wind_strength: Optional[float] = None,
    value: Optional[float] = None,
    use_hold: Optional[bool] = None,
):
    """Add a keyframe to a dynamic scene parameter.

    Give the field matching param_type: gravity, wind_direction and wind_strength, or value.

    With use_hold, any value is refused. A WIND keyframe with zero-length wind_direction and nonzero wind_strength is refused.

    Args:
        param_type: GRAVITY, WIND, AIR_DENSITY, AIR_FRICTION, or VERTEX_AIR_DAMP.
        frame: Blender frame, 1 to 1048574.
        gravity: [x, y, z] for GRAVITY.
        wind_direction: [x, y, z] for WIND. Omit for the scene's current direction.
        wind_strength: Speed (m/s) for WIND. Omit for the scene's current strength.
        value: Scalar for AIR_DENSITY, AIR_FRICTION, or VERTEX_AIR_DAMP, within that scene setting's range (set_scene_parameters).
        use_hold: Hold the previous keyframe value (step function).
    """
    if frame < 1:
        raise ValidationError(f"frame must be >= 1, got {frame}")
    state = get_addon_data(bpy.context.scene).state
    idx, item = _find_dyn_param(state, param_type)
    if item is None:
        raise MCPError(f"Dynamic param {param_type} not found; call add_dynamic_param first")
    _require_used(state, param_type)

    for kf in item.keyframes:
        if kf.frame == frame:
            raise MCPError(f"Keyframe at frame {frame} already exists")

    fields = {
        "gravity": gravity, "wind_direction": wind_direction,
        "wind_strength": wind_strength, "value": value,
    }
    taken = {"GRAVITY": ("gravity",), "WIND": ("wind_direction", "wind_strength")}
    taken = taken.get(param_type, ("value",))
    stray = [name for name, v in fields.items() if v is not None and name not in taken]
    if stray:
        raise ValidationError(
            f"A {param_type} keyframe takes {' and '.join(taken)}, not "
            f"{', '.join(stray)}"
        )
    if use_hold:
        _refuse_unshown(
            [name for name, v in fields.items() if v is not None],
            "on a keyframe whose use_hold is off",
            "a hold repeats the value before it, so leave them out",
        )
        # Nothing reads a hold's own value; it stores the scene's, as Add
        # Keyframe does.
        if param_type == "GRAVITY":
            gravity = tuple(state.gravity_3d)
        elif param_type == "WIND":
            wind_direction = tuple(state.wind_direction)
            wind_strength = state.wind_strength
        else:
            value = getattr(state, param_type.lower())
    elif param_type == "GRAVITY":
        if gravity is None:
            raise ValidationError("GRAVITY keyframe requires 'gravity' argument")
        gravity = _check_vec3("gravity", gravity)
    elif param_type == "WIND":
        # A part left out takes the scene's current wind, as Add Keyframe does.
        wind_direction = (
            tuple(state.wind_direction) if wind_direction is None
            else _check_vec3("wind_direction", wind_direction)
        )
        if wind_strength is None:
            wind_strength = state.wind_strength
    elif value is None:
        raise ValidationError(f"{param_type} keyframe requires 'value' argument")
    else:
        # The keyframe's own field only has a floor, but the list becomes
        # keyframes of the scene's setting when the file is opened, and that
        # field holds its own range: a value past it would be stored cut.
        from ..rna_bindings import value_refusal

        refusal = value_refusal(
            state.bl_rna.properties[param_type.lower()], "value", float(value))
        if refusal is not None:
            raise MCPError(refusal)
    if param_type == "WIND" and not use_hold:
        # Every keyframe after the first carries its own wind (the first is
        # the scene's, judged by set_scene_parameters), and a hold none.
        from ...core.direction_pairs import wind_refusal
        from ._helpers import refuse_zero_directions

        refuse_zero_directions([wind_refusal(
            f"The wind keyframe at frame {frame}", wind_direction,
            wind_strength)])

    kf = item.keyframes.add()
    kf.frame = frame
    if param_type == "GRAVITY":
        kf.gravity_value = gravity
    elif param_type == "WIND":
        kf.wind_direction_value = wind_direction
        kf.wind_strength_value = float(wind_strength)
    else:
        kf.scalar_value = float(value)

    if use_hold is not None:
        kf.use_hold = bool(use_hold)

    item.keyframes_index = sort_keyframes_by_frame(item.keyframes)
    state.dyn_params_index = idx
    return {
        "message": f"Added keyframe at frame {frame} for {param_type}",
        "param_type": param_type,
        "frame": frame,
        "keyframe_count": len(item.keyframes),
    }


# [feature] tool:remove_dynamic_param_keyframe
@mcp_handler
def remove_dynamic_param_keyframe(param_type: DynParamType, frame: int):
    """Remove a keyframe from a dynamic scene parameter.

    The initial keyframe (frame 1) cannot be removed.

    Args:
        param_type: GRAVITY, WIND, AIR_DENSITY, AIR_FRICTION, or VERTEX_AIR_DAMP.
        frame: Frame of the keyframe to remove.
    """
    state = get_addon_data(bpy.context.scene).state
    _, item = _find_dyn_param(state, param_type)
    if item is None:
        raise MCPError(f"Dynamic param {param_type} not found")
    for i, kf in enumerate(item.keyframes):
        if kf.frame == frame:
            if i == 0:
                raise MCPError("Cannot remove the initial keyframe")
            item.keyframes.remove(i)
            item.keyframes_index = safe_update_index(i, len(item.keyframes))
            from ...models.groups import invalidate_overlays
            invalidate_overlays()
            return {
                "message": f"Removed keyframe at frame {frame}",
                "param_type": param_type,
                "frame": frame,
                "keyframe_count": len(item.keyframes),
            }
    raise MCPError(f"No keyframe at frame {frame} for {param_type}")


# ---------------------------------------------------------------------------
# Invisible collider keyframes + property updates
# ---------------------------------------------------------------------------


def _get_collider(index: int):
    state = get_addon_data(bpy.context.scene).state
    n = len(state.invisible_colliders)
    if index < 0 or index >= n:
        raise ValidationError(f"Collider index {index} out of range ({index_range(n)})")
    return state, state.invisible_colliders[index]


# [feature] tool:set_collider_properties
@mcp_handler
def set_collider_properties(
    index: int,
    name: Optional[str] = None,
    position: Optional[list[float]] = None,
    normal: Optional[list[float]] = None,
    radius: Optional[float] = None,
    contact_gap: Optional[float] = None,
    friction: Optional[float] = None,
    thickness: Optional[float] = None,
    invert: Optional[bool] = None,
    hemisphere: Optional[bool] = None,
    enable_active_duration: Optional[bool] = None,
    active_duration: Optional[int] = None,
):
    """Update properties on an invisible collider.

    Pass only the fields to change. active_duration is refused unless enable_active_duration ends up on.

    Args:
        index: Zero-based collider index from list_invisible_colliders.
        name: Display name. Refused when blank or holding a line break, control character or bidirectional control.
        position: [x, y, z] origin.
        normal: [x, y, z] outward normal (WALL only).
        radius: Sphere radius (SPHERE only).
        contact_gap: Contact gap tolerance.
        friction: Friction coefficient [0, 1].
        thickness: Max penetration depth (> 0).
        invert: Flip contact direction (SPHERE only).
        hemisphere: Lower half plus a cylinder above it (SPHERE only).
        enable_active_duration: Enable the per-collider active-until frame.
        active_duration: First frame the collider is no longer active, 1 to 1048574.
    """
    state, col = _get_collider(index)

    if all(value is None for value in (
            name, position, normal, radius, contact_gap, friction, thickness,
            invert, hemisphere, enable_active_duration, active_duration)):
        raise ValidationError(
            "Nothing to set: pass one or more of name, position, normal, "
            "radius, contact_gap, friction, thickness, invert, hemisphere, "
            "enable_active_duration, active_duration"
        )
    if name is not None:
        refuse_unreadable_name("name", name)
    if normal is not None and col.collider_type != "WALL":
        raise ValidationError("'normal' is valid only for WALL colliders")
    if (radius is not None or invert is not None or hemisphere is not None) and col.collider_type != "SPHERE":
        raise ValidationError("'radius', 'invert', and 'hemisphere' are valid only for SPHERE colliders")

    if position is not None:
        position = _check_vec3("position", position)
    if normal is not None:
        normal = _check_vec3("normal", normal)
        refusal = wall_normal_refusal(normal)
        if refusal is not None:
            raise ValidationError(refusal)

    shown = (col.enable_active_duration if enable_active_duration is None
             else enable_active_duration)
    if active_duration is not None and not shown and not holds(
            col, "active_duration", active_duration):
        _refuse_unshown(
            ["active_duration"], "while enable_active_duration is on",
            "pass enable_active_duration true, which the same call may",
        )

    if name is not None:
        col.name = name
    if position is not None:
        col.position = position
    if normal is not None:
        col.normal = normal
    if radius is not None:
        col.radius = float(radius)
    if contact_gap is not None:
        col.contact_gap = float(contact_gap)
    if friction is not None:
        col.friction = float(friction)
    if thickness is not None:
        col.thickness = float(thickness)
    if invert is not None:
        col.invert = bool(invert)
    if hemisphere is not None:
        col.hemisphere = bool(hemisphere)
    if enable_active_duration is not None:
        col.enable_active_duration = bool(enable_active_duration)
    if active_duration is not None:
        col.active_duration = int(active_duration)

    return {
        "message": f"Updated collider {index}",
        "index": index,
        "collider_type": col.collider_type,
    }


# [feature] tool:add_collider_keyframe
@mcp_handler
def add_collider_keyframe(
    index: int,
    frame: int,
    position: Optional[list[float]] = None,
    radius: Optional[float] = None,
    use_hold: Optional[bool] = None,
):
    """Add a keyframe to an invisible collider.

    The initial keyframe is the collider's own state at the starting frame. New keyframes must come after it, or Transfer refuses them.

    Args:
        index: Zero-based collider index.
        frame: Blender frame, 1 to 1048574, after the starting frame.
        position: [x, y, z]. Omit for the collider's own position (not the previous keyframe's).
        radius: Sphere radius (SPHERE only). Omit for the collider's own radius.
        use_hold: Hold the previous keyframe value (step function). Takes no position or radius.
    """
    if frame < 1:
        raise ValidationError(f"frame must be >= 1, got {frame}")
    _, col = _get_collider(index)
    for kf in col.keyframes:
        if kf.frame == frame:
            raise MCPError(f"Keyframe at frame {frame} already exists on collider {index}")

    if use_hold:
        _refuse_unshown(
            [name for name, given in (("position", position), ("radius", radius))
             if given is not None],
            "on a keyframe whose use_hold is off",
            "a hold repeats the value before it, so leave them out",
        )
    if position is not None:
        position = _check_vec3("position", position)
    if radius is not None and col.collider_type != "SPHERE":
        raise ValidationError("radius keyframe is valid only on SPHERE colliders")

    kf = col.keyframes.add()
    kf.frame = frame
    kf.position = tuple(col.position) if position is None else position
    kf.radius = float(col.radius if radius is None else radius)
    if use_hold is not None:
        kf.use_hold = bool(use_hold)

    col.keyframes_index = sort_keyframes_by_frame(col.keyframes)
    return {
        "message": f"Added keyframe at frame {frame} on collider {index}",
        "index": index,
        "frame": frame,
        "keyframe_count": len(col.keyframes),
    }


# [feature] tool:remove_collider_keyframe
@mcp_handler
def remove_collider_keyframe(index: int, frame: int):
    """Remove a keyframe from an invisible collider.

    The initial keyframe (listed first) holds the starting-frame state and cannot be removed.

    Args:
        index: Zero-based collider index.
        frame: Frame of the keyframe to remove.
    """
    _, col = _get_collider(index)
    for i, kf in enumerate(col.keyframes):
        if kf.frame == frame:
            if i == 0:
                # Without it the next keyframe would be read as the initial
                # one, and its own position would be replaced by the
                # collider's base position without a word.
                raise MCPError(
                    f"Cannot remove the initial keyframe of collider {index} "
                    f"(frame {frame}): it holds the collider's state at the "
                    "starting frame"
                )
            col.keyframes.remove(i)
            col.keyframes_index = safe_update_index(i, len(col.keyframes))
            from ...models.groups import invalidate_overlays
            invalidate_overlays()
            return {
                "message": f"Removed keyframe at frame {frame} from collider {index}",
                "index": index,
                "frame": frame,
                "keyframe_count": len(col.keyframes),
            }
    raise MCPError(f"No keyframe at frame {frame} on collider {index}")


# [feature] tool:list_collider_keyframes
@mcp_handler
def list_collider_keyframes(index: int):
    """List keyframes on an invisible collider.

    "position" and "radius" are what the solve uses. The first keyframe ("initial": true) is the collider's own starting-frame state, whatever its frame number. One with use_hold repeats the previous state.

    Args:
        index: Zero-based collider index.
    """
    _, col = _get_collider(index)
    keyframes = [
        {
            "frame": kf.frame,
            "initial": i == 0,
            "position": list(position),
            "radius": radius,
            "use_hold": kf.use_hold,
        }
        for i, (kf, (position, radius)) in enumerate(
            zip(col.keyframes, collider_keyframe_states(col)))
    ]
    return {"index": index, "collider_type": col.collider_type, "keyframes": keyframes}
