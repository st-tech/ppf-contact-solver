# License: GPL-3.0-or-later
"""Dynamic scene parameter and invisible-collider keyframe handlers."""

import collections
import contextlib
from typing import Literal, Optional

import bpy  # pyright: ignore

from ...core.direction_pairs import wind_refusal
from ...core.encoder import resolve_start_frame
from ...core.encoder.scene_anim import (
    REAL_AIR_REPLACES,
    keyed_scene_settings,
    unused_list_entry_reason,
    wind_sample_refusal,
    setting_not_in_use,
)
from ...core.mutation import wall_normal_refusal
from ...core.scene_schedule import (
    PARAM_FIELDS,
    is_hold,
    key_frames,
    keyframes,
    param_curves,
    param_props,
    value_at,
    values_at,
)
from ...models.collection_utils import collider_keyframe_states, index_after_removal, index_range, safe_update_index, sort_keyframes_by_frame
from ...models.groups import get_addon_data, invalidate_overlays
from ..decorators import MCPError, ValidationError, mcp_handler, refuse_unreadable_name
from ..rna_bindings import value_refusal
from ._helpers import holds, refuse_unshown as _refuse_unshown, refuse_zero_directions
from .material_keyframes import (
    _check_frame,
    _delete_keys,
    _insert_key,
    _point_values,
    _refuse_unkeyable,
    _restore_points,
    _set_key_interpolation,
)


_DYN_PARAM_TYPES = {
    "GRAVITY",
    "WIND",
    "AIR_DENSITY",
    "AIR_FRICTION",
    "VERTEX_AIR_DAMP",
    "STEP_SIZE",
}

# The same as a type hint, so the keyframe tools' schemas offer them as
# add_dynamic_param's does.
DynParamType = Literal[
    "GRAVITY", "WIND", "AIR_DENSITY", "AIR_FRICTION", "VERTEX_AIR_DAMP",
    "STEP_SIZE",
]


from ._helpers import check_vec3_validation as _check_vec3


# How many times each setting's schedule has been removed, so a scripting
# builder made before a removal is refused instead of starting a new schedule.
removals = collections.Counter()


def unused_setting(state, param_type: str) -> str | None:
    """Why the solve reads no keyframe of *param_type* at all, or None."""
    if param_type == "GRAVITY" and state.use_scene_gravity:
        return "Take Gravity from Scene is on"
    if param_type in REAL_AIR_REPLACES and state.real_air:
        return "Real Air is on"
    return None


def _list_entry(state, param_type: str):
    """``(index, entry)`` of the keyframe list an older file or profile left
    unconverted, which Transfer still reads, or ``(-1, None)``."""
    for i, item in enumerate(state.dyn_params):
        if item.param_type == param_type and len(item.keyframes) >= 2:
            return i, item
    return -1, None


def _refuse_list_entry(state, param_type: str) -> None:
    if _list_entry(state, param_type)[1] is not None:
        raise MCPError(
            f"{param_type} still has a keyframe list from an older file that "
            "could not become timeline keyframes; remove it with "
            "remove_dynamic_param first"
        )


def _refuse_not_in_use(state, param_type: str) -> None:
    refusal = setting_not_in_use(param_type, lambda name: getattr(state, name))
    if refusal:
        raise MCPError(refusal)


def _check_type(param_type: str) -> None:
    if param_type not in _DYN_PARAM_TYPES:
        raise ValidationError(
            f"Invalid param_type '{param_type}'. Must be one of {sorted(_DYN_PARAM_TYPES)}"
        )


def _points_at(curve, frame: int) -> list:
    return [p for p in curve.keyframe_points if int(round(p.co[0])) == frame]


def _set_value(state, prop: str, value) -> None:
    setattr(state, prop, tuple(value) if isinstance(value, list) else value)


def _curves_by_index(scene, prop: str) -> dict:
    return {c.array_index: c for c in keyed_scene_settings(scene).get(prop, [])}


def _restore_schedule(scene, state, saved: dict, values: dict) -> None:
    """Put the curves and sliders of *values*' properties back as *saved*
    and *values* hold them."""
    for prop, value in values.items():
        for index, curve in _curves_by_index(scene, prop).items():
            if (prop, index) not in saved:
                for time_ in [p.co[0] for p in curve.keyframe_points]:
                    if not state.keyframe_delete(data_path=prop, index=index, frame=time_):
                        raise MCPError(
                            f"Blender deleted no keyframe of '{prop}' at frame {time_:g}")
        length = state.bl_rna.properties[prop].array_length
        for index in range(length or 1):
            points = saved.get((prop, index))
            if points is None:
                continue
            curve = _curves_by_index(scene, prop).get(index)
            if curve is None:
                if not state.keyframe_insert(
                        data_path=prop, index=index if length else -1,
                        frame=points[0]["co"][0]):
                    raise MCPError(f"Blender inserted no keyframe on '{prop}'")
                curve = _curves_by_index(scene, prop)[index]
            _restore_points(curve, points)
            curve.update()
        _set_value(state, prop, value)


@contextlib.contextmanager
def _schedule_edit(scene, state, param_type: str):
    """One edit of a setting's timeline keys, all or nothing: refused if it
    leaves a wind Transfer refuses. The sliders then show the curves' values
    at the current frame, as they do after a frame change."""
    props = param_props(param_type)
    values = {}
    for prop in props:
        value = getattr(state, prop)
        values[prop] = value if isinstance(value, float) else list(value)
    saved = {
        (prop, index): [_point_values(p) for p in curve.keyframe_points]
        for prop in props
        for index, curve in _curves_by_index(scene, prop).items()
    }
    try:
        yield
        if param_type == "WIND":
            refuse_zero_directions([wind_sample_refusal(scene, state)])
    except BaseException:
        _restore_schedule(scene, state, saved, values)
        raise
    for prop in props:
        if prop in keyed_scene_settings(scene):
            _set_value(state, prop, value_at(scene, state, prop, scene.frame_current_final))
    invalidate_overlays()


# ---------------------------------------------------------------------------
# Dynamic parameter entries
# ---------------------------------------------------------------------------


# [node] dynamic_parameter
# [feature] tool:add_dynamic_param
@mcp_handler
def add_dynamic_param(param_type: str):
    """Start a dynamic (time-varying) scene parameter on the timeline.

    Keys the setting's current value at the Starting Frame, on the slider Scene Configuration shows, as set_scene_keyframe does. WIND keys wind_direction and wind_strength. The setting then follows its keyframes.

    Refused if the setting already has keyframes, and for GRAVITY under Take Gravity from Scene.

    Args:
        param_type: One of GRAVITY, WIND, AIR_DENSITY, AIR_FRICTION, VERTEX_AIR_DAMP, STEP_SIZE.
    """
    _check_type(param_type)
    scene = bpy.context.scene
    state = get_addon_data(scene).state
    if key_frames(scene, param_type):
        raise MCPError(
            f"{param_type} already added: the setting has keyframes "
            "(list_dynamic_params)"
        )
    _refuse_list_entry(state, param_type)
    _refuse_not_in_use(state, param_type)
    for prop in param_props(param_type):
        _refuse_unkeyable(state, prop, "inserts")
    start = resolve_start_frame(state)
    with _schedule_edit(scene, state, param_type):
        for prop in param_props(param_type):
            _insert_key(state, prop, getattr(state, prop), start)
            _set_key_interpolation(state, prop, start, "LINEAR")
    return {
        "message": f"Added dynamic param {param_type}",
        "param_type": param_type,
        "frame": start,
        "keyframe_count": 1,
    }


# [node] dynamic_parameter
# [feature] tool:remove_dynamic_param
@mcp_handler
def remove_dynamic_param(param_type: str):
    """Remove every keyframe of a dynamic scene parameter.

    The setting then holds, for the whole solve, the value it had at the Starting Frame.

    Args:
        param_type: One of GRAVITY, WIND, AIR_DENSITY, AIR_FRICTION, VERTEX_AIR_DAMP, STEP_SIZE.
    """
    _check_type(param_type)
    scene = bpy.context.scene
    state = get_addon_data(scene).state
    frames = key_frames(scene, param_type)
    idx, _ = _list_entry(state, param_type)
    if not frames and idx < 0:
        raise MCPError(f"Dynamic param {param_type} not found")
    if frames:
        for prop in param_props(param_type):
            _refuse_unkeyable(state, prop, "deletes")
        start = resolve_start_frame(state)
        held = {prop: value_at(scene, state, prop, start)
                for prop in param_props(param_type)}
        for prop in param_props(param_type):
            times = sorted({
                p.co[0] for c in _curves_by_index(scene, prop).values()
                for p in c.keyframe_points
            })
            _delete_keys(state, prop, times)
            _set_value(state, prop, held[prop])
    gone = [i for i, item in enumerate(state.dyn_params)
            if item.param_type == param_type]
    for i in reversed(gone):
        state.dyn_params.remove(i)
    if gone:
        state.dyn_params_index = index_after_removal(
            state.dyn_params_index, gone, len(state.dyn_params))
    removals[param_type] += 1
    invalidate_overlays()
    return {
        "message": f"Removed dynamic param {param_type}",
        "param_type": param_type,
    }


# [node] none: a query; it changes nothing, so a step of it would do nothing
# [feature] tool:list_dynamic_params
@mcp_handler
def list_dynamic_params():
    """List the dynamic scene parameters: the keyframes of gravity, wind, air and step size on the timeline, however they were keyed.

    Each keyframe has its frame and the value there. The first is "initial". use_hold means it repeats the previous value across a CONSTANT segment. list_scene_keyframes gives each curve's interpolation.

    `unused_reason` says why the solve ignores an entry: Take Gravity from Scene or Real Air is on. An entry with `unconverted` is a list from an older file that Transfer still reads; remove_dynamic_param drops it.
    """
    scene = bpy.context.scene
    state = get_addon_data(scene).state
    out = []
    for param_type in PARAM_FIELDS:
        if key_frames(scene, param_type):
            out.append({
                "param_type": param_type,
                "keyframes": keyframes(scene, state, param_type),
                "unused_reason": unused_setting(state, param_type),
            })
        _, item = _list_entry(state, param_type)
        if item is not None:
            out.append({
                "param_type": param_type,
                "unconverted": True,
                "keyframes": [{"frame": kf.frame} for kf in item.keyframes],
                "unused_reason": unused_list_entry_reason(scene, state, param_type),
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
    """Add a keyframe to a dynamic scene parameter on the timeline.

    Give the field matching param_type: gravity, wind_direction and wind_strength, or value. The setting ramps linearly from the previous keyframe.

    With use_hold, it keeps the previous value up to this frame, and any value is refused. Refused when the frame has a keyframe or is before the initial one, and when it leaves zero-length wind_direction with nonzero wind_strength.

    Args:
        param_type: GRAVITY, WIND, AIR_DENSITY, AIR_FRICTION, VERTEX_AIR_DAMP, or STEP_SIZE.
        frame: Blender frame, 1 to 1048574.
        gravity: [x, y, z] for GRAVITY.
        wind_direction: [x, y, z] for WIND. Omit for the scene's current direction.
        wind_strength: Speed (m/s) for WIND. Omit for the scene's current strength.
        value: Scalar for AIR_DENSITY, AIR_FRICTION, VERTEX_AIR_DAMP, or STEP_SIZE (seconds), within that scene setting's range (set_scene_parameters).
        use_hold: Hold the previous keyframe value (step function).
    """
    if frame < 1:
        raise ValidationError(f"frame must be >= 1, got {frame}")
    _check_frame(frame)
    _check_type(param_type)
    scene = bpy.context.scene
    state = get_addon_data(scene).state
    _refuse_list_entry(state, param_type)
    frames = key_frames(scene, param_type)
    if not frames:
        raise MCPError(f"Dynamic param {param_type} not found; call add_dynamic_param first")
    _refuse_not_in_use(state, param_type)
    if frame in frames:
        raise MCPError(f"Keyframe at frame {frame} already exists")
    if frame < frames[0]:
        raise MCPError(
            f"Frame {frame} is before the initial keyframe of {param_type} "
            f"at frame {frames[0]}"
        )

    fields = {
        "gravity": gravity, "wind_direction": wind_direction,
        "wind_strength": wind_strength, "value": value,
    }
    taken = [field for _, field in PARAM_FIELDS[param_type]]
    stray = [name for name, v in fields.items() if v is not None and name not in taken]
    if stray:
        raise ValidationError(
            f"A {param_type} keyframe takes {' and '.join(taken)}, not "
            f"{', '.join(stray)}"
        )
    previous = max(f for f in frames if f < frame)
    following = min((f for f in frames if f > frame), default=None)
    if use_hold:
        _refuse_unshown(
            [name for name, v in fields.items() if v is not None],
            "on a keyframe whose use_hold is off",
            "a hold repeats the value before it, so leave them out",
        )
        new = values_at(scene, state, param_type, previous)
    elif param_type == "GRAVITY":
        if gravity is None:
            raise ValidationError("GRAVITY keyframe requires 'gravity' argument")
        new = {"gravity": list(_check_vec3("gravity", gravity))}
    elif param_type == "WIND":
        # A part left out takes the scene's current wind, as Add Keyframe does.
        new = {
            "wind_direction": (
                list(state.wind_direction) if wind_direction is None
                else list(_check_vec3("wind_direction", wind_direction))),
            "wind_strength": (
                state.wind_strength if wind_strength is None else wind_strength),
        }
    elif value is None:
        raise ValidationError(f"{param_type} keyframe requires 'value' argument")
    else:
        new = {"value": value}
    if not use_hold:
        for prop, field in PARAM_FIELDS[param_type]:
            refusal = value_refusal(
                state.bl_rna.properties[prop], field, new[field])
            if refusal is not None:
                raise MCPError(refusal)
        if param_type == "WIND":
            refuse_zero_directions([wind_refusal(
                f"The wind keyframe at frame {frame}", new["wind_direction"],
                new["wind_strength"])])
    for prop in param_props(param_type):
        _refuse_unkeyable(state, prop, "inserts")

    holds_next = following is not None and is_hold(
        scene, state, param_type, previous, following)
    with _schedule_edit(scene, state, param_type):
        for prop, field in PARAM_FIELDS[param_type]:
            # A component keyed by itself leaves the other on its slider,
            # which keeps that value up to here.
            if not _curves_by_index(scene, prop):
                _insert_key(state, prop, getattr(state, prop), frames[0])
                _set_key_interpolation(state, prop, frames[0], "LINEAR")
            item = new[field]
            item = tuple(item) if isinstance(item, list) else float(item)
            _insert_key(state, prop, item, frame)
            if holds_next and not use_hold:
                _insert_key(state, prop, item, following)
        for curve in param_curves(scene, param_type):
            before = _points_at(curve, previous)
            mode = before[0].interpolation if before else "LINEAR"
            if use_hold:
                for point in before:
                    point.interpolation = "CONSTANT"
            elif mode == "CONSTANT":
                for point in before:
                    point.interpolation = "LINEAR"
            if holds_next:
                after = "CONSTANT"
            else:
                after = mode if following is not None else "LINEAR"
            for point in _points_at(curve, frame):
                point.interpolation = after
            curve.update()
    return {
        "message": f"Added keyframe at frame {frame} for {param_type}",
        "param_type": param_type,
        "frame": frame,
        "keyframe_count": len(key_frames(scene, param_type)),
    }


# [node] dynamic_parameter
# [feature] tool:remove_dynamic_param_keyframe
@mcp_handler
def remove_dynamic_param_keyframe(param_type: DynParamType, frame: int):
    """Remove a keyframe from a dynamic scene parameter.

    A hold that followed it repeats the keyframe before. The initial keyframe cannot be removed.

    Args:
        param_type: GRAVITY, WIND, AIR_DENSITY, AIR_FRICTION, VERTEX_AIR_DAMP, or STEP_SIZE.
        frame: Frame of the keyframe to remove.
    """
    _check_type(param_type)
    scene = bpy.context.scene
    state = get_addon_data(scene).state
    frames = key_frames(scene, param_type)
    if not frames:
        raise MCPError(f"Dynamic param {param_type} not found")
    if frame not in frames:
        raise MCPError(f"No keyframe at frame {frame} for {param_type}")
    if frame == frames[0]:
        raise MCPError("Cannot remove the initial keyframe")
    for prop in param_props(param_type):
        _refuse_unkeyable(state, prop, "deletes")
    previous = max(f for f in frames if f < frame)
    following = min((f for f in frames if f > frame), default=None)
    holds_next = following is not None and is_hold(
        scene, state, param_type, frame, following)
    kept = values_at(scene, state, param_type, previous)
    with _schedule_edit(scene, state, param_type):
        modes = {
            (curve.data_path, curve.array_index): point.interpolation
            for curve in param_curves(scene, param_type)
            for point in _points_at(curve, frame)
        }
        for prop in param_props(param_type):
            _delete_keys(state, prop, sorted({
                p.co[0] for c in _curves_by_index(scene, prop).values()
                for p in _points_at(c, frame)
            }))
        if following is not None:
            if holds_next:
                for prop, field in PARAM_FIELDS[param_type]:
                    item = kept[field]
                    _insert_key(
                        state, prop,
                        tuple(item) if isinstance(item, list) else item,
                        following)
            for curve in param_curves(scene, param_type):
                mode = modes.get((curve.data_path, curve.array_index))
                for point in _points_at(curve, previous):
                    if holds_next:
                        point.interpolation = "CONSTANT"
                    elif mode is not None:
                        point.interpolation = mode
                curve.update()
    return {
        "message": f"Removed keyframe at frame {frame}",
        "param_type": param_type,
        "frame": frame,
        "keyframe_count": len(key_frames(scene, param_type)),
    }


# ---------------------------------------------------------------------------
# Invisible collider keyframes + property updates
# ---------------------------------------------------------------------------


def _get_collider(index: int):
    state = get_addon_data(bpy.context.scene).state
    n = len(state.invisible_colliders)
    if index < 0 or index >= n:
        raise ValidationError(f"Collider index {index} out of range ({index_range(n)})")
    return state, state.invisible_colliders[index]


def _check_collider_fields(
    col, position=None, normal=None, radius=None, invert=None,
    hemisphere=None, enable_active_duration=None, active_duration=None,
):
    """Every refusal of set_collider_properties for *col* but the name's, and
    the position and normal it writes. The node editor's Check asks it too."""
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
    return position, normal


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
    position, normal = _check_collider_fields(
        col, position, normal, radius, invert, hemisphere,
        enable_active_duration, active_duration)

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


# [node] wall, sphere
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


# [node] wall, sphere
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


# [node] none: a query; it changes nothing, so a step of it would do nothing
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
