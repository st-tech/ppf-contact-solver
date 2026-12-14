# File: direction_pairs.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The settings that pair a direction (or an axis) with a magnitude, and the
# one shape of them the solve cannot take: a zero-length direction carrying a
# nonzero magnitude. Transfer refuses that shape when it encodes the scene
# (``transform._normalize_and_scale`` and the spin-axis and Max Towards checks
# of the encoder), and the panel keeps storing it as an in-between state while
# the artist types one field after the other. An MCP call sets a whole state
# at once, so MCP refuses the call that would leave one, judged on the state
# the call results in. A frame window whose End is not after its Start (the
# other shape Transfer refuses by name, ``check_frame_window``) is kept in the
# same place, for the same reason, and refused the same way.
#
# Every site is listed here once, read through ``getattr`` so a caller can
# hand in the stored entry, a view of it with the call's updates laid over
# it, or a plain namespace built from the call's arguments.
# ``scene_refusals`` walks every site of a scene; the rig's MCP fuzzer reads it
# before and after every accepted call, so a new tool or argument that stores
# the shape is caught without a test of its own.

from __future__ import annotations

import math
import struct

# The encoder's own thresholds: a direction or axis is normalized when its
# norm is above zero, and a Max Towards direction picks a vertex when its norm
# reaches 1e-12 (``encoder.pin._max_towards_center``).
_ZERO = 0.0
_MAX_TOWARDS_MIN_NORM = 1e-12
_FLOAT32_OVERFLOW = 3.4028235677973366e38


def stored_float32(value) -> float:
    """*value* as a Blender float setting holds it: rounded to single
    precision, so a component too small for it is the zero it will read back
    as (1e-160 is a nonzero number in a call and a zero in the setting)."""
    number = float(value)
    # Past the largest single-precision number (its midpoint to the next one
    # is where rounding stops landing on it) the setting holds no finite value.
    if abs(number) >= _FLOAT32_OVERFLOW:
        return math.copysign(math.inf, number)
    return struct.unpack("f", struct.pack("f", number))[0]


def _norm(vector, stored: bool = True) -> float:
    """The length of *vector*, as the settings will hold it unless *stored*
    is off. ``hypot`` does not underflow where a sum of squares does."""
    if stored:
        return math.hypot(*(stored_float32(c) for c in vector))
    return math.hypot(*(float(c) for c in vector))


def _fmt(vector) -> str:
    return "[" + ", ".join(f"{float(c):g}" for c in vector) + "]"


def pair_refusal(what: str, direction_name: str, direction,
                 magnitude_name: str, magnitude) -> str | None:
    """Why *direction* cannot carry *magnitude*, or None."""
    if _norm(direction) > _ZERO or float(magnitude) == 0.0:
        return None
    return (
        f"{what}: {direction_name} {_fmt(direction)} has zero length but "
        f"{magnitude_name} is {float(magnitude):g}. A zero direction names "
        f"no way to apply it; give {direction_name} a nonzero length, or set "
        f"{magnitude_name} to 0."
    )


def max_towards_refusal(what: str, direction_name: str, direction) -> str | None:
    """Why a Max Towards *direction* picks no vertex, or None."""
    if _norm(direction, stored=False) >= _MAX_TOWARDS_MIN_NORM:
        return None
    return (
        f"{what}: the Max Towards center reads {direction_name} "
        f"{_fmt(direction)}, which has zero length and so picks no vertex as "
        f"furthest; give {direction_name} a nonzero length, or choose another "
        "center mode."
    )


class Resulting:
    """An entry as a call would leave it: *updates* laid over *entry*.

    A value of None in *updates* means the call leaves that field alone.
    *entry* may be None for an entry the call creates, with *defaults* giving
    the value of every field the call does not name (an RNA struct's
    defaults, ``rna_defaults``).
    """

    def __init__(self, entry, updates: dict, defaults: dict | None = None):
        self._entry = entry
        self._updates = {k: v for k, v in updates.items() if v is not None}
        self._defaults = defaults or {}

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        if name in self._updates:
            return self._updates[name]
        if self._entry is not None:
            return getattr(self._entry, name)
        if name in self._defaults:
            return self._defaults[name]
        raise AttributeError(name)


def rna_defaults(struct) -> dict:
    """The default of every property of an RNA struct (a collection's
    ``fixed_type`` before the entry exists)."""
    out = {}
    for prop in struct.properties:
        if prop.identifier == "rna_type":
            continue
        if getattr(prop, "is_array", False):
            out[prop.identifier] = tuple(prop.default_array)
        elif hasattr(prop, "default"):
            out[prop.identifier] = prop.default
    return out


def velocity_keyframe_refusals(kf, what: str) -> list[str]:
    """A velocity keyframe: its direction against its speed while it
    overwrites the translation, and a Custom spin axis against its angular
    speed while it overwrites the spin."""
    out = []
    if kf.enable_translational:
        refusal = pair_refusal(what, "direction", kf.direction, "speed", kf.speed)
        if refusal:
            out.append(refusal)
    if kf.enable_angular and kf.angular_axis == "CUSTOM":
        refusal = pair_refusal(
            what, "angular_axis_custom", kf.angular_axis_custom,
            "angular_speed", kf.angular_speed,
        )
        if refusal:
            out.append(refusal)
    return out


def window_refusal(op, what: str) -> str | None:
    """Why an entry's frame window cannot be solved, or None.

    A window covers no time unless its End frame is after its Start frame,
    and Transfer refuses it by name (``check_frame_window``). The panel stores
    it while the artist types one bound after the other; an MCP call sets a
    whole window at once, so a call, a paste or a profile load that would
    leave one is refused, with the window it would have left.
    """
    if getattr(op, "op_type", None) == "EMBEDDED_MOVE":
        return None
    start, end = int(op.frame_start), int(op.frame_end)
    if end > start:
        return None
    return (
        f"{what}: its window runs from frame {start} to frame {end}, which "
        f"covers no time. Give frame_end a frame after frame_start ({start}), "
        "both in one call to move a window past its other end."
    )


def static_op_refusals(op, what: str) -> list[str]:
    """A STATIC object's operation: its window, and a Spin's axis against its
    angular velocity."""
    out = []
    refusal = window_refusal(op, what)
    if refusal:
        out.append(refusal)
    if op.op_type == "SPIN":
        refusal = pair_refusal(
            what, "spin_axis", op.spin_axis,
            "spin_angular_velocity", op.spin_angular_velocity,
        )
        if refusal:
            out.append(refusal)
    return out


def pin_op_refusals(op, what: str) -> list[str]:
    """A pin operation: its window, a Spin's axis against its angular
    velocity, and the direction a Max Towards center of a Spin or a Scale
    reads."""
    out = []
    refusal = window_refusal(op, what)
    if refusal:
        out.append(refusal)
    if op.op_type == "SPIN":
        refusal = pair_refusal(
            what, "spin_axis", op.spin_axis,
            "spin_angular_velocity", op.spin_angular_velocity,
        )
        if refusal:
            out.append(refusal)
    for prefix in ("spin", "scale"):
        if op.op_type == prefix.upper() and getattr(
                op, f"{prefix}_center_mode") == "MAX_TOWARDS":
            refusal = max_towards_refusal(
                what, f"{prefix}_center_direction",
                getattr(op, f"{prefix}_center_direction"),
            )
            if refusal:
                out.append(refusal)
    return out


def wind_refusal(what: str, direction, strength) -> str | None:
    """A wind: its direction against its strength."""
    return pair_refusal(what, "wind_direction", direction, "wind_strength", strength)


def wind_keyframe_refusal(kf, what: str) -> str | None:
    """A keyframe of the WIND entry of the scene-parameter keyframe list. A
    hold repeats the value before it, so its own is read by nothing."""
    if kf.use_hold:
        return None
    return wind_refusal(what, kf.wind_direction_value, kf.wind_strength_value)


def wind_list_refusals(state, item) -> list[str]:
    """The WIND entry of the keyframe list: the first keyframe is the scene's
    own wind (checked with it), the rest carry their own."""
    out = []
    for i, kf in enumerate(item.keyframes):
        if i == 0:
            continue
        refusal = wind_keyframe_refusal(kf, f"The wind keyframe at frame {kf.frame}")
        if refusal:
            out.append(refusal)
    return out


def scene_refusals(scene) -> list[str]:
    """Every site of *scene* holding a zero direction with a magnitude.

    The audit Transfer's refusals amount to, read without encoding: the rig's
    fuzzer compares it before and after each accepted MCP call.
    """
    from ..models.groups import get_addon_data, iterate_active_object_groups
    from .encoder.scene_anim import wind_sample_refusal

    out = []
    state = get_addon_data(scene).state
    refusal = wind_sample_refusal(scene, state)
    if refusal:
        out.append(refusal)
    for item in state.dyn_params:
        if item.param_type == "WIND":
            out.extend(wind_list_refusals(state, item))
    from .mutation import wall_normal_refusal
    for item in state.invisible_colliders:
        if item.collider_type == "WALL":
            refusal = wall_normal_refusal(item.normal)
            if refusal:
                out.append(f"The wall '{item.name}': {refusal}.")
    for group in iterate_active_object_groups(scene):
        for assigned in group.assigned_objects:
            name = assigned.name
            for kf in assigned.velocity_keyframes:
                out.extend(velocity_keyframe_refusals(
                    kf, f"The velocity keyframe at frame {kf.frame} of '{name}'"))
            for i, op in enumerate(assigned.static_ops):
                out.extend(static_op_refusals(
                    op, f"Static operation {i} of '{name}'"))
            # Read only while the group's windows are on, as the encoder does.
            if group.use_collision_windows:
                for i, window in enumerate(assigned.collision_windows):
                    refusal = window_refusal(
                        window, f"Collision window {i} of '{name}'")
                    if refusal:
                        out.append(refusal)
        for pin in group.pin_vertex_groups:
            for i, op in enumerate(pin.operations):
                out.extend(pin_op_refusals(
                    op, f"Operation {i} of pin '{pin.name}'"))
    return out


def _entry_view(data: dict, defaults: dict) -> Resulting:
    """A profile entry's dict as the entry it would build."""
    return Resulting(None, {
        k: tuple(v) if isinstance(v, list) else v for k, v in data.items()
    }, defaults)


def pin_ops_data_refusals(ops, op_struct, where: str) -> list[str]:
    """Pin operations a profile entry would build, from their dicts."""
    defaults = rna_defaults(op_struct)
    out = []
    for i, data in enumerate(ops or []):
        if isinstance(data, dict):
            out.extend(pin_op_refusals(
                _entry_view(data, defaults), f"{where}, operation {i}"))
    return out


def profile_refusals(kind: str, entry: dict, scene, state, op_struct=None) -> list[str]:
    """What a profile entry of *kind* would store that the solve refuses: the
    scene's wind, the wind keyframes of its keyframe list and the normals of
    its walls for SCENE, and the pin operations of PIN and of the pins a
    MATERIAL entry embeds (*op_struct* is the pin operation's RNA struct).
    Judged on the dicts before anything is applied."""
    from .encoder.scene_anim import wind_sample_refusal
    from .mutation import wall_normal_refusal
    from .profile import _SCENE_PARAM_FIELDS

    out = []
    if kind == "SCENE":
        overrides = {
            prop: tuple(entry[key]) if isinstance(entry[key], list) else entry[key]
            for key, prop in _SCENE_PARAM_FIELDS.items() if key in entry
        }
        refusal = wind_sample_refusal(scene, Resulting(state, overrides))
        if refusal:
            out.append(refusal)
        dyn_struct = state.bl_rna.properties["dyn_params"].fixed_type
        kf_defaults = rna_defaults(dyn_struct.properties["keyframes"].fixed_type)
        for param in entry.get("dyn_params") or []:
            if not isinstance(param, dict) or param.get("param_type") != "WIND":
                continue
            for i, data in enumerate(param.get("keyframes") or []):
                if i == 0 or not isinstance(data, dict):
                    continue
                kf = _entry_view(data, kf_defaults)
                refusal = wind_keyframe_refusal(
                    kf, f"The profile's wind keyframe at frame {kf.frame}")
                if refusal:
                    out.append(refusal)
        collider_struct = state.bl_rna.properties["invisible_colliders"].fixed_type
        collider_defaults = rna_defaults(collider_struct)
        for data in entry.get("colliders") or []:
            if not isinstance(data, dict) or data.get("collider_type", "WALL") != "WALL":
                continue
            normal = data.get("normal", collider_defaults.get("normal"))
            refusal = wall_normal_refusal(normal)
            if refusal:
                out.append(f"The profile's wall '{data.get('name', '')}': {refusal}.")
    elif kind == "PIN":
        out.extend(pin_ops_data_refusals(
            entry.get("operations"), op_struct, "The profile's pin"))
    elif kind == "MATERIAL":
        for pin_key, pin_data in (entry.get("pins") or {}).items():
            if isinstance(pin_data, dict):
                out.extend(pin_ops_data_refusals(
                    pin_data.get("operations"), op_struct,
                    f"The profile's pin '{pin_key}'"))
    return out
