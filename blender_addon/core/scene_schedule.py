# File: scene_schedule.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A dynamic scene parameter as the timeline holds it: the F-curves of the
# Scene Configuration sliders it drives. The dynamic parameter tools, the
# scripting API's ``solver.param.dyn``, their operators and the scene profile
# read and describe a schedule here.

import bpy  # pyright: ignore
import numpy as np

from .encoder.param_anim import _drop_collinear
from .encoder.scene_anim import keyed_scene_settings
from .utils import keyframe_frames

# Parameter type -> ((slider property, field name in a keyframe), ...).
PARAM_FIELDS = {
    "GRAVITY": (("gravity_3d", "gravity"),),
    "WIND": (("wind_direction", "wind_direction"),
             ("wind_strength", "wind_strength")),
    "AIR_DENSITY": (("air_density", "value"),),
    "AIR_FRICTION": (("air_friction", "value"),),
    "VERTEX_AIR_DAMP": (("vertex_air_damp", "value"),),
    "STEP_SIZE": (("step_size", "value"),),
}

# How close two values are to be one value, relative to their size: a float
# property and a curve hold single precision.
_SAME = 1e-6


def param_props(param_type: str) -> tuple:
    return tuple(prop for prop, _ in PARAM_FIELDS[param_type])


def param_curves(scene, param_type: str) -> list:
    """The F-curves of the sliders *param_type* drives."""
    keyed = keyed_scene_settings(scene)
    return [c for prop in param_props(param_type) for c in keyed.get(prop, [])]


def key_frames(scene, param_type: str) -> list:
    """The frames, in order, that carry a key of *param_type*; a key between
    whole frames counts for the nearest."""
    return sorted({
        int(frame)
        for curve in param_curves(scene, param_type)
        for frame in np.unique(np.rint(keyframe_frames(curve)))
    })


def value_at(scene, state, prop: str, frame):
    """*prop*'s value at *frame*: its F-curves where it has them, the slider
    for a component with none."""
    curves = {c.array_index: c for c in keyed_scene_settings(scene).get(prop, [])}
    length = state.bl_rna.properties[prop].array_length
    static = getattr(state, prop)
    if not length:
        return float(curves[0].evaluate(frame)) if 0 in curves else float(static)
    return [
        float(curves[i].evaluate(frame)) if i in curves else float(static[i])
        for i in range(length)
    ]


def _components(values: dict) -> list:
    out = []
    for value in values.values():
        out.extend(value if isinstance(value, list) else [value])
    return out


def _close(x: float, y: float) -> bool:
    return abs(x - y) <= _SAME * max(abs(x), abs(y))


def same_values(a: dict, b: dict) -> bool:
    return all(_close(x, y) for x, y in zip(_components(a), _components(b)))


def values_at(scene, state, param_type: str, frame) -> dict:
    """``{field name: value}`` of *param_type* at *frame*."""
    return {
        field: value_at(scene, state, prop, frame)
        for prop, field in PARAM_FIELDS[param_type]
    }


def constant_frames(scene, param_type: str) -> set:
    """The frames at which every curve of *param_type* with a key there holds
    that key's value until its next one (Constant interpolation)."""
    constant = bpy.types.Keyframe.bl_rna.properties["interpolation"].enum_items["CONSTANT"].value
    held, moving = set(), set()
    for curve in param_curves(scene, param_type):
        modes = np.empty(len(curve.keyframe_points), dtype=np.int32)
        curve.keyframe_points.foreach_get("interpolation", modes)
        frames = np.rint(keyframe_frames(curve))
        held.update(frames[modes == constant].astype(int).tolist())
        moving.update(frames[modes != constant].astype(int).tolist())
    return held - moving


def is_hold(scene, state, param_type: str, previous: int, frame: int, constant=None) -> bool:
    """True when the key at *frame* repeats the one at *previous* across a
    Constant segment. *constant* is :func:`constant_frames`, for a caller that
    asks of many keys."""
    if constant is None:
        constant = constant_frames(scene, param_type)
    return previous in constant and same_values(
        values_at(scene, state, param_type, previous),
        values_at(scene, state, param_type, frame),
    )


def keyframes(scene, state, param_type: str) -> list:
    """The schedule of *param_type* as rows for a client."""
    frames = key_frames(scene, param_type)
    constant = constant_frames(scene, param_type)
    return [
        {
            "frame": frame,
            "initial": i == 0,
            "use_hold": i > 0 and is_hold(
                scene, state, param_type, frames[i - 1], frame, constant),
            **values_at(scene, state, param_type, frame),
        }
        for i, frame in enumerate(frames)
    ]


def profile_entry(scene, state, param_type: str, start_frame: int) -> dict:
    """*param_type*'s curves as a scene profile's keyframe list, whose entries
    are joined by straight lines and whose first one is the slider's value at
    the starting frame.

    The curves are sampled once per frame, as the encoder samples them, so
    any interpolation reads back the same. Every keyed frame is kept, so are
    the others only where the curve bends, and the end of a flat run is a
    hold.
    """
    keys = set(key_frames(scene, param_type))
    last = max(keys, default=start_frame)
    frames = list(range(start_frame, max(last, start_frame) + 1))
    rows = [_components(values_at(scene, state, param_type, f)) for f in frames]
    kept = _drop_collinear(
        frames, {c: [row[c] for row in rows] for c in range(len(rows[0]))},
        always={i for i, f in enumerate(frames) if f in keys})
    entry = {"param_type": param_type, "keyframes": [{"frame": frames[0]}]}
    for previous, i in zip(kept, kept[1:]):
        key = {"frame": frames[i], "use_hold": all(
            _close(a, b) for a, b in zip(rows[previous], rows[i]))}
        if not key["use_hold"]:
            values = values_at(scene, state, param_type, frames[i])
            if param_type == "GRAVITY":
                key["gravity_value"] = values["gravity"]
            elif param_type == "WIND":
                key["wind_direction_value"] = values["wind_direction"]
                key["wind_strength_value"] = values["wind_strength"]
            else:
                key["scalar_value"] = values["value"]
        entry["keyframes"].append(key)
    return entry
