# File: encoder/scene_anim.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Sampling of Blender F-curves on the SCENE-level solver settings into the
# dyn_param schedule the solver already reads.
#
# This replaces the addon's own keyframe list. The artist keyframes the slider
# itself, the same gesture that drives a material parameter, and there is no
# second place to learn. The wire format is unchanged: the solver still reads
# `dyn_param.txt` and the frontend still builds it through `session.param.dyn`,
# so only the AUTHORING moved.
#
# Every value goes through the same transform the static encoder applies, per
# sample (`solver_gravity`, `solver_wind`). Gravity and wind are swapped into
# solver axes (they are physical, so World Scaling does not scale them), and
# wind is a direction times a strength. Sampling the raw slider and skipping that would ship a plausible
# number that means something else.
#
# Only the properties named in `SCENE_ANIM_KEYS` are sampled, and they are the
# only animatable State properties. Every other State property is read once,
# at the starting frame (Inactive Momentum Frames, for one, counts frames from
# the start of the solve and the solver reads its key as an on/off flag). A
# curve on any of them is refused before this sampler runs, by
# `curve_refusal.refuse_unsampled_curves`.

from ..utils import get_id_fcurves
from . import frame_to_time, solver_gravity, solver_wind
from .param_anim import _drop_collinear
from ..limits import step_size_refusal
from ...i18n.text import iface_


_STATE_PATH = "zozo_contact_solver.state."

# solver key -> the state properties it reads, and how they combine.
#
# `props` is what must be watched for an F-curve: a key is animated when ANY of
# its properties carries one, because wind is a direction and a strength and
# keyframing either one animates the result.
SCENE_ANIM_KEYS = {
    "gravity": {"props": ("gravity_3d",), "kind": "gravity"},
    "wind": {"props": ("wind_direction", "wind_strength"), "kind": "wind"},
    "air-density": {"props": ("air_density",), "kind": "scalar"},
    "air-friction": {"props": ("air_friction",), "kind": "scalar"},
    "isotropic-air-friction": {"props": ("vertex_air_damp",), "kind": "scalar"},
    "dt": {"props": ("step_size",), "kind": "scalar"},
}


# The scene settings an artist can keyframe, by the name the MCP tools give
# them (`set_scene_parameters` spells gravity_3d "gravity").
KEYABLE_SCENE_SETTINGS = {
    ("gravity" if prop == "gravity_3d" else prop): prop
    for spec in SCENE_ANIM_KEYS.values()
    for prop in spec["props"]
}

# Entry of the older scene-parameter keyframe list -> the solver key it drives.
_LIST_SOLVER_KEYS = {
    "GRAVITY": "gravity",
    "WIND": "wind",
    "AIR_DENSITY": "air-density",
    "AIR_FRICTION": "air-friction",
    "VERTEX_AIR_DAMP": "isotropic-air-friction",
    "STEP_SIZE": "dt",
}


# The keyframe types of the settings that Real Air has values of its own for.
REAL_AIR_REPLACES = ("AIR_DENSITY", "AIR_FRICTION")

# The keyframe type of each setting that another one can stand in for.
REPLACEABLE_SETTINGS = {
    "gravity": "GRAVITY", "gravity_3d": "GRAVITY",
    "air_density": "AIR_DENSITY", "air_friction": "AIR_FRICTION",
}


def setting_not_in_use(param_type: str, switched) -> str:
    """Why no keyframe of *param_type* is used, or "": another setting stands in
    for it. *switched* gives the value of a switch by its name."""
    if param_type == "GRAVITY" and switched("use_scene_gravity"):
        return iface_(
            "Take Gravity from Scene is on, so no gravity keyframe of the add-on "
            "is used; turn use_scene_gravity off first"
        )
    if param_type in REAL_AIR_REPLACES and switched("real_air"):
        setting = iface_("Air Drag") if param_type == "AIR_DENSITY" else iface_("Air Friction")
        return iface_(
            "Real Air is on, so no keyframe of {setting} is used; turn real_air "
            "off first"
        ).format(setting=setting)
    return ""


def keyed_scene_settings(scene) -> dict:
    """``{property: [F-curve]}`` for the keyframed scene settings of *scene*."""
    keyed = {}
    for fcurve in get_id_fcurves(scene):
        if fcurve.data_path.startswith(_STATE_PATH):
            prop = fcurve.data_path[len(_STATE_PATH):]
            if prop in KEYABLE_SCENE_SETTINGS.values():
                keyed.setdefault(prop, []).append(fcurve)
    return keyed


def keyed_write_refusal(scene, names) -> str | None:
    """Why a write to the scene settings *names* is refused, or None.

    A setting that carries keyframes on the timeline is driven by them, and
    the solve follows them in place of a static value. MCP's
    set_scene_parameters and the scripting API's ``solver.param`` read it
    here, so the two refuse the same writes in the same words.
    """
    keyed = sorted(name for name in keyed_scene_settings(scene) if name in names)
    if not keyed:
        return None
    return (
        iface_(
            "Keyframed on the timeline: {keyed}. The solve follows the keyframes, "
            "which replace a static value at the next frame; change them with "
            "set_scene_keyframe and remove_scene_keyframe instead. Nothing was "
            "written."
        ).format(keyed=', '.join(keyed))
    )


def unused_list_entry_reason(scene, state, param_type: str) -> str | None:
    """Why the encoder would not read a keyframe list entry of *param_type*.

    A keyframe on the setting itself replaces the list's schedule, and under
    Take Gravity from Scene neither is in use.
    """
    spec = SCENE_ANIM_KEYS.get(_LIST_SOLVER_KEYS.get(param_type))
    if spec is None:
        return None
    refusal = setting_not_in_use(param_type, lambda name: getattr(state, name))
    if refusal:
        return refusal
    keyed = [p for p in spec["props"] if p in keyed_scene_settings(scene)]
    if keyed:
        return (iface_(
            "{keyed} carries keyframes on the timeline, which replace the "
            "{param_type} schedule; edit them with set_scene_keyframe and "
            "remove_scene_keyframe, or remove them first"
        ).format(keyed=', '.join(keyed), param_type=param_type))
    return None


def _sample(curves_by_key, state, prop, frame, length):
    """`prop`'s value at `frame`: its F-curve where one exists, else the slider.

    A vector property keyframed on one component only is normal (gravity down
    a single axis), so each component falls back independently rather than the
    whole property falling back together.
    """
    static = getattr(state, prop)
    if length == 0:
        fc = curves_by_key.get((prop, 0))
        return float(fc.evaluate(frame)) if fc is not None else float(static)
    out = []
    for i in range(length):
        fc = curves_by_key.get((prop, i))
        out.append(float(fc.evaluate(frame)) if fc is not None else float(static[i]))
    return out


class ConstantCurve:
    """A curve that holds one value: what a key inserted on a property with
    no curve yet leaves behind, for ``wind_sample_refusal``'s *curves*."""

    def __init__(self, value: float):
        self.value = float(value)
        self.keyframe_points = ()

    def evaluate(self, _frame) -> float:
        return self.value


# A wind direction component past this is far from the length wind_refusal
# takes for zero, whatever the others are.
_AWAY = 1e-3


def _keeps_a_direction(by_prop, state) -> bool:
    """Whether some component of the wind direction is away from zero at every
    frame, told from its keys alone: all of one sign, joined by straight or
    held segments and flat outside them. Every edit of a wind schedule asks
    this, so reading each frame of the solve made long schedules slow."""
    import bpy  # pyright: ignore
    import numpy as np

    modes = bpy.types.Keyframe.bl_rna.properties["interpolation"].enum_items
    plain = [modes[name].value for name in ("CONSTANT", "LINEAR")]
    for index in range(3):
        fc = by_prop.get(("wind_direction", index))
        if fc is None:
            values = np.array([state.wind_direction[index]])
        elif isinstance(fc, ConstantCurve):
            values = np.array([fc.value])
        else:
            points = fc.keyframe_points
            kinds = np.empty(len(points), dtype=np.int32)
            points.foreach_get("interpolation", kinds)
            if fc.extrapolation != "CONSTANT" or fc.modifiers or not np.isin(kinds, plain).all():
                continue
            values = np.empty(2 * len(points), dtype=np.float32)
            points.foreach_get("co", values)
            values = values[1::2]
        if (values > _AWAY).all() or (values < -_AWAY).all():
            return True
    return False


def wind_sample_refusal(scene, state, curves=None, extra_frames=()) -> str | None:
    """Why the scene's wind, as Transfer reads it, is refused, or None.

    The static wind always ships, and a keyframed wind is sampled at every
    solve frame; both go through ``solver_wind``, which refuses a zero-length
    direction carrying a nonzero strength. This reads the same values at the
    same frames, and at every key of the two wind curves as well, so a key
    outside the current frame range is judged before the range moves over it.

    A call is judged before it writes: *state* may be a view with the call's
    values laid over it (``direction_pairs.Resulting``), *curves* maps
    ``(property, index)`` to the curve the call leaves there (an F-curve with
    the call's key in it, or a ``ConstantCurve``; one with no key left is no
    curve), and *extra_frames* adds the frames the call keys.
    """
    from ..direction_pairs import wind_refusal
    from . import resolve_start_frame

    by_prop = {}
    for fc in get_id_fcurves(scene):
        if fc.data_path.startswith(_STATE_PATH):
            prop = fc.data_path[len(_STATE_PATH):]
            if prop in ("wind_direction", "wind_strength"):
                by_prop[(prop, fc.array_index)] = fc
    by_prop.update(curves or {})
    by_prop = {
        key: fc for key, fc in by_prop.items()
        if isinstance(fc, ConstantCurve) or len(fc.keyframe_points)
    }
    # The static wind ships as the fields read at Transfer, which a curve
    # drives to its value at the current frame.
    current = scene.frame_current
    refusal = wind_refusal(
        "Wind",
        _sample(by_prop, state, "wind_direction", current, 3),
        _sample(by_prop, state, "wind_strength", current, 0),
    )
    if refusal or not by_prop or _keeps_a_direction(by_prop, state):
        return refusal
    start = resolve_start_frame(state)
    end = start + max(1, int(state.frame_count)) - 1
    keys = [float(kp.co[0]) for fc in by_prop.values() for kp in fc.keyframe_points]
    first, last = start, end
    if all(
        isinstance(fc, ConstantCurve)
        or (fc.extrapolation == "CONSTANT" and not fc.modifiers)
        for fc in by_prop.values()
    ):
        # Every curve is flat outside its keys, so the frames out there read
        # what the two ends of the solve read.
        first = max(start, int(min(keys, default=start)))
        last = min(end, int(max(keys, default=start)) + 1)
    frames = set(range(first, last + 1)) | {start, end}
    frames.update(float(f) for f in extra_frames)
    for fc in by_prop.values():
        frames.update(float(kp.co[0]) for kp in fc.keyframe_points)
    for frame in sorted(frames):
        direction = _sample(by_prop, state, "wind_direction", frame, 3)
        if max(map(abs, direction)) > _AWAY:
            continue
        strength = _sample(by_prop, state, "wind_strength", frame, 0)
        refusal = wind_refusal(
            iface_("The keyframed wind at frame {frame:g}").format(frame=frame), direction, strength)
        if refusal:
            return refusal
    return None


def encode_scene_param_anim(state, fps, start_frame, frame_count):
    """Sample every keyframed scene setting across the solve's frame range.

    Returns the `dyn_param` dict the frontend decoder already consumes:
    ``{solver_key: [(time_seconds, value_list, is_hold), ...]}``. `is_hold` is
    always False here, because a sampled curve carries its own shape and has
    nothing to hold.

    Empty when no scene setting is keyframed, which leaves the run on its
    static values.
    """
    import bpy  # pyright: ignore

    curves = get_id_fcurves(bpy.context.scene)
    if not curves:
        return {}
    by_prop = {}
    for fc in curves:
        if not fc.data_path.startswith(_STATE_PATH):
            continue
        prop = fc.data_path[len(_STATE_PATH):]
        by_prop[(prop, fc.array_index)] = fc
    if not by_prop:
        return {}

    frames = [start_frame + i for i in range(max(1, int(frame_count)))]
    lengths = {
        p: getattr(state.bl_rna.properties[p], "array_length", 0)
        for spec in SCENE_ANIM_KEYS.values()
        for p in spec["props"]
    }

    series = {}
    for key, spec in SCENE_ANIM_KEYS.items():
        watched = spec["props"]
        if not any((p, i) in by_prop for p in watched for i in range(4)):
            continue
        # Under Take Gravity from Scene the add-on's Gravity field is not in
        # use, so neither are its keyframes (`resolve_gravity_3d`).
        if spec["kind"] == "gravity" and state.use_scene_gravity:
            continue
        # Real Air has its own values, which stay the same over the solve.
        if state.real_air and key in (_LIST_SOLVER_KEYS[k] for k in REAL_AIR_REPLACES):
            continue
        values = []
        for frame in frames:
            read = {p: _sample(by_prop, state, p, frame, lengths[p]) for p in watched}
            kind = spec["kind"]
            if kind == "gravity":
                values.append(solver_gravity(read["gravity_3d"]))
            elif kind == "wind":
                values.append(solver_wind(
                    read["wind_direction"], read["wind_strength"],
                    iface_("The keyframed wind at frame {frame}").format(frame=frame)))
            else:
                if key == "dt":
                    # An F-curve is evaluated past the field's maximum, and a
                    # Bezier handle can overshoot between keys inside it.
                    refusal = step_size_refusal(
                        read[watched[0]], iface_("The keyframed Step Size at frame {frame}").format(frame=frame))
                    if refusal is not None:
                        raise ValueError(refusal)
                values.append([read[watched[0]]])
        series[key] = values

    if not series:
        return {}

    # One shared sample set, so a scene animating gravity and wind together
    # ships one time list rather than two that drift apart. A sample is kept
    # when any key needs it.
    times = [max(0.0, frame_to_time(f, fps, start_frame)) for f in frames]
    flat = {}
    for key, values in series.items():
        width = len(values[0])
        for c in range(width):
            flat[f"{key}:{c}"] = [v[c] for v in values]
    keep = _drop_collinear(times, flat)

    out = {}
    for key, values in series.items():
        out[key] = [(times[i], values[i], False) for i in keep]
    return out
