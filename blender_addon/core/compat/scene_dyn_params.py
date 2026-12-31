# File: core/compat/scene_dyn_params.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# One-shot conversion of the addon's own scene-parameter keyframe list into
# real Blender F-curves.
#
# The list was a second place to author keyframes, with its own UI, its own
# hold semantics and no presence on the timeline. Everything it expressed is
# expressible as an F-curve on the slider it drove, so the list is converted
# and cleared: after this the artist keyframes the slider, the same gesture
# that drives a material parameter.
#
# Conversion is lossless for what the list could say. A HOLD keyframe repeats
# the previous value, which is a CONSTANT interpolation segment, so it becomes
# one rather than being flattened into a linear ramp.


# Legacy param_type -> the state property that now carries its curve, and the
# keyframe field the legacy entry stored it in.
_LEGACY = {
    "GRAVITY": ("gravity_3d", "gravity_value", 3),
    "WIND": ("wind_direction", "wind_direction_value", 3),
    "AIR_DENSITY": ("air_density", "scalar_value", 0),
    "AIR_FRICTION": ("air_friction", "scalar_value", 0),
    "VERTEX_AIR_DAMP": ("vertex_air_damp", "scalar_value", 0),
    "STEP_SIZE": ("step_size", "scalar_value", 0),
}


def count_legacy_dyn_params(scene) -> int:
    """How many legacy entries are still waiting to be converted."""
    root = getattr(scene, "zozo_contact_solver", None)
    state = getattr(root, "state", None)
    items = getattr(state, "dyn_params", None)
    if not items:
        return 0
    return sum(1 for item in items if len(item.keyframes) >= 2)


def convert_legacy_dyn_params(scene, *, least: int = 2) -> str:
    """Convert every legacy entry to F-curves and remove it from the list.

    The legacy first entry is the slider's own value in effect at the starting
    frame (``resolve_start_frame``), whatever frame it stores, which is how the
    encoder reads it, so its key lands on the starting frame. An entry with a
    later keyframe at or before the starting frame has no faithful F-curve (the
    key would sort ahead of the one standing for time zero), so it is left in
    the list, where the encoder refuses it by name at Transfer.

    A list entry of one keyframe never reached the solver, so an opened file's
    is not converted. A scene profile's stands for a setting keyed once, and is
    converted with *least* 1.

    Returns a human-readable summary, empty when there was nothing to do.
    """
    from ...models.groups import owner_data_path
    from ..encoder import resolve_start_frame

    root = getattr(scene, "zozo_contact_solver", None)
    state = getattr(root, "state", None)
    items = getattr(state, "dyn_params", None)
    if not items:
        return ""
    start_frame = resolve_start_frame(state)

    converted = []
    kept = []
    kept_indices = set()
    for item_index, item in enumerate(items):
        spec = _LEGACY.get(item.param_type)
        if spec is None or len(item.keyframes) < least:
            continue
        if any(int(kf.frame) <= start_frame for kf in list(item.keyframes)[1:]):
            kept.append(item.param_type)
            kept_indices.add(item_index)
            continue
        prop, value_field, length = spec
        for index, kf in enumerate(item.keyframes):
            frame = start_frame if index == 0 else int(kf.frame)
            if index == 0:
                # The legacy first entry means "the slider's current value at
                # the starting frame", so key the slider as it stands.
                pass
            elif kf.use_hold:
                # Hold repeats the previous value. Setting the slider back to
                # what the previous key holds and marking that key CONSTANT is
                # the F-curve that means the same thing.
                pass
            else:
                if length:
                    setattr(state, prop, tuple(getattr(kf, value_field)))
                else:
                    setattr(state, prop, float(kf.scalar_value))
            scene.keyframe_insert(
                data_path=owner_data_path(state, prop), frame=frame)

        # WIND kept its strength in a separate legacy field, so it needs its
        # own curve or the direction would animate against a frozen strength.
        if item.param_type == "WIND":
            for index, kf in enumerate(item.keyframes):
                if index and not kf.use_hold:
                    state.wind_strength = float(kf.wind_strength_value)
                scene.keyframe_insert(
                    data_path=owner_data_path(state, "wind_strength"),
                    frame=start_frame if index == 0 else int(kf.frame),
                )

        _apply_linear_interpolation(scene, state, item, prop, start_frame)
        _apply_hold_interpolation(scene, state, item, prop)
        converted.append(item.param_type)

    if converted:
        _settle_to_curves(scene, state)
        # Everything but a kept entry goes: an entry with fewer than two
        # keyframes never reached the solver, so it carries nothing to keep.
        for item_index in reversed(range(len(items))):
            if item_index not in kept_indices:
                items.remove(item_index)
        state.dyn_params_index = -1
    summary = []
    if converted:
        summary.append(
            "converted %d scene keyframe list(s) to F-curves: %s"
            % (len(converted), ", ".join(converted))
        )
    if kept:
        summary.append(
            "left %d scene keyframe list(s) unconverted, each with a keyframe "
            "at or before the starting frame %d: %s"
            % (len(kept), start_frame, ", ".join(kept))
        )
    return "; ".join(summary)


def _apply_linear_interpolation(scene, state, item, prop, start_frame):
    """The solver ramps linearly between a list's entries, so each converted
    key is Linear rather than the preferences' default for a new key."""
    from ..utils import get_id_fcurves

    props = (prop, "wind_strength") if item.param_type == "WIND" else (prop,)
    paths = {f"zozo_contact_solver.state.{name}" for name in props}
    frames = {start_frame} | {int(kf.frame) for kf in list(item.keyframes)[1:]}
    for curve in get_id_fcurves(scene):
        if curve.data_path not in paths:
            continue
        for point in curve.keyframe_points:
            if int(round(point.co[0])) in frames:
                point.interpolation = "LINEAR"
        curve.update()


def _apply_hold_interpolation(scene, state, item, prop):
    """Mark the keys a legacy HOLD produced as CONSTANT.

    A hold said "keep the previous value until here". On an F-curve that is a
    constant-interpolation segment; leaving it linear would ramp through values
    the legacy schedule never produced.
    """
    from ..utils import get_id_fcurves

    props = (prop, "wind_strength") if item.param_type == "WIND" else (prop,)
    paths = {f"zozo_contact_solver.state.{name}" for name in props}
    holds = {int(kf.frame) for i, kf in enumerate(item.keyframes)
             if i and kf.use_hold}
    if not holds:
        return
    for curve in get_id_fcurves(scene):
        if curve.data_path not in paths:
            continue
        points = sorted(curve.keyframe_points, key=lambda k: k.co[0])
        for hold_frame in holds:
            # Interpolation belongs to the key a segment STARTS at, so
            # the key that must go constant is the one BEFORE the hold,
            # not the hold's own. Marking the hold instead would flatten
            # the segment AFTER it, freezing a value the legacy
            # schedule meant to move.
            previous = None
            for point in points:
                if point.co[0] < hold_frame:
                    previous = point
                else:
                    break
            if previous is not None:
                previous.interpolation = "CONSTANT"


def _settle_to_curves(scene, state):
    """Give every keyed scene setting the value its curve holds at the current
    frame. Building the keys wrote each slider with the last key's value, and
    Blender evaluates an animated property only when the frame changes, so
    without this the slider read that last value (a wind of strength 1 beside
    a curve at 0) until the next frame change moved it, which a Transfer's
    encode does."""
    from ..utils import get_id_fcurves

    prefix = "zozo_contact_solver.state."
    frame = scene.frame_current
    for curve in get_id_fcurves(scene):
        if not curve.data_path.startswith(prefix) or not len(curve.keyframe_points):
            continue
        prop = curve.data_path[len(prefix):]
        if prop not in state.bl_rna.properties:
            # A curve of a setting this add-on no longer has (a file from an
            # older version) or of a nested path: it drives no slider here.
            continue
        value = float(curve.evaluate(frame))
        if state.bl_rna.properties[prop].is_array:
            current = list(getattr(state, prop))
            current[curve.array_index] = value
            setattr(state, prop, tuple(current))
        else:
            setattr(state, prop, value)


def convert_waiting_dyn_params(scene) -> str:
    """The load step: nothing when no list waits."""
    return convert_legacy_dyn_params(scene) if count_legacy_dyn_params(scene) else ""
