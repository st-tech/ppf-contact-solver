# File: sew_first.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# Sew First: for the first frames of a simulation the seams draw together at an
# even pace while the cloth keeps still, and gravity, wind and force fields wait.
# The artist's own keyframes of them are not touched.
#
# The solver has no figure in motion to sew on, so a body that starts to move
# before the sewing is over is named by the start check.

import numpy as np

# Meters a captured point goes before the body counts as moving.
_STILL = 1e-4

# A seam open by no more than this, in meters of real cloth, is sewn: a loaded
# stitch gives by a few millimeters.
_SEWN = 0.005

# The last answer of `found`: "key" and "early".
_found: dict = {"key": None, "early": []}


def frames(scene) -> int:
    """The frames *scene* sews for, 0 without a Shell group to sew."""
    from ..models.groups import get_addon_data, iterate_active_object_groups

    if not any(g.object_type == "SHELL" for g in iterate_active_object_groups(scene)):
        return 0
    return int(get_addon_data(scene).state.sew_first_frames)


def still_frames(scene) -> int:
    """The frames the cloth carries no momentum for: those of Sew First and
    those of Inactive Momentum Frames run side by side."""
    from ..models.groups import get_addon_data, iterate_active_object_groups

    if not any(g.object_type == "SHELL" for g in iterate_active_object_groups(scene)):
        return 0
    return max(frames(scene), int(get_addon_data(scene).state.inactive_momentum_frames))


def solver_params(scene, fps: float) -> dict:
    """What the solver is told, the one place that names its keys: how long the
    cloth keeps still, how long the seams take to draw together, and from when
    the seams that weld once closed do so. All are seconds; the decoder makes
    the first two into schedules."""
    from . import seam_joins

    still, sewing = still_frames(scene), frames(scene)
    out = {}
    if still:
        out["inactive-momentum"] = still / fps
    if sewing:
        out["stitch-closing"] = sewing / fps
        # From when every seam is to be closed, those that weld then do.
        if seam_joins.entries(scene):
            out["stitch-join-time"] = sewing / fps
    return out


def one_second(state) -> int:
    """The frames of one second of the animation, which the panel starts with."""
    from .encoder import resolve_fps

    top = state.bl_rna.properties["sew_first_frames"].hard_max
    return min(max(1, round(resolve_fps(state))), top)


def _movers(obj):
    """*obj* and what carries it: its parents and the targets of constraints."""
    seen, left = [], [obj]
    while left:
        one = left.pop()
        if one is None or one in seen:
            continue
        seen.append(one)
        left.append(one.parent)
        left.extend(getattr(c, "target", None) for c in one.constraints)
    return seen


def _curves(obj) -> list:
    """The curves that move *obj* as a whole."""
    from .utils import get_id_fcurves

    return [fc for one in _movers(obj) for fc in get_id_fcurves(one)
            if any(word in fc.data_path for word in ("location", "rotation", "scale"))]


def _keys_of(curves) -> int:
    """A number that changes with any key of *curves*."""
    found = []
    for fc in curves:
        for part in ("co", "handle_left", "handle_right"):
            values = np.empty(2 * len(fc.keyframe_points), dtype=np.float32)
            fc.keyframe_points.foreach_get(part, values)
            found.append(values.tobytes())
        found.append((fc.data_path, fc.array_index, fc.extrapolation, fc.mute, len(fc.modifiers)))
    return hash(tuple(found))


def _first_motion(obj, assigned, start: int, count: int):
    """The first frame after *start*, at most *count* later, that *obj* is not
    where it was, or None. In the order Transfer reads a body's motion: its
    capture, then keyframes, then the group's operations. It never steps the
    timeline, so a driver or an NLA strip is not seen."""
    from .pc2 import get_static_deform_cache, has_static_deform_animation

    if has_static_deform_animation(obj):
        cache = get_static_deform_cache(obj)
        for k in range(1, min(count, len(cache) - 1) + 1):
            if float(np.abs(cache[k] - cache[0]).max(initial=0.0)) > _STILL:
                return start + k
        return None
    curves = _curves(obj)
    if curves:
        at = [fc.evaluate(start) for fc in curves]
        for k in range(1, count + 1):
            if any(abs(fc.evaluate(start + k) - was) > _STILL for fc, was in zip(curves, at)):
                return start + k
        return None
    begins = [int(op.frame_start) + 1 for op in assigned.static_ops if op.frame_start < start + count]
    return min(begins, default=None)


def moves_early(scene) -> list:
    """``{"object", "frame"}`` of each body that starts to move while the seams
    are still being sewn, the first one first."""
    from ..models.groups import get_addon_data, iterate_active_object_groups
    from .encoder import resolve_start_frame
    from .uuid_registry import get_object_by_uuid

    count = frames(scene)
    if not count:
        return []
    start = resolve_start_frame(get_addon_data(scene).state)
    out = []
    for group in iterate_active_object_groups(scene):
        if group.object_type != "STATIC":
            continue
        for assigned in group.assigned_objects:
            obj = get_object_by_uuid(assigned.uuid) if assigned.included and assigned.uuid else None
            frame = None if obj is None else _first_motion(obj, assigned, start, count)
            if frame is not None:
                out.append({"object": obj.name, "frame": frame})
    return sorted(out, key=lambda item: item["frame"])


def found(scene, epoch: int) -> list:
    """:func:`moves_early` as the panel shows it. *epoch* counts the object
    updates seen so far."""
    from ..models.groups import get_addon_data, iterate_active_object_groups
    from .encoder import resolve_start_frame
    from .pc2 import get_static_deform_cache
    from .uuid_registry import get_object_by_uuid

    # A key, an operation or a capture may change without an update of the object.
    bodies = []
    for group in iterate_active_object_groups(scene):
        for assigned in group.assigned_objects if group.object_type == "STATIC" else ():
            obj = get_object_by_uuid(assigned.uuid) if assigned.included and assigned.uuid else None
            if obj is not None:
                bodies.append((assigned.uuid, id(get_static_deform_cache(obj)), _keys_of(_curves(obj)),
                               tuple(int(op.frame_start) for op in assigned.static_ops)))
    key = scene.session_uid, epoch, frames(scene), resolve_start_frame(get_addon_data(scene).state), tuple(bodies)
    if _found["key"] != key:
        _found["key"], _found["early"] = key, moves_early(scene)
    return _found["early"]


def open_seam(state, response) -> dict | None:
    """The widest seam the solver has left open, ``{"object", "mm"}``: the piece
    at it, None when the solver has no name for it, and how far, in millimeters
    of real cloth. None without stitches, while the seams still draw together,
    and when all are closed."""
    from .encoder import resolve_world_scaling

    widest = response.get("stitch_gap")
    # "closing" is 0 once every seam is to be closed, in the frame the gap is of.
    if widest is None or widest["closing"] > 0.0:
        return None
    gap = widest["gap"] * resolve_world_scaling(state)
    if gap <= _SEWN:
        return None
    return {"object": widest["object"], "mm": round(1000.0 * gap, 1)}
