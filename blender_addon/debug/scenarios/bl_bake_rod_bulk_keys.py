# File: scenarios/bl_bake_rod_bulk_keys.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# BAKING A ROD NO LONGER PAYS THE SQUARE OF ITS POINTS ONCE FOR EVERY FRAME.
#
# Bake Animation keys a curve's control points, one curve for each coordinate
# of each point (nine for a bezier point). It did that frame by frame with
# ``keyframe_insert``, which looks its curve up among all the object's: a
# rod of 6400 points took 2.2 s a frame in one unbroken step, and the noodle
# example (121 strands of 961 points) never finished, with the window frozen
# throughout. The keys are now written a point at a time, every frame at once,
# from the cache, in slices that hand the event loop back. Blender still checks
# each new curve against the object's others, so making them grows with the
# square of their number, but that is paid once and not once a frame; a bake
# over a limit of curves or keys is refused.
#
# No solver runs: the cache is a made-up array put where the fetch puts it, so
# the keys can be compared to the ones ``keyframe_insert`` writes.
#
#   A. same_keys_as_keyframe_insert -- a bezier spline and a poly spline baked
#      the new way carry the same curves, with the same keys, handle types and
#      interpolation, as a copy keyed the old way, and the points end on the
#      last frame.
#   B. existing_animation_is_keyed_over -- a curve with a key of its own on a
#      baked frame ends with the baked value there, and the same curves as
#      the old way.
#   C. calls_are_short_and_progress_runs_to_the_end -- on a many-point rod no
#      call takes more than a fraction of a second, ``frames_done`` never goes
#      back and ends at the frame count.
#   D. faster_than_keying_frame_by_frame -- 800 points over 30 frames take
#      under a third of the time the frame-by-frame keying took.
#   E. abort_removes_what_was_written -- a bake stopped half way leaves the
#      curves the object had and none of the new ones.
#   F. too_many_keyframes_is_refused -- a bake past the key limit, or the
#      limit of animation curves, is refused before anything is written, and
#      under them it is not.
#   G. bake_tools_state_the_limits -- the MCP bake tools' descriptions name
#      both limits, as the refusal applies them.
#   H. edit_between_slices_stops_the_bake -- points added to the curve after
#      the first slice stop the bake with a reason, and the abort removes
#      what it wrote.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_BODY = r"""
import time
import traceback

import numpy as np

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

dh = DriverHelpers(pkg, result)
mod = lambda name: __import__(pkg + "." + name, fromlist=["_"])
bake = mod("ui.dynamics.bake_ops")
utils = mod("core.utils")
registry = mod("core.uuid_registry")

FRAMES = 6
START = 4
rng = np.random.default_rng(7)


def make_curve(name, bezier_points=3, poly_points=2):
    cu = bpy.data.curves.new(name, "CURVE")
    sp = cu.splines.new("BEZIER")
    sp.bezier_points.add(bezier_points - 1)
    for i, bp in enumerate(sp.bezier_points):
        bp.co = (i, 0, 0)
        bp.handle_left_type = "FREE"
        bp.handle_right_type = "FREE"
        bp.handle_left = (i - 0.3, 0, 0)
        bp.handle_right = (i + 0.3, 0, 0)
    if poly_points:
        pl = cu.splines.new("POLY")
        pl.points.add(poly_points - 1)
        for i, pt in enumerate(pl.points):
            pt.co = (i, 2, 0, 1)
    obj = bpy.data.objects.new(name, cu)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def n_columns(obj):
    return sum(3 * len(s.bezier_points) if s.type == "BEZIER" else len(s.points)
               for s in obj.data.splines)


def entry_for(obj, cache):
    return {
        "obj_uuid": registry.get_or_create_object_uuid(obj),
        "obj_type": "CURVE", "obj_name": obj.name, "n_frames": cache.shape[0],
        "frames_done": 0, "start_frame": START, "cache": cache,
        "pre_fcurves": bake._snapshot_fcurves(obj),
        "handle_snapshot": bake._snapshot_bezier_handles(obj),
        "layout": bake._curve_layout(obj),
    }


def give_back(obj, entry):
    # What the job does before it reads or removes the keys it wrote.
    if "detached" in entry:
        bake._attach_action(entry, obj)


def bake_new(obj, cache, slice_times=None, progress=None):
    entry = entry_for(obj, cache)
    while entry["frames_done"] < entry["n_frames"]:
        t0 = time.perf_counter()
        bake._process_one_frame(entry)
        if slice_times is not None:
            slice_times.append(time.perf_counter() - t0)
        if progress is not None:
            progress.append(entry["frames_done"])
    give_back(obj, entry)
    return entry


def bake_old(obj, cache):
    # What the bake did before: every point, every frame, keyframe_insert.
    for f in range(cache.shape[0]):
        frame = f + START
        cv = 0
        for spline in obj.data.splines:
            if spline.type == "BEZIER":
                for bp in spline.bezier_points:
                    bp.handle_left = cache[f][cv]; cv += 1
                    bp.co = cache[f][cv]; cv += 1
                    bp.handle_right = cache[f][cv]; cv += 1
                    bp.keyframe_insert("co", frame=frame)
                    bp.keyframe_insert("handle_left", frame=frame)
                    bp.keyframe_insert("handle_right", frame=frame)
            else:
                for pt in spline.points:
                    c = cache[f][cv]; cv += 1
                    pt.co[0] = float(c[0]); pt.co[1] = float(c[1]); pt.co[2] = float(c[2])
                    pt.keyframe_insert("co", frame=frame)


def keys_of(obj):
    out = {}
    for fc in utils.get_id_fcurves(obj.data):
        out[(fc.data_path, fc.array_index)] = [
            (round(kp.co[0], 4), round(kp.co[1], 4), kp.interpolation,
             kp.handle_left_type, kp.handle_right_type,
             round(kp.handle_left[1], 3), round(kp.handle_right[1], 3))
            for kp in fc.keyframe_points]
    return out


def pose_of(obj):
    out = []
    for sp in obj.data.splines:
        if sp.type == "BEZIER":
            for bp in sp.bezier_points:
                out += [tuple(round(v, 4) for v in (*bp.handle_left, *bp.co, *bp.handle_right))]
        else:
            for pt in sp.points:
                out += [tuple(round(v, 4) for v in pt.co)]
    return out


def differences(a, b):
    bad = []
    for key in sorted(set(a) | set(b)):
        if key not in a or key not in b:
            bad.append(("missing", key))
        elif a[key] != b[key]:
            bad.append(("differs", key, a[key][:2], b[key][:2]))
    return bad[:4]


try:
    # ---- A ----
    cache = rng.random((FRAMES, 3 * 3 + 2, 3)).astype(np.float32)
    new = make_curve("RodNew")
    old = make_curve("RodOld")
    bake._force_bezier_free(new)
    bake._force_bezier_free(old)
    bake_new(new, cache)
    bake_old(old, cache)
    ka, kb = keys_of(new), keys_of(old)
    diff = differences(ka, kb)
    pose_ok = pose_of(new) == pose_of(old)
    dh.record("A_same_keys_as_keyframe_insert",
              len(ka) == len(kb) and len(ka) > 0 and not diff and pose_ok,
              {"curves_new": len(ka), "curves_old": len(kb), "differences": diff,
               "pose_equal": pose_ok})

    # ---- B ----
    new = make_curve("RodNewB")
    old = make_curve("RodOldB")
    for o in (new, old):
        bake._force_bezier_free(o)
        o.data.splines[0].bezier_points[0].keyframe_insert("co", frame=START)
        o.data.splines[0].bezier_points[0].co = (9.0, 9.0, 9.0)
        o.data.splines[0].bezier_points[0].keyframe_insert("co", frame=START)
    cache_b = rng.random((FRAMES, 11, 3)).astype(np.float32)
    bake_new(new, cache_b)
    bake_old(old, cache_b)
    diff = differences(keys_of(new), keys_of(old))
    first = keys_of(new)[("splines[0].bezier_points[0].co", 0)][0]
    dh.record("B_existing_animation_is_keyed_over",
              not diff and abs(first[1] - float(cache_b[0][1][0])) < 1e-4,
              {"differences": diff, "first_key": first,
               "baked_value": float(cache_b[0][1][0])})

    # ---- C and D ----
    def timed(points, frames, old=False):
        rod = make_curve(f"Rod{points}{'o' if old else 'n'}", bezier_points=points,
                         poly_points=0)
        bake._force_bezier_free(rod)
        data = rng.random((frames, 3 * points, 3)).astype(np.float32)
        times, progress = [], []
        t0 = time.perf_counter()
        if old:
            bake_old(rod, data)
        else:
            bake_new(rod, data, times, progress)
        return time.perf_counter() - t0, (max(times) if times else 0.0), progress

    _, big_step, progress = timed(800, 10)
    dh.record("C_calls_are_short_and_progress_runs_to_the_end",
              big_step < 0.5 and progress == sorted(progress) and progress[-1] == 10
              and len(progress) > 1,
              {"longest_call_s": round(big_step, 3), "calls": len(progress),
               "last": progress[-1]})
    new_total, _, _ = timed(800, 30)
    old_total, _, _ = timed(800, 30, old=True)
    dh.record("D_faster_than_keying_frame_by_frame", old_total > 3.0 * new_total,
              {"new_s": round(new_total, 2), "old_s": round(old_total, 2),
               "speedup": round(old_total / max(new_total, 1e-6), 1)})

    # ---- E ----
    rod = make_curve("RodAbort")
    bake._force_bezier_free(rod)
    rod.data.splines[0].bezier_points[0].keyframe_insert("co", frame=1)
    before = set(keys_of(rod))
    cache_e = rng.random((FRAMES, 11, 3)).astype(np.float32)
    entry = entry_for(rod, cache_e)
    bake._process_one_frame(entry)
    give_back(rod, entry)
    wrote = len(keys_of(rod)) > len(before)
    bake._abort_curve_entry(rod, entry)
    after = set(keys_of(rod))
    dh.record("E_abort_removes_what_was_written", wrote and after == before,
              {"wrote_something": wrote, "before": len(before), "after": len(after)})

    # ---- F ----
    rod = make_curve("RodLimit")
    entry = entry_for(rod, cache_e)
    queue = [entry]
    keys = bake.curve_key_count(rod, FRAMES)
    fine = bake._curve_key_refusal(queue)
    saved = bake._CURVE_KEY_LIMIT
    saved_curves = bake._CURVE_LIMIT
    bake._CURVE_KEY_LIMIT = keys - 1
    try:
        refused = bake._curve_key_refusal(queue)
    finally:
        bake._CURVE_KEY_LIMIT = saved
    bake._CURVE_LIMIT = bake.curve_fcurve_count(rod) - 1
    try:
        refused_curves = bake._curve_key_refusal(queue)
    finally:
        bake._CURVE_LIMIT = saved_curves
    dh.record("F_too_many_keyframes_is_refused",
              fine == "" and "keyframes" in refused and "keyframes" in refused_curves
              and keys == (3 * 9 + 2 * 4) * FRAMES,
              {"keys": keys, "under_limit": fine, "over_key_limit": refused,
               "over_curve_limit": refused_curves})

    # ---- G ----
    described = {t["name"]: t["description"]
                 for t in mod("mcp.tool_schemas").get_tools_list()}
    limits = [f"{bake._CURVE_LIMIT:,}", f"{bake._CURVE_KEY_LIMIT:,}"]
    missing = {name: [n for n in limits if n not in described[name]]
               for name in ("bake_group_animation", "bake_all_animation")}
    dh.record("G_bake_tools_state_the_limits", not any(missing.values()),
              {"limits": limits, "missing": missing})

    # ---- H ----
    rod = make_curve("RodEdited", bezier_points=800, poly_points=0)
    bake._force_bezier_free(rod)
    cache_g = rng.random((10, 3 * 800, 3)).astype(np.float32)
    entry = entry_for(rod, cache_g)
    bake._process_one_frame(entry)
    partway = 0 < entry["frames_done"] < entry["n_frames"]
    rod.data.splines[0].bezier_points.add(1)
    stopped = ""
    try:
        bake._process_one_frame(entry)
    except ValueError as exc:
        stopped = str(exc)
    give_back(rod, entry)
    bake._abort_curve_entry(rod, entry)
    dh.record("H_edit_between_slices_stops_the_bake",
              partway and "added or removed" in stopped and not keys_of(rod),
              {"partway": partway, "refusal": stopped, "left": len(keys_of(rod))})

except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
