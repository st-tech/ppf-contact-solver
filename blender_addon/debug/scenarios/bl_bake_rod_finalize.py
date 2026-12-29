# File: scenarios/bl_bake_rod_finalize.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# THE END OF A ROD BAKE DOES NOT FREEZE THE WINDOW.
#
# A finished bake sets every key of a baked curve to LINEAR. It did that one
# key at a time in one unbroken step: 10 million keys took 5 s and 40 million
# took 22 s, with the window frozen. The keys are now written a curve at a
# time in bulk, in steps. Keying over a curve the object already animated
# recalculated its handles at every insert, which grew with the square of the
# frame count (0.7 s a curve at 4000 frames).
#
# No solver runs: the cache is a made-up array put where the fetch puts it.
#
#   A. steps_come_between_curves -- the finalize hands control back while the
#      curves of one object are still part linear.
#   B. every_key_is_linear -- the baked curves and the one the artist had keyed
#      end LINEAR, and the object leaves its group and loses its cache.
#   C. closed_between_curves_keeps_the_object -- a finalize closed part way
#      leaves the object with its cache and in its group.
#   D. a_failing_curve_keeps_the_object -- a write that raises is reported and
#      the object keeps its cache and its place.
#   E. keys_written_over_are_fast -- every insert over an existing curve leaves
#      the handles for the one update that follows.
#
# bl_bake_rod_finalize_yields covers the event loop on a platform that has one.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


SCENE = r"""
import os
import struct
import traceback

import numpy as np

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

dh = DriverHelpers(pkg, result)
mod = lambda name: __import__(pkg + "." + name, fromlist=["_"])
bake = mod("ui.dynamics.bake_ops")
utils = mod("core.utils")
pc2 = mod("core.pc2")
stepped = mod("core.stepped")
groups = mod("models.groups")

FRAMES = 5
POINTS = 4


def build():
    bpy.ops.wm.read_homefile(use_factory_startup=True)
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    directory = os.path.dirname(PROBE_DIR)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(directory, "rod_finalize.blend"))
    cu = bpy.data.curves.new("Rod", "CURVE")
    sp = cu.splines.new("POLY")
    sp.points.add(POINTS - 1)
    for i, pt in enumerate(sp.points):
        pt.co = (i, 0, 0, 1)
    obj = bpy.data.objects.new("Rod", cu)
    bpy.context.scene.collection.objects.link(obj)
    dh.api.solver.create_group("R", "ROD").add("Rod")
    # A curve the artist had keyed, on a property the bake does not write.
    for frame in (1, FRAMES):
        sp.points[0].radius = float(frame)
        cu.keyframe_insert("splines[0].points[0].radius", frame=frame)
    for fc in utils.get_id_fcurves(cu):
        for kp in fc.keyframe_points:
            kp.interpolation = "BEZIER"
    path = pc2.get_pc2_path(pc2.object_pc2_key(obj))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<12siiffi", b"POINTCACHE2\0", 1, POINTS, 1.0, 1.0, FRAMES))
        rng = np.random.default_rng(3)
        f.write(rng.random((FRAMES, POINTS, 3)).astype(np.float32).tobytes())
    pc2.load_curve_cache(pc2.object_pc2_key(obj))
    bpy.context.scene.frame_end = FRAMES
    return obj


def members():
    group = groups.get_addon_data(bpy.context.scene).object_group_0
    return [a.name for a in group.assigned_objects]


def cache_exists():
    obj = bpy.data.objects["Rod"]
    return os.path.exists(pc2.get_pc2_path(pc2.object_pc2_key_readonly(obj)))


def kinds():
    obj = bpy.data.objects["Rod"]
    return [sorted({k.interpolation for k in fc.keyframe_points})
            for fc in utils.get_id_fcurves(obj.data)]
"""


_DRIVER_BODY = SCENE + r"""
def keyed():
    build()
    queue = bake._build_queue(bpy.context)
    ok, error = bake._start_job(queue, "all")
    assert ok, error
    while bake._tick_job():
        pass


try:
    real_budget = utils._LINEAR_KEYS
    utils._LINEAR_KEYS = 1

    # ---- A and B ----
    keyed()
    curves = len(kinds())
    steps = bake._finalize_steps(bpy.context, stepped.Job(""))
    seen = []
    try:
        while True:
            next(steps)
            linear = sum(1 for k in kinds() if k == ["LINEAR"])
            seen.append((linear, cache_exists(), members()))
    except StopIteration as stop:
        returned = stop.value
    bake._reset_job()
    part = [s for s in seen if 0 < s[0] < curves]
    dh.record("A_steps_come_between_curves",
              curves == 4 * POINTS + 1 and len({s[0] for s in part}) >= curves - 2
              and all(s[1] and s[2] == ["Rod"] for s in part),
              {"curves": curves, "linear_at_steps": [s[0] for s in seen]})
    after = kinds()
    dh.record("B_every_key_is_linear",
              after == [["LINEAR"]] * curves and members() == []
              and not cache_exists() and returned == (1, FRAMES),
              {"kinds": after, "members": members(), "returned": str(returned)})

    # ---- C ----
    keyed()
    job = stepped.Job("")
    steps = bake._finalize_steps(bpy.context, job)
    while not any(k == ["LINEAR"] for k in kinds()):
        next(steps)
    steps.close()
    bake._reset_job()
    dh.record("C_closed_between_curves_keeps_the_object",
              members() == ["Rod"] and cache_exists(),
              {"members": members(), "cache": cache_exists()})

    # ---- D ----
    keyed()
    real = utils.set_linear_keys

    def raising(fcurve):
        raise RuntimeError("injected")

    utils.set_linear_keys = raising
    try:
        stepped.drain(bake._finalize_steps(bpy.context, stepped.Job("")))
        failures = list(bake._bake_job["cleanup_failures"])
    finally:
        utils.set_linear_keys = real
        bake._reset_job()
    dh.record("D_a_failing_curve_keeps_the_object",
              failures == ["Rod: injected"] and members() == ["Rod"]
              and cache_exists(),
              {"failures": failures, "members": members()})
    utils._LINEAR_KEYS = real_budget

    # ---- E ----
    calls = []

    class Points:
        def insert(self, frame, value, options=set()):
            calls.append(("insert", frame, value, sorted(options)))

    class Curve:
        keyframe_points = Points()

        def update(self):
            calls.append(("update",))

    class Bag:
        def find(self, path, index):
            return Curve()

    # The keys written over are kept for an abort before the first insert.
    real_snapshot = bake._snapshot_keys
    bake._snapshot_keys = lambda fc: calls.append(("kept",)) or "kept"
    overwritten = {}
    try:
        bake._write_key_curve(Bag(), "p", 0, np.arange(3, dtype=np.float32),
                              np.ones(3, np.float32), {("p", 0)}, overwritten)
    finally:
        bake._snapshot_keys = real_snapshot
    dh.record("E_keys_written_over_are_fast",
              calls == [("kept",)]
              + [("insert", float(f), 1.0, ["FAST"]) for f in range(3)]
              + [("update",)]
              and overwritten == {("p", 0): "kept"},
              {"calls": calls})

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
