# File: scenarios/bl_curve_playback_bulk.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Playing back a rod curve writes each spline's points in bulk.
#
# The frame-change handler writes every control point of every solved curve on
# every frame change. One property write per point cost about 6 us, over
# 100 ms a frame for 20,000 points, so this counts the walks over the point
# collections rather than timing them.
#
# Subtests:
#   A. playback_walks_no_points: once the handles are freed, a frame is
#      written without iterating or indexing any point collection.
#   B. points_are_the_frame: every control point and handle holds the cached
#      frame, and a poly or NURBS point keeps its weight.
#   C. evaluated_curve_follows: a frame change moves the evaluated geometry,
#      since a bulk write sends no update of its own.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

# Plays back a cache it writes itself.
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import os
import traceback

import numpy as np

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})


class CountingPoints:
    def __init__(self, real, walks):
        self.real, self.walks = real, walks

    def __len__(self):
        return len(self.real)

    def __iter__(self):
        self.walks.append("iter")
        return iter(self.real)

    def __getitem__(self, i):
        self.walks.append("item")
        return self.real[i]

    def foreach_get(self, prop, out):
        self.real.foreach_get(prop, out)

    def foreach_set(self, prop, values):
        self.real.foreach_set(prop, values)


class CountingSpline:
    def __init__(self, spline, walks):
        self.type = spline.type
        self.bezier_points = CountingPoints(spline.bezier_points, walks)
        self.points = CountingPoints(spline.points, walks)


class CountingCurve:
    def __init__(self, data, walks):
        self.data = data
        self.splines = [CountingSpline(s, walks) for s in data.splines]

    def update_tag(self):
        self.data.update_tag()


class CountingObject:
    type = "CURVE"

    def __init__(self, obj, walks):
        self.name = obj.name
        self.data = CountingCurve(obj.data, walks)


def evaluated(obj):
    deps = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(deps)
    mesh = ev.to_mesh()
    co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    ev.to_mesh_clear()
    return co


try:
    dh = DriverHelpers(pkg, result)
    pc2 = __import__(pkg + ".core.pc2", fromlist=["load_curve_cache"])
    dh.reset_scene_to_pinned_plane(name="Sheet")
    dh.save_blend(PROBE_DIR, "curve_playback_bulk.blend")

    curve = bpy.data.curves.new("Rod", "CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth = 0.05
    bezier = curve.splines.new("BEZIER")
    bezier.bezier_points.add(3)
    poly = curve.splines.new("POLY")
    poly.points.add(4)
    for i, p in enumerate(poly.points):
        p.co = (float(i), 1.0, 0.0, 0.5 + i)
    weights = [p.co[3] for p in poly.points]
    obj = bpy.data.objects.new("Rod", curve)
    bpy.context.collection.objects.link(obj)

    n = 3 * 4 + 5
    rng = np.random.default_rng(1)
    frames = [rng.normal(0.0, 1.0, (n, 3)).astype(np.float32) for _ in range(4)]
    key = pc2.object_pc2_key(obj)
    path = pc2.get_pc2_path(key)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pc2.write_pc2(path, frames)
    pc2.load_curve_cache(key)

    pc2._apply_curve_cvs(obj, 0, key=key)
    walks = []
    pc2._apply_curve_cvs(CountingObject(obj, walks), 1, key=key)
    dh.record("A_playback_walks_no_points", not walks, {"walks": len(walks)})

    held = []
    for bp in curve.splines[0].bezier_points:
        held += [list(bp.handle_left), list(bp.co), list(bp.handle_right)]
    held += [list(p.co)[:3] for p in curve.splines[1].points]
    kept = [p.co[3] for p in curve.splines[1].points]
    dh.record("B_points_are_the_frame",
              np.array_equal(np.array(held, dtype=np.float32), frames[1])
              and kept == weights,
              {"weights": kept})

    pc2.ensure_curve_handler()
    scene = bpy.context.scene
    start = 1
    seen = []
    for frame in (start + 2, start + 3, start + 2):
        scene.frame_set(frame)
        seen.append(evaluated(obj))
    dh.record("C_evaluated_curve_follows",
              len(seen[0]) > 0
              and not np.array_equal(seen[0], seen[1])
              and np.array_equal(seen[0], seen[2]),
              {"vertices": len(seen[0]) // 3})
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
