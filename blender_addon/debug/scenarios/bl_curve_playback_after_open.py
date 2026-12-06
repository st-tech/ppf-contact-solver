# File: scenarios/bl_curve_playback_after_open.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A rod opened from a .blend plays its solve back even when another file's
# rod played earlier in the same session.
#
# Background: Curve and Hair Curves solves play through a frame-change
# handler from an in-memory cache keyed by object UUID, which is loaded from
# disk only while it holds nothing. Nothing let go of it on a file load, so
# the previous file's rod kept the opened file's rod from loading its own
# solve, and it stayed at rest through playback.
#
#   A. first_file_plays: the rod of the file open first follows its solve
#      (the control: the handler and the cache file work at all).
#   B. opened_file_plays: after File > Open of a second .blend, its rod
#      follows its own solve.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, os, tempfile, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    pc2 = __import__(pkg + ".core.pc2", fromlist=["write_pc2"])
    work = tempfile.mkdtemp()

    def make_rod(rise):
        data = bpy.data.curves.new("Rod", "CURVE")
        data.dimensions = "3D"
        spline = data.splines.new("NURBS")
        spline.points.add(3)
        for i, p in enumerate(spline.points):
            p.co = (float(i), 0.0, 0.0, 1.0)
        obj = bpy.data.objects.new("Rod", data)
        bpy.context.scene.collection.objects.link(obj)
        key = pc2.object_pc2_key(obj)
        rest = [tuple(p.co)[:3] for p in obj.data.splines[0].points]
        frames = []
        for f in range(4):
            frames.append(__import__("numpy").array(
                [(x, y, z + rise * f) for x, y, z in rest]))
        path = pc2.get_pc2_path(key)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        pc2.write_pc2(path, frames)
        return obj

    def height_at(obj, frame):
        bpy.context.scene.frame_set(frame - 1)
        bpy.context.scene.frame_set(frame)
        return round(obj.data.splines[0].points[0].co[2], 4)

    # The file opened second: saved first, with its solve beside it.
    bpy.ops.wm.read_homefile(use_empty=True)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(work, "second.blend"))
    rod_b = make_rod(2.0)
    rod_b_name = rod_b.name
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(work, "second.blend"))

    # The file open first, whose rod plays.
    bpy.ops.wm.read_homefile(use_empty=True)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(work, "first.blend"))
    rod_a = make_rod(1.0)
    a_height = height_at(rod_a, 3)
    result["checks"]["A_first_file_plays"] = {
        "ok": a_height == 2.0, "details": {"height": a_height, "expected": 2.0},
    }

    bpy.ops.wm.open_mainfile(filepath=os.path.join(work, "second.blend"))
    rod_b = bpy.data.objects[rod_b_name]
    b_height = height_at(rod_b, 3)
    result["checks"]["B_opened_file_plays"] = {
        "ok": b_height == 4.0, "details": {"height": b_height, "expected": 4.0},
    }
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
