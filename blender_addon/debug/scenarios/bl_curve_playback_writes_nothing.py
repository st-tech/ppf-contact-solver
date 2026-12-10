# File: scenarios/bl_curve_playback_writes_nothing.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A frame change plays rod caches back through a frame_change_post handler,
# which loads the caches from disk when none is in memory. That load keyed
# each curve with the key function that stamps a UUID on an object without
# one: playback wrote to the scene.
#
#   A. playback_stamps_no_uuid: a curve with no UUID keeps none through the
#      handler's load.
#
# No server, no solver.

from __future__ import annotations

from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy
import traceback
result.setdefault("errors", [])
result.setdefault("checks", {})


def check(name, ok, details):
    result["checks"][name] = {"ok": bool(ok), "details": details}


try:
    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    pc2 = imp(".core.pc2")
    reg = imp(".core.uuid_registry")
    data = bpy.data.curves.new("rig_playback_curve", "CURVE")
    obj = bpy.data.objects.new("rig_playback_curve", data)
    bpy.context.scene.collection.objects.link(obj)
    try:
        before = reg.get_object_uuid(obj)
        pc2.unload_curve_cache()
        pc2._apply_curves_at_current_frame()
        after = reg.get_object_uuid(obj)
        check("A_playback_stamps_no_uuid", not before and not after,
              {"before": before, "after": after})
    finally:
        bpy.data.objects.remove(obj)
        bpy.data.curves.remove(data)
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
