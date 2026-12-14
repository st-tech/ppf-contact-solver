# File: scenarios/bl_jobs_stop_on_scene_switch.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A job that runs over many timer ticks belongs to the scene it began on, and
# a pin capture holds to what was checked when it began.
#
# Background: each tick read the scene shown at that moment. Switching scene
# during Bake deleted the solve cache while the object stayed in its group, a
# capture sampled one scene and restored the frame on another, and Transfer
# sent one scene's geometry with another's parameters. A Torque operation
# added during a pin capture left a pin the encoder refuses.
#
#   A. staged_op_stops: a stage does not run once the scene is another.
#   B. capture_stops: the static and pin captures abort with the reason.
#   C. capture_restores_its_scene: the frame goes back on the job's scene.
#   D. torque_added_midway: a pin capture aborts instead of writing the pin.
#
# No server, no solver.

from __future__ import annotations

from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import traceback
result.setdefault("errors", [])
result.setdefault("checks", {})


def check(name, ok, details):
    result["checks"][name] = {"ok": bool(ok), "details": details}


try:
    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    async_op = imp(".core.async_op")
    static = imp(".ui.dynamics.static_deform_ops")
    pins = imp(".ui.dynamics.pin_capture_ops")

    first = bpy.context.window.scene if bpy.context.window else bpy.context.scene
    other = bpy.data.scenes.new("rig-other")

    class _Context:
        def __init__(self, scene):
            self.scene = scene
            self.window_manager = bpy.context.window_manager
            self.screen = None

    class _Op:
        _timer = None
        _at_once = False
        _run = _watch = None
        _slice_ended = 0.0
        reports, ran = [], []

        def report(self, kind, text):
            self.reports.append(text)

        _stage_owner = None
        _end_stages = async_op.AsyncOperator._end_stages
        cleanup_modal = async_op.AsyncOperator.cleanup_modal

    op = _Op()
    op._stages = [("a", lambda c: op.ran.append("a"))]
    op._stage_index = 0
    op._stage_scene = first.session_uid
    done = async_op.AsyncOperator._run_stage_tick(op, _Context(other))
    check("A_staged_op_stops", done == {"CANCELLED"} and not op.ran and op.reports,
          {"result": done, "ran": op.ran, "reports": op.reports})

    first.frame_set(5)
    other.frame_set(77)
    seen = {}
    jobs = imp(".ui.dynamics.job_scene")

    class _Shim:
        # job_scene reads the shown scene from bpy.context.
        data = bpy.data
        context = _Context(other)

    real_bpy = jobs.bpy
    jobs.bpy = _Shim
    for name, module, queue in (("static", static, "objects"), ("pin", pins, "entries")):
        module._reset_job()
        module._capture_job.update(
            {"active": True, "scene_uid": first.session_uid, "saved_frame": 7, queue: []})
        more = module._tick_job(_Context(other))
        seen[name] = (more, module._capture_job["aborted"],
                      bool(module._capture_job["error"]))
        module._restore_frame(_Context(other))
        seen[name + "_frames"] = (first.frame_current, other.frame_current)
        module._reset_job()
        first.frame_set(5)
    jobs.bpy = real_bpy
    check("B_capture_stops",
          seen["static"] == seen["pin"] == (False, True, True), seen)
    check("C_capture_restores_its_scene",
          seen["static_frames"] == seen["pin_frames"] == (7, 77), seen)

    class _Op2:
        op_type = "TORQUE"

    class _Pin:
        operations = [_Op2()]

    saved = pins._live_pin
    try:
        pins._live_pin = lambda scene, entry: _Pin()
        pins._capture_job.update(
            {"active": True, "scene_uid": first.session_uid,
             "entries": [{"vg_name": "v", "obj_name": "o"}]})
        more = pins._tick_job(_Context(first))
        got = (more, pins._capture_job["aborted"], pins._capture_job["error"])
    finally:
        pins._live_pin = saved
        pins._reset_job()
    check("D_torque_added_midway", got[:2] == (False, True) and "torque" in got[2],
          {"got": got})
    bpy.data.scenes.remove(other)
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
