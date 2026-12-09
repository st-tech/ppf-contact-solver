# File: scenarios/bl_render_step_failure_ends_render.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A Debug Render step that raises ends the render, as failed, with the error.
#
# Background: Blender drops a timer function that raises, so a step failing
# outside the render call (setting the frame, composing the path) left the
# render "running" with no timer to end it, and every bake and capture was
# refused ("Render Animation is in progress") until a file load.
#
#   A. a_failing_step_ends_the_render: the state is not running afterwards and
#      the last run says failed, with the error.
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
    dbg = __import__(pkg + ".ui.debug_ops", fromlist=["x"])
    scene = bpy.context.scene
    state = dbg._render_anim_state
    state.update(running=True, cancel=False, next_frame=1, end=3, step=1,
                 scene_uid=scene.session_uid, saved_frame=scene.frame_current,
                 saved_filepath=scene.render.filepath, current=0, total=3)

    def broken(frame):
        raise RuntimeError("rig: frame_set failed")

    original = dbg._render_anim_step
    dbg._render_anim_step = lambda: broken(1)
    try:
        nxt = dbg._render_anim_tick()
    finally:
        dbg._render_anim_step = original
    last = dbg.last_render_run()
    check("A_a_failing_step_ends_the_render",
          nxt is None and not state["running"] and last is not None
          and last["outcome"] == "failed" and "frame_set failed" in last["error"],
          {"next": nxt, "running": state["running"], "last": last})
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
