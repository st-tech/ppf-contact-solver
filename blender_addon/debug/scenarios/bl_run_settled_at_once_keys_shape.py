# File: scenarios/bl_run_settled_at_once_keys_shape.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The Run operator's start stage clears the scene's animation and keys the
# visible shape as frame 1 once the server takes the Run up (the hook the
# facade calls). The start can be settled within the tick that takes the Run
# up, which calls the hook inside com.run; the shape was captured only after
# com.run returned, so that hook cleared the animation and keyed nothing.
#
#   A. settled_at_once_keys_captured_shape: com.run calling the hook before it
#      returns hands it the shape captured before the request.
#   B. refused_run_keys_nothing: a Run refused calls no hook.
#
# No server: com.run, and the capture and apply of the shapes, are stand-ins
# that record what the stage hands them.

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
    solver_ui = __import__(pkg + ".ui.solver", fromlist=["x"])
    async_op = __import__(pkg + ".core.async_op", fromlist=["StageAbort"])
    com = solver_ui.com
    own_run = vars(com).get("run")
    saved = (solver_ui.capture_animation_targets, solver_ui.apply_animation_targets)
    keyed = []
    try:
        solver_ui.capture_animation_targets = lambda context: {"obj": "shape at the click"}
        solver_ui.apply_animation_targets = (
            lambda context, snapshots, clear_existing: keyed.append((dict(snapshots), clear_existing)))

        def settled_at_once(context, on_taken_up=None):
            on_taken_up()
            return True

        com.run = settled_at_once
        solver_ui.SOLVER_OT_Run._stage_start_run(None, bpy.context)
        check("A_settled_at_once_keys_captured_shape",
              keyed == [({"obj": "shape at the click"}, True)], {"keyed": keyed})

        del keyed[:]
        com.run = lambda context, on_taken_up=None: False
        refused = False
        try:
            solver_ui.SOLVER_OT_Run._stage_start_run(None, bpy.context)
        except async_op.StageAbort:
            refused = True
        check("B_refused_run_keys_nothing", refused and keyed == [],
              {"refused": refused, "keyed": keyed})
    finally:
        (solver_ui.capture_animation_targets, solver_ui.apply_animation_targets) = saved
        if own_run is None:
            del com.run
        else:
            com.run = own_run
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
