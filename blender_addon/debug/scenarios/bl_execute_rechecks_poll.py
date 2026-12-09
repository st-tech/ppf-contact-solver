# File: scenarios/bl_execute_rechecks_poll.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# An operator's execute refuses a state its own poll refuses.
#
# Background: Blender does not run an operator's poll again when a dialog or a
# file browser is accepted, so the state can change between the click and the
# OK. An execute that did not look again acted on a state the poll said it
# should not: a single-frame bake stepped the timeline under a running
# capture, a confirmed "Stop Other Solvers" sent its request with no other
# solver left, a delete reached the server while a run was in flight. Every
# operator with a poll now begins its execute with that poll, through one
# decorator, and refuses with an error report.
#
#   A. kill_other_solvers_refused: with no other solver reported, execute sends
#      no request.
#   B. bake_single_frame_refused_during_capture: with a capture running,
#      execute neither bakes nor moves the current frame.
#   C. delete_remote_data_refused_offline: with no server, execute sends no
#      request and starts no modal.
#
# The operators are run as Blender runs the OK of a dialog, execute with no
# poll before it. No server, no solver.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import traceback
result.setdefault("errors", [])
result.setdefault("checks", {})


try:
    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    facade = imp(".core.facade")
    ui_control = imp(".ui.solver_control_ops")
    ui_bake = imp(".ui.dynamics.bake_ops")
    ui_solver = imp(".ui.solver")
    static_ops = imp(".ui.dynamics.static_deform_ops")
    com = facade.communicator

    class _Self:
        group_index = 0
        keep_copy = True
        QUERY = {}

        def __init__(self):
            self.reports = []
            self.modal = 0

        def report(self, kinds, message):
            self.reports.append((sorted(kinds), message))

        def setup_modal(self, context):
            self.modal += 1

    def refused(op, verdict):
        return (sorted(verdict) == ["CANCELLED"]
                and any(k == ["ERROR"] and "not available" in m
                        for k, m in op.reports))

    sent = []
    saved_query = com.__dict__.get("query")
    com.query = lambda *a, **k: sent.append(a) or True
    try:
        op = _Self()
        verdict = ui_control.SOLVER_OT_KillOtherSolvers.execute(op, bpy.context)
        result["checks"]["A_kill_other_solvers_refused"] = {
            "ok": refused(op, verdict) and sent == [],
            "details": {"verdict": sorted(verdict), "reports": op.reports,
                        "sent": len(sent)},
        }

        scene = bpy.context.scene
        frame = scene.frame_current
        job = static_ops._capture_job
        was = job.get("active")
        job["active"] = True
        try:
            op = _Self()
            verdict = ui_bake.OBJECT_OT_BakeSingleFrame.execute(op, bpy.context)
        finally:
            job["active"] = was
        result["checks"]["B_bake_single_frame_refused_during_capture"] = {
            "ok": refused(op, verdict) and scene.frame_current == frame,
            "details": {"verdict": sorted(verdict), "reports": op.reports,
                        "frame": [frame, scene.frame_current]},
        }

        sent.clear()
        op = _Self()
        verdict = ui_solver.SOLVER_OT_DeleteRemoteData.execute(op, bpy.context)
        result["checks"]["C_delete_remote_data_refused_offline"] = {
            "ok": refused(op, verdict) and sent == [] and op.modal == 0,
            "details": {"verdict": sorted(verdict), "reports": op.reports,
                        "sent": len(sent), "modal": op.modal},
        }
    finally:
        if saved_query is None:
            com.__dict__.pop("query", None)
        else:
            com.query = saved_query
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
