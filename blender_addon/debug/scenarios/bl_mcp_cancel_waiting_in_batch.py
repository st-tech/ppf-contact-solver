# File: scenarios/bl_mcp_cancel_waiting_in_batch.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# An MCP tool call cancelled before it starts never runs, even when the main
# thread had already taken it off the queue behind a call still running.
#
# Background: the main thread takes every queued call at once and runs them
# one after another. A call cancelled while it waited behind a slow one was
# no longer on the queue, so the cancellation was recorded as "in flight":
# the call still ran, made its changes to the scene, and only its result was
# dropped. A client that cancels a call it has not seen start expects none of
# its effects.
#
#   A. cancelled_waiting_call_does_not_run: two calls queued together; the
#      first one cancels the second while it runs. The second handler never
#      runs, no result is left for it, and no cancellation entry is left
#      behind.
#   B. running_call_result_dropped: a call cancelled while it runs still
#      finishes, and its result is dropped, as before.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import traceback
result.setdefault("errors", [])
result.setdefault("checks", {})


def record(name, ok, details=None):
    result["checks"][name] = {"ok": bool(ok), "details": details or {}}


try:
    ts = __import__(pkg + ".mcp.task_system", fromlist=["post_mcp_task"])
    deco = __import__(pkg + ".mcp.decorators", fromlist=["mcp_handler"])
    # A tool in no undo class is refused and not run.
    undo = __import__(pkg + ".mcp.undo_steps", fromlist=["READS"])
    undo.READS = undo.READS | {"_rig_cancel_next", "_rig_cancel_target",
                               "_rig_cancel_self"}

    ran = []
    pending = {}

    @deco.mcp_handler
    def _rig_cancel_next():
        # Stands for the client cancelling the call queued behind this one
        # while this one runs.
        ran.append("first")
        ts.cancel_mcp_task(pending["second"])
        return {"done": True}

    @deco.mcp_handler
    def _rig_cancel_target():
        ran.append("second")
        return {"done": True}

    @deco.mcp_handler
    def _rig_cancel_self():
        ran.append("self")
        ts.cancel_mcp_task(pending["self"])
        return {"done": True}

    ts.process_mcp_tasks()
    first = ts.post_mcp_task("_rig_cancel_next", {})
    pending["second"] = ts.post_mcp_task("_rig_cancel_target", {})
    ts.process_mcp_tasks()
    first_found, _ = ts.try_get_mcp_result(first)
    second_found, _ = ts.try_get_mcp_result(pending["second"])
    with ts._mcp_lock:
        left = pending["second"] in ts._cancelled_tasks
    record("A_cancelled_waiting_call_does_not_run",
           ran == ["first"] and first_found and not second_found and not left,
           {"ran": list(ran), "first_result": first_found,
            "second_result": second_found, "cancellation_left": left})

    del ran[:]
    pending["self"] = ts.post_mcp_task("_rig_cancel_self", {})
    ts.process_mcp_tasks()
    self_found, _ = ts.try_get_mcp_result(pending["self"])
    with ts._mcp_lock:
        left_self = pending["self"] in ts._cancelled_tasks
    record("B_running_call_result_dropped",
           ran == ["self"] and not self_found and not left_self,
           {"ran": list(ran), "result": self_found, "cancellation_left": left_self})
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
