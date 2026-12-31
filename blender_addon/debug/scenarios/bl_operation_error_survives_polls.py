# File: scenarios/bl_operation_error_survives_polls.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A failed operation's error stays on the panel. The next good status answer
# used to clear it, often before anyone saw it.
#
#   A. operation_error_survives_answers: an upload's failure is still shown
#      after good answers.
#   B. poll_error_is_cleared: a failed background poll's error goes with the
#      next good answer.
#   C. next_request_clears_it: the next request taken up clears the line.

from __future__ import annotations

from . import _runner as r

NEEDS_BLENDER = True

# headless-ok: no window, no GL, no popups; no server or solver is started.
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import traceback
from dataclasses import replace

result.setdefault("errors", [])
result.setdefault("checks", {})


def record(name, ok, details):
    result["checks"][name] = {"ok": bool(ok), "details": details}


try:
    facade = __import__(pkg + ".core.facade", fromlist=["engine"])
    state_mod = __import__(pkg + ".core.state", fromlist=["Phase"])
    events = __import__(pkg + ".core.events", fromlist=["ErrorOccurred"])
    transitions = __import__(pkg + ".core.transitions", fromlist=["transition"])
    protocol = __import__(pkg + ".core.protocol", fromlist=["PROTOCOL_VERSION"])
    engine = facade.engine
    com = facade.communicator

    answer = events.ServerPolled(response={
        "status": protocol.STATUS_READY, "upload_id": "u",
        "protocol_version": protocol.PROTOCOL_VERSION})
    base = state_mod.AppState(
        phase=state_mod.Phase.ONLINE, server=state_mod.Server.RUNNING,
        solver=state_mod.Solver.READY, server_upload_id="u")

    def step(state, event):
        return transitions.transition(state, event)[0]

    saved = engine.state
    failed = step(base, events.ErrorOccurred(
        error="upload failed", source="_do_upload_atomic", upload_id=1))
    engine._state = step(step(failed, answer), answer)
    record("A_operation_error_survives_answers", "upload failed" in com.error,
           {"error": com.error})

    polled = step(base, events.ErrorOccurred(
        error="no answer", source="query", query_failed=True))
    shown = polled.error
    engine._state = step(polled, answer)
    record("B_poll_error_is_cleared", shown and com.error == "",
           {"shown": shown, "error": com.error})

    engine._state = step(failed, events.BuildRequested())
    record("C_next_request_clears_it", com.error == "", {"error": com.error})
    engine._state = saved

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
