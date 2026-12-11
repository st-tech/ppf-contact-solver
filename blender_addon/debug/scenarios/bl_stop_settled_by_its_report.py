# File: scenarios/bl_stop_settled_by_its_report.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The answer of a poll in flight when a stop was asked for showed the server
# running again: Force Terminate Process ended at once with an earlier stop's
# kill report (or none), and Stop was offered and accepted a second time while
# the first stop ran.
#
#   A. answer_keeps_stop: Force Terminate, then a status answer: still
#      stopping, and a second Stop is refused.
#   B. report_settles_stop: the stop's own report ends it.
#   C. failed_stop_settles: a stop that failed ends it too, with the server
#      no longer known to run.
#   D. stop_forgets_old_report: a stop that starts drops the kill report of
#      the one before.
#
# No server, no solver: the real reducer, and the real runner's stop job with
# no backend.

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

    facade = imp(".core.facade")
    effects = imp(".core.effects")
    events = imp(".core.events")
    S = imp(".core.state")
    transitions = imp(".core.transitions")
    protocol = imp(".core.protocol")
    runner = facade.runner

    def answer(status, **kw):
        d = {"protocol_version": protocol.PROTOCOL_VERSION, "upload_id": "u1",
             "status": status, "frame": 0, "root": "/r"}
        d.update(kw)
        return d

    online = S.AppState(phase=S.Phase.ONLINE, server=S.Server.RUNNING,
                        solver=S.Solver.READY, remote_root="/r",
                        server_upload_id="u1", known_upload_id="u1")

    s, fx = transitions.transition(online, events.KillServerRequested())
    killing = (s.server.name, [type(f).__name__ for f in fx])
    s, _ = transitions.transition(s, events.ServerPolled(response=answer("READY")))
    after_answer = s.server.name
    _, again = transitions.transition(s, events.StopServerRequested())
    check("A_answer_keeps_stop",
          killing == ("STOPPING", ["DoStopServer"]) and after_answer == "STOPPING"
          and not any(isinstance(f, effects.DoStopServer) for f in again),
          {"kill": killing, "after_answer": after_answer,
           "second_stop": [type(f).__name__ for f in again]})

    stopped, _ = transitions.transition(s, events.ServerStopped())
    check("B_report_settles_stop", stopped.server.name != "STOPPING",
          {"server": stopped.server.name})

    failed, _ = transitions.transition(s, events.ErrorOccurred(
        error="Stop Server: the solver is still answering", source="stop_server",
        ends_stop=True))
    check("C_failed_stop_settles", failed.server.name == "UNKNOWN",
          {"server": failed.server.name})

    saved_backend, saved_report = runner._backend, runner.last_kill_report
    try:
        runner._backend = None
        runner.last_kill_report = object()
        runner._do_stop_server()
        check("D_stop_forgets_old_report", runner.last_kill_report is None,
              {"report": repr(runner.last_kill_report)})
    finally:
        runner._backend = saved_backend
        runner.last_kill_report = saved_report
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
