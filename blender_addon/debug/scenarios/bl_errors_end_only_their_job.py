# File: scenarios/bl_errors_end_only_their_job.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# An error ends only the job it is the error of, and the stop's report only
# the stop. Each check below was a way an error ended work still queued:
#
#   A. a malformed answer (a count of other solvers that is no number) ended
#      a Transfer's upload and dropped the build it owed;
#   B. an earlier build request left unanswered ended a later build's wait;
#   C. another query left unanswered ended an Abort's wait on a build;
#   D. a launch's error ended a shell command queued behind it;
#   E. the stop's report ended a shell command queued behind the stop;
#   F. a stop's report arriving after its error overwrote a Start Server
#      accepted in between;
#   G. a protocol mismatch whose stop failed went on naming a mismatch over a
#      server not known to run;
#   H. an upload's error ends its own upload, never another's.
#
# Pure state-machine scenario: the real reducer, no server, no solver.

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

    events = imp(".core.events")
    S = imp(".core.state")
    transitions = imp(".core.transitions")
    protocol = imp(".core.protocol")
    step = transitions.transition

    def online(**kw):
        base = dict(phase=S.Phase.ONLINE, server=S.Server.RUNNING,
                    solver=S.Solver.READY, remote_root="/r",
                    server_upload_id="u1", known_upload_id="u1")
        base.update(kw)
        return S.AppState(**base)

    def answer(status, **kw):
        d = {"protocol_version": protocol.PROTOCOL_VERSION, "upload_id": "u1",
             "status": status, "frame": 0, "root": "/r"}
        d.update(kw)
        return d

    # A. A malformed answer is its query's failure: the Transfer goes on.
    s, _ = step(online(), events.BuildPipelineRequested(
        data=b"d", param=b"p", data_hash="dh", param_hash="ph", upload_id=5))
    a, _ = step(s, events.ServerPolled(response=answer("READY", other_solvers="x")))
    check("A_malformed_answer_keeps_transfer",
          s.activity.name == "SENDING" and a.activity.name == "SENDING"
          and a.pending_build and bool(a.error),
          {"before": s.activity.name, "after": a.activity.name,
           "owes_build": a.pending_build, "error": a.error})

    # B. Two build requests out: the earlier one's failure is not the wait's.
    s = online(activity=S.Activity.BUILDING, solver=S.Solver.BUILDING, build_requests=2)
    b1, _ = step(s, events.ErrorOccurred(error="no answer", source="query",
                                         query_failed=True, answers_build=True))
    b2, _ = step(b1, events.ErrorOccurred(error="no answer", source="query",
                                          query_failed=True, answers_build=True))
    check("B_earlier_build_failure_keeps_later_build",
          b1.activity.name == "BUILDING" and b1.build_requests == 1
          and b2.activity.name == "IDLE",
          {"after_earlier": b1.activity.name, "left": b1.build_requests,
           "after_own": b2.activity.name})

    # C. An Abort waits on its build's cancel, not on another query.
    s = online(activity=S.Activity.ABORTING, build_requests=1)
    c1, _ = step(s, events.ErrorOccurred(error="no answer", source="query",
                                         query_failed=True, command_id=4))
    c2, _ = step(c1, events.ErrorOccurred(error="no answer", source="query",
                                          query_failed=True, answers_cancel=True))
    check("C_other_query_keeps_abort",
          c1.activity.name == "ABORTING" and c2.activity.name == "IDLE",
          {"after_other": c1.activity.name, "after_cancel": c2.activity.name})

    # D. A launch's error ends the launch only.
    s = online(server=S.Server.LAUNCHING, activity=S.Activity.EXECUTING, command_id=3)
    d, _ = step(s, events.ErrorOccurred(error="port in use", source="launch_server",
                                        ends_launch=True))
    check("D_launch_error_keeps_command",
          d.server.name == "UNKNOWN" and d.activity.name == "EXECUTING"
          and d.command_id == 3,
          {"server": d.server.name, "activity": d.activity.name, "command": d.command_id})

    # E. The stop's report ends the stop; the command queued behind it reports itself.
    s = online(server=S.Server.STOPPING, activity=S.Activity.EXECUTING, command_id=3)
    e, _ = step(s, events.ServerStopped())
    check("E_stop_report_keeps_queued_command",
          e.server.name == "UNKNOWN" and e.activity.name == "EXECUTING"
          and e.command_id == 3,
          {"server": e.server.name, "activity": e.activity.name, "command": e.command_id})

    # F. A stop's report after its own error: a Start Server since stands.
    s = online(server=S.Server.STOPPING)
    s, _ = step(s, events.ErrorOccurred(error="Stop Server: still answering",
                                        source="stop_server", ends_stop=True))
    s, launch = step(s, events.StartServerRequested())
    f, _ = step(s, events.ServerStopped())
    check("F_late_stop_report_keeps_launch",
          bool(launch) and s.server.name == "LAUNCHING" and f.server.name == "LAUNCHING",
          {"launch": [type(x).__name__ for x in launch], "after_report": f.server.name})

    # G. A mismatch whose stop failed: the server is not known, nor its mismatch.
    s = online(server=S.Server.STOPPING, version_ok=False)
    g, _ = step(s, events.ErrorOccurred(error="Stop Server: kill failed",
                                        source="stop_server", ends_stop=True))
    check("G_failed_mismatch_stop_clears_flag",
          g.server.name == "UNKNOWN" and g.version_ok,
          {"server": g.server.name, "version_ok": g.version_ok})

    # H. An upload's error ends its own upload only.
    s, _ = step(online(), events.UploadOnlyRequested(
        data=b"d", param=b"p", data_hash="dh", param_hash="ph", upload_id=5))
    h1, _ = step(s, events.ErrorOccurred(error="boom", source="_do_upload_atomic",
                                         upload_id=4))
    h2, _ = step(s, events.ErrorOccurred(error="boom", source="_do_upload_atomic",
                                         upload_id=5))
    check("H_upload_error_ends_only_its_upload",
          s.activity.name == "SENDING" and h1.activity.name == "SENDING"
          and h2.activity.name == "IDLE",
          {"other_upload": h1.activity.name, "own_upload": h2.activity.name})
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
