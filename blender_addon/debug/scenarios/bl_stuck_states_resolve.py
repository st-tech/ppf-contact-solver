# File: scenarios/bl_stuck_states_resolve.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Two operations that no poll could end, each left the add-on busy (every
# button off) until the artist found the one way out.
#
#   A. build_gone_ends_wait: a build the server reported in progress, then a
#      server restarted under it, which rebuilds its state from disk and
#      reports NO_BUILD with no error. The add-on waited on the build for
#      good: NO_BUILD does not keep the tick polling, and the ping's answers
#      say the same. It now ends the wait with an error.
#   B. abort_without_server_ends: Abort (the ``ssh.abort`` operator, which
#      the MCP tool calls too, checks for nothing) with no server running. An
#      abort waits for a status answer, and a poll of a server not known to
#      run reports nothing when it fails, so ABORTING never ended and Start
#      Server stayed refused. The abort is now over at once.
#
# Runs the real reducer, and for B the runner's real status poll against a
# backend that cannot be reached. No server, no solve.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import traceback
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    from dataclasses import replace
    tr = __import__(pkg + ".core.transitions", fromlist=["transition"])
    events = __import__(pkg + ".core.events", fromlist=["PollTick"])
    stm = __import__(pkg + ".core.state", fromlist=["AppState"])
    proto = __import__(pkg + ".core.protocol", fromlist=["PROTOCOL_VERSION"])
    runner_mod = __import__(pkg + ".core.effect_runner", fromlist=["EffectRunner"])

    def response(status):
        return {"status": status, "protocol_version": proto.PROTOCOL_VERSION,
                "error": "", "frame": 0, "root": "/tmp/_rig_stuck",
                "upload_id": "u1"}

    def queries(effects):
        return [type(e).__name__ for e in effects if type(e).__name__ == "DoQuery"]

    online = stm.AppState(phase=stm.Phase.ONLINE, server=stm.Server.RUNNING,
                          solver=stm.Solver.NO_BUILD, remote_root="/tmp/_rig_stuck",
                          server_upload_id="u1")

    # A. The build is reported in progress, then gone. The BUILDING answer is
    # the build request's own (answers_build), as it is in the real flow: a
    # status poll's BUILDING alone no longer stands for the request, which
    # may still be queued (an earlier build's answer would read the same).
    s, _ = tr.transition(online, events.BuildRequested())
    s, _ = tr.transition(s, events.ServerPolled(response=response(proto.STATUS_BUILDING),
                                                answers_build=True))
    seen = [(s.activity.name, s.solver.name)]
    s, gone = tr.transition(s, events.ServerPolled(response=response(proto.STATUS_NO_BUILD)))
    seen.append((s.activity.name, s.solver.name))
    error = s.error
    logged = [e.message for e in gone if type(e).__name__ == "DoLog"]
    s, tick = tr.transition(s, events.PollTick())
    s, _ = tr.transition(s, events.ServerPolled(response=response(proto.STATUS_NO_BUILD)))
    seen.append((s.activity.name, s.solver.name))
    result["checks"]["A_build_gone_ends_wait"] = {
        "ok": s.activity == stm.Activity.IDLE and bool(error) and error in logged,
        "details": {"activity/solver": seen, "tick_queries": queries(tick),
                    "error": error, "logged": logged},
    }

    # B. Abort with the server lost, then the runner's status poll of a server
    # that cannot be reached, then Start Server.
    class _Engine:
        def __init__(self, state):
            self.state = state
            self.events = []

        def dispatch(self, event):
            self.events.append(event)

    class _Unreachable:
        backend_type = "local"

        def query(self, request, project, chunk_size=None):
            return {}, False

        def is_alive(self):
            # The transport is up; the server behind it does not answer.
            return True

    s = tr.transition(online, events.ServerLost())[0]
    engine = _Engine(s)
    runner = runner_mod.EffectRunner(engine)
    runner._backend = _Unreachable()
    runner._project_name = "rig-stuck"
    jobs = []
    runner._submit_cmd = lambda fn, *args: jobs.append((fn, args))
    runner._submit_poll = lambda fn, *args: jobs.append((fn, args))

    def step(event):
        engine.state, effects = tr.transition(engine.state, event)
        for e in effects:
            runner.execute(e)

    step(events.AbortRequested())
    after_abort = engine.state.activity.name
    for _ in range(3):
        step(events.PollTick())
        while jobs:
            fn, args = jobs.pop(0)
            fn(*args)
        while engine.events:
            step(engine.events.pop(0))
    after_polls = engine.state.activity.name
    start, _ = tr.transition(engine.state, events.StartServerRequested())
    runner.stop()
    result["checks"]["B_abort_without_server_ends"] = {
        "ok": engine.state.activity == stm.Activity.IDLE
        and start.server == stm.Server.LAUNCHING,
        "details": {"server": s.server.name, "after_abort": after_abort,
                    "after_polls": after_polls,
                    "start_server": start.server.name},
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
