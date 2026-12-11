# File: scenarios/bl_abort_end_lowers_interrupt.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# An Abort or a Terminate raises the runner's interrupt flag. An abort that
# ended on a poll answer left it raised, so every job queued afterwards
# carried it: the live fetch of a run followed later (one started outside, or
# seen after a reconnect) stopped before its first frame and fetched nothing.
#
#   A. answer_ends_abort: Terminate during a run, then the answer that shows
#      the solver at rest: the flag is down after that answer, and a job
#      queued then does not read an abort.
#   B. lost_server_ends_abort: Abort during a build, then the server lost:
#      the flag is down.
#   C. abort_without_server: Abort with no server to wait for is over at
#      once: the flag goes up for what was in flight and down in that step.
#   D. queued_before_stays_aborted: a job queued before the flag went down
#      still reads its abort.
#   E. abort_of_query_during_run: an Abort of a status query asked during a
#      run is over at once (only a build is waited on): kept ABORTING, nothing
#      but the run's end ended it, and its live fetches read the raised flag.
#   F. flag_down_before_final_fetch: the answer that ends a Terminate's abort
#      and queues the run's last frames takes the flag down ahead of that
#      fetch, which runs with the flag down.
#
# No server, no solver: the real reducer, and the real runner's flag, fed only
# the interrupt effects the reducer gives.

from __future__ import annotations

from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import traceback
from dataclasses import replace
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
    state_mod = imp(".core.state")
    transitions = imp(".core.transitions")
    protocol = imp(".core.protocol")
    runner = facade.runner
    S = state_mod

    def answer(status, **kw):
        d = {"protocol_version": protocol.PROTOCOL_VERSION, "upload_id": "u1",
             "status": status, "frame": 0, "root": "/r"}
        d.update(kw)
        return d

    def online(**kw):
        base = dict(phase=S.Phase.ONLINE, server=S.Server.RUNNING,
                    solver=S.Solver.READY, remote_root="/r",
                    server_upload_id="u1", known_upload_id="u1")
        base.update(kw)
        return S.AppState(**base)

    def drive(state, evs):
        # The reducer's steps; only its interrupt effects reach the runner.
        flags = []
        for ev in evs:
            state, fx = transitions.transition(state, ev)
            kinds = [type(f).__name__ for f in fx
                     if isinstance(f, (effects.DoSetInterrupt, effects.DoClearInterrupt))]
            for f in fx:
                if isinstance(f, (effects.DoSetInterrupt, effects.DoClearInterrupt)):
                    runner.execute(f)
            flags.append((type(ev).__name__, state.activity.name, kinds,
                          runner._interrupt.is_set(), [type(f).__name__ for f in fx]))
        return state, flags

    runner.execute(effects.DoClearInterrupt())

    s, flags = drive(online(solver=S.Solver.RUNNING, known_run_id="r1", frame=4), [
        events.TerminateRequested(),
        events.ServerPolled(response=answer("READY", frame=4, run_id="r1")),
    ])
    queued_after = runner._interrupt
    check("A_answer_ends_abort",
          flags[0][1] == "ABORTING" and flags[0][3]
          and flags[1][1] != "ABORTING" and not flags[1][3]
          and not queued_after.is_set(), {"steps": flags})

    s, flags = drive(online(solver=S.Solver.READY), [
        events.BuildRequested(),
        events.AbortRequested(),
    ])
    held_before = runner._interrupt
    s, more = drive(s, [events.ServerLost()])
    flags += more
    check("B_lost_server_ends_abort",
          flags[1][1] == "ABORTING" and flags[1][3]
          and flags[2][1] != "ABORTING" and not flags[2][3], {"steps": flags})
    check("D_queued_before_stays_aborted",
          held_before.is_set() and held_before is not runner._interrupt,
          {"held_before": held_before.is_set()})

    s, flags = drive(replace(online(solver=S.Solver.READY), server=S.Server.UNKNOWN,
                             activity=S.Activity.SENDING), [
        events.AbortRequested(),
    ])
    check("C_abort_without_server",
          flags[0][1] == "IDLE"
          and flags[0][2] == ["DoSetInterrupt", "DoClearInterrupt"]
          and not flags[0][3], {"steps": flags})
    runner.execute(effects.DoClearInterrupt())

    s, flags = drive(online(solver=S.Solver.RUNNING, known_run_id="r1", frame=2), [
        events.QueryRequested(request={"request": "status"}),
        events.AbortRequested(),
        events.ServerPolled(response=answer("BUSY", frame=3, run_id="r1", initialized=True)),
    ])
    check("E_abort_of_query_during_run",
          flags[0][1] == "EXECUTING" and flags[1][1] == "IDLE"
          and flags[1][2] == ["DoSetInterrupt", "DoClearInterrupt"]
          and flags[2][1] == "IDLE" and not flags[2][3], {"steps": flags})

    s, flags = drive(online(solver=S.Solver.RUNNING, known_run_id="r1", frame=4), [
        events.TerminateRequested(),
        events.ServerPolled(response=answer("READY", frame=5, run_id="r1")),
    ])
    names = flags[1][4]
    fetch_at = [i for i, n in enumerate(names) if n == "DoFetchFrames"]
    clear_at = names.index("DoClearInterrupt") if "DoClearInterrupt" in names else -1
    check("F_flag_down_before_final_fetch",
          fetch_at != [] and 0 <= clear_at < fetch_at[0] and not flags[1][3],
          {"effects": names})
    runner.execute(effects.DoClearInterrupt())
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
