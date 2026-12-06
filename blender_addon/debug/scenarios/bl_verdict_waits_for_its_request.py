# File: scenarios/bl_verdict_waits_for_its_request.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A start or a build request still queued, and what the server says before
# it has it.
#
#   A. ready_after_loss_is_not_a_verdict: Run is clicked over a READY
#      project whose last run reached frame 9; a status poll finds the
#      server dead, the server comes back and the next poll answers READY
#      (frame 9), all before the start request goes out. The loss used to
#      drop the start guard with the rest of the run's state, so that
#      answer read as the new run's verdict (READY, frame 9) while the start
#      request was still queued. The run now stays starting until the start
#      is answered, and then runs.
#   B. start_lost_ends_the_run: the start request itself finds the server
#      dead. That loss is the start's answer, so nothing is left starting.
#   C. ready_before_build_request_is_not_a_verdict: Build (the debug panel's,
#      or the MCP build tool) is pressed over a built scene while a status
#      poll is on its way back. Its READY ended the wait at once, "Build
#      done.", with the build request still queued. The build is now waited
#      on until the server has the request and finishes it.
#   D. build_kept_across_server_loss: as A, for a build. The loss ended the
#      wait, and the READY that followed was shown as the scene's state, with
#      Run offered, while the build request was still queued.
#
# No server, no solver: the real reducer, engine and runner, with a stub
# backend.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import threading, time, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    from dataclasses import replace

    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    stm = imp(".core.state")
    events = imp(".core.events")
    proto = imp(".core.protocol")
    backends = imp(".core.backends")
    runner_mod = imp(".core.effect_runner")
    engine_mod = imp(".core.engine")

    def check(name, ok, details):
        result["checks"][name] = {"ok": bool(ok), "details": details}

    def answer(status, frame):
        # A solver at a frame past 0 of a run it started has finished its
        # initialize(), and the server says so in every answer.
        return {"protocol_version": proto.PROTOCOL_VERSION, "upload_id": "u1",
                "status": status, "frame": frame, "root": "/tmp/_rig_start_loss",
                "initialized": status == proto.STATUS_BUSY and frame >= 1}

    class _Server:
        # A stub backend: `down` refuses every connection; a start or a
        # build request waits for `gate`, then the solver is BUSY, or the
        # scene builds over one poll and is READY.
        backend_type = "linux_native"
        server_port = 9090

        def __init__(self):
            self.down = False
            self.gate = threading.Event()
            self.started = False
            self.building = 0

        def query(self, request, project, chunk):
            if self.down:
                backends._last_query_unreachable = True
                return ({}, False)
            backends._last_query_unreachable = False
            kind = (request or {}).get("request")
            if kind in ("start", "resume", "build"):
                self.gate.wait(5.0)
                if self.down:
                    backends._last_query_unreachable = True
                    return ({}, False)
                if kind == "build":
                    self.building = 2
                else:
                    self.started = True
            if self.started:
                return (answer(proto.STATUS_BUSY, 1), True)
            if self.building:
                self.building -= 1
                return (answer(proto.STATUS_BUILDING, 0), True)
            return (answer(proto.STATUS_READY, 9), True)

        def is_alive(self):
            return True

        def disconnect(self):
            pass

    def make(server):
        eng = engine_mod.Engine()
        rnr = runner_mod.EffectRunner(eng)
        rnr.project_name = "rig-start-loss"
        rnr._backend = server
        with eng._lock:
            eng._state = replace(
                stm.AppState(), phase=stm.Phase.ONLINE, server=stm.Server.RUNNING,
                solver=stm.Solver.READY, frame=9, remote_root="/tmp/_rig_start_loss")
        return eng, rnr

    def settle(eng, rnr, cond, limit=3.0):
        # The facade's timer, which paces the polls, serves its own engine.
        end = time.monotonic() + limit
        while time.monotonic() < end:
            eng.dispatch(events.PollTick())
            eng.tick(rnr)
            if cond():
                return True
            time.sleep(0.02)
        eng.tick(rnr)
        return cond()

    # A.
    server = _Server()
    eng, rnr = make(server)
    eng.dispatch(events.RunRequested())
    server.down = True
    rnr._do_query()
    server.down = False
    rnr._do_query()
    eng.tick(rnr)
    queued = (eng.state.solver.name, eng.state.server.name, eng.state.frame)
    server.gate.set()
    ran = settle(eng, rnr, lambda: eng.state.solver == stm.Solver.RUNNING)
    check("A_ready_after_loss_is_not_a_verdict",
          queued[0] == "STARTING" and queued[2] == 0 and ran,
          {"while_start_queued": queued, "after_start": eng.state.solver.name})
    rnr.stop()

    # B.
    server = _Server()
    eng, rnr = make(server)
    eng.dispatch(events.RunRequested())
    eng.tick(rnr)
    server.down = True
    server.gate.set()
    ended = settle(eng, rnr, lambda: eng.state.server == stm.Server.UNKNOWN)
    check("B_start_lost_ends_the_run",
          ended and eng.state.solver == stm.Solver.NO_DATA
          and eng.state.starting_poll_guard == 0,
          {"solver": eng.state.solver.name, "server": eng.state.server.name,
           "guard": eng.state.starting_poll_guard})
    rnr.stop()

    def build_waited(eng):
        return (eng.state.activity.name, eng.state.solver.name)

    # C.
    server = _Server()
    eng, rnr = make(server)
    eng.dispatch(events.BuildRequested())
    rnr._do_query()
    eng.tick(rnr)
    queued = build_waited(eng)
    server.gate.set()
    built = settle(eng, rnr, lambda: eng.state.activity == stm.Activity.IDLE)
    check("C_ready_before_build_request_is_not_a_verdict",
          queued == ("BUILDING", "BUILDING") and built and server.building == 0
          and eng.state.solver == stm.Solver.READY,
          {"while_build_queued": queued, "after_build": build_waited(eng),
           "build_polls_left": server.building})
    rnr.stop()

    # D.
    server = _Server()
    eng, rnr = make(server)
    eng.dispatch(events.BuildRequested())
    server.down = True
    rnr._do_query()
    server.down = False
    rnr._do_query()
    eng.tick(rnr)
    queued = build_waited(eng)
    server.gate.set()
    built = settle(eng, rnr, lambda: eng.state.activity == stm.Activity.IDLE)
    check("D_build_kept_across_server_loss",
          queued == ("BUILDING", "BUILDING") and built and server.building == 0
          and eng.state.solver == stm.Solver.READY,
          {"while_build_queued": queued, "after_build": build_waited(eng),
           "build_polls_left": server.building})
    rnr.stop()
    backends._last_query_unreachable = False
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
