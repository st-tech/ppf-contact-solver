# File: scenarios/bl_lost_requests_are_reported.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A request that is lost, refused or never sent is neither taken for done nor
# left waiting.
#
# Background: a Run still queued when the connection ended counted as taken up
# and deleted the previous animation. A Terminate the server did not take left
# "Aborting..." for the whole run. Save and Quit reported success whatever
# became of the request. A launch report after a Cancel showed the server
# running again, and a failed stop stayed "Stopping Server..." for good.
#
#   A. queued_run_dies_with_its_connection: disconnecting withdraws the start,
#      and the scene's animation is not cleared.
#   B. refused_terminate_ends_the_abort: the abort ends with the reason.
#   C. save_and_quit_needs_a_run: refused with none at work.
#   D. refused_save_and_quit_is_shown: the server's reason is reported, and
#      the run is still shown running.
#   E. late_launch_report_ignored / F. failed_stop_ends.
#
# No server, no solver: the real reducer, facade, runner and I/O worker, with a
# stub backend.

from __future__ import annotations

from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import threading, time, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})


def check(name, ok, details):
    result["checks"][name] = {"ok": bool(ok), "details": details}


try:
    from dataclasses import replace

    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    facade = imp(".core.facade")
    stm = imp(".core.state")
    events = imp(".core.events")
    effects = imp(".core.effects")
    protocol = imp(".core.protocol")
    engine, runner, com = facade.engine, facade.runner, facade.communicator
    release, sent = threading.Event(), []
    # What the stub server's polls say, and the errors reported to the engine
    # (a good poll clears the one shown).
    world, reported = {"status": protocol.STATUS_READY}, []
    real_report = runner._report

    def record_report(event, *args, **kwargs):
        reported.append(str(getattr(event, "error", "") or ""))
        return real_report(event, *args, **kwargs)

    class _Stub:
        backend_type = "linux_native"
        server_port = 9090

        @property
        def current_directory(self):
            return "/tmp"

        def exec_command(self, command, shell=False):
            release.wait(10.0)
            return {"exit_code": 0, "stdout": [], "stderr": []}

        def query(self, request, project, chunk):
            name = (request or {}).get("request")
            if name:
                sent.append(name)
            if name in ("terminate", "save_and_quit"):
                return ({"error": "rig refuses " + name}, True)
            return ({
                "protocol_version": protocol.PROTOCOL_VERSION,
                "upload_id": "", "status": world["status"], "error": "",
                "frame": 1, "initialized": True, "loaded": True,
                "other_solvers": 0, "root": "/tmp/_rig_lost",
                "data_hash": "", "param_hash": "",
            }, True)

        def is_alive(self):
            return True

        def disconnect(self):
            pass

    def settle(cond, limit=5.0):
        end = time.monotonic() + limit
        while time.monotonic() < end and not cond():
            facade.tick()
            time.sleep(0.02)
        return cond()

    def put(solver, server=stm.Server.RUNNING, activity=stm.Activity.IDLE):
        # A disconnect forgets both.
        runner._backend = _Stub()
        runner.project_name = "rig-lost"
        world["status"] = (protocol.STATUS_BUSY if solver == stm.Solver.RUNNING
                           else protocol.STATUS_READY)
        with engine._lock:
            engine._state = replace(
                stm.AppState(), phase=stm.Phase.ONLINE, server=server,
                solver=solver, activity=activity, remote_root="/tmp/_rig_lost")

    saved_name, saved_backend = runner.project_name, runner._backend
    try:
        runner._report = record_report
        put(stm.Solver.READY)
        runner.execute(effects.DoExec("hold", False, command_id=1))
        cleared = []
        accepted = com.run(None, on_taken_up=lambda: cleared.append(True))
        com.disconnect()
        release.set()
        time.sleep(0.3)
        facade.tick()
        check("A_queued_run_dies_with_its_connection",
              accepted and not cleared and "start" not in sent,
              {"accepted": accepted, "cleared": cleared, "sent": sent})

        put(stm.Solver.RUNNING)
        com.terminate()
        done = settle(lambda: engine.state.activity == stm.Activity.IDLE)
        check("B_refused_terminate_ends_the_abort",
              done and any("rig refuses terminate" in e for e in reported),
              {"activity": str(engine.state.activity), "reported": reported})

        # The polls the terminate left behind are taken first.
        time.sleep(0.3)
        facade.tick()
        put(stm.Solver.READY)
        refused = com.save_and_quit()
        put(stm.Solver.RUNNING)
        taken = com.save_and_quit()
        settle(lambda: any("save_and_quit" in e for e in reported))
        check("C_save_and_quit_needs_a_run", not refused and taken,
              {"with_no_run": refused, "with_a_run": taken})
        check("D_refused_save_and_quit_is_shown",
              any("rig refuses save_and_quit" in e for e in reported)
              and engine.state.solver == stm.Solver.RUNNING,
              {"reported": reported, "solver": str(engine.state.solver)})

        time.sleep(0.3)
        facade.tick()
        put(stm.Solver.READY, server=stm.Server.STOPPING)
        runner._backend = None
        engine.dispatch(events.ServerLaunched())
        facade.tick()
        check("E_late_launch_report_ignored",
              engine.state.server == stm.Server.STOPPING,
              {"server": str(engine.state.server)})
        engine.dispatch(events.ErrorOccurred(error="rig stop failed", source="stop_server",
                                             ends_stop=True))
        facade.tick()
        check("F_failed_stop_ends", engine.state.server == stm.Server.UNKNOWN,
              {"server": str(engine.state.server)})
    finally:
        runner._report = real_report
        release.set()
        time.sleep(0.2)
        runner._backend = saved_backend
        runner.project_name = saved_name
        engine.reset()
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
