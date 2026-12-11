# File: scenarios/bl_server_lifecycle_races.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A project switch waits while a command for the old project is queued or
# running, and Start Server is not taken over a server an earlier answer says
# runs.
#
# Background: switching projects on an open connection drops what the jobs
# of the old project report, so that a status answer about the old project
# cannot land on the new one. Start Server and Stop Server run on the same
# worker, and their report (ServerLaunched, ServerStopped, or the error of a
# launch that failed) is the only way out of "Server Launching..." and
# "Stopping Server...": a background poll does not report a server it never
# saw running. A rename while either was under way (the project name field,
# a script, MCP set_scene_parameters) was accepted, the report was dropped,
# and the panel showed the server starting or stopping for good.
#
#   A. stop_reported_across_rename: Stop Server is under way when the
#      project is renamed. The switch is refused, the stop's report arrives,
#      and the server is shown stopped.
#   B. failed_launch_reported_across_rename: the same for a Start Server
#      whose launch fails: its error arrives and the server is shown not
#      running.
#   C. abort_cancels_build_across_rename: an Abort of a build waited on
#      queues the build's cancel behind the build request still on the wire,
#      and an answer from before the build ends the abort. A rename then was
#      accepted, the cancel was dropped with the old project's jobs, and the
#      server went on building what the user had aborted. The switch is
#      refused until the cancel has gone out.
#   D. start_refused_once_server_answers: Start Server is clicked while the
#      server is not known to run, and an answer queued ahead of the click
#      says it runs (busy with another project). The click was taken as a
#      launch over the running server; the launch failed and the state showed
#      the server not running and still busy with the other project. The
#      Start is refused and the server is shown running.
#
# No server, no solver: the real reducer, facade and runner, with a stub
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

    facade = imp(".core.facade")
    stm = imp(".core.state")
    events = imp(".core.events")
    protocol = imp(".core.protocol")
    engine, runner, com = facade.engine, facade.runner, facade.communicator

    class _Stub:
        backend_type = "linux_native"
        server_port = 9090

        def __init__(self):
            self.gate = threading.Event()
            self.entered = threading.Event()

        @property
        def current_directory(self):
            return "/tmp"

        def query(self, request, project, chunk):
            return ({}, False)

        def stop_server(self):
            self.entered.set()
            self.gate.wait(5.0)
            return None

        def start_server(self, *args):
            self.entered.set()
            self.gate.wait(5.0)
            raise RuntimeError("rig: launch refused")

        def is_alive(self):
            return True

        def disconnect(self):
            pass

    def settle(cond, limit=3.0):
        end = time.monotonic() + limit
        while time.monotonic() < end:
            facade.tick()
            if cond():
                return True
            time.sleep(0.02)
        facade.tick()
        return cond()

    def across_rename(server, act):
        stub = _Stub()
        with engine._lock:
            engine._state = replace(
                stm.AppState(), phase=stm.Phase.ONLINE, server=server,
                solver=stm.Solver.NO_DATA, remote_root="/tmp/_rig_switch_srv")
        runner.project_name = "rig-srv-old"
        runner._backend = stub
        act()
        entered = stub.entered.wait(3.0)
        during = engine.state.server.name
        refusal = com.switch_project("rig-srv-new")
        stub.gate.set()
        ended = settle(lambda: engine.state.server == stm.Server.UNKNOWN)
        return {"entered": entered, "during": during, "refusal": refusal,
                "ended": ended, "server": engine.state.server.name,
                "project": runner.project_name}

    class _Builder(_Stub):
        def __init__(self):
            super().__init__()
            self.asked = []

        def query(self, request, project, chunk):
            req = (request or {}).get("request", "")
            self.asked.append(req)
            if req == "build":
                self.entered.set()
                self.gate.wait(5.0)
            return (no_build(), True)

    def no_build():
        return {
            "protocol_version": protocol.PROTOCOL_VERSION,
            "upload_id": "u1", "status": "NO_BUILD", "error": "",
            "frame": 0, "initialized": False, "loaded": False,
            "other_solvers": 0, "root": "/tmp/_rig_switch_srv",
            "data_hash": "", "param_hash": "",
        }

    def abort_across_rename():
        stub = _Builder()
        with engine._lock:
            engine._state = replace(
                stm.AppState(), phase=stm.Phase.ONLINE, server=stm.Server.RUNNING,
                solver=stm.Solver.BUILDING, activity=stm.Activity.BUILDING,
                remote_root="/tmp/_rig_switch_srv")
        runner.project_name = "rig-srv-old"
        runner._backend = stub
        runner._submit_cmd(runner._do_query, {"request": "build"}, 0)
        entered = stub.entered.wait(3.0)
        com.abort()
        aborting = engine.state.activity.name
        engine.dispatch(events.ServerPolled(response=no_build()))
        facade.tick()
        idle = engine.state.activity.name
        refusal = com.switch_project("rig-srv-new")
        stub.gate.set()
        sent = settle(lambda: "cancel_build" in stub.asked)
        return {"entered": entered, "aborting": aborting, "idle": idle,
                "refusal": refusal, "cancel_sent": sent, "asked": stub.asked,
                "project": runner.project_name}

    def start_after_answer():
        stub = _Stub()
        with engine._lock:
            engine._state = replace(
                stm.AppState(), phase=stm.Phase.ONLINE, server=stm.Server.UNKNOWN,
                solver=stm.Solver.NO_DATA, remote_root="/tmp/_rig_switch_srv")
        runner.project_name = "rig-srv-old"
        runner._backend = stub
        engine.dispatch(events.ServerPolled(response={
            "protocol_version": protocol.PROTOCOL_VERSION,
            "upload_id": "", "status": "", "error": "busy with rig-other",
            "busy_project": "rig-other", "busy_with": "build",
        }))
        com.start_server()
        launched = stub.entered.wait(1.0)
        stub.gate.set()
        settle(lambda: engine.state.server != stm.Server.LAUNCHING)
        return {"launched": launched, "server": engine.state.server.name,
                "busy_project": engine.state.busy_project}

    saved_name, saved_backend = runner.project_name, runner._backend
    try:
        a = across_rename(stm.Server.RUNNING, com.stop_server)
        result["checks"]["A_stop_reported_across_rename"] = {
            "ok": bool(a["entered"] and a["during"] == "STOPPING"
                       and a["refusal"] and a["ended"]
                       and a["project"] == "rig-srv-old"),
            "details": a,
        }
        engine.reset()
        b = across_rename(stm.Server.UNKNOWN, com.start_server)
        result["checks"]["B_failed_launch_reported_across_rename"] = {
            "ok": bool(b["entered"] and b["during"] == "LAUNCHING"
                       and b["refusal"] and b["ended"]
                       and b["project"] == "rig-srv-old"),
            "details": b,
        }
        engine.reset()
        c = abort_across_rename()
        result["checks"]["C_abort_cancels_build_across_rename"] = {
            "ok": bool(c["entered"] and c["aborting"] == "ABORTING"
                       and c["idle"] == "IDLE" and c["refusal"]
                       and c["cancel_sent"] and c["project"] == "rig-srv-old"),
            "details": c,
        }
        engine.reset()
        d = start_after_answer()
        result["checks"]["D_start_refused_once_server_answers"] = {
            "ok": bool(not d["launched"] and d["server"] == "RUNNING"
                       and d["busy_project"] == "rig-other"),
            "details": d,
        }
    finally:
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
