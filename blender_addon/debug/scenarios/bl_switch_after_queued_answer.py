# File: scenarios/bl_switch_after_queued_answer.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A project switch decides on the answers already received for the old
# project, not on the state from before them.
#
# Background: the worker's reports wait in the engine's queue until the next
# tick. A rename (the project name field, a script, MCP set_scene_parameters)
# read the state, switched the connection to the new project, and only then
# processed the reports queued ahead of it. An answer saying the old
# project's run was going on (as the first answer after a reconnect to a
# running server says) then asked for that run's latest frame on the
# connection that now names the new project: the old project's folder was
# fetched under the new name, after everything held for the old project had
# been dropped, and its frame was applied as the new project's.
#
#   A. running_answer_queued_at_rename: the add-on idle on the old project,
#      an answer "the old project's run is going on" queued, then a rename.
#      The switch is refused (the project is busy), and nothing of the old
#      project's folder is asked for under the new project's name.
#
# No server, no solver: the real reducer, facade and runner, with a stub
# backend that records what it is asked for.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import time, traceback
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

    OLD_ROOT = "/tmp/_rig_switch_answer_old"

    class _Stub:
        backend_type = "linux_native"
        server_port = 9090

        def __init__(self):
            self.received = []

        @property
        def current_directory(self):
            return "/tmp"

        def query(self, request, project, chunk):
            return ({}, False)

        def receive_data(self, path, project, chunk_size=None):
            self.received.append((path, project))
            raise RuntimeError("rig: nothing to receive")

        def is_alive(self):
            return True

        def disconnect(self):
            pass

    saved_name, saved_backend = runner.project_name, runner._backend
    try:
        stub = _Stub()
        with engine._lock:
            engine._state = replace(
                stm.AppState(), phase=stm.Phase.ONLINE, server=stm.Server.RUNNING,
                solver=stm.Solver.NO_DATA, remote_root=OLD_ROOT)
        runner.project_name = "rig-answer-old"
        runner._backend = stub
        engine.dispatch(events.ServerPolled(response={
            "protocol_version": protocol.PROTOCOL_VERSION,
            "upload_id": "u1", "status": protocol.STATUS_BUSY, "error": "",
            "frame": 7, "initialized": True, "loaded": True,
            "other_solvers": 0, "root": OLD_ROOT,
            "data_hash": "", "param_hash": "",
        }))
        refusal = com.switch_project("rig-answer-new")
        end = time.monotonic() + 1.0
        while time.monotonic() < end and not stub.received:
            time.sleep(0.02)
        time.sleep(0.1)
        foreign = [p for p, project in stub.received
                   if p.startswith(OLD_ROOT) and project != "rig-answer-old"]
        result["checks"]["A_running_answer_queued_at_rename"] = {
            "ok": bool(refusal and runner.project_name == "rig-answer-old"
                       and not foreign),
            "details": {"refusal": refusal, "project": runner.project_name,
                        "solver": engine.state.solver.name,
                        "received": stub.received},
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
