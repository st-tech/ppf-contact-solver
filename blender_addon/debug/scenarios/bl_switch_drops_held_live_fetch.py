# File: scenarios/bl_switch_drops_held_live_fetch.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A live fetch held back for the frame pump does not outlive a project
# switch.
#
# Background: during a run, the latest frame is fetched after every answer.
# While the frame pump is still writing the previous frame, that fetch is
# held back and sent the moment the pump is through. A run that ended while
# the pump was still writing left the add-on idle with that fetch still
# held, so a rename (the project name field, a script, MCP
# set_scene_parameters) was accepted; the pump then finished and sent the
# held fetch of the old project's folder on the connection that names the
# new project, which fetched the old project's latest frame under the new
# name.
#
#   A. held_live_fetch_dropped_at_switch: a live run of the old project with
#      the pump part way through a frame, the run ends, the project is
#      renamed, then the pump finishes. Nothing of the old project's folder
#      is asked for under the new project's name.
#
# No server, no solver: the real reducer, facade, runner and I/O worker,
# with a stub backend that records what it is asked for.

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

    OLD_ROOT = "/tmp/_rig_switch_held_old"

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

        def receive_data(self, path, project, chunk_size=None, **_):
            self.received.append((path, project))
            raise RuntimeError("rig: nothing to receive")

        def is_alive(self):
            return True

        def disconnect(self):
            pass

    def answer(status):
        return events.ServerPolled(response={
            "protocol_version": protocol.PROTOCOL_VERSION,
            "upload_id": "u1", "status": status, "error": "",
            "frame": 7, "initialized": True, "loaded": True,
            "other_solvers": 0, "root": OLD_ROOT,
            "data_hash": "", "param_hash": "",
        })

    def settle(cond, limit=2.0):
        end = time.monotonic() + limit
        while time.monotonic() < end and not cond():
            time.sleep(0.02)
        return cond()

    saved_name, saved_backend = runner.project_name, runner._backend
    try:
        stub = _Stub()
        with engine._lock:
            engine._state = replace(
                stm.AppState(), phase=stm.Phase.ONLINE, server=stm.Server.RUNNING,
                solver=stm.Solver.READY, remote_root=OLD_ROOT)
        runner.project_name = "rig-held-old"
        runner._backend = stub
        # The run goes on and the pump is part way through a frame: the live
        # fetch the answer asks for is held back.
        runner._response_cache.record({"status": protocol.STATUS_BUSY})
        runner.set_applying(True)
        engine.dispatch(answer(protocol.STATUS_BUSY))
        facade.tick()
        held = settle(lambda: runner._live_fetch_waiting is not None
                      and not runner.commands_pending())
        # The run ends; its last answer's fetch runs and finds nothing.
        runner._response_cache.record({"status": protocol.STATUS_READY})
        engine.dispatch(answer(protocol.STATUS_READY))
        facade.tick()
        settle(lambda: not runner.commands_pending())
        refusal = com.switch_project("rig-held-new")
        # The pump finishes its frame.
        runner.set_applying(False)
        time.sleep(0.3)
        settle(lambda: not runner.commands_pending())
        foreign = [p for p, project in stub.received
                   if p.startswith(OLD_ROOT) and project != "rig-held-old"]
        result["checks"]["A_held_live_fetch_dropped_at_switch"] = {
            "ok": bool(held and not refusal
                       and runner.project_name == "rig-held-new" and not foreign),
            "details": {"held": held, "refusal": refusal,
                        "project": runner.project_name,
                        "received": stub.received},
        }
    finally:
        time.sleep(0.2)
        runner.set_applying(False)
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
