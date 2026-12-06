# File: scenarios/bl_project_name_locked_while_commands.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The Project Name field in the main panel takes edits exactly when the
# project switch it asks for is taken.
#
# Background: a rename while connected switches the connection to the new
# project, and the switch is refused while a command of the current
# connection is queued or running (a Start or Stop Server, a probe), whose
# report it would drop. The field was locked only for a build, run,
# transfer or fetch in flight, so during Stop Server it took the new name,
# the switch was refused without a word, and the panel kept showing a name
# the connection did not use, after the stop as well.
#
#   A. field_locked_while_stop_runs: while Stop Server is running, the field
#      is locked and the switch refused; once the stop has reported, the
#      field is editable and the switch is taken.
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
    panel = imp(".ui.main_panel")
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

    saved_name, saved_backend = runner.project_name, runner._backend
    stub = _Stub()
    try:
        with engine._lock:
            engine._state = replace(
                stm.AppState(), phase=stm.Phase.ONLINE, server=stm.Server.RUNNING,
                solver=stm.Solver.NO_DATA, remote_root="/tmp/_rig_name_lock")
        runner.project_name = "rig-lock-old"
        runner._backend = stub
        com.stop_server()
        entered = stub.entered.wait(3.0)
        editable_during = panel._project_name_editable()
        refusal_during = com.switch_project("rig-lock-new")
        stub.gate.set()
        stopped = settle(lambda: engine.state.server == stm.Server.UNKNOWN
                         and not runner.commands_pending())
        editable_after = panel._project_name_editable()
        refusal_after = com.switch_project("rig-lock-new")
        result["checks"]["A_field_locked_while_stop_runs"] = {
            "ok": bool(entered and not editable_during and refusal_during
                       and stopped and editable_after and not refusal_after
                       and runner.project_name == "rig-lock-new"),
            "details": {"entered": entered, "editable_during": editable_during,
                        "refusal_during": refusal_during, "stopped": stopped,
                        "editable_after": editable_after,
                        "refusal_after": refusal_after,
                        "project": runner.project_name},
        }
    finally:
        stub.gate.set()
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
