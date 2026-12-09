# File: scenarios/bl_aborted_job_stays_aborted.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A data transfer aborted while it waited behind another job ran after all once
# a new transfer was asked for: both shared one interrupt flag, which the new
# request lowered.
#
#   A. aborted_job_stays_aborted: the queued receive still reads its abort, and
#      the send asked for afterwards does not.
#
# No server, no solver: the real runner and its worker with a stub backend.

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
    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    facade = imp(".core.facade")
    effects = imp(".core.effects")
    engine, runner = facade.engine, facade.runner
    release, seen = threading.Event(), {}

    class _Stub:
        backend_type = "linux_native"
        server_port = 9090

        @property
        def current_directory(self):
            return "/tmp"

        def exec_command(self, command, shell=False):
            release.wait(10.0)
            return {"exit_code": 0, "stdout": [], "stderr": []}

        def receive_data(self, path, project, chunk_size=None,
                         progress_cb=None, interrupt_cb=None):
            seen["receive"] = bool(interrupt_cb())
            return b""

        def send_data(self, path, data, project, chunk_size=None,
                      progress_cb=None, interrupt_cb=None):
            seen["send"] = bool(interrupt_cb())

        def query(self, request, project, chunk):
            return ({}, False)

        def is_alive(self):
            return True

        def disconnect(self):
            pass

    saved_name, saved_backend = runner.project_name, runner._backend
    try:
        runner.project_name = "rig-aborted"
        runner._backend = _Stub()
        for effect in (
            effects.DoExec(command="true", command_id=1),
            effects.DoClearInterrupt(),
            effects.DoReceiveData(remote_path="a", command_id=2),
            effects.DoSetInterrupt(),
            effects.DoClearInterrupt(),
            effects.DoSendData(remote_path="b", data=b"x", command_id=3),
        ):
            runner.execute(effect)
        release.set()
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and runner.commands_pending():
            time.sleep(0.02)
        check("A_aborted_job_stays_aborted",
              seen == {"receive": True, "send": False}, {"read": seen})
    finally:
        release.set()
        time.sleep(0.1)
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
