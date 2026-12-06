# File: scenarios/bl_build_pipeline_reports_acceptance.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A Transfer records the scene as transferred and drops its fetched
# animation before it hands the pipeline to the engine, and the engine may
# refuse it (the server busy with another project, a run at work, no
# connection): the facade's build_pipeline said nothing either way, so its
# caller could not tell a refused upload from one on its way.
#
#   A. build_pipeline_reports_acceptance: over a server busy with another
#      project build_pipeline returns False and the add-on stays as it was;
#      over a server holding no data it returns True and the upload is shown
#      in flight.
#
# No server, no solver: the real reducer, facade, runner and I/O worker, with
# a stub backend.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import time, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})


try:
    import bpy
    from dataclasses import replace

    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    facade = imp(".core.facade")
    stm = imp(".core.state")
    effects = imp(".core.effects")
    protocol = imp(".core.protocol")
    engine, runner, com = facade.engine, facade.runner, facade.communicator

    ROOT = "/tmp/_rig_build_pipeline_acceptance"

    class _Stub:
        backend_type = "linux_native"
        server_port = 9090

        @property
        def current_directory(self):
            return "/tmp"

        def query(self, request, project, chunk):
            return ({"protocol_version": protocol.PROTOCOL_VERSION, "upload_id": "",
                     "status": protocol.STATUS_NO_DATA, "root": ROOT}, True)

        def upload_atomic(self, *args, **kwargs):
            pass

        def receive_data(self, path, project, chunk_size=None, **_):
            raise RuntimeError("rig: nothing to receive")

        def is_alive(self):
            return True

        def disconnect(self):
            pass

    def online(**fields):
        engine.reset()
        with engine._lock:
            engine._state = replace(
                stm.AppState(), phase=stm.Phase.ONLINE, server=stm.Server.RUNNING,
                solver=stm.Solver.NO_DATA, remote_root=ROOT, **fields)

    def send():
        return com.build_pipeline(data=b"d", param=b"p", data_hash="dh",
                                  param_hash="ph", message="rig")

    saved_name, saved_backend = runner.project_name, runner._backend
    try:
        runner.project_name = "rig-build-pipeline-acceptance"
        runner._backend = _Stub()

        online(busy_project="other", busy_with="run")
        before = engine.state
        refused = send()
        unchanged = engine.state == before

        online()
        accepted = send()
        shown = engine.state.activity.name
        result["checks"]["A_build_pipeline_reports_acceptance"] = {
            "ok": refused is False and unchanged and accepted is True
                  and shown == "SENDING",
            "details": {"refused_returns": refused, "refused_unchanged": unchanged,
                        "accepted_returns": accepted, "accepted_activity": shown},
        }
    finally:
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and runner.commands_pending():
            time.sleep(0.02)
        time.sleep(0.05)
        runner._backend = saved_backend
        runner.project_name = saved_name
        runner.execute(effects.DoResetAnimationBuffer())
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
