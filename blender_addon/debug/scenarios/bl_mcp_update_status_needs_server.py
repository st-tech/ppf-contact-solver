# File: scenarios/bl_mcp_update_status_needs_server.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# MCP update_remote_status refuses while no server runs, as the panel's
# Update Status button does, instead of answering that an update started.
#
# Background: the add-on sends a status query only while a server runs, and
# the panel greys its button otherwise. The MCP tool checked the connection
# and that nothing was in flight, then answered "Status update initiated"
# for a query the add-on had dropped, so an agent read the old status as
# fresh.
#
#   A. no_server_refused: connected, no server running; the tool answers an
#      error naming the server, no query reaches the backend, and the
#      panel's button is greyed out.
#   B. running_server_queries: connected with a server running; the tool
#      answers success, the query reaches the backend, and the button is
#      enabled, as before.
#
# Pure UI scenario: no server, no solver. The real reducer and facade with a
# stub backend; the engine's phase is staged and put back afterward.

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
    protocol = imp(".core.protocol")
    groups = imp(".models.groups")
    conn = imp(".mcp.handlers.connection")
    control = imp(".ui.solver_control_ops")
    engine, runner = facade.engine, facade.runner
    state = groups.get_addon_data(bpy.context.scene).state
    PROJECT = "rig-update-status"
    queries = []

    class _Stub:
        backend_type = "linux_native"
        server_port = 9090

        @property
        def current_directory(self):
            return "/tmp"

        def query(self, request, project, chunk):
            queries.append(dict(request))
            return ({
                "protocol_version": protocol.PROTOCOL_VERSION,
                "upload_id": "", "status": protocol.STATUS_NO_DATA, "error": "",
                "frame": 0, "initialized": False, "loaded": False,
                "other_solvers": 0, "root": "/tmp/_rig_update_status",
                "data_hash": "", "param_hash": "",
            }, True)

        def receive_data(self, path, project, chunk_size=None, **_):
            raise RuntimeError("rig: nothing to receive")

        def is_alive(self):
            return True

        def disconnect(self):
            pass

    def settle(cond, limit=2.0):
        end = time.monotonic() + limit
        while time.monotonic() < end and not cond():
            facade.tick()
            time.sleep(0.02)
        return cond()

    def stage(server):
        queries.clear()
        with engine._lock:
            engine._state = replace(
                stm.AppState(), phase=stm.Phase.ONLINE, server=server,
                activity=stm.Activity.IDLE, remote_root="/tmp/_rig_update_status")

    saved_name, saved_backend = runner.project_name, runner._backend
    saved_field = state.project_name
    try:
        runner._backend = _Stub()
        state.project_name = PROJECT
        runner.project_name = PROJECT

        stage(stm.Server.UNKNOWN)
        poll = control.SOLVER_OT_UpdateStatus.poll(bpy.context)
        answer = conn.update_remote_status({})
        settle(lambda: bool(queries), limit=0.5)
        result["checks"]["A_no_server_refused"] = {
            "ok": answer.get("status") == "error"
            and "server" in answer.get("message", "").lower()
            and queries == [] and poll is False,
            "details": {"answer": answer, "queries": queries[:], "poll": poll},
        }

        stage(stm.Server.RUNNING)
        poll = control.SOLVER_OT_UpdateStatus.poll(bpy.context)
        answer = conn.update_remote_status({})
        settle(lambda: bool(queries))
        result["checks"]["B_running_server_queries"] = {
            "ok": answer.get("status") == "success" and len(queries) >= 1
            and poll is True,
            "details": {"answer": answer, "queries": queries[:], "poll": poll},
        }
        settle(lambda: not runner.commands_pending())
    finally:
        time.sleep(0.2)
        runner._backend = saved_backend
        runner.project_name = saved_name
        runner._response_cache.clear()
        engine.reset()
        state.project_name = saved_field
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
