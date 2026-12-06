# File: scenarios/bl_rename_clears_fetched_record.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A project switch forgets the scene's record of fetched frames, so Fetch All
# fetches the new project's frames instead of skipping the numbers the scene
# holds from the old one.
#
# Background: Fetch All asks only for the frames the scene does not list as
# applied. The list survived a rename, so after switching to a project with
# frames 1..3, a scene that had applied frames 1..3 of the old project fetched
# nothing and kept showing the old project's motion as the new one's.
#
#   A. accepted_rename_clears_record: renaming in the project name field
#      while connected and idle switches the connection and empties the
#      record.
#   B. refused_rename_keeps_record: a rename while the old project is busy is
#      refused and the record stays; the Transfer guard then completes the
#      switch once idle, and the record goes.
#   C. offline_rename_keeps_record: a rename with no connection switches
#      nothing and the record stays.
#   D. mcp_rename_clears_record: MCP set_scene_parameters' rename does what
#      the field does.
#
# No server, no solver: the real reducer, facade, runner and I/O worker,
# with a stub backend.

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
    solver_ui = imp(".ui.solver")
    remote = imp(".mcp.handlers.remote")
    engine, runner, com = facade.engine, facade.runner, facade.communicator
    state = groups.get_addon_data(bpy.context.scene).state

    class _Stub:
        backend_type = "linux_native"
        server_port = 9090

        @property
        def current_directory(self):
            return "/tmp"

        def query(self, request, project, chunk):
            return ({
                "protocol_version": protocol.PROTOCOL_VERSION,
                "upload_id": "", "status": protocol.STATUS_READY, "error": "",
                "frame": 3, "initialized": True, "loaded": True,
                "other_solvers": 0, "root": "/tmp/_rig_rec_" + project,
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
            time.sleep(0.02)
        return cond()

    def put(phase=stm.Phase.ONLINE, activity=stm.Activity.IDLE):
        with engine._lock:
            engine._state = replace(
                stm.AppState(), phase=phase, server=stm.Server.RUNNING,
                solver=stm.Solver.READY, activity=activity,
                remote_root="/tmp/_rig_rec_" + str(runner.project_name))

    def hold_frames():
        state.clear_fetched_frames()
        for n in (1, 2, 3):
            state.add_fetched_frame(n)

    def record():
        return state.convert_fetched_frames_to_list()

    saved_name, saved_backend = runner.project_name, runner._backend
    saved_field = state.project_name
    try:
        runner._backend = _Stub()
        runner.project_name = "rig-rec-a"
        put()
        state.project_name = "rig-rec-a"

        # A. Field rename while connected and idle.
        hold_frames()
        state.project_name = "rig-rec-b"
        settle(lambda: not runner.commands_pending())
        result["checks"]["A_accepted_rename_clears_record"] = {
            "ok": runner.project_name == "rig-rec-b" and record() == [],
            "details": {"project": runner.project_name, "record": record()},
        }

        # B. Refused while busy, then completed by the Transfer guard.
        put(activity=stm.Activity.FETCHING)
        hold_frames()
        state.project_name = "rig-rec-c"
        refused = (runner.project_name == "rig-rec-b", record())
        put()
        error = solver_ui._check_project_name_sync(bpy.context)
        settle(lambda: not runner.commands_pending())
        result["checks"]["B_refused_rename_keeps_record"] = {
            "ok": refused == (True, [1, 2, 3]) and not error
            and runner.project_name == "rig-rec-c" and record() == [],
            "details": {"while_busy": refused, "guard_error": error,
                        "project": runner.project_name, "record": record()},
        }

        # C. Offline rename switches nothing.
        put(phase=stm.Phase.OFFLINE)
        hold_frames()
        state.project_name = "rig-rec-d"
        result["checks"]["C_offline_rename_keeps_record"] = {
            "ok": runner.project_name == "rig-rec-c" and record() == [1, 2, 3],
            "details": {"project": runner.project_name, "record": record()},
        }

        # D. MCP rename.
        state.project_name = "rig-rec-c"
        put()
        hold_frames()
        answer = remote.set_scene_parameters({"project_name": "rig-rec-e"})
        settle(lambda: not runner.commands_pending())
        result["checks"]["D_mcp_rename_clears_record"] = {
            "ok": answer.get("status") == "success"
            and runner.project_name == "rig-rec-e" and record() == [],
            "details": {"answer": answer, "project": runner.project_name,
                        "record": record()},
        }
    finally:
        time.sleep(0.2)
        runner._backend = saved_backend
        runner.project_name = saved_name
        engine.reset()
        state.clear_fetched_frames()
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
