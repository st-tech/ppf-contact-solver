# File: scenarios/bl_fetched_record_follows_project.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The scene's record of fetched frames belongs to the project its frames came
# from, on every path to another project, not only a switch while connected.
#
# Background: Fetch All asks only for the frames the record does not list.
# A rename while connected clears the record, but a rename made offline
# switches nothing, so the next Connect came up on the new name with the old
# project's record and Fetch All skipped every frame number it listed.
#
#   A. offline_rename_then_connect_reads_empty: frames recorded from project
#      a, an offline rename to b (the record still reads as a's while
#      offline), then Connect on b: the record reads empty.
#   B. new_project_frame_starts_new_record: the first frame applied from b
#      replaces a's entries rather than joining them.
#   C. reconnect_same_project_keeps_record: disconnecting and connecting
#      again to the project the frames came from keeps them.
#
# No server, no solver: the real reducer, facade and runner, with a stub
# backend.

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
                "other_solvers": 0, "root": "/tmp/_rig_own_" + project,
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
                remote_root="/tmp/_rig_own_" + str(runner.project_name))

    def hold_frames():
        state.clear_fetched_frames()
        for n in (1, 2, 3):
            state.add_fetched_frame(n)

    def record():
        return state.convert_fetched_frames_to_list()

    def offline():
        put(phase=stm.Phase.OFFLINE)
        runner.project_name = None

    def connect_as_panel():
        # What the Connect button does with the field before connecting.
        com.set_project_name(state.project_name)
        put()

    saved_name, saved_backend = runner.project_name, runner._backend
    saved_field = state.project_name
    try:
        runner._backend = _Stub()
        runner.project_name = "rig-own-a"
        put()
        state.project_name = "rig-own-a"
        settle(lambda: not runner.commands_pending())

        # A. Offline rename, then Connect on the new name.
        state.clear_fetched_frames()
        hold_frames()
        offline()
        state.project_name = "rig-own-b"
        offline_record = record()
        connect_as_panel()
        result["checks"]["A_offline_rename_then_connect_reads_empty"] = {
            "ok": runner.project_name == "rig-own-b" and record() == []
            and offline_record == [1, 2, 3],
            "details": {"project": runner.project_name, "record": record(),
                        "offline_record": offline_record},
        }

        # B. The first frame fetched from the new project starts its record.
        state.add_fetched_frame(2)
        result["checks"]["B_new_project_frame_starts_new_record"] = {
            "ok": record() == [2],
            "details": {"record": record()},
        }

        # C. Reconnecting to the project the frames came from keeps them.
        state.clear_fetched_frames()
        hold_frames()
        offline()
        connect_as_panel()
        result["checks"]["C_reconnect_same_project_keeps_record"] = {
            "ok": runner.project_name == "rig-own-b" and record() == [1, 2, 3],
            "details": {"project": runner.project_name, "record": record()},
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
