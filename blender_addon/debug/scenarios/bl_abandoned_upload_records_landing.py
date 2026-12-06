# File: scenarios/bl_abandoned_upload_records_landing.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A Transfer records the scene as transferred once its upload has landed on
# the server, whether or not an Abort gave the request up before the report
# of the landing arrived.
#
# Background: an Abort between the server taking an upload and the add-on
# receiving its report left the add-on no longer sending, so the report was
# dropped. The server held the new data while the scene stayed unstamped: the
# objects' transferred world matrices were those of the data before, and a
# later Fetch All placed frames with them. The report now names its request,
# and the add-on records the landing for that request whenever it arrives.
#
#   A. abandoned_landing_is_recorded: the stub's upload blocks, the Abort is
#      pressed, the upload then returns. The stamp is recorded, nothing is
#      pending, the animation map is dropped, and no build was started.
#   B. recorded_stamp_is_the_transfers_own: another encode replaced the
#      pending stamp between the Abort and the report; the scene is recorded
#      with the stamp the Transfer that landed encoded, and the later pending
#      one stays pending.
#
# No server, no solver: the real Transfer operator under Blender's event
# loop, with the real reducer, facade and runner over a stub backend.

from __future__ import annotations

from . import _runner as r


NEEDS_BLENDER = True

# The operator's stages and the upload run on Blender's timers.
NEEDS_EVENT_LOOP = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, time, traceback, threading
from dataclasses import replace
result.setdefault("errors", [])
result.setdefault("checks", {})


def imp(m):
    return __import__(pkg + m, fromlist=["x"])


facade = imp(".core.facade")
stm = imp(".core.state")
effects = imp(".core.effects")
protocol = imp(".core.protocol")
groups = imp(".models.groups")
group_tools = imp(".mcp.handlers.group")
solver_ui = imp(".ui.solver")
engine, runner, com = facade.engine, facade.runner, facade.communicator

ROOT = "/tmp/_rig_abandoned_upload"
PROJECT = "rig-abandoned-upload"
SENTINEL = "rig-sentinel"


class _Stub:
    backend_type = "linux_native"
    server_port = 9090
    uploads = 0
    entered = False
    queries = []

    def __init__(self):
        self.release = threading.Event()

    @property
    def current_directory(self):
        return "/tmp"

    def query(self, request, project, chunk):
        self.queries.append((request or {}).get("request"))
        return ({"protocol_version": protocol.PROTOCOL_VERSION, "upload_id": "u1",
                 "status": protocol.STATUS_NO_BUILD, "root": ROOT}, True)

    def upload_atomic(self, *args, **kwargs):
        self.uploads += 1
        self.entered = True
        # The server takes the upload once this returns.
        self.release.wait(30.0)

    def receive_data(self, path, project, chunk_size=None, **_):
        raise RuntimeError("rig: nothing to receive")

    def is_alive(self):
        return True

    def disconnect(self):
        pass


stub = _Stub()
saved = {"name": runner.project_name, "backend": runner._backend}
state = groups.get_addon_data(bpy.context.scene).state
saved["field"] = state.project_name
st = {"step": 0, "t": 0.0, "invoked": None, "stamp": ""}


def kept():
    with runner._anim_lock:
        return SENTINEL in runner._anim_map


def restore():
    stub.release.set()
    engine.reset()
    runner._backend = saved["backend"]
    runner.project_name = saved["name"]
    runner.execute(effects.DoResetAnimationBuffer())
    state.project_name = saved["field"]
    engine.reset()


def DEFERRED():
    try:
        if st["step"] == 0:
            bpy.ops.object.select_all(action="SELECT")
            bpy.ops.object.delete(use_global=False)
            bpy.ops.mesh.primitive_plane_add(size=1.0)
            plane = bpy.context.active_object
            made = group_tools.create_group({"name": "Cloth", "type": "SHELL"})
            group_tools.add_objects_to_group(
                {"group_uuid": made["group_uuid"], "object_names": [plane.name]})
            state.project_name = PROJECT
            runner.project_name = PROJECT
            runner._backend = stub
            state.mesh_hash_json = ""
            state.pending_mesh_hash_json = ""
            engine.reset()
            with engine._lock:
                engine._state = replace(
                    stm.AppState(), phase=stm.Phase.ONLINE, server=stm.Server.RUNNING,
                    solver=stm.Solver.NO_DATA, remote_root=ROOT)
            with runner._anim_lock:
                runner._anim_map[SENTINEL] = [0]
            win = bpy.context.window_manager.windows[0]
            with bpy.context.temp_override(window=win, area=win.screen.areas[0]):
                st["invoked"] = sorted(bpy.ops.solver.transfer())
            st["t"] = time.monotonic()
            st["step"] = 1
            return 0.2
        if st["step"] == 1:
            # The upload is on the wire: the server has not answered yet.
            if not stub.entered and time.monotonic() - st["t"] < 20.0:
                return 0.2
            st["stamp"] = state.pending_mesh_hash_json
            com.abort()
            facade.tick()
            # Another encode replaces the pending stamp before the report.
            state.pending_mesh_hash_json = "{\"second\": 1}"
            stub.release.set()
            st["step"] = 2
            st["t"] = time.monotonic()
            return 0.2
        if st["step"] == 2:
            # The report is taken: the landing is recorded.
            if not state.mesh_hash_json and time.monotonic() - st["t"] < 20.0:
                return 0.2
            facade.tick()
            built = "build" in stub.queries
            result["checks"]["A_abandoned_landing_is_recorded"] = {
                "ok": st["invoked"] == ["RUNNING_MODAL"] and stub.uploads == 1
                and bool(st["stamp"]) and not built and not kept(),
                "details": {"invoked": st["invoked"], "uploads": stub.uploads,
                            "built": built, "animation_kept": kept(),
                            "stamp": bool(state.mesh_hash_json)},
            }
            result["checks"]["B_recorded_stamp_is_the_transfers_own"] = {
                "ok": state.mesh_hash_json == st["stamp"]
                and state.pending_mesh_hash_json == "{\"second\": 1}",
                "details": {"recorded": state.mesh_hash_json, "encoded": st["stamp"],
                            "pending": state.pending_mesh_hash_json},
            }
            restore()
            return None
    except Exception as exc:
        result["errors"].append(type(exc).__name__ + ": " + str(exc))
        result["errors"].append(traceback.format_exc())
        restore()
        return None
    return None
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
