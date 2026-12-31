# File: scenarios/bl_refused_upload_records_nothing.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A Transfer records the scene as transferred, and drops its fetched
# animation, once its upload has landed on the server, not when the add-on
# accepts the request.
#
# Background: the Transfer operator recorded the topology stamp and the
# world matrices of its objects, and cleared the animation map, as soon as the
# reducer took the request up. An upload the server then refused (it is
# building, or busy with another project) or the transport lost left the
# scene recorded as transferred with matrices of data the server never took,
# and silenced the stale-topology warning for it.
#
#   A. failed_upload_records_nothing: the stub's upload fails. The Transfer
#      ends in an error, the topology stamp is still empty, the encoded one is
#      still pending, and the animation map keeps its entry.
#   B. landed_upload_records_scene: the upload lands. The stamp is recorded,
#      nothing is pending, and the animation map is dropped.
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
import bpy, time, traceback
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

ROOT = "/tmp/_rig_refused_upload"
PROJECT = "rig-refused-upload"
SENTINEL = "rig-sentinel"


class _Stub:
    backend_type = "linux_native"
    server_port = 9090
    fail = True
    uploads = 0

    @property
    def current_directory(self):
        return "/tmp"

    def query(self, request, project, chunk):
        return ({"protocol_version": protocol.PROTOCOL_VERSION, "upload_id": "u1",
                 "status": protocol.STATUS_NO_BUILD, "root": ROOT}, True)

    def upload_atomic(self, *args, **kwargs):
        self.uploads += 1
        if self.fail:
            raise RuntimeError("rig: the server refused the upload")

    def receive_data(self, path, project, chunk_size=None, **_):
        raise RuntimeError("rig: nothing to receive")

    def is_alive(self):
        return True

    def disconnect(self):
        pass


stub = _Stub()
# The errors reported. A status answer clears the one shown, so it can be gone
# before the driver looks.
reported = []
dispatch = engine.dispatch


def watched_dispatch(event):
    if type(event).__name__ == "ErrorOccurred":
        reported.append(str(event.error))
    return dispatch(event)


engine.dispatch = watched_dispatch
saved = {"name": runner.project_name, "backend": runner._backend}
state = groups.get_addon_data(bpy.context.scene).state
saved["field"] = state.project_name
st = {"step": 0, "t": 0.0, "invoked": None}


def stage(fail):
    stub.fail = fail
    stub.uploads = 0
    reported.clear()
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


def kept():
    with runner._anim_lock:
        return SENTINEL in runner._anim_map


def snapshot():
    return {"invoked": st["invoked"], "uploads": stub.uploads,
            "stamp": bool(state.mesh_hash_json),
            "pending": bool(state.pending_mesh_hash_json),
            "animation_kept": kept(), "error": any("refused the upload" in e for e in reported)}


def restore():
    engine.dispatch = dispatch
    stub.fail = True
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
            stage(True)
            st["step"] = 1
            return 0.2
        if st["step"] == 1:
            # The upload ran and failed, and the failure was taken.
            if not (stub.uploads and reported and engine.state.activity == stm.Activity.IDLE) \
                    and time.monotonic() - st["t"] < 20.0:
                return 0.2
            facade.tick()
            snap = snapshot()
            result["checks"]["A_failed_upload_records_nothing"] = {
                "ok": snap["invoked"] == ["RUNNING_MODAL"] and snap["uploads"] == 1
                and snap["error"] and not snap["stamp"] and snap["pending"]
                and snap["animation_kept"],
                "details": snap,
            }
            engine.reset()
            st["step"] = 2
            st["t"] = time.monotonic()
            return 0.5
        if st["step"] == 2:
            # The first Transfer's modal ends before the second is pressed.
            if solver_ui._staged_encode_active():
                return 0.2
            stage(False)
            st["step"] = 3
            return 0.2
        if st["step"] == 3:
            # The upload landed and its record was made.
            if not (stub.uploads and state.mesh_hash_json) \
                    and time.monotonic() - st["t"] < 20.0:
                return 0.2
            facade.tick()
            snap = snapshot()
            result["checks"]["B_landed_upload_records_scene"] = {
                "ok": snap["invoked"] == ["RUNNING_MODAL"] and snap["uploads"] == 1
                and snap["stamp"] and not snap["pending"]
                and not snap["animation_kept"],
                "details": snap,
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
