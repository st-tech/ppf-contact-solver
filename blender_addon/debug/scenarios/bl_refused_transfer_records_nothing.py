# File: scenarios/bl_refused_transfer_records_nothing.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A Transfer whose upload the add-on refuses at its last stage records
# nothing and drops nothing.
#
# Background: Transfer encodes the scene over several modal ticks and asks for
# the upload only at the last one. Something can change in between (here the
# connection drops), and the upload is then refused. The last stage still
# recorded the scene's topology stamp as transferred, which silences the
# stale-topology warning for a scene the server never received, and dropped
# the fetched animation the new upload would have replaced.
#
#   A. refused_upload_records_nothing: with the connection gone before the
#      last stage, the Transfer ends, the topology stamp is still empty, the
#      encoded one is still pending, and the fetched animation map keeps its
#      entry.
#
# No server, no solver: the real reducer, facade and Transfer operator, with
# a stub backend; the engine's state is staged and reset afterward.

from __future__ import annotations

from . import _runner as r


NEEDS_BLENDER = True

# Left out where Blender runs --background (the Windows CI leg): its driver defines DEFERRED, answered from Blender's event loop.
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

ROOT = "/tmp/_rig_refused_transfer"
PROJECT = "rig-refused-transfer"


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


saved = {"name": runner.project_name, "backend": runner._backend}
step = {"n": 0, "invoked": None, "poll": None, "deadline": 0.0}
state = groups.get_addon_data(bpy.context.scene).state


def restore():
    runner._backend = saved["backend"]
    runner.project_name = saved["name"]
    runner.execute(effects.DoResetAnimationBuffer())
    engine.reset()


def DEFERRED():
    step["n"] += 1
    try:
        if step["n"] == 1:
            bpy.ops.object.select_all(action="SELECT")
            bpy.ops.object.delete(use_global=False)
            bpy.ops.mesh.primitive_plane_add(size=1.0)
            plane = bpy.context.active_object
            made = group_tools.create_group({"name": "Cloth", "type": "SHELL"})
            group_tools.add_objects_to_group(
                {"group_uuid": made["group_uuid"], "object_names": [plane.name]})
            state.project_name = PROJECT
            state.mesh_hash_json = ""
            runner.project_name = PROJECT
            runner._backend = _Stub()
            engine.reset()
            with engine._lock:
                engine._state = replace(
                    stm.AppState(), phase=stm.Phase.ONLINE,
                    server=stm.Server.RUNNING, solver=stm.Solver.NO_DATA,
                    remote_root=ROOT)
            with runner._anim_lock:
                runner._anim_map["rig-sentinel"] = [0]
            step["poll"] = bool(solver_ui.SOLVER_OT_Transfer.poll(bpy.context))
            win = bpy.context.window_manager.windows[0]
            with bpy.context.temp_override(window=win, area=win.screen.areas[0]):
                step["invoked"] = sorted(bpy.ops.solver.transfer())
            # The connection drops before the last stage runs.
            current = engine.state
            with engine._lock:
                engine._state = replace(current, phase=stm.Phase.OFFLINE)
            step["deadline"] = time.monotonic() + 20.0
            return 0.2
        if solver_ui._staged_encode_active() and time.monotonic() < step["deadline"]:
            return 0.2
        with runner._anim_lock:
            kept = "rig-sentinel" in runner._anim_map
        result["checks"]["A_refused_upload_records_nothing"] = {
            "ok": step["poll"] is True
            and step["invoked"] == ["RUNNING_MODAL"]
            and not solver_ui._staged_encode_active()
            and state.mesh_hash_json == ""
            and bool(state.pending_mesh_hash_json)
            and kept,
            "details": {"poll": step["poll"], "invoked": step["invoked"],
                        "still_staging": solver_ui._staged_encode_active(),
                        "stamp": state.mesh_hash_json[:80],
                        "pending": bool(state.pending_mesh_hash_json),
                        "animation_kept": kept},
        }
        restore()
        return None
    except Exception as exc:
        result["errors"].append(type(exc).__name__ + ": " + str(exc))
        result["errors"].append(traceback.format_exc())
        restore()
        return None
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
