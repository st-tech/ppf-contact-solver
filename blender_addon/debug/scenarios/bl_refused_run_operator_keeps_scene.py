# File: scenarios/bl_refused_run_operator_keeps_scene.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The Run button, pressed on a scene the server then refuses to start,
# leaves the scene as it was; one the server takes up ends cleared as before.
#
# Background: the Run operator cleared the scene's animation and its record
# of fetched frames, and keyed the visible shape as frame 1, as soon as the
# add-on accepted the request, before the server answered the start. A start
# the server refused (or answered busy with another project) still lost the
# earlier run's record. The operator now captures the shape at the same
# moment and clears only once the start settles and is not turned down.
#
#   A. refused_start_keeps_scene: frames 1-4 recorded as fetched. The Run
#      operator runs its stages and the server refuses the start; the record
#      still lists 1-4 and the mesh carries no frame-1 marker.
#   B. taken_up_start_clears_scene: the same, the server takes the start up;
#      the record is empty and the mesh carries the frame-1 marker, as before.
#
# No server, no solver: the real Run operator under Blender's event loop,
# with the real reducer, facade and runner over a stub backend; the scene's
# encodings are stood in by tokens.

from __future__ import annotations

from . import _runner as r


NEEDS_BLENDER = True

# The operator's stages and the start's answer run on Blender's timers.
NEEDS_EVENT_LOOP = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import time, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})

import bpy
from dataclasses import replace


def imp(m):
    return __import__(pkg + m, fromlist=["x"])


facade = imp(".core.facade")
stm = imp(".core.state")
effects = imp(".core.effects")
protocol = imp(".core.protocol")
groups = imp(".models.groups")
animation = imp(".core.animation")
ui_solver = imp(".ui.solver")
engine, runner, com = facade.engine, facade.runner, facade.communicator
scene = bpy.context.scene
scene_state = groups.get_addon_data(scene).state

ROOT = "/tmp/_rig_refused_run_operator"
PROJECT = "rig-refused-run-operator"
A = "aaaaaaaaaaaa"
REASON = "This run was not started."
MARKER = animation._FRAME_ONE_MARKER


def answer(status, refused=""):
    resp = {"protocol_version": protocol.PROTOCOL_VERSION, "upload_id": "u1",
            "status": status, "frame": 4, "root": ROOT, "error": refused,
            "run_id": A, "start_refused": refused, "saved_states": [2],
            "initialized": True, "loaded": True, "other_solvers": 0,
            "data_hash": "", "param_hash": ""}
    if status == protocol.STATUS_BUSY:
        resp["frame"] = 0
        resp["run_id"] = "bbbbbbbbbbbb"
    return resp


class _Stub:
    backend_type = "linux_native"
    server_port = 9090
    refuse = True
    running = False

    @property
    def current_directory(self):
        return "/tmp"

    def query(self, request, project, chunk):
        if request.get("request") == "start":
            if self.refuse:
                return (answer(protocol.STATUS_RESUMABLE, REASON), True)
            self.running = True
        if self.running:
            return (answer(protocol.STATUS_BUSY), True)
        return (answer(protocol.STATUS_RESUMABLE), True)

    def receive_data(self, path, project, chunk_size=None, **_):
        raise RuntimeError("rig: nothing to receive")

    def is_alive(self):
        return True

    def disconnect(self):
        pass


stub = _Stub()
saved = {"name": runner.project_name, "backend": runner._backend,
         "field": scene_state.project_name,
         "hashes": (ui_solver.data_hash_steps, ui_solver.param_hash_steps)}

bpy.ops.mesh.primitive_plane_add()
plane = bpy.context.active_object
plane.name = "RefusedRunPlane"
slot = groups.find_available_group_slot(scene)
bpy.ops.object.create_group()
group = getattr(groups.get_addon_data(scene), "object_group_" + str(slot))
group.object_type = "SHELL"
bpy.ops.object.select_all(action="DESELECT")
plane.select_set(True)
bpy.context.view_layer.objects.active = plane
bpy.ops.object.add_objects_to_group(group_index=slot)


def stage_resumable():
    stub.running = False
    runner._response_cache.record(answer(protocol.STATUS_RESUMABLE))
    engine.reset()
    with engine._lock:
        engine._state = replace(
            stm.AppState(), phase=stm.Phase.ONLINE, server=stm.Server.RUNNING,
            solver=stm.Solver.RESUMABLE, remote_root=ROOT, frame=4,
            server_upload_id="u1", known_upload_id="u1", known_run_id=A)
    scene_state.clear_fetched_frames()
    for n in (1, 2, 3, 4):
        scene_state.add_fetched_frame(n)
    if MARKER in plane.data:
        del plane.data[MARKER]


def press_run():
    win = bpy.context.window_manager.windows[0]
    with bpy.context.temp_override(window=win):
        return sorted(bpy.ops.solver.run())


def snapshot():
    return {"recorded": sorted(scene_state.convert_fetched_frames_to_list()),
            "marker": bool(plane.data.get(MARKER)),
            "solver": engine.state.solver.name,
            "start_refusal": engine.state.start_refusal}


runner.project_name = PROJECT
scene_state.project_name = PROJECT
runner._backend = stub


def rig_hash_steps(context):
    yield
    return "rig"


ui_solver.data_hash_steps = rig_hash_steps
ui_solver.param_hash_steps = rig_hash_steps

st = {"step": 0, "t": 0.0, "pressed": None}


def restore():
    ui_solver.data_hash_steps, ui_solver.param_hash_steps = saved["hashes"]
    stub.running = False
    engine.reset()
    runner._backend = saved["backend"]
    runner.project_name = saved["name"]
    runner.execute(effects.DoResetAnimationBuffer())
    runner.clear_fetched_frames()
    scene_state.clear_fetched_frames()
    scene_state.project_name = saved["field"]
    engine.reset()


def settled(expect_running):
    s = engine.state
    if expect_running:
        return s.solver == stm.Solver.RUNNING and not scene_state.convert_fetched_frames_to_list()
    return s.start_refusal == REASON


def DEFERRED():
    try:
        if st["step"] in (0, 2):
            stage_resumable()
            stub.refuse = st["step"] == 0
            st["pressed"] = press_run()
            st["t"] = time.monotonic()
            st["step"] += 1
            return 0.1
        if st["step"] in (1, 3):
            taken = st["step"] == 3
            if not settled(taken) and time.monotonic() - st["t"] < 10.0:
                return 0.1
            # Let any hook still owed run before looking.
            facade.tick()
            snap = snapshot()
            if not taken:
                result["checks"]["A_refused_start_keeps_scene"] = {
                    "ok": st["pressed"] == ["RUNNING_MODAL"]
                    and snap["start_refusal"] == REASON
                    and snap["recorded"] == [1, 2, 3, 4]
                    and snap["marker"] is False,
                    "details": {"pressed": st["pressed"], **snap},
                }
            else:
                result["checks"]["B_taken_up_start_clears_scene"] = {
                    "ok": st["pressed"] == ["RUNNING_MODAL"]
                    and snap["solver"] == "RUNNING"
                    and snap["recorded"] == []
                    and snap["marker"] is True,
                    "details": {"pressed": st["pressed"], **snap},
                }
                # End the stub's run so the operator's modal finishes.
                stub.running = False
                st["t"] = time.monotonic()
            st["step"] += 1
            return 0.3
        if st["step"] == 4:
            if engine.state.solver == stm.Solver.RUNNING and time.monotonic() - st["t"] < 5.0:
                return 0.2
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
