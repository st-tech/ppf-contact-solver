# File: scenarios/bl_resume_dialog_rechecks_drift.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The Resume dialog's OK refuses a scene whose parameters changed while the
# dialog was open, and the operator run without its dialog refuses a drifted
# scene too.
#
# Background: Resume from a checkpoint checked the scene against what the
# server last echoed only when its dialog opened, on the reasoning that the
# dialog blocks scene edits. It does not: timers keep running while it is
# open, and MCP calls run on a timer, so an MCP client can change a parameter
# before the OK. Blender asks the poll again at the OK (measured in Blender
# 5.2) but the drift test is not part of the poll. The operator run from a
# script (bpy.ops.solver.resume_from()) skipped the test altogether. Either
# way the run resumed with parameters the server does not hold.
#
#   A. ok_after_edit_refused: the dialog opens on an unchanged scene, a
#      parameter changes while it is open, and the OK does not resume.
#   B. exec_without_dialog_refused: run without its dialog on a scene whose
#      parameters changed, the operator does not resume.
#   C. unchanged_scene_resumes: the dialog opened and confirmed on an
#      unchanged scene resumes the chosen checkpoint, as before.
#   D. ok_after_checkpoints_changed_refused: the server lists other
#      checkpoints by the OK (a project or connection change, or a new run,
#      while the dialog was open); the row chosen from the old list is not
#      resumed.
#
#   E. last_frame_warned: the only checkpoint is the last frame. Both Resume
#      operators resume it as they always did (a script or node graph that
#      resumes a finished run keeps working), after a warning that names
#      Frame Count; the earlier rows of a longer list carry no warning.
#
# The OK is driven as Blender drives it: the poll, then execute. No server, no
# solver: the real reducer and facade with a stub backend; the scene's
# encodings are stood in by tokens so a change is one assignment.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True

# Left out where Blender runs --background (the Windows CI leg): it opens the resume dialog, which needs a window (headless runs it as a different path; measured).
NEEDS_EVENT_LOOP = True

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
    ui_solver = imp(".ui.solver")
    engine, runner, com = facade.engine, facade.runner, facade.communicator
    state = groups.get_addon_data(bpy.context.scene).state
    PROJECT = "rig-resume-drift"
    SAVED = [3]

    class _Stub:
        backend_type = "linux_native"
        server_port = 9090

        @property
        def current_directory(self):
            return "/tmp"

        def query(self, request, project, chunk):
            return ({
                "protocol_version": protocol.PROTOCOL_VERSION,
                "upload_id": "", "status": protocol.STATUS_RESUMABLE, "error": "",
                "frame": 12, "initialized": True, "loaded": True,
                "other_solvers": 0, "root": "/tmp/_rig_resume_drift",
                "data_hash": "", "param_hash": "",
                "saved_states": list(SAVED),
            }, True)

        def receive_data(self, path, project, chunk_size=None, **_):
            raise RuntimeError("rig: nothing to receive")

        def is_alive(self):
            return True

        def disconnect(self):
            pass

    resumed = []
    local = {"data": "geom", "param": "param"}

    def fake_resume(context=None, from_frame=None):
        resumed.append(from_frame)
        return True

    def connect():
        resumed.clear()
        local["param"] = "param"
        state.project_name = PROJECT
        runner.project_name = PROJECT
        with engine._lock:
            engine._state = replace(
                stm.AppState(), phase=stm.Phase.ONLINE,
                server=stm.Server.RUNNING, solver=stm.Solver.RESUMABLE,
                activity=stm.Activity.IDLE, remote_root="/tmp/_rig_resume_drift",
                server_data_hash="geom", server_param_hash="param")
        runner._response_cache.clear()
        runner._response_cache.record({"saved_states": list(SAVED)})

    def run_op(mode):
        try:
            return sorted(bpy.ops.solver.resume_from(mode))
        except RuntimeError as exc:
            return ["RuntimeError: " + str(exc).strip()]

    saved_name, saved_backend = runner.project_name, runner._backend
    saved_field = state.project_name
    saved_resume = com.__dict__.get("resume")
    enc_mesh = imp(".core.encoder.mesh")
    enc_params = imp(".core.encoder.params")
    orig = (enc_mesh.compute_data_hash, enc_params.compute_param_hash,
            ui_solver.compute_data_hash, ui_solver.compute_param_hash)
    # A scene that can resume has sent the upload the server names.
    saved_record = state.mesh_hash_json
    state.set_mesh_hash({"sent": True})
    try:
        runner._backend = _Stub()
        com.resume = fake_resume
        enc_mesh.compute_data_hash = lambda context: local["data"]
        enc_params.compute_param_hash = lambda context: local["param"]
        ui_solver.compute_data_hash = lambda context: local["data"]
        ui_solver.compute_param_hash = lambda context: local["param"]

        connect()
        invoked = run_op("INVOKE_DEFAULT")
        local["param"] = "param-edited"
        confirmed = run_op("EXEC_DEFAULT")
        result["checks"]["A_ok_after_edit_refused"] = {
            "ok": invoked == ["RUNNING_MODAL"] and resumed == []
            and confirmed != ["RUNNING_MODAL"],
            "details": {"invoked": invoked, "confirmed": confirmed,
                        "resumed": resumed[:]},
        }

        connect()
        local["param"] = "param-edited"
        state.checkpoint_frames.clear()
        item = state.checkpoint_frames.add()
        item.frame = ui_solver.saved_checkpoint_frames(state, SAVED)[0]
        state.checkpoint_frames_index = 0
        executed = run_op("EXEC_DEFAULT")
        result["checks"]["B_exec_without_dialog_refused"] = {
            "ok": resumed == [] and executed != ["RUNNING_MODAL"],
            "details": {"executed": executed, "resumed": resumed[:]},
        }

        connect()
        invoked = run_op("INVOKE_DEFAULT")
        confirmed = run_op("EXEC_DEFAULT")
        result["checks"]["C_unchanged_scene_resumes"] = {
            "ok": invoked == ["RUNNING_MODAL"] and confirmed == ["RUNNING_MODAL"]
            and resumed == SAVED,
            "details": {"invoked": invoked, "confirmed": confirmed,
                        "resumed": resumed[:]},
        }

        connect()
        invoked = run_op("INVOKE_DEFAULT")
        runner._response_cache.record({"saved_states": [7, 9]})
        confirmed = run_op("EXEC_DEFAULT")
        result["checks"]["D_ok_after_checkpoints_changed_refused"] = {
            "ok": invoked == ["RUNNING_MODAL"] and resumed == []
            and confirmed != ["RUNNING_MODAL"],
            "details": {"invoked": invoked, "confirmed": confirmed,
                        "resumed": resumed[:]},
        }
        def run_plain():
            try:
                return sorted(bpy.ops.solver.resume())
            except RuntimeError as exc:
                return ["RuntimeError: " + str(exc).strip()]

        saved_count = state.frame_count
        state.frame_count = 10
        SAVED[:] = [9]
        connect()
        invoked = run_op("INVOKE_DEFAULT")
        confirmed = run_op("EXEC_DEFAULT")
        connect()
        plain = run_plain()
        with_dialog = ui_solver.past_last_frame_warning(bpy.context, 9)
        earlier = ui_solver.past_last_frame_warning(bpy.context, 3)
        result["checks"]["E_last_frame_warned"] = {
            "ok": invoked == confirmed == plain == ["RUNNING_MODAL"]
            and resumed == [None]
            and "Frame Count" in with_dialog and earlier == "",
            "details": {"invoked": invoked, "confirmed": confirmed,
                        "plain": plain, "resumed": resumed[:],
                        "warning": with_dialog, "earlier": earlier},
        }
        state.frame_count = saved_count
    finally:
        (enc_mesh.compute_data_hash, enc_params.compute_param_hash,
         ui_solver.compute_data_hash, ui_solver.compute_param_hash) = orig
        time.sleep(0.2)
        if saved_resume is None:
            com.__dict__.pop("resume", None)
        else:
            com.resume = saved_resume
        state.checkpoint_frames.clear()
        runner._backend = saved_backend
        runner.project_name = saved_name
        runner._response_cache.clear()
        engine.reset()
        state.project_name = saved_field
        state.mesh_hash_json = saved_record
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
