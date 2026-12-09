# File: scenarios/bl_checkpoint_frames_are_blender_frames.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A checkpoint asked for at Blender frame F is listed as F and resumed by F,
# whatever the starting frame, through MCP and through the Resume dialog.
#
# Background: Save Checkpoints sends Blender frame F to the solver as F minus
# the starting frame. MCP list_checkpoint_frames handed the solver's index back
# unconverted and resume_simulation_from sent the frame it was given as that
# index, while the Resume dialog showed the index plus one whatever the
# starting frame, so only the dialog agreed with Save Checkpoints, and only at
# starting frame 1.
#
#   For starting frame 1 (checkpoint at frame 4) and 5 (checkpoint at frame 9):
#   A/C. mcp_lists_and_resumes_asked_frame: set_save_checkpoint_frames([F]),
#        then with the server holding what that sends, list_checkpoint_frames
#        answers [F] and resume_simulation_from(F) resumes the checkpoint sent.
#   B/D. dialog_shows_and_resumes_asked_frame: the Resume dialog's list shows
#        "Frame F" and its OK resumes the same checkpoint.
#   E. last_saved_is_asked_frame_start_5: the panel's Scene Info shows that
#      checkpoint as "Last Saved" F.
#   F. statistics_frame_row_start_5: the statistics `frame` row shows the
#      solver's frame index as the Blender frame it plays at (index plus the
#      starting frame), like Last Saved (owner decision 2026-12-04).
#
# No server, no solver: the real reducer, facade and runner, with a stub
# backend answering the saved checkpoints.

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
    sim = imp(".mcp.handlers.simulation")
    remote = imp(".mcp.handlers.remote")
    ui_solver = imp(".ui.solver")
    ui_lists = imp(".ui.dynamics.ui_lists")
    main_panel = imp(".ui.main_panel")
    engine, runner, com = facade.engine, facade.runner, facade.communicator
    state = groups.get_addon_data(bpy.context.scene).state
    PROJECT = "rig-ckpt-frames"
    saved = []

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
                "other_solvers": 0, "root": "/tmp/_rig_ckpt_frames",
                "data_hash": "", "param_hash": "",
                "saved_states": list(saved),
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

    resumed = []

    def fake_resume(context=None, from_frame=None):
        resumed.append(from_frame)
        return True

    def connect(remote_frames):
        resumed.clear()
        saved[:] = remote_frames
        state.project_name = PROJECT
        runner.project_name = PROJECT
        with engine._lock:
            engine._state = replace(
                stm.AppState(), phase=stm.Phase.ONLINE,
                server=stm.Server.RUNNING, solver=stm.Solver.RESUMABLE,
                activity=stm.Activity.IDLE, remote_root="/tmp/_rig_ckpt_frames")
        runner._response_cache.clear()
        runner._response_cache.record({
            "saved_states": list(remote_frames),
            "scene_info": {"Last Saved": str(max(remote_frames))},
        })

    class _Layout:
        def __init__(self):
            self.labels = []

        def label(self, text="", icon="NONE"):
            self.labels.append(text)

    class _ListSelf:
        layout_type = "DEFAULT"

    class _AnyLayout:
        # Every UILayout call the panel makes returns another stand-in;
        # label() also records its text.
        def __init__(self, labels):
            self.__dict__["labels"] = labels

        def label(self, text="", **_):
            self.labels.append(text)
            return self

        def __getattr__(self, name):
            return lambda *a, **k: self

        def __setattr__(self, name, value):
            pass

    class _PanelSelf:
        def __init__(self, layout):
            self.layout = layout

    def shown_after(name):
        labels = []
        main_panel.MAIN_PT_RemotePanel.draw(_PanelSelf(_AnyLayout(labels)), bpy.context)
        return [labels[i + 1] for i, t in enumerate(labels[:-1]) if t == name]

    def last_saved_shown():
        return shown_after("Last Saved")

    def shown_rows():
        rows = []
        for item in state.checkpoint_frames:
            lay = _Layout()
            ui_lists.SOLVER_UL_CheckpointFrames.draw_item(
                _ListSelf(), bpy.context, lay, state, item, 0, state,
                "checkpoint_frames_index", 0)
            rows.extend(lay.labels)
        return rows

    saved_name, saved_backend = runner.project_name, runner._backend
    saved_field = state.project_name
    saved_resume = com.__dict__.get("resume")
    saved_use_scene, saved_start = state.use_scene_frame_start, state.frame_start
    saved_show_info = state.show_scene_info
    saved_show_stats = state.show_statistics
    enc_mesh = imp(".core.encoder.mesh")
    enc_params = imp(".core.encoder.params")
    orig = (enc_mesh.compute_data_hash, enc_params.compute_param_hash,
            ui_solver.compute_data_hash, ui_solver.compute_param_hash)
    try:
        runner._backend = _Stub()
        com.resume = fake_resume
        # The scene's encoding is not what is under test: the drift guards
        # pass with no hash on the engine, whatever the scene encodes to.
        enc_mesh.compute_data_hash = lambda context: "rig"
        enc_params.compute_param_hash = lambda context: "rig"
        ui_solver.compute_data_hash = lambda context: "rig"
        ui_solver.compute_param_hash = lambda context: "rig"
        state.use_scene_frame_start = False
        for tag_mcp, tag_dialog, start, asked in (("A", "B", 1, 4), ("C", "D", 5, 9)):
            state.frame_start = start
            remote.set_save_checkpoint_frames({"frames": [asked]})
            sent = state.convert_save_checkpoint_frames_to_remote()
            state.save_checkpoint_frames.clear()

            connect(sent)
            listed = sim.list_checkpoint_frames({})
            answer = sim.resume_simulation_from({"frame": asked})
            settle(lambda: not runner.commands_pending())
            result["checks"][tag_mcp + "_mcp_lists_and_resumes_asked_frame_start_" + str(start)] = {
                "ok": listed.get("checkpoint_frames") == [asked]
                and answer.get("status") == "success" and resumed == sent,
                "details": {"start": start, "asked": asked, "sent": sent,
                            "listed": listed, "answer": answer,
                            "resumed": resumed[:]},
            }

            connect(sent)
            invoked = bpy.ops.solver.resume_from("INVOKE_DEFAULT")
            rows = shown_rows()
            executed = bpy.ops.solver.resume_from("EXEC_DEFAULT")
            settle(lambda: not runner.commands_pending())
            result["checks"][tag_dialog + "_dialog_shows_and_resumes_asked_frame_start_" + str(start)] = {
                "ok": rows == ["Frame " + str(asked)] and resumed == sent,
                "details": {"start": start, "asked": asked, "sent": sent,
                            "invoked": sorted(invoked), "executed": sorted(executed),
                            "rows": rows, "resumed": resumed[:]},
            }

        connect(sent)
        state.show_scene_info = True
        shown = last_saved_shown()
        result["checks"]["E_last_saved_is_asked_frame_start_5"] = {
            "ok": shown == [str(asked)],
            "details": {"start": start, "asked": asked, "sent": sent,
                        "shown": shown},
        }

        # The solver's frame index 8 plays at Blender frame 8 + 5 = 13.
        state.show_statistics = True
        runner._response_cache.record({"average_summary": {"frame": "8"}})
        stats = shown_after("frame")
        result["checks"]["F_statistics_frame_row_start_5"] = {
            "ok": stats == ["13"],
            "details": {"start": start, "solver_frame": 8, "shown": stats},
        }
    finally:
        (enc_mesh.compute_data_hash, enc_params.compute_param_hash,
         ui_solver.compute_data_hash, ui_solver.compute_param_hash) = orig
        state.use_scene_frame_start, state.frame_start = saved_use_scene, saved_start
        state.show_scene_info = saved_show_info
        state.show_statistics = saved_show_stats
        state.save_checkpoint_frames.clear()
        time.sleep(0.2)
        if saved_resume is None:
            com.__dict__.pop("resume", None)
        else:
            com.resume = saved_resume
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
