# File: scenarios/bl_mcp_resume_checkpoints_of_switched_project.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# MCP resume_simulation_from checks the frame against the checkpoints of the
# project it resumes, not of the one the connection named before.
#
# Background: a rename made while the old project could not switch leaves the
# connection on the old name until the next Transfer, Run or Resume, which
# switches first. The panel's Resume From switches and then lists the new
# project's checkpoints. The MCP tool read the checkpoint list before it
# switched, so it accepted a frame only the old project had saved and resumed
# the new project from it, and refused one the new project had, naming the
# old project's frames as the ones available.
#
#   A. old_project_frame_refused: connected on a (checkpoints 5, 10) with the
#      panel naming b (checkpoint 3), resume_simulation_from(11), a's checkpoint
#      10 at starting frame 1, is refused, names b's checkpoints (Blender frame
#      4), and resumes nothing.
#   B. new_project_frame_accepted: resume_simulation_from(4) then resumes b from
#      its checkpoint 3.
#   C. plain_resume_of_an_empty_project_refused: with the panel naming c,
#      which holds nothing, resume_simulation switches to it and is refused
#      rather than reporting a resume the add-on never asked of the server.
#
# No server, no solver: the real reducer, facade and runner, with a stub
# backend answering per project.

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
    sim = imp(".mcp.handlers.simulation")
    ui_solver = imp(".ui.solver")
    engine, runner, com = facade.engine, facade.runner, facade.communicator
    state = groups.get_addon_data(bpy.context.scene).state

    SAVED = {"rig-ckpt-a": [5, 10], "rig-ckpt-b": [3]}

    class _Stub:
        backend_type = "linux_native"
        server_port = 9090

        @property
        def current_directory(self):
            return "/tmp"

        def query(self, request, project, chunk):
            if request.get("request") == "resume":
                asked.append(project)
            empty = project == "rig-ckpt-c"
            return ({
                "protocol_version": protocol.PROTOCOL_VERSION,
                "upload_id": "", "error": "",
                "status": protocol.STATUS_NO_DATA if empty
                else protocol.STATUS_RESUMABLE,
                "frame": 12, "initialized": True, "loaded": True,
                "other_solvers": 0, "root": "/tmp/_rig_ckpt_" + project,
                "data_hash": "", "param_hash": "",
                "saved_states": SAVED.get(project, []),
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
    asked = []

    def fake_resume(context=None, from_frame=None):
        resumed.append((runner.project_name, from_frame))
        return True

    def connect_on_a_naming_b(named="rig-ckpt-b"):
        resumed.clear()
        with engine._lock:
            engine._state = replace(stm.AppState(), phase=stm.Phase.OFFLINE)
        runner.project_name = None
        state.project_name = named
        runner.project_name = "rig-ckpt-a"
        with engine._lock:
            engine._state = replace(
                stm.AppState(), phase=stm.Phase.ONLINE,
                server=stm.Server.RUNNING, solver=stm.Solver.RESUMABLE,
                activity=stm.Activity.IDLE, remote_root="/tmp/_rig_ckpt_a")
        runner._response_cache.clear()
        runner._response_cache.record({"saved_states": SAVED["rig-ckpt-a"]})

    def call(frame):
        try:
            answer = sim.resume_simulation_from({"frame": frame})
        except Exception as exc:
            return type(exc).__name__, str(exc)
        return answer.get("status"), str(answer.get("message", ""))

    saved_name, saved_backend = runner.project_name, runner._backend
    saved_field = state.project_name
    saved_resume = com.__dict__.get("resume")
    try:
        runner._backend = _Stub()
        com.resume = fake_resume
        # The scene's encoding is not what is under test: the drift guards
        # pass with no hash on the engine, whatever the scene encodes to.
        enc_mesh = imp(".core.encoder.mesh")
        enc_params = imp(".core.encoder.params")
        orig_data, orig_param = enc_mesh.compute_data_hash, enc_params.compute_param_hash
        enc_mesh.compute_data_hash = lambda context: "rig"
        enc_params.compute_param_hash = lambda context: "rig"
        try:
            connect_on_a_naming_b()
            kind, text = call(11)
            settle(lambda: not runner.commands_pending())
            result["checks"]["A_old_project_frame_refused"] = {
                "ok": kind == "error" and "[4]" in text and not resumed
                and runner.project_name == "rig-ckpt-b",
                "details": {"kind": kind, "text": text[:300],
                            "resumed": resumed[:], "project": runner.project_name},
            }

            connect_on_a_naming_b()
            kind, text = call(4)
            settle(lambda: not runner.commands_pending())
            result["checks"]["B_new_project_frame_accepted"] = {
                "ok": kind == "success" and resumed == [("rig-ckpt-b", 3)],
                "details": {"kind": kind, "text": text[:300],
                            "resumed": resumed[:], "project": runner.project_name},
            }

            connect_on_a_naming_b("rig-ckpt-c")
            com.__dict__.pop("resume", None)
            asked.clear()
            # The operator's module names the two hashes itself.
            held = ui_solver.compute_data_hash, ui_solver.compute_param_hash
            ui_solver.compute_data_hash = lambda context: "rig"
            ui_solver.compute_param_hash = lambda context: "rig"
            try:
                answer = sim.resume_simulation({})
                kind, text = answer.get("status"), str(answer.get("message", ""))
            except Exception as exc:
                kind, text = type(exc).__name__, str(exc)
            finally:
                ui_solver.compute_data_hash, ui_solver.compute_param_hash = held
            settle(lambda: not runner.commands_pending())
            result["checks"]["C_plain_resume_of_an_empty_project_refused"] = {
                "ok": kind == "error" and not asked
                and runner.project_name == "rig-ckpt-c",
                "details": {"kind": kind, "text": text[:300], "asked": asked[:],
                            "project": runner.project_name},
            }
        finally:
            enc_mesh.compute_data_hash = orig_data
            enc_params.compute_param_hash = orig_param
    finally:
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
