# File: scenarios/bl_mcp_resume_refuses_drift.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# MCP resume_simulation (and the scripting API's solver.resume_simulation,
# which runs it) refuses a scene that has drifted from the last upload, as
# the panel's Resume and resume_simulation_from do.
#
# Background: Resume does not upload or rebuild, so it continues the run the
# server holds. The Resume dialog and resume_simulation_from compare the
# scene's encoding with the hashes the server last echoed and refuse, naming
# Transfer or Update Params. resume_simulation, which continues from the
# latest checkpoint, ran solver.resume, which compared nothing: after a
# material or scene parameter edit it resumed the old parameters, and after a
# geometry edit the old mesh, while the scene said otherwise.
#
#   A. param_drift_refused: with the parameter hash differing from the
#      server's, resume_simulation is refused, names Update Params and
#      resumes nothing.
#   B. geometry_drift_refused: with the geometry hash differing, it is
#      refused, names Transfer and resumes nothing.
#   C. no_drift_resumes: with both hashes matching, it resumes from the
#      latest checkpoint (no frame given).
#
# No server, no solver: the real reducer, facade and runner, with a stub
# backend answering RESUMABLE and the scene's hashes stubbed.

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
    enc_mesh = imp(".core.encoder.mesh")
    enc_params = imp(".core.encoder.params")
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
                "upload_id": "", "status": protocol.STATUS_RESUMABLE, "error": "",
                "frame": 12, "initialized": True, "loaded": True,
                "other_solvers": 0, "root": "/tmp/_rig_drift",
                "data_hash": "data-srv", "param_hash": "param-srv",
                "saved_states": [5, 10],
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

    local = {"data": "data-srv", "param": "param-srv"}

    def data_hash(context):
        return local["data"]

    def param_hash(context):
        return local["param"]

    def connect():
        resumed.clear()
        with engine._lock:
            engine._state = replace(
                stm.AppState(), phase=stm.Phase.ONLINE,
                server=stm.Server.RUNNING, solver=stm.Solver.RESUMABLE,
                activity=stm.Activity.IDLE, remote_root="/tmp/_rig_drift",
                server_data_hash="data-srv", server_param_hash="param-srv")
        runner._response_cache.clear()
        runner._response_cache.record({"saved_states": [5, 10]})

    def call():
        try:
            answer = sim.resume_simulation({})
        except Exception as exc:
            return type(exc).__name__, str(exc)
        return answer.get("status"), str(answer.get("message", answer))

    saved_name, saved_backend = runner.project_name, runner._backend
    saved_field = state.project_name
    saved_resume = com.__dict__.get("resume")
    patched = [(enc_mesh, "compute_data_hash"), (enc_params, "compute_param_hash"),
               (ui_solver, "compute_data_hash"), (ui_solver, "compute_param_hash")]
    originals = [getattr(mod, name) for mod, name in patched]
    # A scene that can resume has sent the upload the server names.
    saved_record = state.mesh_hash_json
    state.set_mesh_hash({"sent": True})
    try:
        state.project_name = "rig-drift"
        runner.project_name = "rig-drift"
        runner._backend = _Stub()
        com.resume = fake_resume
        for mod, name in patched:
            setattr(mod, name, data_hash if "data" in name else param_hash)

        local.update(data="data-srv", param="param-edited")
        connect()
        kind, text = call()
        settle(lambda: not runner.commands_pending())
        result["checks"]["A_param_drift_refused"] = {
            "ok": kind == "error" and "Update Params" in text and not resumed,
            "details": {"kind": kind, "text": text[:300], "resumed": resumed[:]},
        }

        local.update(data="data-edited", param="param-srv")
        connect()
        kind, text = call()
        settle(lambda: not runner.commands_pending())
        result["checks"]["B_geometry_drift_refused"] = {
            "ok": kind == "error" and "Transfer" in text and not resumed,
            "details": {"kind": kind, "text": text[:300], "resumed": resumed[:]},
        }

        local.update(data="data-srv", param="param-srv")
        connect()
        kind, text = call()
        settle(lambda: not runner.commands_pending())
        result["checks"]["C_no_drift_resumes"] = {
            "ok": kind == "success" and resumed == [None],
            "details": {"kind": kind, "text": text[:300], "resumed": resumed[:]},
        }
    finally:
        for (mod, name), value in zip(patched, originals):
            setattr(mod, name, value)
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
