# File: scenarios/bl_mcp_resume_names_ready_status.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# resume_simulation and resume_simulation_from name why Resume is greyed in
# the Ready status.
#
# The Resume button is offered in the Resumable and Simulation Failed
# statuses only. The tools listed Ready among the statuses they accept, so a
# server in Ready that still reported saved checkpoints was refused with the
# generic "button is greyed out in this state", with no word on the status.
#
#   A. ready_names_the_status: in Ready, both tools are refused and the text
#      says the status does not allow it; nothing is resumed.
#   B. resumable_resumes: in Resumable the same call is accepted.
#   C. ready_with_no_checkpoint_names_it: a run that saved nothing ends in
#      Ready, and the refusal says no checkpoint is saved and how to get one.
#
# No server, no solver: the real reducer, facade and runner, with a stub
# backend and the scene's hashes stubbed.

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

    def connect(solver):
        resumed.clear()
        with engine._lock:
            engine._state = replace(
                stm.AppState(), phase=stm.Phase.ONLINE,
                server=stm.Server.RUNNING, solver=solver,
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

    def call_from():
        try:
            answer = sim.resume_simulation_from({"frame": 5})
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

        local.update(data="data-srv", param="param-srv")
        connect(stm.Solver.READY)
        kind, text = call()
        kind2, text2 = call_from()
        settle(lambda: not runner.commands_pending())
        result["checks"]["A_ready_names_the_status"] = {
            "ok": kind == "error" and kind2 == "error"
            and "does not allow it" in text and "does not allow it" in text2
            and not resumed,
            "details": {"text": text[:300], "text_from": text2[:300],
                        "resumed": resumed[:]},
        }

        connect(stm.Solver.READY)
        runner._response_cache.record({"saved_states": []})
        kind, text = call()
        kind2, text2 = call_from()
        settle(lambda: not runner.commands_pending())
        result["checks"]["C_ready_with_no_checkpoint_names_it"] = {
            "ok": kind == "error" and kind2 == "error" and not resumed
            and all("no checkpoint is saved" in t and "save_state_on_finish" in t
                    for t in (text, text2)),
            "details": {"text": text[:400], "text_from": text2[:400]},
        }

        connect(stm.Solver.RESUMABLE)
        kind, text = call()
        settle(lambda: not runner.commands_pending())
        result["checks"]["B_resumable_resumes"] = {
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
