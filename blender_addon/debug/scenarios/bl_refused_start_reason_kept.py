# File: scenarios/bl_refused_start_reason_kept.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A Resume the server does not take up is answered with the reason, which is
# also the answer's error when the server has none of its own. The add-on
# read that answer as a failed run, and the next poll, with no error, read the
# run resumable again with the reason gone.
#
#   A. refused_resume_reason_kept: over a resumable run, Resume is answered
#      start_refused (status RESUMABLE). The add-on stays RESUMABLE, and the
#      reason is still in the state after the next poll; a Run asked for then
#      clears it.
#
# No server, no solver: the real reducer, facade, runner and I/O worker, with
# a stub backend that answers the resume request and the polls.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import time, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})


try:
    import bpy
    from dataclasses import replace

    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    facade = imp(".core.facade")
    stm = imp(".core.state")
    events = imp(".core.events")
    effects = imp(".core.effects")
    protocol = imp(".core.protocol")
    engine, runner, com = facade.engine, facade.runner, facade.communicator

    ROOT = "/tmp/_rig_refused_reason"
    A = "aaaaaaaaaaaa"
    REASON = "This run was not started: there is no saved state to resume from."

    def answer(refused=""):
        resp = {"protocol_version": protocol.PROTOCOL_VERSION, "upload_id": "u1",
                "status": protocol.STATUS_RESUMABLE, "frame": 2, "root": ROOT,
                "run_id": A, "start_refused": refused, "saved_states": [2]}
        if refused:
            resp["error"] = refused
        return resp

    class _Stub:
        backend_type = "linux_native"
        server_port = 9090

        @property
        def current_directory(self):
            return "/tmp"

        def query(self, request, project, chunk):
            if request.get("request") in ("start", "resume"):
                return (answer(REASON), True)
            return (answer(), True)

        def receive_data(self, path, project, chunk_size=None, **_):
            raise RuntimeError("rig: nothing to receive")

        def is_alive(self):
            return True

        def disconnect(self):
            pass

    def settle(until, timeout=3.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            facade.tick()
            if until() and not runner.commands_pending():
                break
            time.sleep(0.02)
        facade.tick()

    saved_name, saved_backend = runner.project_name, runner._backend
    try:
        runner.project_name = "rig-refused-reason"
        runner._backend = _Stub()
        engine.reset()
        with engine._lock:
            engine._state = replace(
                stm.AppState(), phase=stm.Phase.ONLINE, server=stm.Server.RUNNING,
                solver=stm.Solver.RESUMABLE, remote_root=ROOT, frame=2,
                server_upload_id="u1", known_upload_id="u1", known_run_id=A)
        com.resume(None, from_frame=2)
        settle(lambda: engine.state.starting_poll_guard == 0)
        on_answer = (engine.state.solver.name, getattr(engine.state, "start_refusal", None))
        resp = answer()
        runner._response_cache.record(resp)
        engine.dispatch(events.ServerPolled(response=resp))
        settle(lambda: True)
        after_poll = (engine.state.solver.name, getattr(engine.state, "start_refusal", None),
                      engine.state.server_error)
        com.run(None)
        cleared = getattr(engine.state, "start_refusal", None)
        result["checks"]["A_refused_resume_reason_kept"] = {
            "ok": on_answer == ("RESUMABLE", REASON)
                  and after_poll == ("RESUMABLE", REASON, "")
                  and cleared == "",
            "details": {"on_answer": on_answer, "after_poll": after_poll,
                        "after_run": cleared},
        }
    finally:
        time.sleep(0.05)
        runner._backend = saved_backend
        runner.project_name = saved_name
        runner.execute(effects.DoResetAnimationBuffer())
        engine.reset()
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
