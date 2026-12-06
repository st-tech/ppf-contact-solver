# File: scenarios/bl_resume_reads_queued_answers.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A Resume names its checkpoint from the last answer in the runner's
# response cache. The worker recorded an answer there and queued its event
# in two steps, so a Resume clicked between them read an answer the reducer
# had not been given: it named its point from a busy server's answer (which
# lists no checkpoint), and the reducer took the Resume before that answer,
# which would have refused it.
#
#   A. resume_waits_for_answer_being_recorded: the worker's real _do_query
#      records a busy server's answer while the Resume is clicked (the
#      event's dispatch is held for 0.3 s). The Resume is processed after the
#      answer, and refused: the server is busy with another project.
#
# No server, no solver: the real reducer, facade and runner, with a stub
# backend that answers busy.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import threading, time, traceback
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
    protocol = imp(".core.protocol")
    groups = imp(".models.groups")
    engine, runner, com = facade.engine, facade.runner, facade.communicator
    scene_state = groups.get_addon_data(bpy.context.scene).state

    ROOT = "/tmp/_rig_resume_reads_queued"
    A = "aaaaaaaaaaaa"

    def resumable_answer():
        return {"protocol_version": protocol.PROTOCOL_VERSION, "upload_id": "u1",
                "status": protocol.STATUS_RESUMABLE, "frame": 2, "root": ROOT,
                "run_id": A, "start_refused": "", "saved_states": [2]}

    BUSY = {"protocol_version": protocol.PROTOCOL_VERSION, "upload_id": "", "status": "",
            "error": "The server is busy with a run of project 'other'.",
            "busy_project": "other", "busy_with": "run"}

    class _Stub:
        backend_type = "linux_native"
        server_port = 9090

        @property
        def current_directory(self):
            return "/tmp"

        def query(self, request, project, chunk):
            return (dict(BUSY), True)

        def is_alive(self):
            return True

        def disconnect(self):
            pass

    saved_name, saved_backend = runner.project_name, runner._backend
    saved_dispatch = engine.dispatch
    try:
        runner.project_name = "rig-resume-reads-queued"
        runner._backend = _Stub()
        runner._response_cache.record(resumable_answer())
        engine.reset()
        with engine._lock:
            engine._state = replace(
                stm.AppState(), phase=stm.Phase.ONLINE, server=stm.Server.RUNNING,
                solver=stm.Solver.RESUMABLE, remote_root=ROOT, frame=2,
                server_upload_id="u1", known_upload_id="u1", known_run_id=A)
        scene_state.clear_fetched_frames()

        recorded = threading.Event()

        def slow_dispatch(event):
            # The worker's answer: the cache holds it now; its event is
            # queued 0.3 s later.
            if isinstance(event, events.ServerPolled):
                recorded.set()
                time.sleep(0.3)
            saved_dispatch(event)

        engine.dispatch = slow_dispatch
        worker = threading.Thread(target=runner._do_query, args=({},))
        worker.start()
        recorded.wait(2.0)
        com.resume(bpy.context)
        state = engine.state
        seen = (state.solver.name, state.busy_project)
        worker.join(3.0)
        engine.dispatch = saved_dispatch
        result["checks"]["A_resume_waits_for_answer_being_recorded"] = {
            "ok": seen == ("NO_DATA", "other"),
            "details": {"after_click": seen, "error": state.error,
                        "events": [e[1] for e in engine.recent_events][-6:]},
        }
    finally:
        engine.dispatch = saved_dispatch
        time.sleep(0.1)
        engine.reset()
        runner._backend = saved_backend
        runner.project_name = saved_name
        runner._response_cache.clear()
        scene_state.clear_fetched_frames()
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
