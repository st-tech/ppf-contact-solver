# File: scenarios/bl_resume_and_foreign_run_frames.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Frames of a run the add-on is about to see rewritten.
#
#   A. resume_load_refuses_fetch_all: Resume from the checkpoint at frame 2
#      over a run that reached frame 5. The answer to the resume names frame
#      2 and the solver is not yet initialized: the earlier run's frames 3
#      to 5 are still on disk. It read RUNNING, and a Fetch All asked for then
#      (MCP, the scripting API) was accepted and took those frames as
#      fetched. Now the run reads starting until initialized, and the fetch
#      is refused.
#   B. foreign_build_and_run_shows_frames: frames 1 to 5 fetched; another
#      client uploads, builds and runs. The record was cleared at the upload
#      but the runner's list was not, and the run met from BUILDING was not
#      taken for another's: its frame 2 was refused as going back. Now it is
#      fetched.
#
# No server, no solver: the real reducer, facade, runner and I/O worker, with
# a stub backend.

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
    import numpy
    from dataclasses import replace

    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    facade = imp(".core.facade")
    stm = imp(".core.state")
    events = imp(".core.events")
    effects = imp(".core.effects")
    protocol = imp(".core.protocol")
    groups = imp(".models.groups")
    engine, runner, com = facade.engine, facade.runner, facade.communicator
    record = groups.get_addon_data(bpy.context.scene).state

    ROOT = "/tmp/_rig_resume_foreign_run"

    def check(name, ok, details):
        result["checks"][name] = {"ok": bool(ok), "details": details}

    class _Stub:
        backend_type = "linux_native"
        server_port = 9090

        def __init__(self):
            self.frames = []

        @property
        def current_directory(self):
            return "/tmp"

        def query(self, request, project, chunk):
            return ({}, False)

        def receive_data(self, path, project, chunk_size=None, **_):
            if "vert_" in path:
                self.frames.append(int(path.rsplit("vert_", 1)[1][:-4]))
                return numpy.zeros((1, 3), dtype=numpy.float32).tobytes()
            raise RuntimeError("rig: nothing else to receive")

        def is_alive(self):
            return True

        def disconnect(self):
            pass

    def answer(status, frame, upload="u1", initialized=True):
        return {"protocol_version": protocol.PROTOCOL_VERSION, "upload_id": upload,
                "status": status, "frame": frame, "root": ROOT,
                "initialized": initialized}

    def polled(resp, answers_start=False):
        runner._response_cache.record(resp)
        engine.dispatch(events.ServerPolled(response=resp, answers_start=answers_start))
        facade.tick()

    def at(solver, frame):
        engine.reset()
        with engine._lock:
            engine._state = replace(
                stm.AppState(), phase=stm.Phase.ONLINE, server=stm.Server.RUNNING,
                solver=solver, remote_root=ROOT, frame=frame,
                server_upload_id="u1", known_upload_id="u1")

    def holding(frames):
        runner.execute(effects.DoResetAnimationBuffer())
        runner.set_fetched_frames(list(frames))
        record.clear_fetched_frames()
        for n in frames:
            record.add_fetched_frame(n)

    def queued():
        with runner._anim_lock:
            return [f[0] for f in runner._anim_frames]

    saved_name, saved_backend = runner.project_name, runner._backend
    try:
        runner.project_name = "rig-resume-foreign-run"

        # A. No backend: nothing is downloaded whatever is accepted.
        runner._backend = None
        holding([1, 2, 3, 4, 5])
        at(stm.Solver.RESUMABLE, 5)
        com.resume(bpy.context, from_frame=2)
        polled(answer(protocol.STATUS_BUSY, 2, initialized=False), answers_start=True)
        solver = engine.state.solver.name
        com.fetch(bpy.context)
        check("A_resume_load_refuses_fetch_all",
              solver == "STARTING" and engine.state.activity == stm.Activity.IDLE,
              {"solver": solver, "activity": engine.state.activity.name,
               "record": record.convert_fetched_frames_to_list()})
        engine.reset()

        # B. Another client's upload, build and run.
        stub = _Stub()
        runner._backend = stub
        holding([1, 2, 3, 4, 5])
        at(stm.Solver.READY, 5)
        polled(answer(protocol.STATUS_NO_BUILD, 0, upload="u2"))
        polled(answer(protocol.STATUS_BUILDING, 0, upload="u2"))
        with runner._anim_lock:
            runner._anim_map = {"rig-uuid": numpy.zeros(1, dtype=numpy.int64)}
            runner._anim_upload_id = "u2"
            runner._anim_statistics_manifest = b""
            runner._ensure_fluid_scene = lambda *_: b""
        polled(answer(protocol.STATUS_BUSY, 2, upload="u2"))
        deadline = time.monotonic() + 3.0
        while runner.commands_pending() and time.monotonic() < deadline:
            time.sleep(0.02)
        facade.tick()
        check("B_foreign_build_and_run_shows_frames",
              queued() == [2] and stub.frames == [2]
              and record.convert_fetched_frames_to_list() == [],
              {"queued": queued(), "downloaded": stub.frames,
               "runner_fetched": list(runner._fetched),
               "record": record.convert_fetched_frames_to_list()})
    finally:
        time.sleep(0.05)
        runner._backend = saved_backend
        runner.project_name = saved_name
        runner.execute(effects.DoResetAnimationBuffer())
        runner.clear_fetched_frames()
        record.clear_fetched_frames()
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
