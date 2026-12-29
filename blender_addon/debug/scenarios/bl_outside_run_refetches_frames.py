# File: scenarios/bl_outside_run_refetches_frames.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A run this add-on did not start (a notebook resuming the project after a
# crash), followed by the add-on.
#
#   A. outside_resume_shows_its_frames: a run crashed at frame 5 with frames
#      1 to 5 fetched and applied, its frame 5 still queued for the pump; a
#      notebook resumes from frame 2 and the add-on first sees the run at
#      frame 3. The live fetch refused frame 3 as going back (the runner still
#      listed frame 5), the crashed run's queued frame stayed, and the scene's
#      record kept frames 3 to 5, which a Fetch All then skipped. Now the
#      answer drops all three and frame 3 is fetched.
#   B. outside_run_before_start_is_no_verdict: Run is clicked over a verdict
#      while such a run is at work; before the start request reaches the
#      server, polls show that run at work and then over. The first lowered
#      the start's guard and the second was read as this run's verdict.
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

    ROOT = "/tmp/_rig_outside_run"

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

    def answer(status, frame):
        return {"protocol_version": protocol.PROTOCOL_VERSION, "upload_id": "u1",
                "status": status, "frame": frame, "root": ROOT,
                "initialized": status == protocol.STATUS_BUSY}

    def polled(resp):
        runner._response_cache.record(resp)
        engine.dispatch(events.ServerPolled(response=resp))
        facade.tick()

    def at(solver, frame):
        engine.reset()
        with engine._lock:
            engine._state = replace(
                stm.AppState(), phase=stm.Phase.ONLINE, server=stm.Server.RUNNING,
                solver=solver, remote_root=ROOT, frame=frame,
                server_upload_id="u1", known_upload_id="u1")

    def queued():
        with runner._anim_lock:
            return [f[0] for f in runner._anim_frames]

    saved_name, saved_backend = runner.project_name, runner._backend
    try:
        runner.project_name = "rig-outside-run"

        # A. A crash at frame 5, then a resume from outside.
        stub = _Stub()
        runner._backend = stub
        runner.execute(effects.DoResetAnimationBuffer())
        runner.set_fetched_frames([1, 2, 3, 4, 5])
        with runner._anim_lock:
            runner._anim_map = {"rig-uuid": numpy.zeros(1, dtype=numpy.int64)}
            runner._anim_upload_id = "u1"
            runner._anim_statistics_manifest = b""
            runner._ensure_fluid_scene = lambda *_: b""
            runner._anim_frames.append(
                (5, numpy.zeros((1, 3), dtype=numpy.float32), [], None))
        record.clear_fetched_frames()
        for n in (1, 2, 3, 4, 5):
            record.add_fetched_frame(n)
        at(stm.Solver.FAILED, 5)
        polled(answer(protocol.STATUS_BUSY, 3))
        deadline = time.monotonic() + 3.0
        while runner.commands_pending() and time.monotonic() < deadline:
            time.sleep(0.02)
        facade.tick()
        check("A_outside_resume_shows_its_frames",
              engine.state.solver == stm.Solver.RUNNING and queued() == [3]
              and stub.frames == [3]
              and record.convert_fetched_frames_to_list() == [],
              {"solver": engine.state.solver.name, "queued": queued(),
               "downloaded": stub.frames,
               "record": record.convert_fetched_frames_to_list(),
               "runner_fetched": list(runner._fetched)})
        runner.execute(effects.DoResetAnimationBuffer())
        runner.clear_fetched_frames()
        record.clear_fetched_frames()

        # B. Run clicked while a run started outside is at work. No backend:
        # the start request is not answered.
        runner._backend = None
        at(stm.Solver.READY, 3)
        accepted = com.run()
        polled(answer(protocol.STATUS_BUSY, 2))
        polled(answer(protocol.STATUS_READY, 3))
        check("B_outside_run_before_start_is_no_verdict",
              accepted and engine.state.solver == stm.Solver.STARTING
              and engine.state.frame == 0,
              {"accepted": accepted, "solver": engine.state.solver.name,
               "frame": engine.state.frame,
               "guard": engine.state.starting_poll_guard})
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
