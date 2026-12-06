# File: scenarios/bl_resume_refetches_overwritten_frames.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A resumed run overwrites every frame after the checkpoint it resumes from,
# and none of the earlier run's frames past it reaches the scene afterwards.
#
# Background: plain Resume resumes from the latest checkpoint, and the solver
# drops and rewrites every frame after it, as it does for Resume from a chosen
# frame. Only the chosen-frame path dropped those frames from the scene's
# record, so after a plain Resume a Fetch All skipped them and kept the
# earlier run's frames. And neither path dropped the frames still queued for
# the frame pump: the pump applied the earlier run's frames after the Resume,
# recording them in the scene as fetched.
#
#   A. plain_resume_refetches_tail: a run fetched up to frame 10 with its
#      latest checkpoint at frame 5 is resumed without a frame. The Fetch All
#      that follows asks for frames 6 to 10 again.
#   B. resume_drops_queued_frames: frame 8 of the earlier run waits for the
#      pump when Resume is accepted. The pump applies nothing afterwards and
#      the scene's record does not list frame 8.
#
# No server, no solver: the real reducer, facade, runner, I/O worker and
# frame apply, with a stub backend.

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
    client = imp(".core.client")
    stm = imp(".core.state")
    events = imp(".core.events")
    effects = imp(".core.effects")
    protocol = imp(".core.protocol")
    groups = imp(".models.groups")
    engine, runner, com = facade.engine, facade.runner, facade.communicator
    scene_state = groups.get_addon_data(bpy.context.scene).state

    ROOT = "/tmp/_rig_resume_overwritten"

    class _Stub:
        backend_type = "linux_native"
        server_port = 9090

        @property
        def current_directory(self):
            return "/tmp"

        def query(self, request, project, chunk):
            return ({}, False)

        def receive_data(self, path, project, chunk_size=None, **_):
            raise RuntimeError("rig: nothing to receive")

        def upload_atomic(self, *args, **kwargs):
            pass

        def is_alive(self):
            return True

        def disconnect(self):
            pass

    def settle(cond, limit=3.0):
        end = time.monotonic() + limit
        while time.monotonic() < end and not cond():
            time.sleep(0.02)
        return cond()

    def resumable(frames):
        runner._response_cache.record({
            "status": protocol.STATUS_RESUMABLE, "upload_id": "u1",
            "saved_states": [5]})
        with engine._lock:
            engine._state = replace(
                stm.AppState(), phase=stm.Phase.ONLINE, server=stm.Server.RUNNING,
                solver=stm.Solver.RESUMABLE, remote_root=ROOT)
        scene_state.clear_fetched_frames()
        for n in frames:
            scene_state.add_fetched_frame(n)

    def fetch_all_skips():
        settle(lambda: not runner.commands_pending())
        with engine._lock:
            engine._state = replace(engine._state, solver=stm.Solver.READY,
                                    activity=stm.Activity.IDLE,
                                    starting_poll_guard=0)
        com.fetch(bpy.context)
        handed = sorted(runner._fetched)
        settle(lambda: not runner.commands_pending())
        engine.reset()
        return handed

    saved_name, saved_backend = runner.project_name, runner._backend
    try:
        runner.project_name = "rig-resume-overwritten"
        runner._backend = _Stub()

        # A. Plain Resume of a run fetched up to frame 10, checkpoint at 5.
        resumable(range(1, 11))
        com.resume(bpy.context)
        resumed = engine.state.solver == stm.Solver.STARTING
        handed = fetch_all_skips()
        result["checks"]["A_plain_resume_refetches_tail"] = {
            "ok": bool(resumed and handed == [1, 2, 3, 4, 5]),
            "details": {"resumed": resumed, "fetch_all_skips": handed},
        }

        # B. Frame 8 of the earlier run waits for the pump at the Resume.
        resumable(range(1, 8))
        runner.execute(effects.DoResetAnimationBuffer())
        with runner._anim_lock:
            runner._anim_frames.append(
                (8, numpy.zeros((1, 3), dtype=numpy.float32), [], None))
        client._suspended = None
        com.resume(bpy.context, from_frame=5)
        resumed = engine.state.solver == stm.Solver.STARTING
        # The frames the earlier run left go once the server has taken the
        # Resume up (its answer), not at the request.
        engine.dispatch(events.ServerPolled(response={
            "protocol_version": protocol.PROTOCOL_VERSION,
            "upload_id": "u1", "status": protocol.STATUS_BUSY,
            "error": "", "frame": 5, "initialized": True, "loaded": True,
            "other_solvers": 0, "root": ROOT,
            "data_hash": "", "param_hash": "",
        }, answers_start=True))
        facade.tick()
        pending = runner.has_pending_animation_frames()
        client.apply_animation()
        recorded = scene_state.convert_fetched_frames_to_list()
        result["checks"]["B_resume_drops_queued_frames"] = {
            "ok": bool(resumed and not pending and 8 not in recorded),
            "details": {"resumed": resumed, "queued_after_resume": pending,
                        "recorded": recorded},
        }
        fetch_all_skips()
    finally:
        time.sleep(0.1)
        client._suspended = None
        runner.set_applying(False)
        runner._backend = saved_backend
        runner.project_name = saved_name
        runner.execute(effects.DoResetAnimationBuffer())
        runner.clear_fetched_frames()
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
