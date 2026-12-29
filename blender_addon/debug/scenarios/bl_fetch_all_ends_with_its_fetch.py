# File: scenarios/bl_fetch_all_ends_with_its_fetch.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A Fetch All that has ended queues nothing more, and the first fetch of
# another project sets the timeline's end.
#
# Background: the fetch watchdog ends a Fetch All whose progress has stalled
# (an apply that raises ends it the same way). That clears the queued
# animation and raises no interrupt, so the worker's frame loop went on
# downloading and queued every remaining frame for the frame pump, which
# applied and recorded them with the add-on idle and showing the failure,
# and after a Transfer accepted meanwhile. Separately, the first frames
# applied in a run set the timeline's end outright (later ones only extend
# it); "first" was read from the scene's raw record of fetched frames, which
# still held another project's frames after a change of project, so the
# timeline kept that project's end.
#
#   A. watchdog_ends_frame_loop: the watchdog fires while the loop is in a
#      frame's download. Nothing is queued for the pump afterwards.
#   B. first_fetch_of_project_sets_end: the scene's record holds frames of
#      project a, the connection names project b, and b's first frame is
#      applied. The timeline ends at that frame.
#
# No server, no solver: the real reducer, facade, runner, I/O worker and
# frame apply, with a stub backend.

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
    scene = bpy.context.scene
    scene_state = groups.get_addon_data(scene).state

    ROOT = "/tmp/_rig_fetch_all_ends"

    class _Stub:
        backend_type = "linux_native"
        server_port = 9090

        def __init__(self):
            self.entered = threading.Event()
            self.go = threading.Event()

        @property
        def current_directory(self):
            return "/tmp"

        def query(self, request, project, chunk):
            return ({}, False)

        def receive_data(self, path, project, chunk_size=None, **_):
            if path.endswith("statistics_manifest.cbor"):
                return b""
            if "vert_" in path:
                self.entered.set()
                self.go.wait(5.0)
                return numpy.zeros((1, 3), dtype=numpy.float32).tobytes()
            raise RuntimeError("rig: nothing else to receive")

        def is_alive(self):
            return True

        def disconnect(self):
            pass

    def settle(cond, limit=3.0):
        end = time.monotonic() + limit
        while time.monotonic() < end and not cond():
            time.sleep(0.02)
        return cond()

    def queued():
        with runner._anim_lock:
            return [f[0] for f in runner._anim_frames]

    saved_name, saved_backend = runner.project_name, runner._backend
    saved_end = scene.frame_end
    try:
        # A. The watchdog fires while Fetch All downloads its first frame.
        stub = _Stub()
        runner.execute(effects.DoResetAnimationBuffer())
        runner.clear_fetched_frames()
        with runner._anim_lock:
            # The session's artifacts are already held, so the fetch goes
            # straight to the frames.
            runner._anim_map = {"rig-uuid": numpy.zeros(1, dtype=numpy.int64)}
            runner._anim_upload_id = "u1"
            runner._anim_statistics_manifest = b""
            runner._ensure_fluid_scene = lambda *_: b""
        runner._count_remote_frames = lambda root: 3
        runner.project_name = "rig-fetch-all-a"
        runner._backend = stub
        runner._response_cache.record({"status": protocol.STATUS_READY,
                                       "upload_id": "u1"})
        # The fetch's map is in: the state shows it FETCHING and its frame
        # download is queued (what FetchMapComplete leads to).
        fetch_id = 41
        with engine._lock:
            engine._state = replace(
                stm.AppState(), phase=stm.Phase.ONLINE, server=stm.Server.RUNNING,
                solver=stm.Solver.READY, remote_root=ROOT, frame=3,
                activity=stm.Activity.FETCHING, fetch_id=fetch_id)
        scene_state.clear_fetched_frames()
        runner.execute(effects.DoFetchFrames(root=ROOT, frame_count=3,
                                             fetch_id=fetch_id))
        downloading = stub.entered.wait(3.0)
        engine.dispatch(events.FetchFailed(reason="watchdog timeout",
                                           fetch_id=fetch_id))
        facade.tick()
        ended = engine.state.activity == stm.Activity.IDLE
        stub.go.set()
        settle(lambda: not runner.commands_pending())
        after = queued()
        result["checks"]["A_watchdog_ends_frame_loop"] = {
            "ok": bool(downloading and ended and not after),
            "details": {"downloading": downloading, "ended": ended,
                        "queued_after_watchdog": after},
        }
        del runner._count_remote_frames
        engine.reset()
        runner.execute(effects.DoResetAnimationBuffer())
        runner.clear_fetched_frames()

        # B. A record of project a's frames 1..3, the connection on project
        # b, and b's frame 1 applied over a timeline that ends at 300.
        runner.project_name = "rig-fetch-all-a"
        scene_state.clear_fetched_frames()
        for n in (1, 2, 3):
            scene_state.add_fetched_frame(n)
        runner.project_name = "rig-fetch-all-b"
        other_reads_empty = scene_state.convert_fetched_frames_to_list() == []
        scene.frame_end = 300
        with engine._lock:
            engine._state = replace(
                stm.AppState(), phase=stm.Phase.ONLINE, server=stm.Server.RUNNING,
                solver=stm.Solver.READY, remote_root=ROOT)
        with runner._anim_lock:
            runner._anim_frames.append(
                (1, numpy.zeros((1, 3), dtype=numpy.float32), [], None))
        client._suspended = None
        client.apply_animation()
        from_record = scene_state.convert_fetched_frames_to_list()
        end = scene.frame_end
        expected = scene.frame_start + 1
        result["checks"]["B_first_fetch_of_project_sets_end"] = {
            "ok": bool(other_reads_empty and from_record == [1] and end == expected),
            "details": {"other_reads_empty": other_reads_empty,
                        "record_after": from_record, "frame_end": end,
                        "expected_end": expected},
        }
    finally:
        time.sleep(0.1)
        client._suspended = None
        runner.set_applying(False)
        runner.__dict__.pop("_count_remote_frames", None)
        runner._backend = saved_backend
        runner.project_name = saved_name
        runner.execute(effects.DoResetAnimationBuffer())
        runner.clear_fetched_frames()
        scene_state.clear_fetched_frames()
        scene.frame_end = saved_end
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
