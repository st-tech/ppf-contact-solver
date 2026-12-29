# File: scenarios/bl_resume_of_known_run_keeps_frames.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A run the add-on did not start, resumed from the run its fetched frames are
# of, rewrites only the frames after its start. Where the answer names the
# run's parent (run_parent_id) and its start frame (run_start_frame), the
# frames up to that start stay fetched.
#
#   A. run_over_run_keeps_frames_to_start: frames 1 to 5 of run
#      "aaaaaaaaaaaa" fetched while it ran; the next answer shows run
#      "bbbbbbbbbbbb", resumed outside from frame 2 of it, at frame 3. The
#      whole record went; now frames 1 and 2 stay (stamped with the new run),
#      and frame 3 is fetched live.
#   B. saved_record_trimmed_at_connect: the scene's record of frames 1 to 4
#      is of run "aaaaaaaaaaaa"; a connection's first answer names run
#      "bbbbbbbbbbbb", resumed from frame 3 of it while Blender was closed.
#      The whole record went; now frames 1 to 3 stay.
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

    ROOT = "/tmp/_rig_resume_known_run"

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

    def answer(status, frame, run, parent, start):
        return {"protocol_version": protocol.PROTOCOL_VERSION, "upload_id": "u1",
                "status": status, "frame": frame, "root": ROOT,
                "initialized": True, "run_id": run,
                "run_parent_id": parent, "run_start_frame": start}

    def polled(resp):
        runner._response_cache.record(resp)
        engine.dispatch(events.ServerPolled(response=resp))
        facade.tick()

    fields = {f.name for f in __import__("dataclasses").fields(stm.AppState)}

    def at(solver, frame, run):
        engine.reset()
        known = {"known_run_id": run} if "known_run_id" in fields else {}
        with engine._lock:
            engine._state = replace(
                stm.AppState(), phase=stm.Phase.ONLINE, server=stm.Server.RUNNING,
                solver=solver, remote_root=ROOT, frame=frame,
                server_upload_id="u1", known_upload_id="u1", **known)

    def holding(frames, run):
        runner.execute(effects.DoResetAnimationBuffer())
        runner.set_fetched_frames(list(frames))
        record.clear_fetched_frames()
        for n in frames:
            record.add_fetched_frame(n)
            if hasattr(record.fetched_frame[0], "run"):
                for item in record.fetched_frame:
                    item.run = run

    def queued():
        with runner._anim_lock:
            return [f[0] for f in runner._anim_frames]

    saved_name, saved_backend = runner.project_name, runner._backend
    try:
        runner.project_name = "rig-resume-known-run"
        stub = _Stub()
        runner._backend = stub

        # A. A run resumed from the run watched, met while it still shows.
        holding([1, 2, 3, 4, 5], "aaaaaaaaaaaa")
        at(stm.Solver.RUNNING, 5, "aaaaaaaaaaaa")
        with runner._anim_lock:
            runner._anim_map = {"rig-uuid": numpy.zeros(1, dtype=numpy.int64)}
            runner._anim_upload_id = "u1"
            runner._anim_statistics_manifest = b""
            runner._ensure_fluid_scene = lambda *_: b""
        polled(answer(protocol.STATUS_BUSY, 3, "bbbbbbbbbbbb", "aaaaaaaaaaaa", 2))
        deadline = time.monotonic() + 3.0
        while runner.commands_pending() and time.monotonic() < deadline:
            time.sleep(0.02)
        facade.tick()
        stamps = sorted({item.run for item in record.fetched_frame})
        check("A_run_over_run_keeps_frames_to_start",
              record.convert_fetched_frames_to_list() == [1, 2]
              and stamps == ["bbbbbbbbbbbb"]
              and queued() == [3] and stub.frames == [3]
              and sorted(runner._fetched) == [1, 2, 3],
              {"record": record.convert_fetched_frames_to_list(), "stamps": stamps,
               "queued": queued(), "downloaded": stub.frames,
               "runner_fetched": list(runner._fetched)})
        engine.reset()
        runner.execute(effects.DoResetAnimationBuffer())

        # B. A connection over a record of the run another resumed from.
        holding([1, 2, 3, 4], "aaaaaaaaaaaa")
        saved_run = runner._saved_record_run()
        engine.reset()
        with engine._lock:
            engine._state = replace(stm.AppState(), phase=stm.Phase.CONNECTING)
        engine.dispatch(events.Connected(remote_root=ROOT, session_id="s1",
                                         saved_run_id=saved_run))
        facade.tick()
        polled(answer(protocol.STATUS_RESUMABLE, 4, "bbbbbbbbbbbb", "aaaaaaaaaaaa", 3))
        stamps = sorted({item.run for item in record.fetched_frame})
        check("B_saved_record_trimmed_at_connect",
              saved_run == "aaaaaaaaaaaa"
              and record.convert_fetched_frames_to_list() == [1, 2, 3]
              and stamps == ["bbbbbbbbbbbb"]
              and sorted(runner._fetched) == [1, 2, 3],
              {"saved_run": saved_run, "record": record.convert_fetched_frames_to_list(),
               "stamps": stamps, "runner_fetched": list(runner._fetched)})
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
