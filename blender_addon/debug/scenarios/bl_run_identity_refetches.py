# File: scenarios/bl_run_identity_refetches.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The server names the run each answer is about (run_id); a run named other
# than the one the add-on's fetched frames are of rewrote them.
#
#   A. saved_record_of_other_run_cleared: the scene's record of fetched
#      frames 1 to 3 is of run "aaaaaaaaaaaa" (as a .blend saved after a run
#      is). The connection reads that run off the record; its answers then
#      name run "bbbbbbbbbbbb", run outside while Blender was closed. The
#      record was kept, and Fetch All skipped the frames it named. Now it
#      is cleared.
#   B. run_over_run_shows_frame: frames 1 to 5 of run "aaaaaaaaaaaa" fetched
#      while it ran; the next answer shows run "bbbbbbbbbbbb", resumed outside
#      from frame 2, at frame 3. Read as the same run, its frame 3 was refused
#      as going back. Now it is fetched.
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

    ROOT = "/tmp/_rig_run_identity"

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

    def answer(status, frame, run, initialized=True):
        return {"protocol_version": protocol.PROTOCOL_VERSION, "upload_id": "u1",
                "status": status, "frame": frame, "root": ROOT,
                "initialized": initialized, "run_id": run}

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
        runner.project_name = "rig-run-identity"
        stub = _Stub()
        runner._backend = stub

        # A. A connection over a record of another run.
        holding([1, 2, 3], "aaaaaaaaaaaa")
        saved_run = getattr(runner, "_saved_record_run", lambda: "")()
        engine.reset()
        with engine._lock:
            engine._state = replace(stm.AppState(), phase=stm.Phase.CONNECTING)
        seed = ({"saved_run_id": saved_run} if "saved_run_id" in
                {f.name for f in __import__("dataclasses").fields(events.Connected)} else {})
        engine.dispatch(events.Connected(remote_root=ROOT, session_id="s1", **seed))
        facade.tick()
        polled(answer(protocol.STATUS_READY, 0, ""))
        kept_over_unnamed = record.convert_fetched_frames_to_list()
        polled(answer(protocol.STATUS_READY, 4, "bbbbbbbbbbbb"))
        check("A_saved_record_of_other_run_cleared",
              saved_run == "aaaaaaaaaaaa" and kept_over_unnamed == [1, 2, 3]
              and record.convert_fetched_frames_to_list() == [],
              {"saved_run": saved_run, "kept_over_unnamed": kept_over_unnamed,
               "record": record.convert_fetched_frames_to_list()})
        engine.reset()

        # B. Another run met while the add-on still shows the one it watched.
        holding([1, 2, 3, 4, 5], "aaaaaaaaaaaa")
        at(stm.Solver.RUNNING, 5, "aaaaaaaaaaaa")
        with runner._anim_lock:
            runner._anim_map = {"rig-uuid": numpy.zeros(1, dtype=numpy.int64)}
            runner._anim_upload_id = "u1"
            runner._anim_statistics_manifest = b""
            runner._ensure_fluid_scene = lambda *_: b""
        polled(answer(protocol.STATUS_BUSY, 3, "bbbbbbbbbbbb"))
        deadline = time.monotonic() + 3.0
        while runner.commands_pending() and time.monotonic() < deadline:
            time.sleep(0.02)
        facade.tick()
        check("B_run_over_run_shows_frame",
              queued() == [3] and stub.frames == [3]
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
