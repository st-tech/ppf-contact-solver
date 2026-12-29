# File: scenarios/bl_refused_start_claims_no_run.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A Resume the add-on makes keeps the scene's frames up to its resume point,
# and the first run the server names after the resume's answer is taken for
# its own. Two runs it did not start were taken that way, their frames below
# the resume point left as fetched and their own frames of those numbers
# never fetched.
#
#   A. refused_resume_claims_no_run: a notebook started the project over and
#      the server follows that run, not yet named (it still names run
#      "aaaaaaaaaaaa"). Resume from frame 2 is answered start_refused; the
#      reason goes to the Console, and the next answer names the notebook's run
#      "cccccccccccc" at frame 1. The record kept frames 1 and 2 and frame 1
#      was not fetched; now the record goes and frame 1 is fetched live.
#   B. outside_resume_after_own_claims_no_run: the resume is taken up, its run
#      ends with no answer naming it, and a notebook resumes from its frame 1.
#      The next answer names that run, with the add-on's run "bbbbbbbbbbbb" as
#      its parent: another lineage than the run the frames are of. Same as A.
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

    ROOT = "/tmp/_rig_refused_start"
    A, B, C = "aaaaaaaaaaaa", "bbbbbbbbbbbb", "cccccccccccc"
    REFUSAL = ("This run was not started: a run of this project started "
               "outside the add-on is already at work, and the server follows it.")

    def check(name, ok, details):
        result["checks"][name] = {"ok": bool(ok), "details": details}

    def answer(status, frame, run, parent="", start=0, initialized=True, refused=""):
        resp = {"protocol_version": protocol.PROTOCOL_VERSION, "upload_id": "u1",
                "status": status, "frame": frame, "root": ROOT,
                "initialized": initialized, "run_id": run,
                "run_parent_id": parent, "run_start_frame": start,
                "start_refused": refused}
        if refused:
            resp["error"] = refused
        return resp

    class _Stub:
        backend_type = "linux_native"
        server_port = 9090

        def __init__(self, start_answer, poll_answer):
            self.frames = []
            self.start_answer = start_answer
            self.poll_answer = poll_answer

        @property
        def current_directory(self):
            return "/tmp"

        def query(self, request, project, chunk):
            if request.get("request") in ("start", "resume"):
                return (self.start_answer, True)
            return (self.poll_answer, True)

        def receive_data(self, path, project, chunk_size=None, **_):
            if "vert_" in path:
                self.frames.append(int(path.rsplit("vert_", 1)[1][:-4]))
                return numpy.zeros((1, 3), dtype=numpy.float32).tobytes()
            raise RuntimeError("rig: nothing else to receive")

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

    def resumable_over(frames, run):
        engine.reset()
        runner.execute(effects.DoResetAnimationBuffer())
        runner.set_fetched_frames(list(frames))
        record.clear_fetched_frames()
        for n in frames:
            record.add_fetched_frame(n)
            for item in record.fetched_frame:
                item.run = run
        with engine._lock:
            engine._state = replace(
                stm.AppState(), phase=stm.Phase.ONLINE, server=stm.Server.RUNNING,
                solver=stm.Solver.RESUMABLE, remote_root=ROOT, frame=frames[-1],
                server_upload_id="u1", known_upload_id="u1", known_run_id=run)
        with runner._anim_lock:
            runner._anim_map = {"rig-uuid": numpy.zeros(1, dtype=numpy.int64)}
            runner._anim_upload_id = "u1"
            runner._anim_statistics_manifest = b""
            runner._ensure_fluid_scene = lambda *_: b""

    def queued():
        with runner._anim_lock:
            return [f[0] for f in runner._anim_frames]

    def names(stub, resp):
        stub.poll_answer = resp
        runner._response_cache.record(resp)
        engine.dispatch(events.ServerPolled(response=resp))
        settle(lambda: engine.state.known_run_id == resp["run_id"])

    def outcome(stub, extra):
        out = {"record": record.convert_fetched_frames_to_list(),
               "downloaded": list(stub.frames), "queued": queued(),
               "runner_fetched": sorted(runner._fetched),
               "known_run": engine.state.known_run_id}
        out.update(extra)
        return out

    logged = []
    plain_execute = runner.execute

    def spying(effect):
        if type(effect).__name__ == "DoLog":
            logged.append(effect.message)
        return plain_execute(effect)

    saved_name, saved_backend = runner.project_name, runner._backend
    runner.execute = spying
    try:
        runner.project_name = "rig-refused-start"

        # A. The resume over a run outside that the server has not named.
        unnamed = answer(protocol.STATUS_BUSY, 0, A, initialized=False)
        stub = _Stub(answer(protocol.STATUS_BUSY, 0, A, initialized=False,
                            refused=REFUSAL), unnamed)
        runner._backend = stub
        resumable_over([1, 2, 3, 4], A)
        com.resume(bpy.context, from_frame=2)
        kept_at_resume = record.convert_fetched_frames_to_list()
        settle(lambda: engine.state.starting_poll_guard == 0)
        st = engine.state
        refusal = {"solver": st.solver.name, "own_start": st.own_start,
                   "reason_logged": any(REFUSAL in line for line in logged),
                   "kept_at_resume": kept_at_resume}
        names(stub, answer(protocol.STATUS_BUSY, 1, C, parent="", start=0))
        check("A_refused_resume_claims_no_run",
              refusal["solver"] == "STARTING" and not refusal["own_start"]
              and refusal["reason_logged"]
              and refusal["kept_at_resume"] == [1, 2, 3, 4]
              and record.convert_fetched_frames_to_list() == []
              and stub.frames == [1] and queued() == [1],
              outcome(stub, refusal))
        engine.reset()
        runner.execute(effects.DoResetAnimationBuffer())

        # B. An outside resume from the add-on's own resumed run, unseen.
        stub = _Stub(answer(protocol.STATUS_BUSY, 2, A, initialized=False),
                     answer(protocol.STATUS_BUSY, 2, A, initialized=False))
        runner._backend = stub
        resumable_over([1, 2, 3, 4], A)
        com.resume(bpy.context, from_frame=2)
        settle(lambda: engine.state.starting_poll_guard == 0)
        taken = {"solver": engine.state.solver.name, "own_start": engine.state.own_start}
        names(stub, answer(protocol.STATUS_BUSY, 1, C, parent=B, start=1))
        check("B_outside_resume_after_own_claims_no_run",
              taken["solver"] == "STARTING" and taken["own_start"]
              and record.convert_fetched_frames_to_list() == []
              and stub.frames == [1] and queued() == [1],
              outcome(stub, taken))
    finally:
        time.sleep(0.05)
        runner.execute = plain_execute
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
