# File: scenarios/bl_refused_run_keeps_fetched_record.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A Run clears the scene's record of fetched frames, since the new run
# rewrites every frame. The record was cleared as soon as the add-on accepted
# the request, before the server answered: a Run the server refused left the
# frames of the earlier run recorded as unfetched, although nothing rewrote
# them, so the panel reported them missing and Bake Animation refused until a
# Fetch All downloaded them again. A Resume already waited for the answer.
#
#   A. refused_run_keeps_record: frames 1-4 fetched. The server refuses the
#      Run; the record still lists 1-4, and the Run's ``on_taken_up`` hook
#      (where the operator clears the animation) is not called.
#   B. accepted_run_clears_record: the same, the server takes the Run up; the
#      record is empty and the hook was called once, after the answer.
#   C. fetch_behind_answer_hands_nothing: a Fetch All asked for while the
#      answer to an accepted Run is still queued hands the runner no frame.
#
# No server, no solver: the real reducer, facade, runner and I/O worker, with
# a stub backend that answers the start request and the polls.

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
    effects = imp(".core.effects")
    protocol = imp(".core.protocol")
    groups = imp(".models.groups")
    engine, runner, com = facade.engine, facade.runner, facade.communicator
    scene_state = groups.get_addon_data(bpy.context.scene).state

    ROOT = "/tmp/_rig_refused_run_record"
    A = "aaaaaaaaaaaa"
    REASON = "This run was not started."

    def answer(status, refused=""):
        resp = {"protocol_version": protocol.PROTOCOL_VERSION, "upload_id": "u1",
                "status": status, "frame": 4, "root": ROOT,
                "run_id": A, "start_refused": refused, "saved_states": [2]}
        if refused:
            resp["error"] = refused
        if status == protocol.STATUS_BUSY:
            resp["initialized"] = True
            resp["loaded"] = True
            resp["frame"] = 0
            resp["run_id"] = "bbbbbbbbbbbb"
        return resp

    class _Stub:
        backend_type = "linux_native"
        server_port = 9090
        refuse = True
        running = False

        @property
        def current_directory(self):
            return "/tmp"

        def query(self, request, project, chunk):
            if request.get("request") == "start":
                if self.refuse:
                    return (answer(protocol.STATUS_RESUMABLE, REASON), True)
                self.running = True
            if self.running:
                return (answer(protocol.STATUS_BUSY), True)
            return (answer(protocol.STATUS_RESUMABLE), True)

        def receive_data(self, path, project, chunk_size=None, **_):
            raise RuntimeError("rig: nothing to receive")

        def is_alive(self):
            return True

        def disconnect(self):
            pass

    def wait_worker(timeout=3.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and runner.commands_pending():
            time.sleep(0.02)
        time.sleep(0.05)

    def resumable():
        stub.running = False
        runner._response_cache.record(answer(protocol.STATUS_RESUMABLE))
        engine.reset()
        with engine._lock:
            engine._state = replace(
                stm.AppState(), phase=stm.Phase.ONLINE, server=stm.Server.RUNNING,
                solver=stm.Solver.RESUMABLE, remote_root=ROOT, frame=4,
                server_upload_id="u1", known_upload_id="u1", known_run_id=A)
        scene_state.clear_fetched_frames()
        for n in (1, 2, 3, 4):
            scene_state.add_fetched_frame(n)

    saved_name, saved_backend = runner.project_name, runner._backend
    stub = _Stub()
    try:
        runner.project_name = "rig-refused-run-record"
        runner._backend = stub

        calls = []

        def run():
            return com.run(bpy.context, on_taken_up=lambda: calls.append(
                sorted(scene_state.convert_fetched_frames_to_list())))

        # A. The server refuses the Run.
        resumable()
        stub.refuse = True
        accepted = run()
        wait_worker()
        facade.tick()
        refused = (accepted, engine.state.solver.name, engine.state.start_refusal)
        recorded = sorted(scene_state.convert_fetched_frames_to_list())
        result["checks"]["A_refused_run_keeps_record"] = {
            "ok": (refused == (True, "RESUMABLE", REASON) and recorded == [1, 2, 3, 4]
                   and calls == []),
            "details": {"after_answer": refused, "recorded": recorded, "hook": calls},
        }

        # B. The server takes the Run up.
        resumable()
        stub.refuse = False
        del calls[:]
        run()
        before_answer = list(calls)
        wait_worker()
        facade.tick()
        state = (engine.state.solver.name, engine.state.start_refusal)
        recorded = sorted(scene_state.convert_fetched_frames_to_list())
        result["checks"]["B_accepted_run_clears_record"] = {
            "ok": (state == ("RUNNING", "") and recorded == [] and before_answer == []
                   and calls == [[]]),
            "details": {"after_answer": state, "recorded": recorded,
                        "hook_before_answer": before_answer, "hook": calls},
        }

        # C. A Fetch All behind the queued answer of an accepted Run: the
        # answer is handled first, and a Fetch All while the run goes is
        # refused, so it hands over nothing.
        resumable()
        stub.refuse = False
        com.run(bpy.context)
        wait_worker()
        com.fetch(bpy.context)
        handed = sorted(runner._fetched)
        state = (engine.state.solver.name, engine.state.activity.name)
        result["checks"]["C_fetch_behind_answer_hands_nothing"] = {
            "ok": state == ("RUNNING", "IDLE") and handed == [],
            "details": {"after_fetch": state, "handed": handed},
        }
    finally:
        time.sleep(0.1)
        engine.reset()
        wait_worker()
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
