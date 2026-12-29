# File: scenarios/bl_cleared_animation_stays_cleared.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Animation dropped by a Transfer or a project switch stays dropped, and an
# undo in the middle of a frame loses none.
#
# Background: a run's last answer asks for its final frame, and that live
# fetch can still be downloading when Transfer is clicked. Transfer drops the
# queued animation, but the fetch then queued the old run's frame behind it,
# which the frame pump applied after the Transfer. Likewise the pump writes a
# frame over several ticks, and a project switch in between let it finish the
# old project's frame afterwards, recording it in the scene after the rename
# had cleared the scene's fetched frames.
#
#   A. live_fetch_dropped_by_transfer: the final live fetch of a run is part
#      way through its download when Transfer is accepted. Nothing of it is
#      queued for the pump afterwards.
#   B. half_applied_frame_dropped_by_switch: the pump is part way through a
#      frame when the project is switched. Its next tick records nothing of
#      that frame in the scene.
#   C. resume_from_refetches_tail: a run resumed from a checkpoint before its
#      last fetched frame overwrites the frames after it, so the Fetch All
#      that follows asks for them again. The scene's record kept them, and
#      Fetch All skipped them, leaving the earlier run's frames in place.
#   D. undo_part_way_through_a_frame: Ctrl+Z, then redo, while the pump is part
#      way through a frame. Both queued frames end up recorded and no fetch
#      failure is reported. The suspended apply held objects an undo frees.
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
    scene_state = groups.get_addon_data(bpy.context.scene).state

    ROOT = "/tmp/_rig_cleared_animation"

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
            if path.endswith("vert_7.bin"):
                self.entered.set()
                self.go.wait(5.0)
                return numpy.zeros((1, 3), dtype=numpy.float32).tobytes()
            raise RuntimeError("rig: nothing else to receive")

        def upload_atomic(self, *args, **kwargs):
            pass

        def is_alive(self):
            return True

        def disconnect(self):
            pass

    def answer(status):
        return events.ServerPolled(response={
            "protocol_version": protocol.PROTOCOL_VERSION,
            "upload_id": "u1", "status": status, "error": "",
            "frame": 7, "initialized": True, "loaded": True,
            "other_solvers": 0, "root": ROOT,
            "data_hash": "", "param_hash": "",
        })

    def settle(cond, limit=3.0):
        end = time.monotonic() + limit
        while time.monotonic() < end and not cond():
            time.sleep(0.02)
        return cond()

    def queued():
        with runner._anim_lock:
            return [f[0] for f in runner._anim_frames]

    saved_name, saved_backend = runner.project_name, runner._backend
    try:
        # A. The run's final live fetch is downloading when Transfer lands.
        stub = _Stub()
        runner.execute(effects.DoResetAnimationBuffer())
        runner.clear_fetched_frames()
        with runner._anim_lock:
            # The session's artifacts are already held, so the fetch goes
            # straight to the frame.
            runner._anim_map = {"rig-uuid": numpy.zeros(1, dtype=numpy.int64)}
            runner._anim_upload_id = "u1"
            runner._anim_statistics_manifest = b""
            runner._ensure_fluid_scene = lambda *_: b""
        with engine._lock:
            engine._state = replace(
                stm.AppState(), phase=stm.Phase.ONLINE, server=stm.Server.RUNNING,
                solver=stm.Solver.RUNNING, remote_root=ROOT)
        runner.project_name = "rig-cleared-a"
        runner._backend = stub
        runner._response_cache.record({"status": protocol.STATUS_READY,
                                       "upload_id": "u1"})
        engine.dispatch(answer(protocol.STATUS_READY))
        facade.tick()
        downloading = stub.entered.wait(3.0)
        com.build_pipeline(data=b"rig", data_hash="rig",
                           message="rig: transfer")
        accepted = engine.state.activity == stm.Activity.SENDING
        stub.go.set()
        # The fetch's frames go when the upload lands (its report), not at the
        # request: wait for the report to be taken.
        settle(lambda: (facade.tick() or True)
               and engine.state.activity != stm.Activity.SENDING
               and not runner.commands_pending())
        after = queued()
        result["checks"]["A_live_fetch_dropped_by_transfer"] = {
            "ok": bool(downloading and accepted and not after),
            "details": {"downloading": downloading, "accepted": accepted,
                        "queued_after_transfer": after,
                        "runner_fetched": list(runner._fetched)},
        }
        stub.go.set()
        engine.reset()
        runner.execute(effects.DoResetAnimationBuffer())
        runner.clear_fetched_frames()

        # B. The pump is part way through a frame when the project switches.
        stub = _Stub()
        with engine._lock:
            engine._state = replace(
                stm.AppState(), phase=stm.Phase.ONLINE, server=stm.Server.RUNNING,
                solver=stm.Solver.READY, remote_root=ROOT)
        runner.project_name = "rig-cleared-b"
        runner._backend = stub
        scene_state.clear_fetched_frames()
        with runner._anim_lock:
            runner._anim_frames.append(
                (7, numpy.zeros((1, 3), dtype=numpy.float32), [], None))
        client._suspended = None
        client.apply_animation(budget_s=0.0)
        part_way = client._suspended is not None
        refusal = com.switch_project("rig-cleared-b2")
        # A rename clears the scene's record of fetched frames.
        scene_state.clear_fetched_frames()
        client.apply_animation()
        recorded = scene_state.convert_fetched_frames_to_list()
        result["checks"]["B_half_applied_frame_dropped_by_switch"] = {
            "ok": bool(part_way and not refusal and not recorded),
            "details": {"part_way": part_way, "refusal": refusal,
                        "recorded_after_switch": recorded},
        }
        client.apply_animation()
        engine.reset()

        # C. Resume from frame 5 of a run fetched up to frame 10, then Fetch
        # All once the resumed run is over.
        stub = _Stub()
        with engine._lock:
            engine._state = replace(
                stm.AppState(), phase=stm.Phase.ONLINE, server=stm.Server.RUNNING,
                solver=stm.Solver.RESUMABLE, remote_root=ROOT)
        runner._backend = stub
        scene_state.clear_fetched_frames()
        for n in range(1, 11):
            scene_state.add_fetched_frame(n)
        com.resume(bpy.context, from_frame=5)
        resumed = engine.state.solver == stm.Solver.STARTING
        settle(lambda: not runner.commands_pending())
        with engine._lock:
            engine._state = replace(engine._state, solver=stm.Solver.READY,
                                    activity=stm.Activity.IDLE,
                                    starting_poll_guard=0)
        com.fetch(bpy.context)
        handed = sorted(runner._fetched)
        settle(lambda: not runner.commands_pending())
        result["checks"]["C_resume_from_refetches_tail"] = {
            "ok": bool(resumed and handed == [1, 2, 3, 4, 5]),
            "details": {"resumed": resumed, "fetch_all_skips": handed},
        }

        # D. An undo, and a redo, in the middle of a frame. Last: undo reaches
        # back over the scene the checks above used.
        engine.reset()
        runner.execute(effects.DoResetAnimationBuffer())
        runner.clear_fetched_frames()
        groups_api = imp(".ops.api").solver
        sheet = bpy.data.objects["Cube"]
        groups_api.create_group("Undone", "SHELL").add(sheet.name)
        uid = groups.get_addon_data(bpy.context.scene).object_group_0.assigned_objects[0].uuid
        count = len(sheet.data.vertices)
        runner.project_name = "rig-cleared-d"
        failures, undone = [], {}
        dispatch = engine.dispatch

        def watch(event):
            if isinstance(event, events.FetchFailed):
                failures.append(event.reason)
            return dispatch(event)

        def in_window():
            return bpy.context.temp_override(
                window=bpy.context.window_manager.windows[0])

        engine.dispatch = watch
        try:
            for label, step in (("undo", bpy.ops.ed.undo),
                                ("redo", bpy.ops.ed.redo)):
                if label == "undo":
                    with in_window():
                        bpy.ops.ed.undo_push(message="rig: before")
                        bpy.data.objects["Cube"].location.x += 1.0
                        bpy.ops.ed.undo_push(message="rig: moved")
                scene_state = groups.get_addon_data(bpy.context.scene).state
                scene_state.clear_fetched_frames()
                with runner._anim_lock:
                    runner._anim_map = {uid: numpy.arange(count, dtype=numpy.int64)}
                    runner._anim_frames.extend(
                        (n, numpy.zeros((count, 3), dtype=numpy.float32), [], None)
                        for n in (1, 2))
                client.apply_animation(budget_s=0.0)
                part_way = client._suspended is not None
                with in_window():
                    step()
                client.apply_animation()
                state = groups.get_addon_data(bpy.context.scene).state
                undone[label] = (part_way, state.convert_fetched_frames_to_list(),
                                 queued())
        finally:
            del engine.dispatch
            # Read again: the one held from before is freed by an undo.
            scene_state = groups.get_addon_data(bpy.context.scene).state
        result["checks"]["D_undo_part_way_through_a_frame"] = {
            "ok": bool(not failures and undone == {
                "undo": (True, [1, 2], []), "redo": (True, [1, 2], [])}),
            "details": {"undone": undone, "failures": failures},
        }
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
