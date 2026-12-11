# File: scenarios/bl_races_and_stale_jobs.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Requests acted on a state that had moved on, and jobs that outlived their
# context.
#
#   A. fetch_refused_while_run_stages: Fetch All is not offered while a Run is
#      still staging its encode. It was, and the fetch it started was then
#      cleared by the Run's last stage.
#   B. refused_run_keeps_scene_frames: the Run's last stage, refused because
#      a Fetch All is in flight, leaves the scene's applied frames as they
#      were and says why. It cleared them, and the animation, for a run that
#      never started.
#   C. worker_survives_disable_enable: stop() then restart() (what an add-on
#      disable and enable run) while the worker is inside a job. The restart
#      saw a live worker and did nothing; the worker then left its loop and
#      no command ran again, and the queued ones were dropped.
#   D. abort_with_nothing_in_flight: an Abort during a run, with no client
#      operation in flight, changes nothing. It showed Aborting... for the
#      rest of the run and raised the interrupt, which stopped every live
#      frame download.
#   E. terminate_offline_changes_nothing: Terminate with no connection. It
#      left the add-on ABORTING offline, with nothing to end it.
#   F. abort_cancels_build_queued_ahead: an Abort clicked as an upload
#      completes, its completion still queued. The cancel was decided from
#      the activity before the queue ran and never sent; the build ran on.
#   G. stale_job_not_run_on_next_connection: a request queued for one
#      connection is not sent over the next one after a disconnect.
#   H. stale_report_dropped: a poll of the old connection still running
#      across a disconnect and a reconnect does not report into the new
#      connection's state.
#   I. cancel_then_connected_stays_offline: a Cancel queued ahead of the
#      Connected of an attempt that had passed its ticket check. Taken after
#      the disconnect, the Connected put the add-on ONLINE with no backend.
#   J. status_after_disconnect_ignored: a status answer queued behind a
#      disconnect. Taken, it left an offline add-on with its server RUNNING,
#      and an Abort then waited for an answer nothing could give.
#
# No server, no solver: the real reducer, facade, operators and runner, with
# stub backends.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, threading, time, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    from dataclasses import replace

    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    facade = imp(".core.facade")
    stm = imp(".core.state")
    events = imp(".core.events")
    encode_progress = imp(".core.encode_progress")
    runner_mod = imp(".core.effect_runner")
    engine_mod = imp(".core.engine")
    groups = imp(".models.groups")
    solver_ui = imp(".ui.solver")
    engine, runner, com = facade.engine, facade.runner, facade.communicator
    online = dict(phase=stm.Phase.ONLINE, server=stm.Server.RUNNING,
                  remote_root="/tmp/_rig_races")

    def set_state(**kw):
        with engine._lock:
            engine._state = replace(stm.AppState(), **kw)

    def check(name, ok, details):
        result["checks"][name] = {"ok": bool(ok), "details": details}

    # A.
    set_state(solver=stm.Solver.READY, frame=3, **online)
    runner._response_cache.record({"frame": 3, "status": "READY",
                                   "upload_id": "u1"})
    encode_progress.begin(3, "Checking scene geometry...")
    try:
        offered = bool(solver_ui.SOLVER_OT_FetchData.poll(bpy.context))
    finally:
        encode_progress.end()
    check("A_fetch_refused_while_run_stages", not offered, {"offered": offered})

    # B.
    scene_state = groups.get_addon_data(bpy.context.scene).state
    scene_state.clear_fetched_frames()
    for n in (1, 2):
        scene_state.add_fetched_frame(n)
    before = scene_state.convert_fetched_frames_to_list()
    set_state(solver=stm.Solver.READY, frame=3,
              activity=stm.Activity.FETCHING, **online)
    refusal = None
    try:
        solver_ui.SOLVER_OT_Run._stage_start_run(object(), bpy.context)
    except Exception as exc:
        refusal = type(exc).__name__ + ": " + str(exc)
    after = scene_state.convert_fetched_frames_to_list()
    check("B_refused_run_keeps_scene_frames",
          after == before and refusal and refusal.startswith("StageAbort")
          and engine.state.activity == stm.Activity.FETCHING,
          {"before": before, "after": after, "refusal": refusal,
           "activity": engine.state.activity.name})
    scene_state.clear_fetched_frames()

    # D.
    set_state(solver=stm.Solver.RUNNING, frame=2, **online)
    runner._interrupt.clear()
    com.abort()
    check("D_abort_with_nothing_in_flight",
          engine.state.activity == stm.Activity.IDLE
          and not runner._interrupt.is_set(),
          {"activity": engine.state.activity.name,
           "interrupt": runner._interrupt.is_set()})

    # E.
    set_state()
    com.terminate()
    check("E_terminate_offline_changes_nothing",
          engine.state.activity == stm.Activity.IDLE,
          {"phase": engine.state.phase.name,
           "activity": engine.state.activity.name})

    # F.
    sent = []
    submit = runner._submit_cmd
    runner._submit_cmd = lambda fn, *args: sent.append(
        (args[0] or {}).get("request", "") if args else fn.__name__)
    try:
        set_state(activity=stm.Activity.SENDING, pending_build=True, **online)
        engine.dispatch(events.UploadPipelineComplete())
        com.abort()
    finally:
        runner._submit_cmd = submit
    check("F_abort_cancels_build_queued_ahead",
          sent == ["build", "cancel_build"]
          and engine.state.activity == stm.Activity.ABORTING,
          {"sent": sent, "activity": engine.state.activity.name})
    engine.reset()

    # I.
    set_state(phase=stm.Phase.CONNECTING)
    engine.dispatch(events.DisconnectRequested())
    engine.dispatch(events.Connected(remote_root="/tmp/_rig_races"))
    facade.tick()
    check("I_cancel_then_connected_stays_offline",
          engine.state.phase == stm.Phase.OFFLINE,
          {"phase": engine.state.phase.name,
           "backend": runner.backend is not None})

    # J.
    set_state(**online)
    engine.dispatch(events.DisconnectRequested())
    engine.dispatch(events.ServerPolled(response={
        "status": "READY", "upload_id": "u1", "frame": 1,
        "protocol_version": imp(".core.protocol").PROTOCOL_VERSION}))
    facade.tick()
    check("J_status_after_disconnect_ignored",
          engine.state.phase == stm.Phase.OFFLINE
          and engine.state.server == stm.Server.UNKNOWN,
          {"phase": engine.state.phase.name, "server": engine.state.server.name})
    engine.reset()

    # C, G and H use a runner of their own.
    class _Sink:
        def __init__(self):
            self.events = []
            self.state = stm.AppState()

        def dispatch(self, event):
            self.events.append(event)

    def wait_for(cond, limit=3.0):
        end = time.monotonic() + limit
        while not cond() and time.monotonic() < end:
            time.sleep(0.02)
        return cond()

    # C.
    own = runner_mod.EffectRunner(_Sink())
    gate, inside, ran = threading.Event(), threading.Event(), []
    own._submit_cmd(lambda: (inside.set(), gate.wait(3.0), ran.append("first")))
    inside.wait(2.0)
    own._submit_cmd(lambda: ran.append("queued"))
    own.stop()
    own.restart()
    gate.set()
    own._submit_cmd(lambda: ran.append("after"))
    done = wait_for(lambda: len(ran) == 3)
    check("C_worker_survives_disable_enable",
          done and ran == ["first", "queued", "after"],
          {"ran": ran, "worker_alive": own._worker.is_alive()})
    own.stop()

    # G and H.
    class _Backend:
        backend_type = "ssh"

        def __init__(self, name, hold=None):
            self.name, self.hold, self.got = name, hold, []

        def query(self, request, project, chunk_size=None):
            self.got.append(request.get("request", ""))
            if self.hold is not None:
                self.hold.wait(3.0)
            return {"root": "/" + self.name, "status": "READY"}, True

        def is_alive(self):
            return True

        def disconnect(self):
            pass

    sink = _Sink()
    own = runner_mod.EffectRunner(sink)
    hold = threading.Event()
    old, new = _Backend("old", hold), _Backend("new")
    own._backend, own._project_name = old, "rig-races"
    own._submit_cmd(own._do_query, {"request": "status_of_old"}, 0)
    wait_for(lambda: old.got)
    own._submit_cmd(own._do_query, {"request": "start"}, 0)
    own._do_disconnect()
    own._adopt_backend(new, own._take_connect_ticket())
    own._project_name = "rig-races"
    hold.set()
    time.sleep(0.6)
    reported = [getattr(e, "response", {}).get("root") for e in sink.events
                if type(e).__name__ == "ServerPolled"]
    check("G_stale_job_not_run_on_next_connection", "start" not in new.got,
          {"old_got": old.got, "new_got": new.got})
    check("H_stale_report_dropped", "/old" not in reported,
          {"reported_roots": reported})
    own.stop()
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
