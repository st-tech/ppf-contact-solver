# File: scenarios/bl_fetch_and_run_requests_meet_queued_answers.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A request the artist makes is processed after the answers the worker queued
# ahead of it, and what it reads or installs must hold across them:
#
#   A. fetch_refused_during_run: a Fetch All clicked while an answer showing a
#      run at work is queued is refused. Taken up, an Abort of it showed
#      Aborting... for the whole run, and the interrupt it raised stopped
#      every live frame download of that run.
#   B. fetch_reads_record_after_queue: a Fetch All clicked while an answer
#      naming another run is queued hands the runner the record that answer
#      left (cleared), not the one read before it: the Fetch All downloaded
#      none of the new run's frames.
#   C. run_hook_before_its_answer: a Run's hook is in place before the
#      request: a start answer queued within the tick that takes the Run up
#      clears the scene's animation, and no hook is left for a later run.
#   D. unrelated_error_keeps_stop: an error of another job (a shell command
#      ahead of a queued Stop Server) leaves the server shown stopping; only
#      the stop's own report ends it.
#   E. launch_error_keeps_cancel: a Cancel of a launch queues the stop behind
#      it; the launch failing leaves the server shown stopping (Start Server
#      stays refused), and the stop's report ends it.
#   F. named_query_ends_on_its_answer: a query with a request (Stop Other
#      Solvers) is not ended by an answer to a poll in flight when it was
#      asked for, and is ended by its own answer, or its own loss.
#   G. refused_cancel_no_verdict: the refusal of a cancel with no build left
#      (request_refused, the answer's error) leaves a finished run READY,
#      not FAILED.
#   H. version_mismatch_stops_once: an answer of a server of another protocol
#      version shows the server stopping and asks for one stop; the next
#      answer of it asks for none.
#   I. unnamed_upload_keeps_artifacts: an answer naming no upload (error-only)
#      does not drop the fetch's map and epoch as a new upload would.
#   K. empty_transfer_refused: a Transfer with no payload gives no effects, so
#      the facade reads it refused.
#   L. unanswered_request_ends_only_its_own: a request query a server never
#      answered ends its own build or named query, not a Fetch All shown since.
#   N. upload_landing_in_its_tick_finds_its_hook: an upload whose report
#      arrives within the tick that took the request up still records the
#      scene (its hook was installed after the tick); a refused request
#      leaves no hook behind.
#   M. fetch_needs_connection_and_folder: a Fetch All is refused offline and
#      before the project's folder is known (after a switch, before the new
#      project's first answer).
#
# No server, no solver: the real reducer, facade and runner, with the jobs the
# runner would submit to its worker kept, not run.

from __future__ import annotations

from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import traceback
import types
result.setdefault("errors", [])
result.setdefault("checks", {})


def check(name, ok, details):
    result["checks"][name] = {"ok": bool(ok), "details": details}


try:
    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    facade = imp(".core.facade")
    events = imp(".core.events")
    S = imp(".core.state")
    transitions = imp(".core.transitions")
    protocol = imp(".core.protocol")
    groups = imp(".models.groups")
    engine, runner = facade.engine, facade.runner

    def answer(status, **kw):
        d = {"protocol_version": protocol.PROTOCOL_VERSION, "upload_id": "u1",
             "status": status, "frame": 0, "root": "/r"}
        d.update(kw)
        return d

    def online(**kw):
        base = dict(phase=S.Phase.ONLINE, server=S.Server.RUNNING,
                    solver=S.Solver.READY, remote_root="/r",
                    server_upload_id="u1", known_upload_id="u1")
        base.update(kw)
        return S.AppState(**base)

    def set_state(s):
        with engine._lock:
            engine._state = s

    # The scene's record of fetched frames, as a plain list.
    record = []

    class _St:
        def convert_fetched_frames_to_list(self):
            return list(record)

    class _Data:
        state = _St()

    jobs = []
    saved = (runner._submit_cmd, runner._submit_poll, groups.get_addon_data,
             runner._clear_scene_fetched_record, runner.on_run_taken_up,
             runner._fetched, engine.state)
    runner._submit_cmd = lambda fn, *a: jobs.append((fn.__name__, a))
    runner._submit_poll = lambda fn, *a: None
    groups.get_addon_data = lambda scene: _Data()
    runner._clear_scene_fetched_record = record.clear
    com = facade.CommunicatorFacade(engine, runner)
    com._bind_apply_scene = lambda context: None
    com._bind_report_scene = lambda context: None
    ctx = types.SimpleNamespace(scene=object())
    try:
        # A
        set_state(online(frame=3, known_run_id="L1"))
        engine.dispatch(events.ServerPolled(response=answer(
            "BUSY", frame=1, run_id="L2", initialized=True, loaded=True)))
        fid = com.fetch(context=ctx)
        s = engine.state
        check("A_fetch_refused_during_run",
              fid == 0 and s.activity.name == "IDLE" and s.solver.name == "RUNNING",
              {"fetch_id": fid, "activity": s.activity.name, "solver": s.solver.name})

        # B
        record[:] = [1, 2, 3]
        runner.set_fetched_frames([1, 2, 3])
        set_state(online(frame=3, known_run_id="L1"))
        engine.dispatch(events.ServerPolled(response=answer("READY", frame=3, run_id="L2")))
        fid = com.fetch(context=ctx)
        handed = list(runner._fetched)
        check("B_fetch_reads_record_after_queue",
              fid != 0 and record == [] and handed == [],
              {"fetch_id": fid, "record": list(record), "handed_over": handed})

        # C
        set_state(online(frame=3, known_run_id="L1"))
        submit = runner._submit_cmd

        def fast_worker(fn, *a):
            submit(fn, *a)
            if fn == runner._do_query and a and a[0] and a[0].get("request") == "start":
                engine.dispatch(events.ServerPolled(
                    response=answer("BUSY", frame=0, run_id="L1"), answers_start=True))

        runner._submit_cmd = fast_worker
        called = []
        accepted = com.run(context=ctx, on_taken_up=lambda: called.append("cleared"))
        runner._submit_cmd = submit
        check("C_run_hook_before_its_answer",
              accepted and called == ["cleared"] and runner.on_run_taken_up is None,
              {"accepted": accepted, "called": called,
               "hook_left": runner.on_run_taken_up is not None})

        # D
        s = online()
        s, _ = transitions.transition(s, events.ExecRequested(
            command="tail log", shell=True, command_id=1))
        s, _ = transitions.transition(s, events.StopServerRequested())
        stopping = s.server.name
        s, _ = transitions.transition(s, events.ErrorOccurred(error="exec failed",
                                                              source="_do_exec"))
        after_other = s.server.name
        _, start = transitions.transition(s, events.StartServerRequested())
        ended, _ = transitions.transition(s, events.ErrorOccurred(
            error="Stop Server: the solver is still answering", source="stop_server",
            ends_stop=True))
        check("D_unrelated_error_keeps_stop",
              stopping == "STOPPING" and after_other == "STOPPING" and not start
              and ended.server.name == "UNKNOWN",
              {"stopping": stopping, "after_other_error": after_other,
               "start_offered": [type(f).__name__ for f in start],
               "after_own_report": ended.server.name})

        s = online(server=S.Server.LAUNCHING)
        s, _ = transitions.transition(s, events.StopServerRequested())
        cancelled = s.server.name
        s, _ = transitions.transition(s, events.ErrorOccurred(
            error="port in use", source="launch_server", ends_launch=True))
        after_launch_error = s.server.name
        _, start = transitions.transition(s, events.StartServerRequested())
        s, _ = transitions.transition(s, events.ServerStopped())
        check("E_launch_error_keeps_cancel",
              cancelled == "STOPPING" and after_launch_error == "STOPPING" and not start
              and s.server.name == "UNKNOWN",
              {"cancelled": cancelled, "after_launch_error": after_launch_error,
               "start_offered": [type(f).__name__ for f in start], "after_stop": s.server.name})

        s0, fx = transitions.transition(online(), events.QueryRequested(
            request={"request": "kill_other_solvers"}, command_id=7))
        asked = (s0.activity.name, [getattr(f, "command_id", None) for f in fx])
        s1, _ = transitions.transition(s0, events.ServerPolled(response=answer("READY")))
        s2, _ = transitions.transition(s1, events.ServerPolled(response=answer("READY"), command_id=7))
        s3, _ = transitions.transition(s0, events.ServerLost(command_id=7))
        s4, _ = transitions.transition(s0, events.ServerLost())
        check("F_named_query_ends_on_its_answer",
              asked == ("EXECUTING", [7]) and s1.activity.name == "EXECUTING"
              and s2.activity.name == "IDLE" and s3.activity.name == "IDLE"
              and s4.activity.name == "EXECUTING",
              {"asked": asked, "after_other_answer": s1.activity.name,
               "after_own_answer": s2.activity.name, "after_own_loss": s3.activity.name,
               "after_other_loss": s4.activity.name})

        why = "The cancel was refused: no build of this project is running."
        g, _ = transitions.transition(online(), events.ServerPolled(
            response=answer("READY", error=why, request_refused=why)))
        check("G_refused_cancel_no_verdict", g.solver.name == "READY",
              {"solver": g.solver.name})

        stale = dict(answer("READY"), protocol_version="0")
        h1, f1 = transitions.transition(online(), events.ServerPolled(response=stale))
        h2, f2 = transitions.transition(h1, events.ServerPolled(response=stale))
        stops = lambda fx: sum(type(f).__name__ == "DoStopServer" for f in fx)
        check("H_version_mismatch_stops_once",
              h1.server.name == "STOPPING" and stops(f1) == 1
              and h2.server.name == "STOPPING" and stops(f2) == 0 and bool(h2.error),
              {"first": (h1.server.name, stops(f1)), "second": (h2.server.name, stops(f2))})

        with runner._anim_lock:
            anim_saved = (runner._response_cache, runner._anim_upload_id, runner._anim_map,
                          runner._anim_epoch)
            runner._anim_upload_id, runner._anim_map = "u1", {"probe": 1}
        try:
            runner._response_cache = {"upload_id": ""}
            e0 = runner._anim_epoch
            e1 = runner._drop_stale_session_artifacts(e0)
            kept = (runner._anim_map == {"probe": 1}, e1 == e0, runner._anim_epoch == e0)
        finally:
            with runner._anim_lock:
                (runner._response_cache, runner._anim_upload_id, runner._anim_map,
                 runner._anim_epoch) = anim_saved
        check("I_unnamed_upload_keeps_artifacts", all(kept), {"map_epoch_counter": kept})

        _, kb = transitions.transition(online(), events.BuildPipelineRequested(data=b"", param=b""))
        _, ku = transitions.transition(online(), events.UploadOnlyRequested(data=b"", param=b""))
        check("K_empty_transfer_refused", kb == [] and ku == [],
              {"build_pipeline": [type(f).__name__ for f in kb],
               "upload_only": [type(f).__name__ for f in ku]})

        fetching = online(activity=S.Activity.FETCHING)
        l1, _ = transitions.transition(fetching, events.ErrorOccurred(
            error="no answer", source="query", query_failed=True))
        named = online(activity=S.Activity.EXECUTING, command_id=9)
        l2, _ = transitions.transition(named, events.ErrorOccurred(
            error="no answer", source="query", query_failed=True, command_id=9))
        own_fetch = online(activity=S.Activity.FETCHING, fetch_id=3)
        l3, _ = transitions.transition(own_fetch, events.ErrorOccurred(
            error="boom", source="_do_fetch_map", fetch_id=3))
        l4, _ = transitions.transition(own_fetch, events.ErrorOccurred(error="boom", source="x"))
        check("L_unanswered_request_ends_only_its_own",
              l1.activity.name == "FETCHING" and l2.activity.name == "IDLE"
              and l3.activity.name == "IDLE" and l4.activity.name == "FETCHING",
              {"fetch_after_other": l1.activity.name, "named_after_own": l2.activity.name,
               "fetch_after_its_job_error": l3.activity.name,
               "fetch_after_unnamed_error": l4.activity.name})

        # M. No Fetch All without the connection and the project's folder.
        _, m_root = transitions.transition(online(remote_root=""), events.FetchRequested(fetch_id=4))
        _, m_off = transitions.transition(online(phase=S.Phase.OFFLINE, remote_root=""), events.FetchRequested(fetch_id=4))
        _, m_ok = transitions.transition(online(), events.FetchRequested(fetch_id=4))
        check("M_fetch_needs_connection_and_folder",
              not m_root and not m_off and bool(m_ok),
              {"no_folder": [type(f).__name__ for f in m_root],
               "offline": [type(f).__name__ for f in m_off],
               "online": [type(f).__name__ for f in m_ok]})

        # N. An upload landing within the tick that took it up finds its hook.
        set_state(online())
        landed = []

        def landing_worker(fn, *a):
            jobs.append((fn.__name__, a))
            if fn == runner._do_upload_atomic:
                engine.dispatch(events.UploadPipelineComplete(upload_id=a[5]))

        runner._submit_cmd = landing_worker
        took = com.upload_only(data=b"d", param=b"p", data_hash="dh", param_hash="ph",
                               on_landed=lambda: landed.append(True))
        left = dict(runner.upload_hooks)
        refused_hook = com.upload_only(on_landed=lambda: landed.append("refused"))
        runner._submit_cmd = lambda fn, *a: jobs.append((fn.__name__, a))
        check("N_upload_landing_in_its_tick_finds_its_hook",
              took and landed == [True] and not left and not refused_hook
              and not runner.upload_hooks,
              {"accepted": took, "hook_called": landed, "hooks_left": list(left),
               "refused_left": list(runner.upload_hooks)})
    finally:
        (runner._submit_cmd, runner._submit_poll, groups.get_addon_data,
         runner._clear_scene_fetched_record, runner.on_run_taken_up,
         runner._fetched) = saved[:6]
        set_state(saved[6])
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
