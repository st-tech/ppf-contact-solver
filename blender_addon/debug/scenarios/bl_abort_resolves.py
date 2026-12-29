# File: scenarios/bl_abort_resolves.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Regression guard for the stuck-"Aborting..." deadlock.
#
# ``com.abort()`` sets ``activity = ABORTING`` and the ServerPolled handler
# clears it back to IDLE once a status response shows the solver in a
# terminal phase (READY / RESUMABLE / FAILED / NO_DATA / NO_BUILD). The bug:
# the PollTick handler only re-queried while the SOLVER was non-terminal
# (RUNNING / STARTING / SAVING / BUILDING). Aborting a fetch / send / apply
# (where the solver stays READY the whole time), or a build that finished
# just before the abort, therefore left ABORTING with no reason to poll
# again -- so the engine sat in ABORTING forever and ``com.busy()`` gated
# every button (Fetch All Animation, Clear Local Animation, ...) off.
#
# The fix makes PollTick re-query whenever ``activity == ABORTING``. This
# scenario locks that behavior on the pure (side-effect-free) transition
# function:
#   A. aborting_terminal_solver_repolls: ABORTING + solver READY -> PollTick
#      emits a DoQuery (the regression; it emitted nothing before).
#   B. aborting_running_solver_repolls: ABORTING + solver RUNNING -> DoQuery
#      (unchanged path, still polls).
#   C. idle_terminal_solver_no_spurious_poll: IDLE + solver READY -> PollTick
#      emits NO DoQuery (the fix is scoped to ABORTING; idle does not spam).
#   D. aborting_resolves_on_ready_poll: feeding the ABORTING state a
#      ServerPolled whose status is READY clears activity back to IDLE.
#   E. fetch_report_after_abort_resolves: an Abort during Fetch All that the
#      worker sees between frames. The worker still reports the frames it
#      got; the client stays ABORTING (the report once made it APPLYING with
#      nothing to apply until the fetch watchdog fired), then resolves to
#      IDLE on the next READY poll. Runs the worker's real fetch loop
#      against a stub backend.
#   F. aborted_fetch_reports_skip_the_next_fetch: a Fetch All aborted after
#      its map arrived, then Fetch pressed again once the abort resolved. The
#      map, taken after the Abort, used to start the aborted fetch's frame
#      download, which the worker ran before the new fetch's jobs and whose
#      FetchFailed ("context reset") failed the new fetch. Each report now
#      names its fetch and moves on only that one: the new fetch downloads,
#      applies and ends without an error.
#
# Assertion-only: exercises the pure reducer (and, for E and F, the worker's
# fetch jobs with a stub backend), so no server or solve.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True

# RUNS ON THE REAL BACKEND, established by RUNNING it rather than by reading
# it. A full rig sweep against a CPU build passed it, and that run is the
# evidence this line rests on.
BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import time, traceback
result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})


def record(name, ok, details=None):
    result["checks"][name] = {"ok": bool(ok), "details": details or {}}


try:
    from dataclasses import replace
    tr = __import__(pkg + ".core.transitions", fromlist=["transition"])
    events = __import__(pkg + ".core.events",
                        fromlist=["PollTick", "ServerPolled"])
    stm = __import__(pkg + ".core.state",
                     fromlist=["Activity", "Solver", "Server", "Phase",
                               "AppState"])
    eff = __import__(pkg + ".core.effects", fromlist=["DoQuery"])
    proto = __import__(pkg + ".core.protocol",
                       fromlist=["PROTOCOL_VERSION", "STATUS_READY"])
    facade = __import__(pkg + ".core.facade", fromlist=["engine"])

    base = facade.engine.state

    def has_query(effects):
        return any(type(e).__name__ == "DoQuery" for e in effects)

    online = dict(server=stm.Server.RUNNING, phase=stm.Phase.ONLINE, remote_root="/r")

    # A. ABORTING + terminal solver must re-poll (the regression).
    s_abort_ready = replace(base, activity=stm.Activity.ABORTING,
                            solver=stm.Solver.READY, **online)
    _, eff_a = tr.transition(s_abort_ready, events.PollTick())
    record("A_aborting_terminal_solver_repolls", has_query(eff_a),
           {"effects": [type(e).__name__ for e in eff_a]})

    # B. ABORTING + running solver still re-polls (unchanged path).
    s_abort_run = replace(base, activity=stm.Activity.ABORTING,
                          solver=stm.Solver.RUNNING, **online)
    _, eff_b = tr.transition(s_abort_run, events.PollTick())
    record("B_aborting_running_solver_repolls", has_query(eff_b),
           {"effects": [type(e).__name__ for e in eff_b]})

    # C. IDLE + terminal solver must NOT re-poll (fix scoped to ABORTING).
    s_idle_ready = replace(base, activity=stm.Activity.IDLE,
                           solver=stm.Solver.READY, **online)
    _, eff_c = tr.transition(s_idle_ready, events.PollTick())
    record("C_idle_terminal_solver_no_spurious_poll", not has_query(eff_c),
           {"effects": [type(e).__name__ for e in eff_c]})

    # D. A READY status response clears ABORTING back to IDLE.
    ready_resp = {
        "status": proto.STATUS_READY,
        "protocol_version": proto.PROTOCOL_VERSION,
        "error": "",
        "initialized": True,
        "frame": 0,
        "root": "/tmp/_rig_abort",
        "upload_id": "rig-abort",
    }
    s_after, _ = tr.transition(s_abort_ready,
                               events.ServerPolled(response=ready_resp))
    record("D_aborting_resolves_on_ready_poll",
           s_after.activity == stm.Activity.IDLE,
           {"activity_after": s_after.activity.name})

    # E. An Abort during Fetch All that the worker sees between frames: the
    # worker still reports the frames it got, and that report must not turn
    # the abort into an apply (the abort has already dropped those frames).
    # The Abort ends the fetch at once (it waits only for a build).
    # The worker's own loop runs here against a backend that hands back
    # small frames and takes the Abort while frame 2's last file is read.
    import numpy
    runner_mod = __import__(pkg + ".core.effect_runner",
                            fromlist=["EffectRunner"])

    class _Sink:
        def __init__(self):
            self.events = []

        def dispatch(self, event):
            self.events.append(event)

        def has_pending(self):
            return False

    sink = _Sink()
    runner = runner_mod.EffectRunner(sink)

    class _Backend:
        backend_type = "local"

        def receive_data(self, path, project, chunk_size=None,
                         progress_cb=None, interrupt_cb=None):
            if interrupt_cb and interrupt_cb():
                raise Exception("Data receive interrupted.")
            if path.endswith("statistics_2.cbor"):
                runner._interrupt.set()
            return numpy.zeros(9, numpy.float32).tobytes()

    runner._backend = _Backend()
    runner._project_name = "rig-abort"
    runner._count_remote_frames = lambda root: 5
    runner._ensure_anim_map = lambda root: None
    runner._anim_statistics_manifest = b"manifest"
    runner._ensure_fluid_scene = lambda *_: b""
    runner._do_fetch_frames("/tmp/_rig_abort", 5, runner._fetched, False)
    worker_end = [e for e in sink.events
                  if type(e).__name__ in ("FetchComplete", "FetchFailed")]
    s_e = replace(base, activity=stm.Activity.IDLE,
                  solver=stm.Solver.READY, **online)
    s_e, _ = tr.transition(s_e, events.FetchRequested())
    s_e, _ = tr.transition(s_e, events.AbortRequested())
    for ev_e in worker_end:
        s_e, _ = tr.transition(s_e, ev_e)
    after_worker = s_e.activity.name
    s_e, eff_e = tr.transition(s_e, events.PollTick())
    s_e, _ = tr.transition(s_e, events.ServerPolled(response=ready_resp))
    # An Abort waits only for a build (an Abort of a Fetch All ends at once,
    # the worker's report then meeting an idle add-on), so the report leaves
    # it idle: no apply of frames the Abort dropped.
    record("E_fetch_report_after_abort_resolves",
           after_worker == "IDLE" and s_e.activity == stm.Activity.IDLE
           and not any(type(f).__name__ == "DoApplyFrames" for f in eff_e),
           {"worker_events": [repr(e) for e in worker_end],
            "after_worker": after_worker,
            "poll_effects": [type(e).__name__ for e in eff_e],
            "after_ready_poll": s_e.activity.name})

    # F. A fetch aborted after its map arrived, then Fetch pressed again. The
    # aborted fetch's map is taken after the Abort, and the worker runs the
    # jobs that leaves in the order they were queued. Its reports must not
    # reach the new fetch: one used to fail it ("context reset before
    # start"). The reducer, the runner's execute and its fetch jobs are the
    # real ones; the worker's queue is run by hand, in order, against a
    # backend that hands back small frames.
    sink_f = _Sink()
    runner_f = runner_mod.EffectRunner(sink_f)
    jobs_f = []
    runner_f._submit_cmd = lambda fn, *args: jobs_f.append((fn, args))
    class _BackendF(_Backend):
        def receive_data(self, path, project, chunk_size=None,
                         progress_cb=None, interrupt_cb=None):
            if interrupt_cb and interrupt_cb():
                raise Exception("Data receive interrupted.")
            return numpy.zeros(9, numpy.float32).tobytes()

    runner_f._backend = _BackendF()
    runner_f._project_name = "rig-abort"
    runner_f._count_remote_frames = lambda root: 2
    runner_f._ensure_anim_map = lambda root: None
    runner_f._ensure_fluid_scene = lambda *_: b""

    class _Engine:
        def dispatch(self, event):
            self.event = event

        def has_pending(self):
            return False

    requests_f = _Engine()
    com_f = facade.CommunicatorFacade(requests_f, runner_f)

    def request_fetch():
        runner_f.set_fetched_frames([])
        com_f.fetch()
        return requests_f.event

    def step_f(state, event):
        state, effects = tr.transition(state, event)
        for e in effects:
            runner_f.execute(e)
        return state

    def worker_f(state):
        # One job at a time, each report handled before the next job runs.
        seen = []
        while jobs_f:
            fn, args = jobs_f.pop(0)
            fn(*args)
            while sink_f.events:
                ev_f = sink_f.events.pop(0)
                if type(ev_f).__name__ == "ProgressUpdated":
                    continue
                state = step_f(state, ev_f)
                seen.append((type(ev_f).__name__, state.activity.name, state.error))
        return state, seen

    s_f = replace(base, activity=stm.Activity.IDLE, solver=stm.Solver.READY,
                  frame=2, error="", **online)
    s_f = step_f(s_f, request_fetch())
    fn_f, args_f = jobs_f.pop(0)
    fn_f(*args_f)
    map_f = [e for e in sink_f.events if type(e).__name__ == "FetchMapComplete"]
    sink_f.events.clear()
    s_f = step_f(s_f, events.AbortRequested())
    for ev_f in map_f:
        s_f = step_f(s_f, ev_f)
    s_f = step_f(s_f, events.ServerPolled(response=ready_resp))
    after_abort = s_f.activity.name
    s_f = step_f(s_f, request_fetch())
    s_f, seen_f = worker_f(s_f)
    while runner_f.has_pending_animation_frames():
        runner_f.take_one_animation_frame()
    if s_f.activity == stm.Activity.APPLYING:
        s_f = step_f(s_f, events.AllFramesApplied())
    record("F_aborted_fetch_reports_skip_the_next_fetch",
           after_abort == "IDLE"
           and all(not err for _, _, err in seen_f)
           and "APPLYING" in [act for _, act, _ in seen_f]
           and s_f.activity == stm.Activity.IDLE and not s_f.error,
           {"after_abort": after_abort, "worker_reports": seen_f,
            "final": [s_f.activity.name, s_f.error]})
    runner_f.stop()

    result["phases"].append((round(time.time(), 3),
                             "checks=" + str(len(result["checks"]))))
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
