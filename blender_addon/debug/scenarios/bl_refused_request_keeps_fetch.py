# File: scenarios/bl_refused_request_keeps_fetch.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A request the add-on refuses changes nothing, and in particular does not
# fail a Fetch All in flight.
#
# Background: ``facade.fetch``, ``facade.run`` and ``facade.resume`` handed the
# runner a new list of fetched frames before dispatching their request, even
# when the add-on then refused it because it was busy. A Fetch All in flight
# checks that list before and during its download, so a Run (the last stage
# of a Run whose staging began before the fetch), a second Fetch or a Resume
# made while it ran failed it with "context reset". The list is now handed
# over by the request's own transition, which a refused request does not
# make.
#
#   A. refused_run_keeps_fetch: Run while Fetch All waits on its frames.
#   B. refused_fetch_keeps_fetch: Fetch All again while one waits.
#   C. refused_resume_keeps_fetch: Resume while Fetch All waits.
#
# Each runs the real reducer, the runner's execute and its fetch jobs (by
# hand, in queue order) against a backend that hands back small frames, and
# the request through the real facade with the scene's context. The fetch
# must download, apply and end without an error. No server, no solve.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    from dataclasses import replace
    import numpy
    tr = __import__(pkg + ".core.transitions", fromlist=["transition"])
    events = __import__(pkg + ".core.events", fromlist=["AllFramesApplied"])
    stm = __import__(pkg + ".core.state", fromlist=["Activity", "Solver"])
    runner_mod = __import__(pkg + ".core.effect_runner", fromlist=["EffectRunner"])
    facade = __import__(pkg + ".core.facade", fromlist=["CommunicatorFacade"])

    class _Sink:
        # Stands in for the engine: it records what is dispatched and
        # carries the state the facade and runner read.
        def __init__(self):
            self.events = []
            self.state = facade.engine.state

        def dispatch(self, event):
            self.events.append(event)

        def has_pending(self):
            return False

    class _Backend:
        backend_type = "local"

        def receive_data(self, path, project, chunk_size=None,
                         progress_cb=None, interrupt_cb=None):
            if path.endswith("fluid_sim.toml"):  # the scene has no Fluid Simulator
                raise Exception("Server error: File not found")
            return numpy.zeros(9, numpy.float32).tobytes()

    def scenario(request):
        sink = _Sink()
        runner = runner_mod.EffectRunner(sink)
        jobs = []
        runner._submit_cmd = lambda fn, *args: jobs.append((fn, args))
        runner._backend = _Backend()
        runner._project_name = "rig-refused"
        runner._count_remote_frames = lambda root: 2
        runner._ensure_anim_map = lambda root: None
        requests = _Sink()
        com = facade.CommunicatorFacade(requests, runner)
        state = replace(facade.engine.state, activity=stm.Activity.IDLE,
                        solver=stm.Solver.RESUMABLE, frame=2, error="",
                        server=stm.Server.RUNNING, phase=stm.Phase.ONLINE,
                        remote_root="/tmp/_rig_refused")
        sink.state = requests.state = state

        def step(s, event):
            s, effects = tr.transition(s, event)
            for e in effects:
                runner.execute(e)
            return s

        def drain(s, seen):
            while jobs:
                fn, args = jobs.pop(0)
                fn(*args)
                while sink.events:
                    ev = sink.events.pop(0)
                    if type(ev).__name__ == "ProgressUpdated":
                        continue
                    s = step(s, ev)
                    seen.append((type(ev).__name__, s.activity.name, s.error))
            return s

        seen = []
        com.fetch(bpy.context)
        state = step(state, requests.events.pop())
        # The map job runs, and its report queues the frame download.
        fn, args = jobs.pop(0)
        fn(*args)
        for ev in sink.events:
            state = step(state, ev)
            seen.append((type(ev).__name__, state.activity.name, state.error))
        sink.events.clear()
        before = state
        request(com)
        for ev in requests.events:
            state = step(state, ev)
        refused = state == before
        state = drain(state, seen)
        applied = 0
        while runner.has_pending_animation_frames():
            runner.take_one_animation_frame()
            applied += 1
        if state.activity == stm.Activity.APPLYING:
            state = step(state, events.AllFramesApplied())
        runner.stop()
        ok = (refused and applied == 2 and "APPLYING" in [a for _, a, _ in seen]
              and state.activity == stm.Activity.IDLE and not state.error)
        return ok, {"refused": refused, "reports": seen, "applied": applied,
                    "final": [state.activity.name, state.error]}

    for name, request in (
        ("A_refused_run_keeps_fetch", lambda com: com.run(bpy.context)),
        ("B_refused_fetch_keeps_fetch", lambda com: com.fetch(bpy.context)),
        ("C_refused_resume_keeps_fetch", lambda com: com.resume(bpy.context)),
    ):
        ok, details = scenario(request)
        result["checks"][name] = {"ok": ok, "details": details}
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
