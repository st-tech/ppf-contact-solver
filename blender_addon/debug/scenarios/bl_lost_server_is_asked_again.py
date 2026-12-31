# File: scenarios/bl_lost_server_is_asked_again.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# After one request that could not reach the server, the add-on is connected,
# idle and knows of no server. The timer returned early in that state, so it
# never asked again and the panel waited for good.
#
#   A. timer_asks_an_unheard_server: the persistent timer itself polls, and
#      the answer brings the server back.
#   B. local_error_ends_nothing: an error set by the add-on (a mesh repair
#      clearing it) leaves a transfer under way.
#   C. error_only_answer_settles_the_start: a Run answered by an error alone
#      is no longer waited for, and the fetched record stays.
#   D. unsent_start_keeps_the_record: a Run that opened no connection.
#   E. error_only_answer_settles_the_build: a Build answered by an error
#      alone is no longer waited for, and the error shows.
#   F. lost_server_drops_its_run: a server that dies mid-run leaves no answer
#      naming a run, so nothing goes on showing it or refusing the local
#      animation's buttons for it.
#
# No server, no solver: the real reducer, facade, runner and timer with a stub
# backend.

from __future__ import annotations

from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import time, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})


def check(name, ok, details):
    result["checks"][name] = {"ok": bool(ok), "details": details}


try:
    import bpy
    from dataclasses import replace

    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    facade = imp(".core.facade")
    stm = imp(".core.state")
    events = imp(".core.events")
    protocol = imp(".core.protocol")
    backends = imp(".core.backends")
    groups = imp(".models.groups")
    engine, runner, com = facade.engine, facade.runner, facade.communicator
    scene_state = groups.get_addon_data(bpy.context.scene).state
    queries = []

    def answer(status, error=""):
        return {"protocol_version": protocol.PROTOCOL_VERSION, "upload_id": "u1" if status else "",
                "status": status, "error": error, "frame": 4, "root": "/tmp/_rig_unheard"}

    class _Stub:
        backend_type = "linux_native"
        server_port = 9090
        mode = "up"

        @property
        def current_directory(self):
            return "/tmp"

        def query(self, request, project, chunk):
            queries.append(dict(request))
            if self.mode == "running":
                return (answer(protocol.STATUS_BUSY), True)
            if self.mode == "gone":
                backends._last_query_unreachable = True
                return ({}, False)
            if self.mode == "unreadable_all" or (
                    request.get("request") == "start" and self.mode == "unreadable"):
                return (answer("", "The session cannot be examined."), True)
            if request.get("request") == "start" and self.mode == "refused_connection":
                backends._last_query_unreachable = True
                return ({}, False)
            return (answer(protocol.STATUS_RESUMABLE), True)

        def is_alive(self):
            return True

        def disconnect(self):
            pass

    def settle(timeout=3.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and runner.commands_pending():
            time.sleep(0.02)
        time.sleep(0.05)
        facade.tick()

    def stage(**kw):
        engine.reset()
        with engine._lock:
            engine._state = replace(stm.AppState(), phase=stm.Phase.ONLINE, **kw)

    def resumable():
        stage(server=stm.Server.RUNNING, solver=stm.Solver.RESUMABLE,
              remote_root="/tmp/_rig_unheard", frame=4, server_upload_id="u1",
              known_upload_id="u1")
        scene_state.clear_fetched_frames()
        for n in (1, 2, 3):
            scene_state.add_fetched_frame(n)

    saved_name, saved_backend = runner.project_name, runner._backend
    stub = _Stub()
    try:
        runner.project_name = "rig-unheard"
        runner._backend = stub

        stage(server=stm.Server.UNKNOWN)
        facade._last_watch[0] = 0.0
        facade._persistent_tick()
        settle()
        check("A_timer_asks_an_unheard_server",
              queries and engine.state.server == stm.Server.RUNNING,
              {"queries": len(queries), "server": engine.state.server.name})

        stage(server=stm.Server.RUNNING, activity=stm.Activity.SENDING, pending_build=True)
        com.set_error("")
        facade.tick()
        check("B_local_error_ends_nothing",
              engine.state.activity == stm.Activity.SENDING and engine.state.pending_build,
              {"activity": engine.state.activity.name})

        for name, mode in (("C_error_only_answer_settles_the_start", "unreadable"),
                           ("D_unsent_start_keeps_the_record", "refused_connection")):
            resumable()
            stub.mode = mode
            calls = []
            com.run(bpy.context, on_taken_up=lambda: calls.append(1))
            settle()
            s = engine.state
            recorded = sorted(scene_state.convert_fetched_frames_to_list())
            check(name,
                  s.solver != stm.Solver.STARTING and s.starting_poll_guard == 0
                  and recorded == [1, 2, 3] and calls == [],
                  {"solver": s.solver.name, "guard": s.starting_poll_guard,
                   "recorded": recorded, "hook": len(calls)})
        stage(server=stm.Server.RUNNING, solver=stm.Solver.NO_BUILD,
              remote_root="/tmp/_rig_unheard", server_upload_id="u1",
              known_upload_id="u1")
        # Every request is answered so, polls included: no later answer ends
        # the build in the request's place.
        stub.mode = "unreadable_all"
        before = len(queries)
        com.build()
        asked = engine.state.solver == stm.Solver.BUILDING or engine.state.activity != stm.Activity.IDLE
        settle()
        s = engine.state
        check("E_error_only_answer_settles_the_build",
              any(q.get("request") == "build" for q in queries[before:]) and asked
              and s.activity == stm.Activity.IDLE
              and "cannot be examined" in (s.error or ""),
              {"asked": asked, "solver": s.solver.name, "activity": s.activity.name,
               "error": s.error, "queries": queries[before:]})

        derived = imp(".core.derived")
        solver_ui = imp(".ui.solver")
        stage(server=stm.Server.RUNNING, solver=stm.Solver.NO_BUILD,
              remote_root="/tmp/_rig_unheard")
        stub.mode = "running"
        com.query()
        settle()
        ran = (derived.is_sim_running_from_response(com.info.response)
               and bool(solver_ui.solver_writes_refusal()))
        stub.mode = "gone"
        com.query()
        settle()
        response = com.info.response
        refusal = solver_ui.solver_writes_refusal()
        check("F_lost_server_drops_its_run",
              ran and engine.state.server == stm.Server.UNKNOWN
              and not derived.is_server_busy_from_response(response)
              and refusal == "",
              {"ran": ran, "server": engine.state.server.name,
               "status": response.get("status"), "refusal": refusal})
    finally:
        time.sleep(0.1)
        engine.reset()
        settle()
        runner._backend = saved_backend
        runner.project_name = saved_name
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
