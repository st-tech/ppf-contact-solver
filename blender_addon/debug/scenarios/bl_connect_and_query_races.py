# File: scenarios/bl_connect_and_query_races.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A connection attempt cut off by an add-on disable, user requests taken in a
# state that cannot answer them, and a Terminate that met a build.
#
#   A. disable_mid_connect_ends_the_attempt: stop() then restart() (what an
#      add-on disable and enable run) while a connect is still handshaking.
#      The stop took the attempt's ticket, so it never reported, and the
#      add-on showed Connecting... until Cancel.
#   B. disable_mid_probe_closes_the_backend: the same while the attempt had
#      already adopted its backend and was probing the solver host. The
#      backend is closed, and the add-on is offline with none.
#   C. status_query_after_connection_loss: Update Status clicked with a lost
#      connection's report queued ahead of it. The tick took the loss, then
#      the query, and the add-on sat offline in EXECUTING for good. The
#      click now reports that it was turned down.
#   D. status_query_after_server_loss: the same with a lost server's report
#      queued ahead. A status poll of a server not known to run reports
#      nothing when it fails, so EXECUTING never ended.
#   E. terminate_cancels_build: a Terminate that meets a build being waited
#      on cancels it, as Abort does. It sent only the terminate, which leaves
#      a build alone, and showed Aborting... until the build finished.
#   F. lost_connection_is_closed: a lost connection is torn down like a
#      disconnect. Its dead backend stayed published while offline, and a job
#      queued for it before the loss was processed reported a second loss
#      into the next connection attempt: that attempt was reset to offline,
#      and the backend it then adopted stayed published with the add-on
#      offline.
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


class _StandIn:
    backend_type = "linux_native"
    server_port = 9090

    def __init__(self):
        self.closed = False

    @property
    def current_directory(self):
        return "/tmp/_rig_connect_races"

    def exec_command(self, command, shell=False, cwd=None, timeout=None):
        return {"exit_code": 0, "stdout": [], "stderr": []}

    def query(self, request, project, chunk):
        return ({}, True)

    def is_alive(self):
        return True

    def disconnect(self):
        self.closed = True


try:
    from dataclasses import replace

    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    facade = imp(".core.facade")
    stm = imp(".core.state")
    events = imp(".core.events")
    runner_mod = imp(".core.effect_runner")
    engine_mod = imp(".core.engine")
    engine, runner, com = facade.engine, facade.runner, facade.communicator
    online = dict(phase=stm.Phase.ONLINE, server=stm.Server.RUNNING,
                  remote_root="/tmp/_rig_connect_races")

    def set_state(**kw):
        with engine._lock:
            engine._state = replace(stm.AppState(), **kw)

    def check(name, ok, details):
        result["checks"][name] = {"ok": bool(ok), "details": details}

    def settle(eng, rnr, cond, limit=3.0):
        end = time.monotonic() + limit
        while time.monotonic() < end:
            eng.tick(rnr)
            if cond():
                return True
            time.sleep(0.02)
        eng.tick(rnr)
        return cond()

    # A and B use an engine and runner of their own.
    opened = []
    hold, probe_gate = threading.Event(), threading.Event()

    def fake_create_backend(backend_type, config):
        if config.get("hold"):
            hold.wait(5.0)
        backend = _StandIn()
        opened.append(backend)
        return backend

    class _Dead(_StandIn):
        backend_type = "ssh"

        def __init__(self, gate=None):
            super().__init__()
            self.gate = gate

        def upload_atomic(self, *args, **kwargs):
            if self.gate is not None:
                self.gate.wait(5.0)
            raise OSError("rig: transport closed")

        def is_alive(self):
            return False

    def make():
        eng = engine_mod.Engine()
        rnr = runner_mod.EffectRunner(eng)
        rnr.project_name = "rig-connect-races"
        rnr._probe_solver_host_gpus = lambda backend, generation=None: probe_gate.wait(5.0)
        rnr._probe_solver_host_builds = lambda backend, generation=None: None
        rnr._do_validate_path = lambda: None
        return eng, rnr

    saved_create = runner_mod.create_backend
    runner_mod.create_backend = fake_create_backend
    try:
        # A.
        eng, rnr = make()
        probe_gate.set()
        eng.dispatch(events.ConnectRequested(backend_type="linux_native",
                                             config={"hold": True}))
        eng.tick(rnr)
        rnr.stop()
        rnr.restart()
        hold.set()
        ended = settle(eng, rnr, lambda: eng.state.phase != stm.Phase.CONNECTING)
        check("A_disable_mid_connect_ends_the_attempt",
              ended and eng.state.phase == stm.Phase.OFFLINE
              and rnr.backend is None and all(b.closed for b in opened),
              {"phase": eng.state.phase.name, "error": eng.state.error,
               "backend": rnr.backend is not None,
               "closed": [b.closed for b in opened]})
        rnr.stop()

        # B.
        opened.clear()
        probe_gate.clear()
        eng, rnr = make()
        eng.dispatch(events.ConnectRequested(backend_type="linux_native", config={}))
        eng.tick(rnr)
        adopted = settle(eng, rnr, lambda: rnr.backend is not None)
        rnr.stop()
        rnr.restart()
        probe_gate.set()
        settle(eng, rnr, lambda: all(b.closed for b in opened))
        check("B_disable_mid_probe_closes_the_backend",
              adopted and eng.state.phase == stm.Phase.OFFLINE
              and rnr.backend is None and opened and all(b.closed for b in opened),
              {"adopted": adopted, "phase": eng.state.phase.name,
               "backend": rnr.backend is not None,
               "closed": [b.closed for b in opened]})
        rnr.stop()

        # F.
        opened.clear()
        hold.clear()
        probe_gate.set()
        eng, rnr = make()
        job_gate = threading.Event()
        dead = _Dead(job_gate)
        with eng._lock:
            eng._state = replace(stm.AppState(), **online)
        rnr._backend = dead
        upload = lambda: rnr._do_upload_atomic("/r", b"d", b"", "", "")
        rnr._submit_cmd(upload)
        job_gate.set()
        reported = settle(eng, rnr, lambda: eng.state.phase == stm.Phase.OFFLINE)
        dead_closed = dead.closed and rnr.backend is None
        job_gate.clear()
        with eng._lock:
            eng._state = replace(stm.AppState(), **online)
        rnr._backend = dead
        rnr._submit_cmd(upload)
        eng.dispatch(events.ConnectionLost(cause="rig: transport closed"))
        time.sleep(0.2)
        eng.tick(rnr)
        eng.dispatch(events.ConnectRequested(backend_type="linux_native",
                                             config={"hold": True}))
        eng.tick(rnr)
        job_gate.set()
        time.sleep(0.3)
        eng.tick(rnr)
        hold.set()
        settle(eng, rnr, lambda: eng.state.phase == stm.Phase.ONLINE)
        check("F_lost_connection_is_closed",
              reported and dead_closed and eng.state.phase == stm.Phase.ONLINE
              and rnr.backend is not None and rnr.backend is not dead,
              {"first_loss_offline": reported, "dead_closed": dead_closed,
               "phase": eng.state.phase.name,
               "backend": type(rnr.backend).__name__})
        rnr.stop()
    finally:
        runner_mod.create_backend = saved_create
        hold.set()
        probe_gate.set()

    # C.
    set_state(**online)
    engine.dispatch(events.ConnectionLost(cause="rig: transport closed"))
    offered = bool(imp(".ui.solver_control_ops").SOLVER_OT_UpdateStatus.poll(bpy.context))
    def update_status():
        try:
            bpy.ops.solver.update_status()
        except RuntimeError as exc:
            return str(exc)
        return ""

    turned_down = update_status()
    time.sleep(0.5)
    facade.tick()
    check("C_status_query_after_connection_loss",
          offered and turned_down and engine.state.activity == stm.Activity.IDLE,
          {"offered": offered, "turned_down": turned_down,
           "phase": engine.state.phase.name,
           "activity": engine.state.activity.name})
    engine.reset()

    # D.
    set_state(**online)
    engine.dispatch(events.ServerLost())
    turned_down = update_status()
    time.sleep(0.5)
    facade.tick()
    check("D_status_query_after_server_loss",
          turned_down and engine.state.activity == stm.Activity.IDLE,
          {"server": engine.state.server.name, "turned_down": turned_down,
           "activity": engine.state.activity.name})
    engine.reset()

    # E.
    sent = []
    submit = runner._submit_cmd
    runner._submit_cmd = lambda fn, *args: sent.append(
        (args[0] or {}).get("request", "") if args else fn.__name__)
    try:
        set_state(activity=stm.Activity.BUILDING, solver=stm.Solver.BUILDING, **online)
        com.terminate()
    finally:
        runner._submit_cmd = submit
    check("E_terminate_cancels_build",
          sent == ["cancel_build", "_do_terminate"]
          and engine.state.activity == stm.Activity.ABORTING,
          {"sent": sent, "activity": engine.state.activity.name})
    runner._interrupt.clear()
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
