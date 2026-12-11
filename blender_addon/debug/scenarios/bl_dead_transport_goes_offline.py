# File: scenarios/bl_dead_transport_goes_offline.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A status poll over a transport that is itself gone (an SSH session closed,
# a container stopped) reported only the server lost: the add-on stayed
# connected over the dead transport, polling it for ever.
#
#   A. dead_transport_is_reported: the poll's failure says the transport is
#      gone, whatever the server was known to be.
#   B. dead_transport_goes_offline: the reducer takes the connection down,
#      as a ConnectionLost does, with the reason shown.
#   C. live_transport_keeps_the_connection: a request with no answer over a
#      live transport is not reported as the transport gone, and the add-on
#      stays connected.
#   D. waiting_start_is_turned_down: that poll's loss, met while a Run waits
#      for its start's answer, turns the start down: the request never
#      reached the server, and the scene's fetched frames and animation are
#      kept (taken up, they were cleared for a run that never began).
#
# No server, no solver.

from __future__ import annotations

from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import traceback
from dataclasses import replace
result.setdefault("errors", [])
result.setdefault("checks", {})


def check(name, ok, details):
    result["checks"][name] = {"ok": bool(ok), "details": details}


try:
    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    facade = imp(".core.facade")
    stm = imp(".core.state")
    tr = imp(".core.transitions")
    effects = imp(".core.effects")
    runner = facade.runner

    class _Transport:
        backend_type = "ssh"

        def __init__(self, alive):
            self.alive = alive

        def query(self, request, project, chunk):
            return {}, False

        def is_alive(self):
            return self.alive

    online = replace(stm.AppState(), phase=stm.Phase.ONLINE,
                     server=stm.Server.UNKNOWN)
    saved = runner._backend, runner._project_name, runner._report
    try:
        reported = []
        runner._report = lambda event, *a, **k: reported.append(event)
        runner._project_name = "rig-dead-transport"
        runner._backend = _Transport(alive=False)
        runner._do_query({})
        dead = reported[-1] if reported else None
        check("A_dead_transport_is_reported",
              type(dead).__name__ == "ServerLost" and dead.transport_dead,
              {"reported": [repr(e) for e in reported]})
        after, fx = tr.transition(online, dead)
        check("B_dead_transport_goes_offline",
              after.phase == stm.Phase.OFFLINE and "closed" in after.error
              and any(isinstance(f, effects.DoDisconnect) for f in fx),
              {"phase": after.phase.name, "error": after.error,
               "effects": [type(f).__name__ for f in fx]})

        starting = replace(online, server=stm.Server.RUNNING,
                           solver=stm.Solver.STARTING, starting_poll_guard=1,
                           run_clears_record=True, remote_root="/rig")
        down, fx = tr.transition(starting, dead)
        check("D_waiting_start_is_turned_down",
              down.phase == stm.Phase.OFFLINE
              and not any(isinstance(f, effects.DoRunTakenUp) for f in fx),
              {"phase": down.phase.name, "effects": [type(f).__name__ for f in fx]})

        reported.clear()
        runner._backend = _Transport(alive=True)
        runner._do_query({"request": "build"})
        lost = reported[-1] if reported else None
        kept, _ = tr.transition(online, lost) if lost else (online, [])
        check("C_live_transport_keeps_the_connection",
              lost is not None and not getattr(lost, "transport_dead", False)
              and kept.phase == stm.Phase.ONLINE,
              {"reported": [repr(e) for e in reported], "phase": kept.phase.name})
    finally:
        runner._backend, runner._project_name, runner._report = saved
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
