# File: scenarios/bl_project_switch_drops_stale_poll.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A status poll still in flight for the project the connection leaves reports
# nothing once the connection works on another project.
#
# Background: switching projects on an open connection (a renamed project)
# clears the project's folder from the state, so nothing is uploaded into the
# old project's folder before the new project's first answer. A poll the
# worker had already sent for the old project answered after the switch, and
# its answer put the old project's folder, and its status, back: until the
# next poll, Transfer was offered and sent the new project's data into the
# old project's folder, and the cached response named the old project.
#
#   A. stale_poll_dropped_after_switch: a poll for project "old" is held on
#      the wire while the connection switches to "new", then answers with
#      the old folder. The state keeps no folder and the cached response
#      holds nothing of the old project; the new project's own poll then
#      gives the new folder.
#   B. poll_in_switch_window_names_new_project: a poll queued while the
#      switch drops the old project's data (as the ping thread may) goes out
#      under the new project's name, and its answer gives the new folder.
#      The name used to move after the generation, so such a poll ran under
#      the old name, passed the generation check, and put the old folder back.
#
# No server, no solver: the real reducer, facade and runner, with a stub
# backend.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import threading, time, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})


try:
    from dataclasses import replace

    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    facade = imp(".core.facade")
    stm = imp(".core.state")
    protocol = imp(".core.protocol")
    engine, runner, com = facade.engine, facade.runner, facade.communicator

    roots = {"rig-switch-old": "/tmp/_rig_switch_old",
             "rig-switch-new": "/tmp/_rig_switch_new"}
    gates = {name: threading.Event() for name in roots}
    asked = []
    first_query = threading.Event()

    class _Held:
        backend_type = "linux_native"
        server_port = 9090

        @property
        def current_directory(self):
            return "/tmp"

        def query(self, request, project, chunk):
            asked.append(project)
            first_query.set()
            gates[project].wait(5.0)
            return ({
                "protocol_version": protocol.PROTOCOL_VERSION,
                "upload_id": "u-" + project, "status": "READY", "error": "",
                "frame": 0, "initialized": False, "loaded": False,
                "other_solvers": 0, "root": roots[project],
                "data_hash": "", "param_hash": "",
            }, True)

        def is_alive(self):
            return True

        def disconnect(self):
            pass

    def settle(cond, limit=3.0):
        end = time.monotonic() + limit
        while time.monotonic() < end:
            facade.tick()
            if cond():
                return True
            time.sleep(0.02)
        facade.tick()
        return cond()

    saved_name, saved_backend = runner.project_name, runner._backend
    try:
        with engine._lock:
            engine._state = replace(
                stm.AppState(), phase=stm.Phase.ONLINE, server=stm.Server.RUNNING,
                solver=stm.Solver.READY, remote_root=roots["rig-switch-old"])
        runner.project_name = "rig-switch-old"
        runner._backend = _Held()
        runner._submit_poll(runner._do_query, {}, 0)
        sent = first_query.wait(3.0)
        refused = com.switch_project("rig-switch-new")
        gates["rig-switch-old"].set()
        time.sleep(0.3)
        facade.tick()
        root_after_stale = engine.state.remote_root
        cached_after_stale = runner._response_cache.last_response.get("root", "")
        gates["rig-switch-new"].set()
        settled = settle(lambda: engine.state.remote_root == roots["rig-switch-new"])
        result["checks"]["A_stale_poll_dropped_after_switch"] = {
            "ok": bool(sent and not refused and root_after_stale == ""
                       and cached_after_stale == "" and settled
                       and asked[:2] == ["rig-switch-old", "rig-switch-new"]),
            "details": {"sent": sent, "refused": refused,
                        "root_after_stale": root_after_stale,
                        "cached_after_stale": cached_after_stale,
                        "settled": settled, "root": engine.state.remote_root,
                        "asked": asked},
        }

        # B: a poll queued in the window between the generation moving and
        # the switch returning.
        for gate in gates.values():
            gate.set()
        with engine._lock:
            engine._state = replace(
                stm.AppState(), phase=stm.Phase.ONLINE, server=stm.Server.RUNNING,
                solver=stm.Solver.READY, remote_root=roots["rig-switch-old"])
        settle(lambda: not runner.commands_pending(), 1.0)
        runner.project_name = "rig-switch-old"
        forget = runner._forget_project_data
        window = {}

        def forget_with_a_poll():
            window["name"] = runner._project_name
            before = len(asked)
            runner._submit_poll(runner._do_query, {}, 0)
            end = time.monotonic() + 3.0
            while len(asked) == before and time.monotonic() < end:
                time.sleep(0.01)
            window["asked"] = asked[before:]
            forget()

        runner._forget_project_data = forget_with_a_poll
        try:
            refused_b = com.switch_project("rig-switch-new")
        finally:
            del runner._forget_project_data
        settle(lambda: False, 0.5)
        result["checks"]["B_poll_in_switch_window_names_new_project"] = {
            "ok": bool(not refused_b and window.get("asked") == ["rig-switch-new"]
                       and engine.state.remote_root != roots["rig-switch-old"]),
            "details": {"refused": refused_b, "window": window,
                        "root": engine.state.remote_root},
        }
    finally:
        for gate in gates.values():
            gate.set()
        time.sleep(0.2)
        runner._backend = saved_backend
        runner.project_name = saved_name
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
