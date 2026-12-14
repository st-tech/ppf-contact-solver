# File: scenarios/bl_mcp_request_not_taken_up.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A request the add-on turns down is reported as refused, not as initiated.
#
# A tool's check, like a button's poll, reads the state before the events
# still queued. A lost server or connection queued there is processed ahead
# of the request, which the reducer then drops.
#
#   A. lost_in_the_queue_is_refused: with the loss queued, each tool answers
#      an error and nothing of the request reaches the backend.
#   B. accepted_without_the_loss: the same calls with nothing queued answer
#      success, so A is not refusing for some other reason.
#
# No server, no solver: the real reducer, facade and runner, with a stub
# backend.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import time, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})


try:
    from dataclasses import replace

    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    facade = imp(".core.facade")
    stm = imp(".core.state")
    events = imp(".core.events")
    protocol = imp(".core.protocol")
    groups = imp(".models.groups")
    registry = imp(".mcp.decorators").get_handler_registry()
    engine, runner = facade.engine, facade.runner
    state = groups.get_addon_data(bpy.context.scene).state

    PROJECT = "rig-not-taken-up"
    ROOT = "/tmp/_rig_not_taken_up"
    sent = []
    # What the stub answers a status poll with: the response the case staged.
    # A poll still in flight when a case is staged lands after it, and an
    # answer that differed (no data="READY") made the state read as not ready
    # to the poll of the call under test, on a slow host.
    answering = {}
    # The status polls the stub answered since the case was staged. The
    # ping thread polls on its own clock, and a poll answered READY that the
    # engine processes after the staged loss puts the server back to RUNNING
    # ahead of the request, which a tool then takes up (a Windows run did,
    # once in 596). The scenario holds the ping off and counts what got in.
    polled = []

    class _Stub:
        backend_type = "linux_native"
        server_port = 9090
        current_directory = "/tmp"

        def query(self, request, project, chunk):
            if request:
                sent.append(dict(request))
            else:
                polled.append(1)
            return ({
                "protocol_version": protocol.PROTOCOL_VERSION,
                "upload_id": "", "status": protocol.STATUS_READY, "error": "",
                "frame": 3, "initialized": True, "loaded": True,
                "other_solvers": 0, "root": ROOT,
                "data_hash": "", "param_hash": "",
                **answering,
            }, True)

        def exec_command(self, command, *a, **kw):
            sent.append({"exec": command})
            return {"exit_code": 0, "stdout": [], "stderr": []}

        def send_data(self, *a, **kw):
            sent.append({"send": True})

        def receive_data(self, *a, **kw):
            return b""

        def start_server(self, *a, **kw):
            return False

        def stop_server(self):
            return None

        def is_alive(self):
            return True

        def disconnect(self):
            pass

    def drain():
        end = time.monotonic() + 5.0
        while time.monotonic() < end and runner.commands_pending():
            time.sleep(0.02)
        time.sleep(0.05)
        facade.tick()

    def stage(response, other_solvers=0, server=stm.Server.RUNNING):
        drain()
        # The worker is serial and runs commands before polls: once a
        # command queued now has run, no poll is mid-flight, and none is
        # slotted once the slot is emptied with the ping off.
        with runner._io_lock:
            runner._poll_slot = None
        runner._submit_cmd(lambda: None)
        drain()
        engine.reset()
        sent.clear()
        runner._backend = _Stub()
        runner.project_name = PROJECT
        with engine._lock:
            engine._state = replace(
                stm.AppState(), phase=stm.Phase.ONLINE,
                server=server, solver=stm.Solver.READY,
                activity=stm.Activity.IDLE, remote_root=ROOT,
                other_solvers=other_solvers)
        answering.clear()
        answering.update(response)
        runner._response_cache.clear()
        runner._response_cache.record(response)
        polled.clear()

    ready = {"status": protocol.STATUS_READY, "data": "READY"}
    running = {"status": protocol.STATUS_BUSY, "data": "READY"}
    server_lost, connection_lost = events.ServerLost, events.ConnectionLost
    CASES = (
        ("update_remote_status", {}, ready, 0, server_lost),
        ("execute_server_command", {"server_script": "--request list"}, ready, 0, server_lost),
        ("delete_remote_data", {}, ready, 0, server_lost),
        ("build_remote_scene", {}, ready, 0, server_lost),
        ("kill_other_solvers", {}, ready, 1, server_lost),
        ("terminate_simulation", {}, running, 0, connection_lost),
        ("execute_shell_command", {"shell_command": "true"}, ready, 0, connection_lost),
        ("git_pull_remote", {}, ready, 0, connection_lost),
        ("compile_project", {}, ready, 0, connection_lost),
        ("debug_data_send", {}, ready, 0, connection_lost),
        ("stop_remote_server", {}, ready, 0, server_lost),
        ("start_remote_server", {}, ready, 0, connection_lost),
    )

    saved_name, saved_backend = runner.project_name, runner._backend
    saved_ping = runner.ping_interval_s
    runner.ping_interval_s = 1e12
    saved_field = state.project_name
    try:
        state.project_name = PROJECT
        refused, accepted, strays = {}, {}, {}
        for name, arguments, response, others, loss in CASES:
            server = (stm.Server.UNKNOWN if name == "start_remote_server"
                      else stm.Server.RUNNING)
            stage(response, others, server)
            engine.dispatch(loss())
            strays[name] = len(polled)
            answer = registry[name]["func"](dict(arguments))
            drain()
            refused[name] = {
                "status": answer.get("status"),
                "message": str(answer.get("message", ""))[:160],
                "sent": sent[:],
            }
            stage(response, others, server)
            answer = registry[name]["func"](dict(arguments))
            accepted[name] = {
                "status": answer.get("status"),
                "message": str(answer.get("message", ""))[:160],
            }
        result["checks"]["A_lost_in_the_queue_is_refused"] = {
            "ok": all(v["status"] == "error" and not v["sent"]
                      for v in refused.values()),
            "details": refused,
        }
        result["checks"]["C_no_poll_between_stage_and_call"] = {
            "ok": not any(strays.values()), "details": strays,
        }
        result["checks"]["B_accepted_without_the_loss"] = {
            "ok": all(v["status"] == "success" for v in accepted.values()),
            "details": accepted,
        }
    finally:
        drain()
        runner.ping_interval_s = saved_ping
        runner._backend = saved_backend
        runner.project_name = saved_name
        runner._response_cache.clear()
        engine.reset()
        state.project_name = saved_field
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
