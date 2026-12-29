# File: bl_mcp_server_killed_mid_job.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What an MCP client is told when the server process dies under a running
# solve, an upload and a fetch, and that nothing stays stuck.
#
# The solver of a run outlives its server, and the add-on keeps the connection:
# what it knows then is that the server does not answer ("Waiting for Server
# Start..."). The tools that send a request to the server were refused with
# "operator conditions not met" and the status line, which does not say the
# server is gone, and terminate_simulation was ACCEPTED: it answered success
# for a request that went nowhere, and cleared the fetched animation.
#
#   A. killed_under_a_run: the server is killed while a run is going. The
#      add-on settles (nothing busy), get_remote_status says the server is not
#      running, every tool that needs the server refuses and names
#      start_remote_server, terminate_simulation refuses without clearing the
#      fetched frames, and the reads that need no server still answer.
#   B. killed_under_an_upload: the same with a Transfer in flight; the upload
#      ends and Transfer is refused with the same reason.
#   C. killed_under_a_fetch: a Fetch All with the server killed under it ends,
#      and get_fetch_status says it failed. The server is frozen first, so the
#      fetch cannot finish before the kill.
#   D. restart_is_accepted: stop_remote_server with no server running and
#      start_remote_server with one running are refused with that reason (not
#      with "operator conditions not met"); start_remote_server brings the
#      server back and the refusals no longer name a stopped server.

from __future__ import annotations

import os
import sys

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True
BACKENDS = ("real",)
KNOBS = {"PPF_STEP_DELAY_MS": "300"}


_DRIVER_BODY = r"""
import json
import os
import time
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
DATA_ROOT = "<<DATA_ROOT>>"
BUILD_PYTHON = "<<BUILD_PYTHON>>"
FRAMES = 30

try:
    dh = DriverHelpers(pkg, result)
    decorators = __import__(pkg + ".mcp.decorators", fromlist=["get_handler_registry"])
    registry = decorators.get_handler_registry()
    server_kill = __import__(pkg + ".core.server_kill", fromlist=["kill_local_server"])
    com = dh.com

    def tool(name, arguments=None):
        try:
            return registry[name]["func"](arguments or {})
        except Exception as exc:
            return {"status": "error", "message": type(exc).__name__ + ": " + str(exc)}

    def ok(a):
        return a.get("status") == "success"

    def pump(seconds):
        end = time.time() + seconds
        while time.time() < end:
            dh.facade.engine.dispatch(dh.events.PollTick())
            dh.facade.tick()
            try:
                dh.client.apply_animation()
            except Exception:
                pass
            time.sleep(0.05)

    def wait(pred, timeout):
        end = time.time() + timeout
        while time.time() < end:
            dh.facade.engine.dispatch(dh.events.PollTick())
            dh.facade.tick()
            if pred():
                return True
            time.sleep(0.05)
        return False

    def state():
        return dh.facade.engine.state

    def freeze(pids):
        # Stop the processes without ending them (SIGSTOP; on Windows
        # NtSuspendProcess): their sockets stay open and nothing is answered.
        if os.name == "nt":
            import ctypes
            kernel = ctypes.windll.kernel32
            kernel.OpenProcess.restype = ctypes.c_void_p
            for pid in pids:
                handle = kernel.OpenProcess(0x0800, False, pid)
                ctypes.windll.ntdll.NtSuspendProcess(ctypes.c_void_p(handle))
                kernel.CloseHandle(ctypes.c_void_p(handle))
        else:
            import signal
            for pid in pids:
                os.kill(pid, signal.SIGSTOP)

    NEEDS_SERVER = ("run_simulation", "resume_simulation", "fetch_animation",
                    "transfer_data", "update_params", "delete_remote_data",
                    "terminate_simulation")

    def refusals():
        answers = {name: tool(name) for name in NEEDS_SERVER}
        named = all(a.get("status") == "error"
                    and "start_remote_server" in a.get("message", "")
                    for a in answers.values())
        return named, {k: v.get("message", v.get("status")) for k, v in answers.items()}

    def reads_answer():
        names = ("get_remote_status", "get_fetch_status", "list_checkpoint_frames",
                 "get_connection_info", "list_statistics_objects")
        answers = {n: tool(n).get("status") for n in names}
        # list_statistics_objects refuses with no statistics on disk; the rest
        # have no such state.
        answers.pop("list_statistics_objects")
        return all(v == "success" for v in answers.values()), answers

    def fetched():
        return tool("get_fetch_status").get("fetched_count")

    dh.reset_scene_to_pinned_plane(name="RunMesh")
    dh.save_blend(PROBE_DIR, "killed.blend")
    root = dh.configure_state(project_name="killed_mid_job", frame_count=FRAMES)
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add("RunMesh")
    cloth.create_pin("RunMesh", "AllPin")
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT,
               project_name=root.state.project_name)
    dh.settle_idle(timeout=20.0)

    # ----- A: killed under a running solve
    tool("transfer_data")
    built = wait(lambda: not com.busy() and state().solver.name == "READY", 120.0)
    dh.settle_idle(timeout=20.0)
    started = tool("run_simulation")
    t_run = time.time()
    going = wait(lambda: com.response.get("status") == "BUSY" and state().frame > 2, 60.0)
    going_s = time.time() - t_run
    at_frame, at_status = state().frame, com.response.get("status")
    # On a loaded machine a second can pass with no frame fetched yet.
    wait(lambda: dh.client.apply_animation() or fetched(), 60.0)
    frames_before = fetched()
    report = server_kill.kill_local_server(SERVER_PORT)
    settled = wait(lambda: not com.is_server_running() and not com.busy(), 30.0)
    pump(2.0)
    remote = tool("get_remote_status")
    named, answers = refusals()
    reads, read_answers = reads_answer()
    dh.record(
        "A_killed_under_a_run",
        ok(started) and built and going and bool(report.killed) and settled
        and remote.get("server_running") is False and named and reads
        and fetched() >= frames_before and frames_before,
        {"started": started, "built": built, "going": going, "going_s": going_s,
         "frame": at_frame, "status": at_status,
         "killed": list(report.killed), "settled": settled,
         "kill_error": report.error, "survivors": list(report.survivors),
         "server_running": remote.get("server_running"), "refusals": answers,
         "reads": read_answers, "fetched_before": frames_before,
         "fetched_after": fetched()},
    )

    # ----- D: the server is started again, on the data it held
    os.environ["PPF_CTS_DATA_ROOT"] = DATA_ROOT
    os.environ["PPF_CTS_BUILD_PYTHON"] = BUILD_PYTHON
    for name in ("PPF_LINUX_NATIVE_NO_SPAWN", "PPF_MAC_NATIVE_NO_SPAWN",
                 "PPF_WIN_NATIVE_NO_SPAWN"):
        os.environ.pop(name, None)

    def restart():
        answer = tool("start_remote_server")
        up = wait(lambda: com.is_server_running() and not com.busy()
                  and com.response.get("status") not in (None, ""), 60.0)
        pump(1.0)
        return answer, up

    def ended():
        gone = wait(lambda: com.response.get("status") not in ("BUSY", "SAVE_AND_QUIT")
                    and not com.busy() and state().solver.name != "RUNNING", 60.0)
        dh.settle_idle(timeout=20.0)
        return gone

    stop_while_down_answer = tool("stop_remote_server")
    restarted, back = restart()
    start_again = tool("start_remote_server")
    terminate = tool("terminate_simulation")
    dh.record(
        "D_restart_is_accepted",
        ok(restarted) and back
        and "server is not running" not in terminate.get("message", "")
        and stop_while_down_answer.get("status") == "error"
        and "no server is running" in stop_while_down_answer.get("message", "")
        and start_again.get("status") == "error"
        and "already running" in start_again.get("message", ""),
        {"stop_while_down": stop_while_down_answer.get("message"),
         "start_while_up": start_again.get("message"), "restart": restarted, "back": back, "terminate": terminate.get("message"),
         "solver": state().solver.name},
    )

    # ----- C: killed under a fetch
    # The abort terminate_simulation started is still in flight on a slow box,
    # and a Run pressed then is refused.
    dh.settle_idle(timeout=60.0)
    again = tool("run_simulation")
    began = wait(lambda: com.response.get("status") == "BUSY", 60.0)
    ran = began and wait(lambda: com.response.get("status") != "BUSY"
                         and not com.busy(), 120.0)
    pump(1.0)
    dh.settle_idle(timeout=20.0)
    dh.force_frame_query(expected_frames=FRAMES - 1)
    dh.wait_not_busy(timeout=30.0)
    solver_ui = __import__(pkg + ".ui.solver", fromlist=["SOLVER_OT_FetchData"])
    solver_ui.prepare_animation_targets(bpy.context)

    class Fetch:
        _fetch_id = 0

        # Stands in for the modal operator, whose timer the rig's main thread
        # does not let tick: its own execute, is_complete and on_complete run.
        def setup_modal(self, context):
            pass

        def report(self, kind, message):
            pass

    fetch_class = solver_ui.SOLVER_OT_FetchData
    root.state.clear_fetched_frames()
    dh.facade.runner.clear_fetched_frames()
    op = Fetch()
    # The server is frozen before Fetch All starts, so the fetch is still
    # waiting for its answer whenever the kill comes: a fast fetch used to
    # finish first and end as a success.
    held = server_kill.find_local_listener_pids(SERVER_PORT)
    freeze(held)
    pressed = fetch_class.execute(op, bpy.context)
    busy = wait(lambda: com.busy(), 5.0)
    still_going = busy and not fetch_class.is_complete(op)
    pump(1.0)
    still_going = still_going and com.busy() and not fetch_class.is_complete(op)
    t0 = time.time()
    report = server_kill.kill_local_server(SERVER_PORT)
    kill_s = time.time() - t0

    def fetch_ended():
        dh.client.apply_animation()
        return fetch_class.is_complete(op)

    ended = wait(fetch_ended, 60.0)
    # A press the add-on did not take up set nothing on_complete reads; the
    # record below says what it answered.
    if ended and pressed == {"RUNNING_MODAL"}:
        fetch_class.on_complete(op, bpy.context)
    settled = wait(lambda: not com.is_server_running() and not com.busy(), 30.0)
    pump(1.0)
    status = tool("get_fetch_status")
    last = status.get("last_fetch") or {}
    dh.record(
        "C_killed_under_a_fetch",
        ok(again) and ran and pressed == {"RUNNING_MODAL"} and bool(held)
        and still_going and bool(report.killed)
        and ended and settled and last.get("level") == "ERROR",
        {"run": again.get("message"), "ran": ran, "held": held, "still_going": still_going, "resp": com.response.get("status"),
         "pressed": list(pressed), "busy_before_kill": busy,
         "killed": list(report.killed), "ended": ended, "settled": settled,
         "kill_error": report.error, "survivors": list(report.survivors),
         "running": com.is_server_running(), "busy": com.busy(),
         "kill_s": kill_s, "last_fetch": last, "fetched": status.get("fetched_count"),
         "unfetched": status.get("unfetched_count")},
    )
    restart()

    # ----- B: killed under an upload
    sent = tool("transfer_data")
    busy = wait(lambda: com.busy(), 5.0)
    report = server_kill.kill_local_server(SERVER_PORT)
    settled = wait(lambda: not com.is_server_running() and not com.busy(), 30.0)
    pump(1.0)
    again = tool("transfer_data")
    dh.record(
        "B_killed_under_an_upload",
        ok(sent) and busy and bool(report.killed) and settled
        and again.get("status") == "error"
        and "start_remote_server" in again.get("message", ""),
        {"sent": sent, "busy_before_kill": busy, "killed": list(report.killed),
         "kill_error": report.error, "survivors": list(report.survivors),
         "settled": settled, "again": again.get("message")},
    )
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""

_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return (
        _DRIVER_TEMPLATE
        .replace("<<LOCAL_PATH>>", REPO_ROOT_POSIX)
        .replace("<<SERVER_PORT>>", str(ctx.server_port))
        .replace("<<DATA_ROOT>>", os.path.dirname(ctx.project_root).replace("\\", "/"))
        .replace("<<BUILD_PYTHON>>", sys.executable.replace("\\", "/"))
    )


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
