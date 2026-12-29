# File: scenarios/bl_debug_server_timeout_runs_nothing.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The panel's debug server while Blender's main thread is held, as it is
# through a long MCP call: an `execute` answered "timed out" must not run
# later, or a client that sends it again runs it twice.
#
#   A. busy_main_thread_runs_nothing: the reply says the code was not run, and
#      it never is.
#   B. bad_timeout_runs_nothing: a timeout that is no number is refused before
#      the code is scheduled.
#   C. slow_code_is_reported_running: code already running past the timeout is
#      said to be running, and it finishes.
#   D. a_quick_execute_answers: the plain call still answers its output.
#   E. busy_reload_runs_nothing: `reload` and `full_reload` answered "timed
#      out" while the main thread is held are said not to have run, and never
#      do.
#   F. slow_reload_is_reported_running: a reload past its wait, and a full
#      reload whose second half never comes, are said to be still running.
#   G. finished_reload_answers_its_end: a full reload that ends answers ok,
#      or the phase and error it failed with.

from __future__ import annotations

from . import _driver_lib as dl
from . import _mcp_lib as ml
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)
# The subject is Blender's event loop, which `--background` has none of.
NEEDS_EVENT_LOOP = True

_BODY = r"""
import json
import socket
import threading
import traceback

KEY = "_ppf_debug_timeout_marks"


dh = DriverHelpers(pkg, result)


def marks():
    return bpy.app.driver_namespace.setdefault(KEY, [])


def mark(name):
    return "bpy.app.driver_namespace[%r].append(%r)" % (KEY, name)


def send(port, packet, replies, label):
    def work():
        with socket.create_connection(("127.0.0.1", port), timeout=20.0) as sock:
            sock.sendall(json.dumps(packet).encode("utf-8"))
            chunks = []
            while True:
                chunk = sock.recv(65536)
                if not chunk:
                    break
                chunks.append(chunk)
        replies[label] = json.loads(b"".join(chunks))

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    return thread


def script():
    port = mcp_alloc_free_port()
    bpy.context.scene.zozo_contact_solver.state.reload_port = port
    bpy.ops.addon.start_reload_server()
    marks().clear()
    replies = {}

    # A: the main thread is held past the timeout.
    thread = send(port, {"command": "execute", "code": mark("late"),
                         "timeout": 0.3}, replies, "busy")
    time.sleep(1.5)
    for _ in range(100):
        yield
    thread.join(5.0)
    reply = replies.get("busy", {})
    dh.record("A_busy_main_thread_runs_nothing",
              "was not run" in reply.get("error", "") and marks() == [],
              {"reply": reply, "marks": list(marks())})

    # B, C, D answer while the event loop turns.
    for label, packet in (
        ("bad", {"command": "execute", "code": mark("bad"), "timeout": "soon"}),
        ("slow", {"command": "execute", "timeout": 0.5,
                  "code": "import time\ntime.sleep(1.5)\n" + mark("slow")}),
        ("quick", {"command": "execute", "code": mark("quick") + "\nprint(7)"}),
    ):
        thread = send(port, packet, replies, label)
        deadline = time.monotonic() + 15.0
        while thread.is_alive() and time.monotonic() < deadline:
            yield
        for _ in range(50):
            yield

    reply = replies.get("bad", {})
    dh.record("B_bad_timeout_runs_nothing",
              "must be a number" in reply.get("error", "")
              and "bad" not in marks(),
              {"reply": reply, "marks": list(marks())})
    reply = replies.get("slow", {})
    dh.record("C_slow_code_is_reported_running",
              "still running" in reply.get("error", "") and "slow" in marks(),
              {"reply": reply, "marks": list(marks())})
    reply = replies.get("quick", {})
    dh.record("D_a_quick_execute_answers",
              reply.get("status") == "ok" and reply.get("output") == "7\n"
              and "quick" in marks(),
              {"reply": reply, "marks": list(marks())})

    # E, F, G: the reloads, their work replaced on this server so nothing is
    # unregistered, and their waits shortened.
    server = __import__(pkg + ".core.reload_server",
                        fromlist=["_"])._reload_server_instance
    server.reload_wait_s = server.full_reload_wait_s = 0.3
    server.perform_reload = lambda: marks().append("reload")
    server.perform_full_reload = lambda **_: marks().append("full")
    marks().clear()
    rows = {}
    for command in ("reload", "full_reload"):
        thread = send(port, {"command": command}, replies, command)
        time.sleep(1.5)
        for _ in range(100):
            yield
        thread.join(5.0)
        rows[command] = replies.pop(command, {})
    dh.record("E_busy_reload_runs_nothing",
              all("was not run" in row.get("error", "")
                  for row in rows.values()) and marks() == [],
              {"replies": rows, "marks": list(marks())})

    def turn(command):
        thread = send(port, {"command": command}, replies, command)
        deadline = time.monotonic() + 15.0
        while thread.is_alive() and time.monotonic() < deadline:
            yield
        return replies.pop(command, {})

    server.perform_reload = lambda: (time.sleep(1.0), marks().append("reload"))
    rows = {}
    for command in ("reload", "full_reload"):
        rows[command] = yield from turn(command)
    dh.record("F_slow_reload_is_reported_running",
              all("still running" in row.get("error", "")
                  for row in rows.values())
              and marks() == ["reload", "full"],
              {"replies": rows, "marks": list(marks())})

    server.full_reload_wait_s = 5.0
    server.perform_full_reload = lambda on_success, on_error: on_success()
    ended = yield from turn("full_reload")
    server.perform_full_reload = (
        lambda on_success, on_error: on_error("enable", ValueError("rig")))
    failed = yield from turn("full_reload")
    dh.record("G_finished_reload_answers_its_end",
              ended.get("status") == "ok"
              and failed.get("status") == "error"
              and failed.get("error") == "enable: rig",
              {"ok": ended, "failed": failed})
    __import__(pkg + ".core.reload_server",
               fromlist=["_"]).stop_reload_server()


_steps = script()


def DEFERRED():
    try:
        next(_steps)
        return 0.01
    except StopIteration:
        return None
    except Exception:
        result["errors"].append(traceback.format_exc())
        return None
"""

_CHECKS = (
    "A_busy_main_thread_runs_nothing",
    "B_bad_timeout_runs_nothing",
    "C_slow_code_is_reported_running",
    "D_a_quick_execute_answers",
    "E_busy_reload_runs_nothing",
    "F_slow_reload_is_reported_running",
    "G_finished_reload_answers_its_end",
)


def build_driver(ctx: r.ScenarioContext) -> str:
    return dl.DRIVER_LIB + ml.MCP_LIB + _BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 120.0))
    if err is not None:
        return err
    checks = dict(result.get("checks", {}))
    for name in _CHECKS:
        checks.setdefault(name, {"ok": False, "details": "not recorded"})
    verdict = r.report_named_checks(checks)
    if result.get("errors"):
        verdict["status"] = "fail"
        verdict.setdefault("violations", []).extend(result["errors"][:2])
    return verdict
