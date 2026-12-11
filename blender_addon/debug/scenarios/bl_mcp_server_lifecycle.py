# File: scenarios/bl_mcp_server_lifecycle.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What the MCP server does with a call when the server stops, the client
# leaves, or a script tries to end Blender. Every outcome is read back from
# bpy.data: a refused or cancelled call must have changed nothing.
#
#   A. stop_refuses_a_queued_call: Stop with a call still queued. The client
#      is told at once and the call never runs. It is told with the JSON-RPC
#      error a call arriving after Stop gets (-32603, HTTP 503, its own id),
#      never a CallToolResult with isError, which says the tool ran.
#      Also A_a_queued_session_call_gets_the_stopped_error (the 2025 era) and
#      A_a_streamed_queued_call_gets_the_stopped_error (a call already moved
#      to a response stream, which carries the same error as its event).
#   B. unregister_refuses_a_queued_call: the same through the cleanup that
#      disabling the add-on runs.
#   C. stop_inside_a_call_refuses_the_one_behind: a running call stops the
#      server; the call queued behind it never runs, and gets the same error.
#   D. script_exit_and_interrupt_are_errors: sys.exit() and
#      KeyboardInterrupt from run_python_script are error results naming the
#      exception, Blender stays up, and the next call runs.
#   E. a_dropped_connection_cancels_a_queued_call: the client of a queued
#      call closes its connection (the 2026-07-28 cancellation), which the
#      server notices at once, not when it next writes to the socket.
#   F. a_cancelled_notification_drops_a_queued_call: the 2025 era's
#      notifications/cancelled, and a second request under the same id is
#      refused while the first is in flight.
#      Also F_a_dropped_session_call_can_still_be_cancelled: the client of a
#      queued call closes its connection, which in this era cancels nothing,
#      and the notification it sends after the server has found that out
#      still drops the call.
#      Also F_a_dropped_call_that_ended_is_released: the id of a dropped call
#      is taken while the call is queued, and once it has run the next request
#      on the session takes the id again and the session holds nothing.
#   G. a_resource_read_waits_for_a_busy_blender: resources/read behind seven
#      seconds of work answers, it does not give up.
#   H. the_live_port_is_the_one_reported: with the scene's Port field
#      changed under a running server, the panel label, the state saved for a
#      reload and the debug start_mcp reply all name the port listened on.
#      Also H_a_taken_port_is_refused: the debug start_mcp on a port another
#      socket holds answers an error naming that port and starts nothing,
#      where it once listened on a neighbouring port.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)

# macOS runners block loopback HTTP to Blender's in-process MCP server, so the
# rig does not select this scenario there.
PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
import http.client
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})


def present(name):
    return name in bpy.data.objects


def make(name):
    return "bpy.data.objects.new(%r, None)" % name


def post_in_background(url, method, params, request_id=1, era=None, headers=None):
    # Send a request without pumping; box["resp"] fills when it is answered.
    if era is None:
        body, base = mcp_build(method, params, request_id)
    else:
        body = {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}
        base = {"Content-Type": "application/json", "Accept": "application/json",
                "MCP-Protocol-Version": era}
    base.update(headers or {})
    box = {}
    thread = threading.Thread(
        target=lambda: box.update(resp=mcp_post(url, body, base, timeout=40.0)),
        daemon=True)
    thread.start()
    return thread, box


def script(url, code, request_id=1):
    return post_in_background(
        url, "tools/call",
        {"name": "run_python_script", "arguments": {"code": code}}, request_id)


def wait_for(condition, seconds=10.0):
    deadline = time.time() + seconds
    while time.time() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return False


def refusal(thread, box, request_id, seconds=5.0, status=503):
    # The stopped protocol error under the call's own id, and nothing else:
    # no result, so no isError either.
    thread.join(timeout=seconds)
    response = box.get("resp") or {}
    if thread.is_alive() or response.get("status") != status:
        return False
    try:
        reply = json.loads(response.get("body") or "")
    except ValueError:
        return False
    error = reply.get("error") or {}
    return ("result" not in reply and reply.get("id") == request_id
            and error.get("code") == -32603 and error.get("message") == STOPPED)


try:
    ts = __import__(pkg + ".mcp.task_system", fromlist=["process_mcp_tasks"])
    mcp_mod = __import__(pkg + ".mcp.mcp_server", fromlist=["start_mcp_server"])
    http_mod = __import__(pkg + ".mcp.http_handler", fromlist=["_"])
    STOPPED = __import__(pkg + ".mcp.listener", fromlist=["_"]).STOPPED_MESSAGE

    def queued(count):
        return wait_for(lambda: len(ts._mcp_task_queue) == count)

    def start():
        actual, _ = mcp_start_server(pkg, mcp_alloc_free_port())
        return actual, "http://127.0.0.1:%d/mcp" % actual

    # ----- A, B ------------------------------------------------------
    for name, stopper in (("A_stop_refuses_a_queued_call", "stop_mcp_server"),
                          ("B_unregister_refuses_a_queued_call", "cleanup_mcp_server")):
        port, url = start()
        thread, box = script(url, make(name))
        arrived = queued(1)
        getattr(mcp_mod, stopper)()
        told = refusal(thread, box, 1)
        ts.process_mcp_tasks()
        mcp_check(result, name, arrived and told and not present(name),
                  {"queued": arrived, "ran": present(name), "response": box.get("resp")})

    port, url = start()
    opened = mcp_post(url, {"jsonrpc": "2.0", "id": 5, "method": "initialize",
                            "params": {"protocolVersion": MCP_LEGACY_VERSION,
                                       "capabilities": {},
                                       "clientInfo": {"name": "rig", "version": "0"}}},
                      {"Content-Type": "application/json", "Accept": "application/json"})
    session = {k.lower(): v for k, v in opened["headers"].items()}.get("mcp-session-id", "")
    thread, box = post_in_background(
        url, "tools/call",
        {"name": "run_python_script", "arguments": {"code": make("A_session")}}, 6,
        era=MCP_LEGACY_VERSION, headers={"Mcp-Session-Id": session})
    arrived = queued(1)
    mcp_mod.stop_mcp_server()
    told = refusal(thread, box, 6)
    ts.process_mcp_tasks()
    mcp_check(result, "A_a_queued_session_call_gets_the_stopped_error",
              bool(session) and arrived and told and not present("A_session"),
              {"session": session, "queued": arrived, "ran": present("A_session"),
               "response": box.get("resp")})

    port, url = start()
    inline = http_mod._TOOL_CALL_INLINE_SECONDS
    http_mod._TOOL_CALL_INLINE_SECONDS = 0.05
    try:
        thread, box = script(url, make("A_streamed"), 7)
        arrived = queued(1)
        # Long past the inline window: the response stream is open.
        time.sleep(0.5)
        mcp_mod.stop_mcp_server()
        told = refusal(thread, box, 7, status=200)
    finally:
        http_mod._TOOL_CALL_INLINE_SECONDS = inline
    ts.process_mcp_tasks()
    streamed = "text/event-stream" in str((box.get("resp") or {}).get("headers", {}))
    mcp_check(result, "A_a_streamed_queued_call_gets_the_stopped_error",
              arrived and streamed and told and not present("A_streamed"),
              {"queued": arrived, "streamed": streamed, "ran": present("A_streamed"),
               "response": box.get("resp")})

    # ----- C ---------------------------------------------------------
    port, url = start()
    first, first_box = script(
        url, "import sys; sys.modules[%r].stop_mcp_server()" % (pkg + ".mcp.mcp_server"), 1)
    queued(1)
    second, second_box = script(url, make("C_behind"), 2)
    arrived = queued(2)
    ts.process_mcp_tasks()
    told = refusal(second, second_box, 2)
    ts.process_mcp_tasks()
    first.join(timeout=5.0)
    mcp_check(result, "C_stop_inside_a_call_refuses_the_one_behind",
              arrived and told and not present("C_behind")
              and not mcp_mod.is_mcp_running(),
              {"queued": arrived, "ran": present("C_behind"),
               "first": first_box.get("resp"), "second": second_box.get("resp")})

    # ----- D ---------------------------------------------------------
    port, url = start()
    seen = {}
    for rid, (label, code) in enumerate(
            (("SystemExit", "import sys; sys.exit(3)"),
             ("KeyboardInterrupt", "raise KeyboardInterrupt('rig')")), 10):
        envelope, response = mcp_call(
            pkg, url, "tools/call",
            {"name": "run_python_script", "arguments": {"code": code}},
            request_id=rid, timeout=10.0)
        payload = mcp_tool_payload(envelope)
        seen[label] = payload
    after = mcp_tool(pkg, url, "run_python_script", {"code": make("D_after")},
                     request_id=20, timeout=10.0)[0]
    mcp_check(result, "D_script_exit_and_interrupt_are_errors",
              all(seen[k].get("status") == "error" and k in seen[k].get("message", "")
                  for k in seen)
              and after.get("status") == "success" and present("D_after"),
              {"seen": seen, "after": after})

    # ----- E ---------------------------------------------------------
    body, headers = mcp_build(
        "tools/call",
        {"name": "run_python_script", "arguments": {"code": make("E_dropped")}}, 30)
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    connection.request("POST", "/mcp", json.dumps(body), headers)
    arrived = queued(1)
    connection.sock.shutdown(socket.SHUT_RDWR)
    connection.close()
    # At once: before the one second after which a response stream opens.
    emptied = wait_for(lambda: not ts._mcp_task_queue, 0.8)
    ts.process_mcp_tasks()
    mcp_check(result, "E_a_dropped_connection_cancels_a_queued_call",
              arrived and emptied and not present("E_dropped"),
              {"queued": arrived, "removed": emptied, "ran": present("E_dropped")})

    # ----- F ---------------------------------------------------------
    version = MCP_LEGACY_VERSION
    opened = mcp_post(url, {"jsonrpc": "2.0", "id": 40, "method": "initialize",
                            "params": {"protocolVersion": version, "capabilities": {},
                                       "clientInfo": {"name": "rig", "version": "0"}}},
                      {"Content-Type": "application/json", "Accept": "application/json"})
    session = {k.lower(): v for k, v in opened["headers"].items()}["mcp-session-id"]
    own = {"Mcp-Session-Id": session}

    def legacy(name, request_id):
        return post_in_background(
            url, "tools/call",
            {"name": "run_python_script", "arguments": {"code": make(name)}},
            request_id, era=version, headers=own)

    thread, box = legacy("F_cancelled", 41)
    arrived = queued(1)
    twin, twin_box = legacy("F_twin", 41)
    twin.join(timeout=5.0)
    told = mcp_post(url, {"jsonrpc": "2.0", "method": "notifications/cancelled",
                          "params": {"requestId": 41}},
                    {"Content-Type": "application/json", "Accept": "application/json",
                     "MCP-Protocol-Version": version, "Mcp-Session-Id": session})
    emptied = queued(0)
    ts.process_mcp_tasks()
    thread.join(timeout=5.0)
    mcp_check(result, "F_a_cancelled_notification_drops_a_queued_call",
              arrived and told["status"] == 202 and emptied
              and not present("F_cancelled") and not present("F_twin")
              and "in flight" in (twin_box.get("resp") or {}).get("body", ""),
              {"queued": arrived, "notification": told["status"], "removed": emptied,
               "ran": [present("F_cancelled"), present("F_twin")],
               "twin": twin_box.get("resp")})

    paced = http_mod._TOOL_CALL_PROGRESS_SECONDS
    http_mod._TOOL_CALL_PROGRESS_SECONDS = 0.1
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    connection.request("POST", "/mcp", json.dumps(
        {"jsonrpc": "2.0", "id": 42, "method": "tools/call",
         "params": {"name": "run_python_script",
                    "arguments": {"code": make("F_dropped")}}}),
        {"Content-Type": "application/json", "MCP-Protocol-Version": version,
         "Accept": "application/json, text/event-stream", "Mcp-Session-Id": session})
    arrived = queued(1)
    stream = connection.getresponse()
    stream.close()
    connection.close()
    # Long past the keep-alive write that fails on the closed connection.
    time.sleep(1.0)
    http_mod._TOOL_CALL_PROGRESS_SECONDS = paced
    kept = len(ts._mcp_task_queue) == 1
    told = mcp_post(url, {"jsonrpc": "2.0", "method": "notifications/cancelled",
                          "params": {"requestId": 42}},
                    {"Content-Type": "application/json", "Accept": "application/json",
                     "MCP-Protocol-Version": version, "Mcp-Session-Id": session})
    emptied = queued(0)
    ts.process_mcp_tasks()
    mcp_check(result, "F_a_dropped_session_call_can_still_be_cancelled",
              arrived and kept and told["status"] == 202 and emptied
              and not present("F_dropped"),
              {"queued": arrived, "kept_by_the_drop": kept,
               "notification": told["status"], "removed": emptied,
               "ran": present("F_dropped")})

    sessions_mod = __import__(pkg + ".mcp.sessions", fromlist=["_"])
    legacy = {"Content-Type": "application/json", "MCP-Protocol-Version": version,
              "Accept": "application/json, text/event-stream",
              "Mcp-Session-Id": session}

    def call_as(request_id, marker):
        return {"jsonrpc": "2.0", "id": request_id, "method": "tools/call",
                "params": {"name": "run_python_script",
                           "arguments": {"code": make(marker)}}}

    http_mod._TOOL_CALL_PROGRESS_SECONDS = 0.1
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    connection.request("POST", "/mcp", json.dumps(call_as(43, "F_left")), legacy)
    arrived = queued(1)
    stream = connection.getresponse()
    stream.close()
    connection.close()
    time.sleep(1.0)
    http_mod._TOOL_CALL_PROGRESS_SECONDS = paced
    early = mcp_post(url, call_as(43, "F_early"), legacy)
    ts.process_mcp_tasks()
    ran = present("F_left")
    reused = {}

    def reuse():
        reused["resp"] = mcp_post(url, call_as(43, "F_reused"), legacy)

    again = threading.Thread(target=reuse, daemon=True)
    again.start()
    deadline = time.time() + 15.0
    while again.is_alive() and time.time() < deadline:
        ts.process_mcp_tasks()
        time.sleep(0.02)
    again.join(timeout=1.0)
    held = len(sessions_mod.get_session(session)._in_flight)
    mcp_check(result, "F_a_dropped_call_that_ended_is_released",
              arrived and early["status"] == 400 and not present("F_early")
              and ran and reused["resp"]["status"] == 200
              and present("F_reused") and held == 0,
              {"queued": arrived, "id_while_queued": early["status"],
               "dropped_ran": ran, "id_after": reused.get("resp"),
               "held": held})

    # ----- G ---------------------------------------------------------
    thread, box = post_in_background(url, "resources/read",
                                     {"uri": "blender://scene/current"}, 50)
    time.sleep(7.0)
    waiting = thread.is_alive()
    ts.process_mcp_tasks()
    thread.join(timeout=10.0)
    response = box.get("resp") or {}
    mcp_check(result, "G_a_resource_read_waits_for_a_busy_blender",
              waiting and '"contents"' in response.get("body", "")
              and "frame_end" in response.get("body", ""),
              {"still_waiting": waiting, "response": response.get("body", "")[:400]})

    # ----- H ---------------------------------------------------------
    scene_root = __import__(pkg + ".models.groups",
                            fromlist=["get_addon_data"]).get_addon_data(bpy.context.scene)
    other = mcp_alloc_free_port()
    scene_root.state.mcp_port = other
    labels = []

    class Layout:
        def __getattr__(self, name):
            def record(*args, **kwargs):
                if name == "label":
                    labels.append(kwargs.get("text", ""))
                return Layout()
            return record

    class Panel:
        layout = Layout()

        def __getattr__(self, name):
            return getattr(solver_panel, name).__get__(self)

    solver_panel = __import__(pkg + ".ui.solver",
                              fromlist=["SOLVER_PT_SolverPanel"]).SOLVER_PT_SolverPanel
    solver_panel.draw(Panel(), bpy.context)
    mcp_labels = [t for t in labels if "MCP Server" in str(t)]

    reload_mod = __import__(pkg + ".core.reload_server", fromlist=["ReloadServer"])
    reload_mod._save_server_state_before_reload()
    saved = reload_mod.get_restart_server_state()

    mcp_check(result, "H_the_live_port_is_the_one_reported",
              len(mcp_labels) == 1 and str(port) in mcp_labels[0]
              and str(other) not in mcp_labels[0]
              and saved.get("mcp_port") == port,
              {"labels": mcp_labels, "listening": port, "field": other, "saved": saved})

    # A taken port is refused, never traded for a neighbouring one.
    mcp_mod.stop_mcp_server()
    holder = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    holder.bind(("127.0.0.1", 0))
    holder.listen(1)
    taken = holder.getsockname()[1]
    reply = reload_mod.ReloadServer(0)._start_mcp_server(taken)
    running = bool(mcp_mod.is_mcp_running())
    landed = mcp_mod.get_mcp_server().port if running else None
    holder.close()
    mcp_check(result, "H_a_taken_port_is_refused",
              reply.get("status") == "error" and str(taken) in reply.get("error", "")
              and not running,
              {"reply": reply, "running": running, "landed": landed, "taken": taken})
    mcp_mod.stop_mcp_server()
except BaseException as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return ml.MCP_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
