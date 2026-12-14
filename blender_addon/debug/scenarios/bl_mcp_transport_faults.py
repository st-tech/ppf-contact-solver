# File: scenarios/bl_mcp_transport_faults.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What the MCP transport must do whatever a tool or a client does.
#
#   A. tools_are_described_on_the_main_thread: describing a tool reads
#      Blender's property definitions, so tools/list must not do it on the
#      thread serving the request.
#   B. a_result_that_is_not_json_is_an_error: a tool result holding NaN or an
#      object is answered with a JSON-RPC error saying the call ran, inline,
#      on a response stream and for resources/read, never with a body that
#      is not JSON.
#   C. an_error_reply_to_a_gone_client_is_silent: the error of a call whose
#      client reset the connection has nowhere to go, and the server reports
#      no exception for it; it serves the next request.
#   D. ending_a_session_ends_every_stream: two GET streams of one session both
#      close at once on DELETE, and two of another at once on Stop.
#   E. a_malformed_chunk_is_answered: a negative or oversized chunk size is
#      refused at once, not waited on, and one that is not hexadecimal digits
#      alone (0x, a sign, an underscore, leading space) is refused, not read
#      as the number Python's int() makes of it.
#   F. an_unreadable_number_is_a_parse_error: an integer of 5000 digits is
#      answered as a parse error, not as an internal one.
#   G. a_stalled_request_is_given_up: a client that stops, or dribbles, while
#      sending its request is answered or disconnected after the read bound,
#      and neither a call longer than that bound nor an open stream is cut.
#   H. a_truncated_body_is_not_run: a body that ends before its framing says
#      it does is refused, even when what arrived reads as a whole call; a
#      chunked body whose trailer section never ends included.
#   I. a_call_past_the_ceiling_says_whether_it_ran: one still queued says it
#      never started and never runs; one already running says it may still be.
#   J. a_client_that_reads_nothing_is_dropped: a response too large to buffer,
#      to a client that does not read it, is given up after the write bound.
#   K. a_refusal_reaches_a_client_still_sending: a body past the size limit,
#      and a large one refused for its Origin, path or Accept, are answered
#      with the refusal, not with a reset connection.
#   L. headers_are_read_as_http_defines_them: space around a value is not part
#      of it, and a repeated single-valued header is refused, running nothing.
#   M. bytes_after_a_request_do_not_hide_a_disconnect: a 2026-07-28 client
#      that sends more and then closes cancels its queued call.
#   N. an_impossible_frame_count_is_invalid_params: a prompt given thousands
#      of digits is refused as bad parameters, not as an internal error.
#   P. a_silent_client_gives_up_its_slot_at_the_header_bound: a client that
#      connects and sends nothing, or dribbles its header section, is dropped
#      at the shorter header bound, while one that sent its headers and is
#      still sending the body keeps the longer body bound.
#   O. a_burst_of_clients_is_taken_at_once: sixty clients connecting together
#      are all connected at once, not left in SYN retries of a second or more
#      by a listener that holds five.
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
import struct
import sys
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})


def module(name):
    return __import__(pkg + "." + name, fromlist=["_"])


try:
    ts = module("mcp.task_system")
    mcp_mod = module("mcp.mcp_server")
    bindings = module("mcp.rna_bindings")
    registry = module("mcp.decorators")._handler_registry

    # ----- A ---------------------------------------------------------
    main = threading.get_ident()
    described_on = []
    enrich = bindings.enrich_tool_schema

    def recording(schema, func):
        described_on.append(threading.get_ident())
        return enrich(schema, func)

    bindings.enrich_tool_schema = recording
    try:
        port, _ = mcp_start_server(pkg, mcp_alloc_free_port())
        url = "http://127.0.0.1:%d/mcp" % port
        listed, _ = mcp_call(pkg, url, "tools/list", request_id=1)
    finally:
        bindings.enrich_tool_schema = enrich
    tools = (listed.get("result") or {}).get("tools") or []
    mcp_check(result, "A_tools_are_described_on_the_main_thread",
              len(tools) > 100 and len(described_on) >= len(tools)
              and set(described_on) == {main},
              {"tools": len(tools), "described": len(described_on),
               "off_main": sum(1 for t in described_on if t != main)})

    # ----- B ---------------------------------------------------------
    real = registry["get_scene_info"]["func"]

    def fake(value, delay=0.0):
        def handler(args):
            time.sleep(delay)
            return value
        registry["get_scene_info"]["func"] = handler

    def strict(text):
        def refuse(constant):
            raise ValueError(constant)
        return json.loads(text, parse_constant=refuse)

    answers = {}
    try:
        for label, value, delay, method, params in (
            ("nan", {"status": "success", "x": float("nan")}, 0.0,
             "tools/call", {"name": "get_scene_info", "arguments": {}}),
            ("object", {"status": "success", "x": object()}, 0.0,
             "tools/call", {"name": "get_scene_info", "arguments": {}}),
            ("streamed", {"status": "success", "x": float("inf")}, 1.5,
             "tools/call", {"name": "get_scene_info", "arguments": {}}),
            ("resource", {"status": "success", "x": float("nan")}, 0.0,
             "resources/read", {"uri": "blender://scene/current"}),
        ):
            fake(value, delay)
            body, headers = mcp_build(method, params, 20)
            response = mcp_drive(pkg, url, body, headers, timeout=15.0)
            try:
                error = strict(response.get("body") or "null")["error"]
                answers[label] = (error["code"], error["message"])
            except Exception as exc:
                answers[label] = ("not an error", response.get("body", "")[:200])
    finally:
        registry["get_scene_info"]["func"] = real
    mcp_check(result, "B_a_result_that_is_not_json_is_an_error",
              len(answers) == 4 and all(
                  code == -32603 and "the call ran" in message
                  for code, message in answers.values()),
              answers)

    # ----- C ---------------------------------------------------------
    reported = []
    mcp_mod.get_mcp_server().server.handle_error = (
        lambda request, address: reported.append(repr(sys.exc_info()[1])))
    opened = mcp_post(url, {"jsonrpc": "2.0", "id": 30, "method": "initialize",
                            "params": {"protocolVersion": MCP_LEGACY_VERSION,
                                       "capabilities": {},
                                       "clientInfo": {"name": "rig", "version": "0"}}},
                      {"Content-Type": "application/json", "Accept": "application/json"})
    session = {k.lower(): v for k, v in opened["headers"].items()}["mcp-session-id"]
    payload = json.dumps({"jsonrpc": "2.0", "id": 31, "method": "resources/read",
                          "params": {"uri": "blender://scene/current"}}).encode()
    request = ("POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:%d\r\n"
               "Content-Type: application/json\r\nAccept: application/json\r\n"
               "Mcp-Session-Id: %s\r\nContent-Length: %d\r\n\r\n"
               % (port, session, len(payload))).encode() + payload
    fake({"status": "error", "message": "rig"})
    try:
        client = socket.create_connection(("127.0.0.1", port), timeout=5.0)
        client.sendall(request)
        deadline = time.time() + 10.0
        while not ts._mcp_task_queue and time.time() < deadline:
            time.sleep(0.01)
        queued = bool(ts._mcp_task_queue)
        # Close with a reset, so the server's write of the error fails.
        client.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        client.close()
        time.sleep(0.3)
        ts.process_mcp_tasks()
        time.sleep(1.0)
    finally:
        registry["get_scene_info"]["func"] = real
    after, _ = mcp_call(pkg, url, "tools/list", request_id=32)
    mcp_check(result, "C_an_error_reply_to_a_gone_client_is_silent",
              queued and not reported and bool(after.get("result"))
              and not ts._mcp_results,
              {"queued": queued, "reported": reported,
               "served_after": bool(after.get("result"))})
    # ----- E ---------------------------------------------------------
    def raw(text, seconds=5.0):
        client = socket.create_connection(("127.0.0.1", port), timeout=seconds)
        client.sendall(text.encode())
        data = b""
        try:
            while True:
                chunk = client.recv(4096)
                if not chunk:
                    break
                data += chunk
        except OSError as exc:
            data += ("<%s>" % type(exc).__name__).encode()
        client.close()
        return data.decode("utf-8", "replace")

    chunked = {}
    for label, size in (("negative", "-1"), ("oversized", "7fffffff")):
        chunked[label] = raw(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1\r\nAccept: application/json\r\n"
            "Content-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n"
            "%s\r\n" % size)
    # A chunk size is hexadecimal digits and nothing else (RFC 9112 7.1).
    # Python's int() also reads a 0x prefix, a sign, underscores and leading
    # space; each is refused, while upper case and space before a chunk
    # extension are still read.
    discover = json.dumps({"jsonrpc": "2.0", "id": 9, "method": "server/discover"})
    hexsize = "%x" % len(discover)
    for label, size in (("prefixed", "0x" + hexsize), ("signed", "+" + hexsize),
                        ("underscored", hexsize[0] + "_" + hexsize[1:]),
                        ("indented", " " + hexsize), ("upper", hexsize.upper()),
                        ("extension", hexsize + " ;name=value")):
        chunked[label] = raw(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1\r\nAccept: application/json\r\n"
            "Content-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n"
            "%s\r\n%s\r\n0\r\n\r\n" % (size, discover))[-160:]
    mcp_check(result, "E_a_malformed_chunk_is_answered",
              "Malformed chunked body" in chunked["negative"]
              and "too large" in chunked["oversized"]
              and all("Malformed chunked body" in chunked[label]
                      and '"resultType"' not in chunked[label]
                      for label in ("prefixed", "signed", "underscored", "indented"))
              and all('"resultType"' in chunked[label]
                      for label in ("upper", "extension")), chunked)

    # ----- F ---------------------------------------------------------
    digits = raw(
        "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1\r\nAccept: application/json\r\n"
        "Content-Type: application/json\r\nContent-Length: 5006\r\n\r\n"
        '{"a":' + "1" * 5000 + "}")
    mcp_check(result, "F_an_unreadable_number_is_a_parse_error",
              "-32700" in digits, digits[-300:])

    # ----- H ---------------------------------------------------------
    body, headers = mcp_build("tools/call", {"name": "create_group", "arguments": {}}, 50)
    payload = json.dumps(body)
    head = "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1\r\n" + "".join(
        "%s: %s\r\n" % item for item in headers.items())

    def cut(text, half_close=True):
        # Send, close the sending side, and read the answer.
        client = socket.create_connection(("127.0.0.1", port), timeout=3.0)
        client.sendall(text.encode())
        if half_close:
            client.shutdown(socket.SHUT_WR)
        data = b""
        try:
            while True:
                chunk = client.recv(4096)
                if not chunk:
                    break
                data += chunk
        except OSError as exc:
            data += ("<%s>" % type(exc).__name__).encode()
        client.close()
        return data.decode("utf-8", "replace")

    truncated = {}
    for label, text in (
        ("short_of_length", head + "Content-Length: %d\r\n\r\n%s"
         % (len(payload) + 40, payload)),
        ("no_last_chunk", head + "Transfer-Encoding: chunked\r\n\r\n%x\r\n%s\r\n"
         % (len(payload), payload)),
        ("short_chunk", head + "Transfer-Encoding: chunked\r\n\r\n%x\r\n%s"
         % (len(payload) + 40, payload)),
        # Every chunk arrived, and the trailer section did not end.
        ("cut_trailer", head + "Transfer-Encoding: chunked\r\n\r\n%x\r\n%s\r\n0\r\nX-T: 1"
         % (len(payload), payload)),
        ("no_trailer_end", head + "Transfer-Encoding: chunked\r\n\r\n%x\r\n%s\r\n0\r\n"
         % (len(payload), payload)),
    ):
        truncated[label] = (cut(text)[-200:], len(ts._mcp_task_queue))
        ts._mcp_task_queue.clear()
    whole = {}
    box = {}
    sender = threading.Thread(target=lambda: box.update(text=cut(
        head + "Transfer-Encoding: chunked\r\n\r\n%x\r\n%s\r\n0\r\nX-T: 1\r\n\r\n"
        % (len(payload), payload), half_close=False)))
    sender.start()
    deadline = time.time() + 10.0
    while sender.is_alive() and time.time() < deadline:
        ts.process_mcp_tasks()
        time.sleep(0.01)
    sender.join(5.0)
    whole = box.get("text", "")
    mcp_check(result, "H_a_truncated_body_is_not_run",
              all("-32700" in text and queued == 0
                  for text, queued in truncated.values())
              and "Created group" in whole,
              {"truncated": truncated, "whole": whole[-200:]})

    # ----- K ---------------------------------------------------------
    def sent_whole(path, extra, size):
        client = http.client.HTTPConnection("127.0.0.1", port, timeout=10.0)
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        headers.update(extra)
        try:
            client.request("POST", path, b" " * size, headers)
            response = client.getresponse()
            return response.status, response.read().decode()[:200]
        except OSError as exc:
            return type(exc).__name__, ""
        finally:
            client.close()

    refused = {
        "limit": sent_whole("/mcp", {}, 11 * 1024 * 1024),
        "origin": sent_whole("/mcp", {"Origin": "http://evil.example"}, 3_000_000),
        "path": sent_whole("/nope", {}, 3_000_000),
        "accept": sent_whole("/mcp", {"Accept": "text/html"}, 3_000_000),
    }
    mcp_check(result, "K_a_refusal_reaches_a_client_still_sending",
              [refused[k][0] for k in ("limit", "origin", "path", "accept")]
              == [400, 403, 404, 406]
              and "too large" in refused["limit"][1], refused)

    # ----- L ---------------------------------------------------------
    body, headers = mcp_build("tools/call", {"name": "create_group", "arguments": {}}, 70)
    payload70 = json.dumps(body)

    def sent(lines):
        return raw("POST /mcp HTTP/1.1\r\n" + "".join(
            "%s: %s\r\n" % item for item in lines)
            + "Content-Length: %d\r\n\r\n%s" % (len(payload70), payload70))

    # JSON only: a call wrongly queued then ends the read by its timeout,
    # where an event stream's keep-alives would hold it open.
    headers["Accept"] = "application/json"
    one = [("Host", "127.0.0.1")] + list(headers.items())
    repeated = {
        name: sent(one + [(name, value)])
        for name, value in (("Mcp-Method", "tools/call"), ("Mcp-Name", "x"),
                            ("Host", "localhost"))
    }
    repeated["Origin"] = sent(one + [("Origin", "http://localhost"),
                                     ("Origin", "http://evil.example")])
    ran_repeated = len(ts._mcp_task_queue)
    ts._mcp_task_queue.clear()
    box = {}
    sender = threading.Thread(target=lambda: box.update(
        text=sent([(name, " %s \t" % value) for name, value in one])))
    sender.start()
    deadline = time.time() + 10.0
    while sender.is_alive() and time.time() < deadline:
        ts.process_mcp_tasks()
        time.sleep(0.01)
    sender.join(5.0)
    padded = box.get("text", "")
    mcp_check(result, "L_headers_are_read_as_http_defines_them",
              ran_repeated == 0 and "Created group" in padded
              and "-32020" in repeated["Mcp-Method"] and "-32020" in repeated["Mcp-Name"]
              and " 400 " in repeated["Host"] and " 403 " in repeated["Origin"],
              {"repeated": {k: v[-200:] for k, v in repeated.items()},
               "queued": ran_repeated, "padded": padded[-200:]})

    # ----- M ---------------------------------------------------------
    gone = socket.create_connection(("127.0.0.1", port), timeout=5.0)
    gone.sendall(("POST /mcp HTTP/1.1\r\n" + "".join(
        "%s: %s\r\n" % item for item in one)
        + "Content-Length: %d\r\n\r\n%s" % (len(payload70), payload70)).encode())
    deadline = time.time() + 10.0
    while not ts._mcp_task_queue and time.time() < deadline:
        time.sleep(0.01)
    waiting = len(ts._mcp_task_queue)
    gone.sendall(b"\r\n")
    time.sleep(0.3)
    still_waiting = len(ts._mcp_task_queue)
    gone.close()
    deadline = time.time() + 5.0
    while ts._mcp_task_queue and time.time() < deadline:
        time.sleep(0.01)
    left = len(ts._mcp_task_queue)
    ts._mcp_task_queue.clear()
    mcp_check(result, "M_bytes_after_a_request_do_not_hide_a_disconnect",
              (waiting, still_waiting, left) == (1, 1, 0),
              {"waiting": waiting, "still_waiting": still_waiting, "left": left})

    # ----- N ---------------------------------------------------------
    long_count, _ = mcp_call(pkg, url, "prompts/get",
                             {"name": "run_simulation",
                              "arguments": {"frames": "9" * 5000}}, request_id=71)
    fine, _ = mcp_call(pkg, url, "prompts/get",
                       {"name": "run_simulation", "arguments": {"frames": "250"}},
                       request_id=72)
    mcp_check(result, "N_an_impossible_frame_count_is_invalid_params",
              (long_count.get("error") or {}).get("code") == -32602
              and "250 frames" in json.dumps(fine),
              {"long": str(long_count)[:200], "fine": str(fine)[:200]})

    # ----- G ---------------------------------------------------------
    http = module("mcp.http_handler")
    bound = getattr(http, "_REQUEST_READ_SECONDS", None)
    http._REQUEST_READ_SECONDS = 1.5

    def stall(first, then=(), every=0.4):
        # Seconds until the server lets go, and what it said.
        client = socket.create_connection(("127.0.0.1", port), timeout=every)
        started = time.time()
        client.sendall(first.encode())
        pieces = list(then)
        data = b""
        while time.time() - started < 6.0:
            try:
                chunk = client.recv(4096)
                if not chunk:
                    break
                data += chunk
            except socket.timeout:
                if pieces:
                    try:
                        client.sendall(pieces.pop(0).encode())
                    except OSError:
                        break
            except OSError:
                break
        client.close()
        text = data.decode("utf-8", "replace")
        return round(time.time() - started, 1), text[:15] + " ... " + text[-120:]

    try:
        stalled = {
            "nothing": stall(""),
            "headers": stall("POST /mcp HTTP/1.1\r\nHost: 127.0.0.1\r\n"),
            "body": stall(head + "Content-Length: %d\r\n\r\n%s"
                          % (len(payload), payload[:10])),
            "dribble": stall(head + "Content-Length: 4000\r\n\r\n", ["x"] * 20),
        }
        # A call and a stream that both outlast the bound.
        listener_stream = socket.create_connection(("127.0.0.1", port), timeout=5.0)
        listen_body, listen_headers = mcp_build(
            "subscriptions/listen", {"notifications": {}}, 51)
        listen_payload = json.dumps(listen_body)
        listener_stream.sendall((
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1\r\n" + "".join(
                "%s: %s\r\n" % item for item in listen_headers.items())
            + "Content-Length: %d\r\n\r\n%s"
            % (len(listen_payload), listen_payload)).encode())

        def slow(args):
            time.sleep(3.0)
            return {"status": "success", "slow": True}

        registry["get_scene_info"]["func"] = slow
        try:
            long_call, _ = mcp_call(pkg, url, "tools/call",
                                    {"name": "get_scene_info", "arguments": {}},
                                    request_id=52, timeout=15.0)
        finally:
            registry["get_scene_info"]["func"] = real
        listener_stream.settimeout(0.5)
        stream_open = False
        try:
            while listener_stream.recv(4096):
                pass
        except socket.timeout:
            stream_open = True
        listener_stream.close()
    finally:
        http._REQUEST_READ_SECONDS = bound
    mcp_check(result, "G_a_stalled_request_is_given_up",
              all(seconds < 4.0 for seconds, _ in stalled.values())
              and "408" in stalled["body"][1]
              and "slow" in json.dumps(long_call) and stream_open,
              {"stalled": stalled, "long_call": str(long_call)[:200],
               "stream_open": stream_open})

    # ----- P ---------------------------------------------------------
    header_bound = getattr(http, "_HEADER_READ_SECONDS", None)
    body_bound = http._REQUEST_READ_SECONDS
    http._HEADER_READ_SECONDS = 1.0
    http._REQUEST_READ_SECONDS = 5.0
    try:
        silent = stall("")
        half = stall("POST /mcp HTTP/1.1\r\nHost: 127.0.0.1\r\n")
        dribble = stall("POST /mcp HTTP/1.1\r\n", ["X: y\r\n"] * 20, every=0.3)
        # Headers whole, body still coming: alive past the header bound.
        body_slow = stall(head + "Content-Length: 4000\r\n\r\n", ["x"] * 20,
                          every=0.3)
    finally:
        http._HEADER_READ_SECONDS = header_bound
        http._REQUEST_READ_SECONDS = body_bound
    mcp_check(result, "P_a_silent_client_gives_up_its_slot_at_the_header_bound",
              silent[0] < 2.5 and half[0] < 2.5 and dribble[0] < 2.5
              and body_slow[0] > 3.0,
              {"silent": silent, "half": half, "dribble": dribble,
               "body_slow": body_slow})

    # ----- I ---------------------------------------------------------
    ceiling = http._TOOL_CALL_MAX_SECONDS
    http._TOOL_CALL_MAX_SECONDS = 1.5
    ran = []

    def counted(args):
        ran.append(time.time())
        time.sleep(3.0)
        return {"status": "success"}

    registry["get_scene_info"]["func"] = counted
    try:
        def ceiling_call(request_id, pump):
            box = {}
            body, headers = mcp_build(
                "tools/call", {"name": "get_scene_info", "arguments": {}},
                request_id)
            headers["Accept"] = "application/json"

            def send():
                request = urllib.request.Request(
                    url, data=json.dumps(body).encode(), method="POST",
                    headers=headers)
                with urllib.request.urlopen(request, timeout=15) as response:
                    box["body"] = response.read().decode()

            thread = threading.Thread(target=send, daemon=True)
            thread.start()
            deadline = time.time() + 12
            while thread.is_alive() and time.time() < deadline:
                if pump:
                    ts.process_mcp_tasks()
                time.sleep(0.01)
            return box.get("body", "")

        # Nothing drains the queue: the call is still waiting at the ceiling.
        queued = ceiling_call(60, pump=False)
        ts.process_mcp_tasks()
        never = len(ran)
        # The main thread runs it, and is still in it at the ceiling.
        running = ceiling_call(61, pump=True)
    finally:
        registry["get_scene_info"]["func"] = real
        http._TOOL_CALL_MAX_SECONDS = ceiling
    mcp_check(result, "I_a_call_past_the_ceiling_says_whether_it_ran",
              "It never started" in queued and "will not run" in queued
              and never == 0 and len(ran) == 1
              and "may still be running" in running
              and "never started" not in running,
              {"queued": queued[-300:], "never": never, "running": running[-300:]})

    # ----- J ---------------------------------------------------------
    write_bound = http._WRITE_SECONDS
    http._WRITE_SECONDS = 1.0
    registry["get_scene_info"]["func"] = lambda args: {
        "status": "success", "big": "x" * (32 * 1024 * 1024)}
    try:
        body, headers = mcp_build(
            "tools/call", {"name": "get_scene_info", "arguments": {}}, 62)
        payload62 = json.dumps(body)
        before_threads = set(threading.enumerate())
        client = socket.socket()
        client.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        client.connect(("127.0.0.1", port))
        client.sendall((
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1\r\n" + "".join(
                "%s: %s\r\n" % item for item in headers.items())
            + "Content-Length: %d\r\n\r\n%s"
            % (len(payload62), payload62)).encode())
        deadline = time.time() + 10
        while not ts._mcp_task_queue and time.time() < deadline:
            time.sleep(0.01)
        serving = [t for t in threading.enumerate() if t not in before_threads]
        ts.process_mcp_tasks()
        for thread in serving:
            thread.join(8.0)
        held = [t.name for t in serving if t.is_alive()]
        client.close()
    finally:
        registry["get_scene_info"]["func"] = real
        http._WRITE_SECONDS = write_bound
    mcp_check(result, "J_a_client_that_reads_nothing_is_dropped",
              bool(serving) and not held, {"serving": len(serving), "held": held})

    # ----- D ---------------------------------------------------------
    def session_id():
        reply = mcp_post(url, {"jsonrpc": "2.0", "id": 40, "method": "initialize",
                               "params": {"protocolVersion": MCP_LEGACY_VERSION,
                                          "capabilities": {},
                                          "clientInfo": {"name": "rig", "version": "0"}}},
                         {"Content-Type": "application/json", "Accept": "application/json"})
        return {k.lower(): v for k, v in reply["headers"].items()}["mcp-session-id"]

    def two_streams(sid):
        streams = []
        for _ in range(2):
            client = socket.create_connection(("127.0.0.1", port), timeout=5.0)
            client.sendall(("GET /mcp HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                            "Accept: text/event-stream\r\nMcp-Session-Id: %s\r\n\r\n"
                            % sid).encode())
            assert b"200" in client.recv(4096)
            streams.append(client)
        time.sleep(0.3)
        return streams

    def closed_within(streams, seconds):
        deadline = time.time() + seconds
        ended = []
        for client in streams:
            client.settimeout(max(0.01, deadline - time.time()))
            try:
                while client.recv(4096):
                    pass
                ended.append(True)
            except OSError:
                ended.append(False)
            client.close()
        return ended

    import threading as _threading

    took = []
    barrier = _threading.Barrier(60)

    def connect_once():
        barrier.wait()
        started = time.time()
        client = socket.create_connection(("127.0.0.1", port), timeout=10)
        took.append(time.time() - started)
        client.close()

    clients = [_threading.Thread(target=connect_once) for _ in range(60)]
    for client in clients:
        client.start()
    for client in clients:
        client.join()
    mcp_check(result, "O_a_burst_of_clients_is_taken_at_once",
              len(took) == 60 and max(took) < 0.9,
              {"connected": len(took), "slowest_s": round(max(took or [0]), 3)})

    first = session_id()
    streams = two_streams(first)
    status = mcp_verb(url, "DELETE", {"Mcp-Session-Id": first})["status"]
    on_delete = closed_within(streams, 3.0)
    streams = two_streams(session_id())
    mcp_mod.stop_mcp_server()
    on_stop = closed_within(streams, 3.0)
    mcp_check(result, "D_ending_a_session_ends_every_stream",
              status == 204 and on_delete == [True, True] and on_stop == [True, True],
              {"delete": status, "on_delete": on_delete, "on_stop": on_stop})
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
