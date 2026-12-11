# File: scenarios/bl_mcp_stream_and_connection_caps.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What a client that opens many long-lived connections can make the MCP
# server hold. Each connection is a request thread, a few hundred kilobytes;
# unbounded, a few thousand streams took gigabytes in a second or two.
#
#   A. streams_past_the_cap_are_refused: with the stream cap at two, a listen
#      stream and a session GET stream open, and a third of either kind is
#      answered 503 naming the cap; nothing else is opened.
#   B. a_closed_stream_frees_its_place_at_once: the client closes one of the
#      two, and a new listen stream opens within three seconds, not after the
#      keep-alives (fifteen seconds each) that used to find the close.
#   C. connections_past_the_cap_wait: with the connection cap at three, three
#      idle connections are served and a fourth client's request gets no
#      answer while they last; when one closes, the fourth is answered.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)

# macOS runners block loopback HTTP to Blender's in-process MCP server.
PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})


def module(name):
    return __import__(pkg + "." + name, fromlist=["_"])


def raw(port, request, timeout=5.0):
    sock = socket.create_connection(("127.0.0.1", port), timeout=timeout)
    sock.sendall(request)
    return sock


def listen_request(port, request_id):
    body, headers = mcp_build("subscriptions/listen", {"notifications": {}},
                              request_id=request_id)
    payload = json.dumps(body).encode("utf-8")
    lines = ["POST /mcp HTTP/1.1", "Host: 127.0.0.1:%d" % port,
             "Content-Length: %d" % len(payload)]
    lines += ["%s: %s" % item for item in headers.items()]
    return ("\r\n".join(lines) + "\r\n\r\n").encode("ascii") + payload


def get_request(port, session_id):
    return ("GET /mcp HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nAccept: text/event-stream\r\n"
            "Mcp-Session-Id: %s\r\n\r\n" % (port, session_id)).encode("ascii")


def head_of(sock, whole):
    # The status line, and for a refusal (which closes) the whole reply.
    data = sock.recv(4096)
    if whole:
        try:
            while True:
                more = sock.recv(4096)
                if not more:
                    break
                data += more
        except OSError:
            pass
    return data


def status(data):
    try:
        return int(data.split(b" ", 2)[1])
    except Exception:
        return 0


subs = module("mcp.subscriptions")
http_mod = module("mcp.http_handler")
# Read through getattr, so code from before the caps fails on what is
# checked rather than on a missing name.
saved = (getattr(subs, "_MAX_STREAMS", None), getattr(http_mod, "_MAX_CONNECTIONS", None))


def open_streams():
    return getattr(subs, "_open_streams", 0)

held = []
try:
    port, _ = mcp_start_server(pkg, mcp_alloc_free_port())
    url = "http://127.0.0.1:%d/mcp" % port
    reply = mcp_post(url, {"jsonrpc": "2.0", "id": 1, "method": "initialize",
                           "params": {"protocolVersion": MCP_LEGACY_VERSION,
                                      "capabilities": {},
                                      "clientInfo": {"name": "rig", "version": "0"}}},
                     {"Content-Type": "application/json", "Accept": "application/json"})
    session_id = {k.lower(): v for k, v in reply["headers"].items()}["mcp-session-id"]

    # ----- A ---------------------------------------------------------
    subs._MAX_STREAMS = 2
    first = raw(port, listen_request(port, 1))
    held.append(first)
    first_status = status(head_of(first, False))
    second = raw(port, get_request(port, session_id))
    held.append(second)
    second_status = status(head_of(second, False))
    third = raw(port, listen_request(port, 3))
    held.append(third)
    third_reply = head_of(third, True)
    fourth = raw(port, get_request(port, session_id))
    held.append(fourth)
    fourth_reply = head_of(fourth, True)
    mcp_check(result, "A_streams_past_the_cap_are_refused",
              first_status == 200 and second_status == 200
              and status(third_reply) == 503 and status(fourth_reply) == 503
              and b"Too many open event streams" in third_reply
              and b"Too many open event streams" in fourth_reply
              and open_streams() == 2,
              {"opened": [first_status, second_status],
               "refused": [status(third_reply), status(fourth_reply)],
               "open": open_streams()})

    # ----- B ---------------------------------------------------------
    first.close()
    started = time.time()
    reopened = 0
    while time.time() - started < 3.0:
        again = raw(port, listen_request(port, 5))
        held.append(again)
        reopened = status(head_of(again, False))
        if reopened == 200:
            break
        time.sleep(0.2)
    mcp_check(result, "B_a_closed_stream_frees_its_place_at_once",
              reopened == 200,
              {"status": reopened, "after_s": round(time.time() - started, 2)})
    for sock in held:
        sock.close()
    held = []
    deadline = time.time() + 5.0
    while open_streams() and time.time() < deadline:
        time.sleep(0.05)
    subs._MAX_STREAMS = saved[0]

    # ----- C ---------------------------------------------------------
    http_mod._MAX_CONNECTIONS = 3
    idle = [socket.create_connection(("127.0.0.1", port), timeout=5.0) for _ in range(3)]
    held += idle
    time.sleep(0.3)
    body, headers = mcp_build("server/discover", {}, request_id=7)
    payload = json.dumps(body).encode("utf-8")
    lines = ["POST /mcp HTTP/1.1", "Host: 127.0.0.1:%d" % port,
             "Content-Length: %d" % len(payload)]
    lines += ["%s: %s" % item for item in headers.items()]
    waiting = raw(port, ("\r\n".join(lines) + "\r\n\r\n").encode("ascii") + payload)
    held.append(waiting)
    waiting.settimeout(0.8)
    try:
        early = waiting.recv(64)
    except socket.timeout:
        early = b""
    idle[0].close()
    waiting.settimeout(5.0)
    try:
        late = early or waiting.recv(64)
    except socket.timeout:
        late = b""
    mcp_check(result, "C_connections_past_the_cap_wait",
              early == b"" and status(late) == 200,
              {"before_a_slot_freed": early[:40].decode("latin-1"),
               "after": late[:40].decode("latin-1")})
except BaseException as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
finally:
    for sock in held:
        try:
            sock.close()
        except Exception:
            pass
    subs._MAX_STREAMS, http_mod._MAX_CONNECTIONS = saved
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return ml.MCP_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 120.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
