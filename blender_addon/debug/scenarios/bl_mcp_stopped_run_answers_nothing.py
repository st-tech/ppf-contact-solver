# File: scenarios/bl_mcp_stopped_run_answers_nothing.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What a connection the MCP server accepted before Stop gets afterwards, and
# what a full connection cap holds across Stop.
# Stop does not end a connection it accepted, so the request on one can arrive
# after it. Such a request was served by the stopped run: tools/list answered
# from that run, a GET opened a stream on the next run's session, a DELETE
# ended one.
#
#   A. stop_is_prompt_with_the_cap_full: with the connection cap at three,
#      three idle connections and a fourth client waiting in the listen queue,
#      Stop returns within two seconds, and the waiting client is closed
#      unanswered rather than served by the stopped run.
#   B. a_stopped_run_answers_nothing: after Stop, then Start on the same port,
#      tools/list on a connection the first run accepted is answered 503 with
#      the stopped message, and a GET and a DELETE on such connections naming
#      the new run's session are 503 too and leave that session as it was. A
#      new connection is served.
#
# An add-on reload at the cap is bl_mcp_reload_at_connection_cap.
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
import importlib
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})


def module(name):
    return importlib.import_module(pkg + "." + name)


def connect(port):
    return socket.create_connection(("127.0.0.1", port), timeout=5.0)


def post_bytes(port, method, request_id):
    body, headers = mcp_build(method, {}, request_id=request_id)
    payload = json.dumps(body).encode("utf-8")
    lines = ["POST /mcp HTTP/1.1", "Host: 127.0.0.1:%d" % port,
             "Content-Length: %d" % len(payload)]
    lines += ["%s: %s" % item for item in headers.items()]
    return ("\r\n".join(lines) + "\r\n\r\n").encode("ascii") + payload


def session_bytes(verb, port, session_id):
    accept = "Accept: text/event-stream\r\n" if verb == "GET" else ""
    return ("%s /mcp HTTP/1.1\r\nHost: 127.0.0.1:%d\r\n%sMcp-Session-Id: %s\r\n"
            "MCP-Protocol-Version: %s\r\n\r\n"
            % (verb, port, accept, session_id, MCP_LEGACY_VERSION)).encode("ascii")


def whole(sock, seconds=5.0):
    sock.settimeout(seconds)
    data = b""
    try:
        while True:
            more = sock.recv(65536)
            if not more:
                break
            data += more
    except OSError as exc:
        data += ("<%s>" % type(exc).__name__).encode("ascii")
    return data


def status(data):
    try:
        return int(data.split(b" ", 2)[1])
    except Exception:
        return 0


def open_session(port):
    reply = mcp_post("http://127.0.0.1:%d/mcp" % port,
                     {"jsonrpc": "2.0", "id": 1, "method": "initialize",
                      "params": {"protocolVersion": MCP_LEGACY_VERSION,
                                 "capabilities": {},
                                 "clientInfo": {"name": "rig", "version": "0"}}},
                     {"Content-Type": "application/json", "Accept": "application/json"})
    return {k.lower(): v for k, v in reply["headers"].items()}["mcp-session-id"]


def fill(port):
    # Three idle connections at the cap, and a fourth client in the queue.
    idle = [connect(port) for _ in range(3)]
    time.sleep(0.4)
    waiting = connect(port)
    waiting.sendall(post_bytes(port, "server/discover", 9))
    waiting.settimeout(0.6)
    try:
        early = waiting.recv(64)
    except socket.timeout:
        early = b""
    return idle, waiting, early


held = []
saved_cap = None
try:
    http_mod = module("mcp.http_handler")
    saved_cap = http_mod._MAX_CONNECTIONS
    port, mcp_mod = mcp_start_server(pkg, mcp_alloc_free_port())
    http_mod._MAX_CONNECTIONS = 3

    # ----- A ---------------------------------------------------------
    idle, waiting, early = fill(port)
    held += idle + [waiting]
    started = time.time()
    mcp_mod.stop_mcp_server()
    stop_s = time.time() - started
    late = whole(waiting, 3.0)
    mcp_check(result, "A_stop_is_prompt_with_the_cap_full",
              early == b"" and stop_s < 2.0 and status(late) != 200,
              {"answer_before_stop": early[:40].decode("latin-1"),
               "stop_s": round(stop_s, 3),
               "waiting_client_got": late[:60].decode("latin-1")})

    # ----- B ---------------------------------------------------------
    http_mod._MAX_CONNECTIONS = saved_cap
    port, mcp_mod = mcp_start_server(pkg, port)
    session_id = open_session(port)
    sessions = module("mcp.sessions")
    later = sessions.get_session(session_id)
    replies = []
    for sock, request in zip(idle, [post_bytes(port, "tools/list", 3),
                                    session_bytes("GET", port, session_id),
                                    session_bytes("DELETE", port, session_id)]):
        sock.sendall(request)
        replies.append(whole(sock))
    fresh = connect(port)
    held.append(fresh)
    fresh.sendall(post_bytes(port, "tools/list", 4))
    fresh_reply = whole(fresh)
    stopped = module("mcp.listener").STOPPED_MESSAGE.encode("utf-8")
    mcp_check(result, "B_a_stopped_run_answers_nothing",
              all(status(x) == 503 and stopped in x for x in replies)
              and sessions.get_session(session_id) is later and later._streams == 0
              and status(fresh_reply) == 200,
              {"old_connections": [x[:40].decode("latin-1") for x in replies],
               "session_kept": sessions.get_session(session_id) is later,
               "streams_on_it": later._streams,
               "new_connection": fresh_reply[:40].decode("latin-1")})

except BaseException as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
finally:
    for sock in held:
        try:
            sock.close()
        except Exception:
            pass
    if saved_cap is not None:
        http_mod._MAX_CONNECTIONS = saved_cap
    try:
        module("mcp.mcp_server").stop_mcp_server()
    except Exception:
        pass
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return ml.MCP_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 120.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
