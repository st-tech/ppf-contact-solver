# File: scenarios/bl_mcp_reload_at_connection_cap.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# An add-on reload while the MCP server holds as many connections as it
# serves (http_handler._MAX_CONNECTIONS), with one more client waiting in the
# listen queue: the reload stops that run, whose accept loop is waiting for a
# free slot, and the restarted server takes the same port.
#
#   A. a_reload_with_the_cap_full_releases_everything: the server is up again
#      on the same port within ten seconds of the reload; the waiting client
#      is not served by the stopped run; a new client is answered at once;
#      the connections the old run accepted are answered 503 with the stopped
#      message; and once their clients close, no request thread of the old
#      run is left.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)

# The restart after a reload is a timer, which needs Blender's event loop:
# left out where Blender runs --background (the Windows CI leg).
NEEDS_EVENT_LOOP = True

# macOS runners block loopback HTTP to Blender's in-process MCP server.
PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
import importlib
import sys
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})


def failed(exc):
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())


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


def request_threads(server):
    # The request threads of one run: socketserver names none, so they are
    # told by the server object their target belongs to.
    return [t for t in threading.enumerate()
            if getattr(getattr(t, "_target", None), "__self__", None) is server]


held = []
state = {}

try:
    http_mod = module("mcp.http_handler")
    state["saved_cap"] = http_mod._MAX_CONNECTIONS
    port, mcp_mod = mcp_start_server(pkg, mcp_alloc_free_port())
    http_mod._MAX_CONNECTIONS = 3

    def session():
        idle = [connect(port) for _ in range(3)]
        held.extend(idle)
        yield 0.4
        waiting = connect(port)
        held.append(waiting)
        waiting.sendall(post_bytes(port, "server/discover", 9))
        waiting.settimeout(0.6)
        try:
            early = waiting.recv(64)
        except socket.timeout:
            early = b""
        old_server = mcp_mod.get_mcp_server().server
        module("core.reload_server")._save_server_state_before_reload()
        started = time.time()
        bpy.ops.preferences.addon_disable(module=pkg)
        # The old module is gone with the reload: its cap goes back with it.
        http_mod._MAX_CONNECTIONS = state.pop("saved_cap")
        for name in [n for n in sys.modules if n == pkg or n.startswith(pkg + ".")]:
            del sys.modules[name]
        importlib.invalidate_caches()
        bpy.ops.preferences.addon_enable(module=pkg)
        new_mcp = module("mcp.mcp_server")
        while not new_mcp.is_mcp_running() and time.time() - started < 10.0:
            yield 0.1
        reload_s = time.time() - started
        up = new_mcp.is_mcp_running()
        new_port = new_mcp.get_mcp_server().port if up else None
        late = whole(waiting, 3.0)
        first = connect(port)
        held.append(first)
        first.sendall(post_bytes(port, "tools/list", 5))
        first_started = time.time()
        first_reply = whole(first)
        first_s = time.time() - first_started
        old_replies = []
        for sock in idle:
            sock.sendall(post_bytes(port, "tools/list", 6))
            old_replies.append(whole(sock))
            sock.close()
        stopped = module("mcp.listener").STOPPED_MESSAGE.encode("utf-8")
        waited = 0.0
        while request_threads(old_server) and waited < 3.0:
            waited += 0.05
            yield 0.05
        lingering = len(request_threads(old_server))
        mcp_check(result, "A_a_reload_with_the_cap_full_releases_everything",
                  early == b"" and up and new_port == port and reload_s < 10.0
                  and status(late) != 200
                  and status(first_reply) == 200 and first_s < 2.0
                  and all(status(x) == 503 and stopped in x for x in old_replies)
                  and lingering == 0,
                  {"answer_before_reload": early[:40].decode("latin-1"),
                   "up": up, "port": [port, new_port], "reload_s": round(reload_s, 2),
                   "waiting_client_got": late[:60].decode("latin-1"),
                   "new_client": first_reply[:40].decode("latin-1"),
                   "new_client_s": round(first_s, 3),
                   "old_connections": [x[:40].decode("latin-1") for x in old_replies],
                   "old_threads_left": lingering})

    steps = session()

    def finish():
        for sock in held:
            try:
                sock.close()
            except Exception:
                pass
        if "saved_cap" in state:
            http_mod._MAX_CONNECTIONS = state.pop("saved_cap")
        try:
            module("mcp.mcp_server").stop_mcp_server()
        except Exception:
            pass

    def advance():
        try:
            return next(steps)
        except StopIteration:
            pass
        except Exception as exc:
            failed(exc)
        finish()
        return None

    DEFERRED = advance
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return ml.MCP_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 120.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
