# File: scenarios/bl_servers_restart_on_their_ports.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# An add-on reload starts the local servers that were running again, about a
# second after the fresh import, and each comes back where its clients left
# it or not at all.
#
#   A_debug_server_back_on_its_port: the Add-on Local Debug Server, started
#      on a Port other than the default, is running after the reload on that
#      Port, and the instance of the old generation no longer holds it. It
#      came back on the default 8765, which on some hosts another program
#      holds (the reason the Port was changed), while the old generation's
#      listener kept answering on the Port with the replaced modules.
#   B_mcp_server_back_on_its_port: the MCP server comes back on the port it
#      listened on and answers tools/list there.
#   C_mcp_restart_refuses_a_taken_port: that port taken by another socket
#      while the add-on reloads, the MCP server stays stopped. It moved to a
#      neighbouring port, where a client configured with the Port reached
#      nothing, or another Blender that held it.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)

# The restart is a one-second timer, which needs Blender's event loop.
NEEDS_EVENT_LOOP = True

# macOS runners block loopback HTTP to Blender's in-process MCP server.
PLATFORMS = ("linux", "win32")

_CHECKS = (
    "A_debug_server_back_on_its_port",
    "B_mcp_server_back_on_its_port",
    "C_mcp_restart_refuses_a_taken_port",
)

_DRIVER_BODY = r"""
import importlib
import json
import socket
import sys
import time
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})


def failed(exc):
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())


def module(name):
    return importlib.import_module(pkg + "." + name)


def reload_addon(between=None):
    module("core.reload_server")._save_server_state_before_reload()
    bpy.ops.preferences.addon_disable(module=pkg)
    if between is not None:
        between()
    for name in [n for n in sys.modules if n == pkg or n.startswith(pkg + ".")]:
        del sys.modules[name]
    importlib.invalidate_caches()
    # A reload as slow as a loaded box's: longer than the margin a fixed wait
    # leaves for the restart register() puts off.
    time.sleep(2.5)
    bpy.ops.preferences.addon_enable(module=pkg)


def ping(port):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=5.0) as c:
            c.sendall(json.dumps({"command": "ping"}).encode())
            c.shutdown(socket.SHUT_WR)
            data = b""
            while True:
                chunk = c.recv(4096)
                if not chunk:
                    break
                data += chunk
        return json.loads(data.decode() or "{}")
    except Exception as exc:
        return {"error": repr(exc)}


def tools_listed(port):
    url = "http://127.0.0.1:%d/mcp" % port
    envelope, resp = mcp_call(pkg, url, "tools/list", {}, request_id=3)
    ok, why = mcp_envelope_ok(envelope, 3)
    return ok and bool((envelope.get("result") or {}).get("tools")), why


def session():
    debug_port = mcp_alloc_free_port()
    module("core.reload_server").start_reload_server(debug_port)
    old_debug = module("core.reload_server")._reload_server_instance
    mcp_port, _ = mcp_start_server(pkg, mcp_alloc_free_port())

    reload_addon()
    yield from mcp_wait_reload_settled(pkg)

    rs = module("core.reload_server")
    inst = rs._reload_server_instance
    reply = ping(debug_port)
    mcp_check(result, "A_debug_server_back_on_its_port",
              rs.get_reload_server_status() and inst is not old_debug
              and inst.port == debug_port and old_debug.socket is None
              and reply.get("status") == "ok",
              {"running": rs.get_reload_server_status(),
               "port": getattr(inst, "port", None), "wanted": debug_port,
               "old_still_listening": old_debug.socket is not None,
               "ping": reply})

    mcp_mod = module("mcp.mcp_server")
    running = bool(mcp_mod.is_mcp_running())
    port = mcp_mod.get_mcp_server().port if running else None
    listed, why = tools_listed(mcp_port) if running else (False, "not running")
    mcp_check(result, "B_mcp_server_back_on_its_port",
              running and port == mcp_port and listed,
              {"running": running, "port": port, "wanted": mcp_port, "why": why})

    holder = {}

    def take_port():
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        # POSIX only: past the TIME_WAIT the stopped server's connections
        # leave; on Windows it would bind beside a listener instead.
        if sys.platform != "win32":
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", mcp_port))
        s.listen(1)
        holder["socket"] = s

    try:
        if not running:
            mcp_start_server(pkg, mcp_port)
        reload_addon(take_port)
        yield from mcp_wait_reload_settled(pkg)
        mcp_mod = module("mcp.mcp_server")
        running = bool(mcp_mod.is_mcp_running())
        mcp_check(result, "C_mcp_restart_refuses_a_taken_port",
                  "socket" in holder and not running,
                  {"held": "socket" in holder, "running": running,
                   "port": mcp_mod.get_mcp_server().port if running else None,
                   "taken": mcp_port})
    finally:
        if "socket" in holder:
            holder["socket"].close()


try:
    steps = session()

    def advance():
        try:
            return next(steps)
        except StopIteration:
            pass
        except Exception as exc:
            failed(exc)
        for stop in (lambda: module("mcp.mcp_server").stop_mcp_server(),
                     lambda: module("core.reload_server").stop_reload_server()):
            try:
                stop()
            except Exception:
                pass
        return None

    DEFERRED = advance
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return ml.MCP_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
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
