# File: scenarios/bl_mcp_listens_on_both_loopbacks.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The MCP server answers on 127.0.0.1 and on ::1 at the same port, because a
# client that resolves `localhost` to ::1 first and does not fall back got
# ECONNREFUSED from the IPv4-only listener the docs' URL pointed it at.
#
#   A. ``ipv6_answers_a_tool_call`` -- a tool call over http://[::1]:PORT/mcp
#      is answered, and get_connection_info reports both addresses (on a host
#      with no IPv6 it reports IPv4 only and says why in ipv6_note).
#   B. ``a_taken_port_is_refused_on_ipv6_alone`` -- a program holding the port
#      on ::1 only makes the Start refuse, leaving the server stopped and the
#      IPv4 side unbound too.
#   D. ``a_wildcard_listener_holds_the_port_on_both_families`` -- a program
#      listening on 0.0.0.0 (or on [::]) makes the Start refuse, where a
#      loopback bind would succeed beside it (Windows).
#   C. ``stop_closes_both_and_leaks_no_thread`` -- after Stop both addresses
#      refuse connections and the thread count is what it was before Start.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

BACKENDS = ("real",)

NEEDS_BLENDER = True

PLATFORMS = ("linux", "win32")

# headless-ok: nothing here needs a window.

_DRIVER_BODY = r"""
import socket
import threading
import time
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})


def has_ipv6():
    try:
        with socket.socket(socket.AF_INET6) as probe:
            probe.bind(("::1", 0))
        return True
    except OSError:
        return False


def refused(family, host, port):
    with socket.socket(family) as s:
        s.settimeout(3)
        try:
            s.connect((host, port))
        except ConnectionRefusedError:
            return True
        except OSError:
            return False
    return False


try:
    v6 = has_ipv6()
    port = mcp_alloc_free_port()
    threads_before = set(threading.enumerate())
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url6 = "http://[::1]:%d/mcp" % actual_port
    url4 = "http://127.0.0.1:%d/mcp" % actual_port

    # ----- A --------------------------------------------------------
    via4, _ = mcp_tool(pkg, url4, "get_connection_info", {}, request_id=1)
    if v6:
        via6, _ = mcp_tool(pkg, url6, "get_connection_info", {}, request_id=2)
        shown = via6.get("mcp_server") or {}
        ok = (shown.get("listening") == ["127.0.0.1:%d" % actual_port,
                                         "[::1]:%d" % actual_port]
              and shown.get("ipv6_note") is None)
    else:
        shown = via4.get("mcp_server") or {}
        ok = (shown.get("listening") == ["127.0.0.1:%d" % actual_port]
              and bool(shown.get("ipv6_note")))
    mcp_check(result, "A_ipv6_answers_a_tool_call", ok,
              {"ipv6_host": v6, "mcp_server": shown})

    # ----- C (stop) -------------------------------------------------
    run_threads = [t for t in (mcp_mod.mcp_server.thread, mcp_mod.mcp_server.thread6)
                   if t is not None]
    mcp_mod.stop_mcp_server()
    # The threads of the run: its accept loops, and the ones that served its
    # connections. Stop ends the loops and leaves a connection's thread to
    # finish its own reply, so a thread count taken the moment Stop returns
    # reads one still finishing as a leak (it failed once in a loaded gate:
    # 4 against 3). A thread of the run is waited for, and a thread still
    # alive at the end is the leak.
    run_threads += [t for t in threading.enumerate()
                    if t not in threads_before
                    and "process_request_thread" in t.name]
    deadline = time.monotonic() + 5.0
    for t in run_threads:
        t.join(max(0.0, deadline - time.monotonic()))
    leaked = [t.name for t in run_threads if t.is_alive()]
    closed4 = refused(socket.AF_INET, "127.0.0.1", actual_port)
    closed6 = refused(socket.AF_INET6, "::1", actual_port) if v6 else True
    mcp_check(result, "C_stop_closes_both_and_leaks_no_thread",
              closed4 and closed6
              and not leaked,
              {"closed4": closed4, "closed6": closed6,
               "run_threads": len(run_threads), "leaked": leaked})

    # ----- B --------------------------------------------------------
    reload_mod = __import__(pkg + ".core.reload_server",
                            fromlist=["ReloadServer"])
    if v6:
        taken_port = mcp_alloc_free_port()
        holder = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
        holder.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
        holder.bind(("::1", taken_port))
        holder.listen(1)
        try:
            reply = reload_mod.ReloadServer(0)._start_mcp_server(taken_port)
            running = bool(mcp_mod.is_mcp_running())
            four_closed = refused(socket.AF_INET, "127.0.0.1", taken_port)
        finally:
            holder.close()
        mcp_check(result, "B_a_taken_port_is_refused_on_ipv6_alone",
                  reply.get("status") == "error"
                  and str(taken_port) in reply.get("error", "")
                  and not running and four_closed,
                  {"reply": reply, "running": running,
                   "four_closed": four_closed})
    else:
        mcp_check(result, "B_a_taken_port_is_refused_on_ipv6_alone", True,
                  {"skipped": "no IPv6 loopback on this host"})

    # ----- D --------------------------------------------------------
    # A wildcard listener holds the port on the system that lets a loopback
    # bind succeed beside it (Windows): the Start refuses it, on both families.
    wild = {}
    for label, family, host in (("v4_any", socket.AF_INET, "0.0.0.0"),
                                ("v6_any", socket.AF_INET6, "::")):
        if family == socket.AF_INET6 and not v6:
            continue
        taken_port = mcp_alloc_free_port()
        holder = socket.socket(family, socket.SOCK_STREAM)
        if family == socket.AF_INET6:
            holder.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
        try:
            holder.bind((host, taken_port))
            holder.listen(1)
            reply = reload_mod.ReloadServer(0)._start_mcp_server(taken_port)
            wild[label] = (reply.get("status"), bool(mcp_mod.is_mcp_running()))
        finally:
            holder.close()
    mcp_check(result, "D_a_wildcard_listener_holds_the_port_on_both_families",
              all(v == ("error", False) for v in wild.values()) and bool(wild),
              {"wild": wild})
except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
finally:
    try:
        mcp_mod.stop_mcp_server()
    except Exception:
        pass
"""


_DRIVER_TEMPLATE = ml.MCP_LIB + "\nimport importlib\nimport traceback\n" + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 120.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
