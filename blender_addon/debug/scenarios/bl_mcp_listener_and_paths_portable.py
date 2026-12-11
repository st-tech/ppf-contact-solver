# File: scenarios/bl_mcp_listener_and_paths_portable.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Places the MCP server and its path arguments differ between systems, read
# back from what the running server and Blender hold (the Windows side is
# stood in for by addon_host_tests/_windows_differences_.py).
#
#   A. ``listener_lets_no_second_listener_in`` -- the server's socket carries
#      no SO_REUSEPORT (set after the bind and listen it only let a second
#      process bind the same port and take connections), and a second socket
#      that asks for it is refused with EADDRINUSE.
#   B. ``delete_log_names_the_file_as_the_system_does`` -- delete_log_file
#      takes the path the Console Log Export field holds in another spelling
#      (a doubled or a trailing "./" separator) and deletes that one file,
#      as the panel's Delete Log does; a different file is still refused.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

BACKENDS = ("real",)

NEEDS_BLENDER = True

PLATFORMS = ("linux", "win32")

# headless-ok: nothing here needs a window.

_DRIVER_BODY = r"""
import errno
import os
import socket
import tempfile
import time
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

_rid = [1000]


def call(name, args=None):
    _rid[0] += 1
    payload, _raw = mcp_tool(pkg, url, name, args or {}, request_id=_rid[0])
    return payload


try:
    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port

    # ----- A --------------------------------------------------------
    server = mcp_mod.get_mcp_server().server
    held = {}
    if hasattr(socket, "SO_REUSEPORT"):
        held["reuseport"] = server.socket.getsockopt(
            socket.SOL_SOCKET, socket.SO_REUSEPORT)
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind(("127.0.0.1", actual_port))
                probe.listen(1)
                held["second_listener"] = "bound"
            except OSError as exc:
                held["second_listener"] = errno.errorcode.get(exc.errno, str(exc))
        finally:
            probe.close()
        ok_a = held["reuseport"] == 0 and held["second_listener"] == "EADDRINUSE"
    else:
        # Windows: SO_REUSEADDR is what shares a port, and the probe sets it.
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind(("127.0.0.1", actual_port))
                probe.listen(1)
                held["second_listener"] = "bound"
            except OSError as exc:
                held["second_listener"] = errno.errorcode.get(exc.errno, str(exc))
        finally:
            probe.close()
        ok_a = held["second_listener"] != "bound"
    mcp_check(result, "A_listener_lets_no_second_listener_in", ok_a, held)

    # ----- B --------------------------------------------------------
    from importlib import import_module
    groups = import_module(pkg + ".models.groups")
    state = groups.get_addon_data(bpy.context.scene).state
    folder = tempfile.mkdtemp(prefix="bl_mcp_portable_")
    mine = os.path.join(folder, "mine.log")
    other = os.path.join(folder, "other.log")
    for path in (mine, other):
        with open(path, "w") as handle:
            handle.write("x\n")
    state.log_file_path = mine
    spelled = os.path.join(folder, ".", "mine.log")
    wrong = call("delete_log_file", {"log_file_path": other})
    survivors = (os.path.exists(mine), os.path.exists(other))
    right = call("delete_log_file", {"log_file_path": spelled})
    after = (os.path.exists(mine), os.path.exists(other))
    mcp_check(result, "B_delete_log_names_the_file_as_the_system_does",
              wrong.get("status") == "error" and survivors == (True, True)
              and right.get("status") == "success" and after == (False, True),
              {"wrong": wrong, "right": right, "survivors": survivors,
               "after": after, "spelled": spelled})
    state.log_file_path = ""
    mcp_mod.stop_mcp_server()

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = ml.MCP_LIB + "\nimport importlib\nimport traceback\n" + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 120.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
