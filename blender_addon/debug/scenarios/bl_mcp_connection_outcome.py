# File: scenarios/bl_mcp_connection_outcome.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# How an MCP client learns that a connection attempt failed or that an open
# connection was lost.
#
# The connect tools return once the attempt has started. A failed attempt and
# a lost connection both leave the add-on offline with the reason in the
# engine's error, which the panel draws under the connection status. The one
# tool that answers while nothing is connected, get_connection_info, reported
# only "Disconnected", the same as a connection never tried, and
# get_remote_status refuses while offline, so the reason sat in the console
# alone.
#
#   A. failed_attempt_is_reported: a connect whose backend cannot be created
#      ends offline, and connection_status.error names why.
#   B. new_attempt_clears_it: the next connect to the rig's server is
#      connected with an empty error.
#   C. lost_connection_is_reported: a connection lost under an open
#      connection leaves connected false, status Disconnected, and
#      connection_status.error carrying the cause; get_remote_status refuses.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True
BACKENDS = ("real",)

_DRIVER_BODY = r"""
import time
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
PROJECT = "mcp_connection_outcome"

try:
    dh = DriverHelpers(pkg, result)
    decorators = __import__(pkg + ".mcp.decorators", fromlist=["get_handler_registry"])
    registry = decorators.get_handler_registry()
    runner_mod = __import__(pkg + ".core.effect_runner", fromlist=["create_backend"])

    def tool(name, arguments=None):
        return registry[name]["func"](arguments or {})

    def wait(predicate, timeout):
        deadline = time.time() + timeout
        while time.time() < deadline:
            dh.facade.engine.dispatch(dh.events.PollTick())
            dh.facade.tick()
            if predicate():
                return True
            time.sleep(0.05)
        return False

    def status():
        return tool("get_connection_info")["connection_status"]

    dh.reset_scene_to_pinned_plane(name="OutcomeSheet")
    dh.configure_state(project_name=PROJECT, frame_count=4)
    dh.com.set_project_name(PROJECT)
    root = dh.groups.get_addon_data(bpy.context.scene)
    device = dh.resolve_native_device(dh.platform_native()[2], LOCAL_PATH)

    # ----- A -----------------------------------------------------------------
    real_create = runner_mod.create_backend

    def refusing_create(backend_type, config):
        raise RuntimeError("rig host unreachable")

    runner_mod.create_backend = refusing_create
    try:
        answer = tool("connect_linux_native",
                      {"path": LOCAL_PATH, "port": SERVER_PORT, "device": device})
        failed = wait(lambda: not dh.com.is_connecting() and bool(dh.com.error), 30.0)
    finally:
        runner_mod.create_backend = real_create
    after = status()
    dh.record("A_failed_attempt_is_reported",
              answer.get("status") == "success" and failed
              and after.get("connected") is False
              and "rig host unreachable" in after.get("error", ""),
              {"answer": answer, "status": after})

    # ----- B -----------------------------------------------------------------
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=PROJECT)
    after = status()
    dh.record("B_new_attempt_clears_it",
              after.get("connected") is True and after.get("error") == "",
              {"status": after})

    # ----- C -----------------------------------------------------------------
    dh.facade.engine.dispatch(dh.events.ConnectionLost(cause="rig link dropped"))
    wait(lambda: not dh.com.is_connected(), 30.0)
    after = status()
    remote = tool("get_remote_status")
    dh.record("C_lost_connection_is_reported",
              after.get("connected") is False
              and after.get("status") == "Disconnected"
              and "rig link dropped" in after.get("error", "")
              and remote.get("status") == "error",
              {"status": after, "remote": remote})


except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return dl.DRIVER_LIB + (
        _DRIVER_BODY
        .replace("<<LOCAL_PATH>>", REPO_ROOT_POSIX)
        .replace("<<SERVER_PORT>>", str(ctx.server_port))
    )


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 300.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
