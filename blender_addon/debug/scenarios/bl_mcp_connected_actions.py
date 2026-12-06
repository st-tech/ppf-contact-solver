# File: scenarios/bl_mcp_connected_actions.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The MCP tools for panel functions that act through a live connection,
# round-tripped against the rig's own server.
#
# ``bl_mcp_panel_actions`` covers these tools disconnected, where each one
# refuses or answers from state alone. Here they run for real: the scene is
# uploaded without a build and then built through the debug panel's two
# buttons, a shell command runs on the solver host (this machine, for the
# native connection the rig uses) and its result is read back, and the status
# and build tools report what the connection holds. One pinned unit plane
# keeps the build small. Nothing is simulated.
#
# The tools are called through the handler registry, so each call runs the
# validation and the connection gate an MCP call runs; the transport is
# covered by the other MCP scenarios.
#
# Assertions:
#   A. ``solver_builds_while_connected`` -- list_solver_builds reports this
#      tree's builds, with no refusal for the device the connection runs.
#   B. ``transfer_without_build_then_build`` -- debug_transfer_without_build
#      uploads the scene and leaves it waiting for a build, and
#      build_remote_scene then builds it to Ready to Run.
#   C. ``shell_command_result_reads_back`` -- execute_shell_command runs an
#      echo, and get_shell_command_result reports its exit code 0 and its
#      line of output.
#   D. ``remote_status_reports_the_connection`` -- get_remote_status, connected
#      and built, reports the session folder under the connection's root, no
#      crash kind, and no violations for a scene that built.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True

# RUNS ON THE REAL BACKEND: it builds a scene on the rig's server, which the
# frontend does for real, and never steps the solver.
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import time
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
PROJECT = "mcp_connected_actions"


try:
    dh = DriverHelpers(pkg, result)
    decorators = __import__(pkg + ".mcp.decorators", fromlist=["get_handler_registry"])
    registry = decorators.get_handler_registry()

    def tool(name, arguments=None):
        # What a tools/call runs: argument validation, the connection gate,
        # the handler, and the error mapping.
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

    plane = dh.reset_scene_to_pinned_plane(name="ConnectedSheet")
    root = dh.configure_state(project_name=PROJECT, frame_count=4)
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add(plane.name)
    cloth.create_pin(plane.name, "AllPin")
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=PROJECT)
    dh.log("connected")

    # ----- A. the builds, connected ---------------------------------------
    builds = tool("list_solver_builds")
    found = builds.get("builds") or {}
    device = root.ssh_state.native_device
    dh.record("A_solver_builds_while_connected",
              builds.get("status") == "success" and builds.get("location") == "local"
              and bool(found.get(device)) and builds.get("selection_refused") is None,
              {"builds": builds, "device": device})

    # ----- B. upload without a build, then build ----------------------------
    uploaded = tool("debug_transfer_without_build")
    waiting = wait(lambda: not dh.com.busy()
                   and dh.facade.engine.state.solver.name == "NO_BUILD", 60.0)
    after_upload = tool("get_remote_status")
    built = tool("build_remote_scene")
    ready = wait(lambda: not dh.com.busy()
                 and dh.facade.engine.state.solver.name in ("READY", "FAILED"), 120.0)
    after_build = tool("get_remote_status")
    dh.record("B_transfer_without_build_then_build",
              uploaded.get("status") == "success" and waiting
              and built.get("status") == "success" and ready
              and dh.facade.engine.state.solver.name == "READY",
              {"uploaded": uploaded, "after_upload": after_upload.get("current_status"),
               "built": built, "after_build": after_build.get("current_status"),
               "solver": dh.facade.engine.state.solver.name,
               "error": after_build.get("error")})

    # ----- C. a shell command and its result ----------------------------------
    sent = tool("execute_shell_command", {"shell_command": "echo mcp-shell-ok"})
    ran = wait(lambda: dh.com.exec_output is not None and not dh.com.busy(), 30.0)
    shell = tool("get_shell_command_result")
    dh.record("C_shell_command_result_reads_back",
              sent.get("status") == "success" and ran
              and shell.get("exit_code") == 0
              and any("mcp-shell-ok" in line for line in shell.get("stdout") or []),
              {"sent": sent, "result": shell})

    # ----- D. the status, connected and built ----------------------------------
    status = tool("get_remote_status")
    folder = status.get("session_folder") or ""
    dh.record("D_remote_status_reports_the_connection",
              status.get("status") == "success" and folder.endswith("/session")
              and folder.startswith(dh.com.normalized_remote_root())
              and status.get("crash_kind") == "" and status.get("violations") == []
              and isinstance(status.get("exemptions"), list),
              {"session_folder": folder, "crash_kind": status.get("crash_kind"),
               "violations": status.get("violations"),
               "remote_root": dh.com.normalized_remote_root()})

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
