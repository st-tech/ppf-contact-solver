# File: scenarios/bl_mcp_show_console_headless.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# show_console in a Blender with no window (--background, the Windows CI leg).
#
# Background: the tool opens a new window for the console. Without a window
# system Blender answers "wm.window_new.poll() failed, context is incorrect",
# which names neither the cause nor what to do. The call must be refused for
# the real reason, and must open no window.
#
#   A. headless_show_console_names_background: in --background the reply is an
#      error naming --background, and the window count is unchanged. In a
#      Blender with a window the scenario has nothing to check (the tool
#      opens a window there) and passes.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)

_DRIVER = r"""
import bpy, traceback

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    decorators = __import__(pkg + ".mcp.decorators", fromlist=["get_handler_registry"])
    registry = decorators.get_handler_registry()
    if bpy.app.background:
        windows = len(bpy.context.window_manager.windows)
        reply = registry["show_console"]["func"]({})
        result["checks"]["A_headless_show_console_names_background"] = {
            "ok": reply.get("status") == "error"
            and "--background" in reply.get("message", "")
            and "poll()" not in reply.get("message", "")
            and len(bpy.context.window_manager.windows) == windows,
            "details": {"reply": reply},
        }
    else:
        result["checks"]["A_headless_show_console_names_background"] = {
            "ok": True, "details": {"skipped": "this Blender has a window"},
        }
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
