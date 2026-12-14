# File: console.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Blender text editor integration for the console.
# Console class and singleton live in models.console; this module
# provides the Blender timer callback and registration.

import bpy  # pyright: ignore

from ..core.timer_failures import report_timer_failure, timer_step_ok
from ..core.utils import get_timer_wait_time
from ..models.console import console


def timer_callback():
    """Blender timer callback to process messages and MCP tasks.

    Each step runs under its own report: a console flush that raised must not
    end the timer, because Blender never calls a timer that raised again and
    no MCP tool call would be served for the rest of the session.
    """
    try:
        console.process_messages()
    except Exception as e:
        report_timer_failure("console flush", e)
    else:
        timer_step_ok("console flush")

    # Also process MCP tasks in the main thread
    wait = get_timer_wait_time()
    try:
        from ..mcp.task_system import process_mcp_tasks, timer_wait_time

        process_mcp_tasks(deferrable=True)
        wait = timer_wait_time(wait)
    except Exception as e:
        report_timer_failure("MCP task pump", e)
    else:
        timer_step_ok("MCP task pump")

    return wait


def register():
    """Register the console timer."""
    if not bpy.app.timers.is_registered(timer_callback):
        bpy.app.timers.register(timer_callback, persistent=True)


def unregister():
    """Unregister the console timer."""
    if bpy.app.timers.is_registered(timer_callback):
        bpy.app.timers.unregister(timer_callback)
