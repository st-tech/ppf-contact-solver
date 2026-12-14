# File: scenarios/bl_mcp_staged_tools_headless.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# With no event loop to tick an operator, an MCP tool that encodes answers
# inside the pump that took it, with the reply and upload of the handler
# called directly. The Windows leg runs this; bl_mcp_staged_tools_yield covers
# the interface, where the same call answers later.
#
# Subtests (the server is a stub: nothing is solved):
#   A. answers_in_the_pump: each tool posted and pumped once. A background
#      Blender is pumped as the console timer pumps, deferrable; the rig's
#      windowed legs, where that pump would answer later, pump as a driver
#      does.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from .bl_mcp_staged_tools_yield import STUB


NEEDS_BLENDER = True

# Tools and encodes; the server is stubbed in the driver.
BACKENDS = ("real",)


_DRIVER_BODY = STUB + r"""
rows = {}
try:
    setup_scene()
    for tool, args, _ in TOOLS:
        prepare(tool)
        args = call_args(tool, args)
        expected = inline(tool, args)
        prepare(tool)
        task = post(tool, args)
        task_system.process_mcp_tasks(deferrable=bpy.app.background)
        found, reply = task_system.try_get_mcp_result(task)
        rows[tool] = {
            "found": found,
            "same": (reply, list(sent), len(ran), list(resumed)) == expected,
            "status": (reply or {}).get("status"), "reply": reply,
        }
    dh.record(
        "A_answers_in_the_pump",
        len(rows) == len(TOOLS) and all(
            v["found"] and v["same"] and v["status"] == "success"
            for v in rows.values()),
        rows,
    )
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
