# File: scenarios/bl_mcp_stop_tools_refuse_offline.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The MCP Terminate and Save and Quit tools refuse what the add-on refuses.
#
# Background: with no connection the add-on takes up no Terminate (there is
# no transport to send it on) and sends no Save and Quit, and the panel's
# Save and Quit button is greyed out. terminate_simulation and
# save_and_quit_simulation did not check, so each answered that it had
# initiated a request nothing sent.
#
#   A. terminate_refused_offline: terminate_simulation answers an error and
#      the add-on is still idle.
#   B. save_and_quit_refused_offline: save_and_quit_simulation answers an
#      error, as the Save and Quit button's poll is False.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    facade = imp(".core.facade")
    sim_tools = imp(".mcp.handlers.simulation")
    control = imp(".ui.solver_control_ops")
    com = facade.communicator
    engine = facade.engine

    offline = not com.is_connected()
    term = sim_tools.terminate_simulation({})
    busy_after = com.busy()
    result["checks"]["A_terminate_refused_offline"] = {
        "ok": offline and term.get("status") == "error" and not busy_after,
        "details": {"offline": offline, "reply": term,
                    "busy_after": busy_after},
    }

    poll = bool(control.SOLVER_OT_SaveAndQuit.poll(bpy.context))
    save = sim_tools.save_and_quit_simulation({})
    result["checks"]["B_save_and_quit_refused_offline"] = {
        "ok": offline and not poll and save.get("status") == "error",
        "details": {"offline": offline, "poll": poll, "reply": save},
    }
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
