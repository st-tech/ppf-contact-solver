# File: scenarios/bl_mcp_integer_arguments_exact.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# An MCP argument that names an integer (a frame, a count, an index) is the
# integer the caller gave, or the call is refused and changes nothing.
#
# Background: the argument check converted a float with ``int()``, which
# truncates, and let a JSON boolean through as an integer. A call with 12.5
# acted on 12 and reported success, and ``true`` acted on 1.
#
#   A. scalar_fraction_refused: set_console_max_lines with 250.5 and with
#      true is refused and leaves Max Console Lines as it was, and 300.0
#      still sets 300.
#   B. frame_list_fraction_refused: set_save_checkpoint_frames with [12.5]
#      is refused and leaves the Save Checkpoints list as it was, and
#      [12.0, 20] still sets [12, 20].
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
    groups_mod = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])
    dec = __import__(pkg + ".mcp.decorators", fromlist=["get_handler_registry"])
    registry = dec.get_handler_registry()
    state = groups_mod.get_addon_data(bpy.context.scene).state

    def call(name, **args):
        return registry[name]["func"](args)

    state.max_console_lines = 200
    calls = {
        "fraction": call("set_console_max_lines", max_console_lines=250.5),
        "after_fraction": int(state.max_console_lines),
        "bool": call("set_console_max_lines", max_console_lines=True),
        "after_bool": int(state.max_console_lines),
        "whole_float": call("set_console_max_lines", max_console_lines=300.0),
        "after_whole_float": int(state.max_console_lines),
    }
    result["checks"]["A_scalar_fraction_refused"] = {
        "ok": calls["fraction"].get("status") == "error"
        and calls["after_fraction"] == 200
        and calls["bool"].get("status") == "error"
        and calls["after_bool"] == 200
        and calls["whole_float"].get("status") == "success"
        and calls["after_whole_float"] == 300,
        "details": calls,
    }

    def saved():
        return [int(item.frame) for item in state.save_checkpoint_frames]

    state.save_checkpoint_frames.clear()
    item = state.save_checkpoint_frames.add()
    item.frame = 40
    frames = {
        "fraction": call("set_save_checkpoint_frames", frames=[12.5]),
        "after_fraction": saved(),
        "whole": call("set_save_checkpoint_frames", frames=[12.0, 20]),
        "after_whole": saved(),
    }
    result["checks"]["B_frame_list_fraction_refused"] = {
        "ok": frames["fraction"].get("status") == "error"
        and frames["after_fraction"] == [40]
        and frames["whole"].get("status") == "success"
        and frames["after_whole"] == [12, 20],
        "details": frames,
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
