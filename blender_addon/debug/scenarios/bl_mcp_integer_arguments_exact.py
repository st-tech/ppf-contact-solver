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
#   C. text_reads_as_the_prompt_reads_it: set_console_max_lines with text
#      "+250", " 250", "2_50", full-width "２５０" and Arabic-Indic "٢٥٠" is
#      refused and leaves Max Console Lines as it was, as the prompt's
#      'frames' refuses the same text; "250" still sets 250, and the prompt
#      reads "0120" and "120" alike.
#   D. operator_reads_the_same_text: zozo_contact_solver.set (behind
#      solver.param) refuses the same texts for Max Console Lines, and a
#      Preview Resolution of (4.5, 8, 8), which it truncated to 4; "260" and
#      (6, 8, 8) still set.
#
# Background (C, D): tool arguments read text with int(), which takes a sign,
# spaces, "_" and the digits of every script, while the prompt took ASCII
# digits only, so one text named a number through one route and was refused
# through the other; the operator truncated a fractional array element.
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

    # (text for Max Console Lines, the same spelling for a frame count)
    odd_pairs = [("+250", "+120"), (" 250", " 120"), ("2_50", "1_20"),
                 ("\uff12\uff15\uff10", "\uff11\uff12\uff10"),
                 ("\u0662\u0665\u0660", "\u0661\u0662\u0660")]
    odd = [tool_text for tool_text, _ in odd_pairs]
    prompts = __import__(pkg + ".mcp.prompts", fromlist=["get_prompt"])

    def prompt_frames(text):
        try:
            got = prompts.get_prompt("run_simulation", {"frames": text})
        except Exception as exc:  # noqa: BLE001 - a refusal is the answer
            return "refused: " + type(exc).__name__
        return "read: ok" if got else "read: nothing"

    state.max_console_lines = 200
    text = {}
    for value, frames in odd_pairs:
        text[value] = {
            "tool": call("set_console_max_lines", max_console_lines=value).get("status"),
            "after": int(state.max_console_lines),
            "prompt": prompt_frames(frames),
        }
    text["250"] = {"tool": call("set_console_max_lines", max_console_lines="250").get("status"),
                   "after": int(state.max_console_lines)}
    text["prompt 0120"] = prompt_frames("0120")
    text["prompt 120"] = prompt_frames("120")
    result["checks"]["C_text_reads_as_the_prompt_reads_it"] = {
        "ok": all(text[v]["tool"] == "error" and text[v]["after"] == 200
                  and text[v]["prompt"].startswith("refused") for v in odd)
        and text["250"] == {"tool": "success", "after": 250}
        and text["prompt 0120"] == text["prompt 120"] == "read: ok",
        "details": text,
    }

    def op_set(key, value):
        try:
            return sorted(bpy.ops.zozo_contact_solver.set(key=key, value=value))[0]
        except RuntimeError as exc:
            return "refused: " + str(exc)[:80]

    state.max_console_lines = 200
    ops = {}
    for value in odd:
        ops[value] = {"op": op_set("max_console_lines", value),
                      "after": int(state.max_console_lines)}
    ops["260"] = {"op": op_set("max_console_lines", "260"),
                  "after": int(state.max_console_lines)}
    state.force_field_preview_resolution = (8, 8, 8)
    ops["fraction"] = {"op": op_set("force_field_preview_resolution", "(4.5, 8, 8)"),
                       "after": list(state.force_field_preview_resolution)}
    ops["whole"] = {"op": op_set("force_field_preview_resolution", "(6, 8, 8)"),
                    "after": list(state.force_field_preview_resolution)}
    result["checks"]["D_operator_reads_the_same_text"] = {
        "ok": all(ops[v]["op"].startswith("refused") and ops[v]["after"] == 200 for v in odd)
        and ops["260"] == {"op": "FINISHED", "after": 260}
        and ops["fraction"]["op"].startswith("refused")
        and ops["fraction"]["after"] == [8, 8, 8]
        and ops["whole"] == {"op": "FINISHED", "after": [6, 8, 8]},
        "details": ops,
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
