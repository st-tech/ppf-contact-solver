# File: scenarios/bl_mcp_replies_match_their_claims.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What a tool's text says (description, schema, refusal) against what the
# call does, over the whole tool list so a tool added tomorrow is held to it.
#
#   A. add_curve_spline_states_its_minimum -- the points argument carries
#      minItems 2 and per-point 3 in its schema; one point is refused naming
#      add_curve_spline (not the Python API's add_spline) and "got 1"; a
#      two-number point is refused with "got 2"; two points are accepted and
#      report spline_index 0.
#   B. unnamed_group_messages_are_whole -- create_group and rename_group with
#      "" answer a message that does not end after a colon or quote an empty
#      pair of quotes as the whole name, and the unnamed group is described
#      as what the panel draws.
#   D. long_values_in_refusals_say_they_are_cut -- a 200-character text given
#      as the frames of the run_simulation prompt, and as an integer
#      argument of a tool, is refused with the first characters quoted and
#      the full length said, not a quoted prefix that reads as the value.
#   C. generated_not_found_refusals_name_the_value -- every tool taking a
#      group_uuid, called with a UUID no group has (and with ""), that refuses
#      with a "not found" / "No such" message names the value it was given
#      between quotes, with no gap where an empty value stood; the same for
#      every tool taking an object_name or object_names.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

BACKENDS = ("real",)
NEEDS_BLENDER = True
PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
import re

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

_rid = [900]
# Tools whose call would end the add-on's connection, the server or the
# process, or reach outside Blender.
SKIP = re.compile(
    r"^(connect|git_pull|install_|run_python_script|execute_shell|"
    r"force_terminate|compile_project|render_animation|populate_example|"
    r"reload|stop_mcp|start_remote|stop_remote|kill_other|run_simulation|"
    r"resume|debug_data|export_|capture_viewport|refresh_solver|"
    r"fetch_animation|migrate|run_uuid|transfer_data|build_remote|"
    r"update_remote|update_params|save_and_quit|terminate|debug_transfer|"
    r"disconnect|delete_remote|execute_server|set_connection|clear_solver|"
    r"delete_all_groups)")


def call(name, args=None):
    _rid[0] += 1
    payload, raw = mcp_tool(pkg, url, name, args or {}, request_id=_rid[0])
    return payload


try:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    bpy.ops.mesh.primitive_cube_add()
    bpy.context.object.name = "Block"

    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    tools = {t["name"]: t for t in __import__(
        pkg + ".mcp.tool_schemas", fromlist=["get_tools_list"]).get_tools_list()}

    # A
    pts = tools["add_curve_spline"]["inputSchema"]["properties"]["points"]
    call("create_curve", {"name": "Strand"})
    one = call("add_curve_spline", {"name": "Strand", "points": [[0, 0, 0]]})
    two_numbers = call("add_curve_spline", {"name": "Strand", "points": [[0, 0, 0], [1, 0]]})
    ok = call("add_curve_spline", {"name": "Strand", "points": [[0, 0, 0], [1, 0, 0]]})
    mcp_check(result, "A_add_curve_spline_states_its_minimum",
              pts.get("minItems") == 2
              and pts.get("items", {}).get("minItems") == 3
              and pts.get("items", {}).get("maxItems") == 3
              and "add_curve_spline needs at least 2" in str(one.get("message"))
              and "got 1" in str(one.get("message"))
              and "add_spline" not in str(one.get("message")).replace("add_curve_spline", "")
              and "got 2" in str(two_numbers.get("message"))
              and ok.get("spline_index") == 0,
              {"schema": pts, "one": one, "two_numbers": two_numbers, "ok": ok})

    # B
    made = call("create_group")
    renamed = call("rename_group", {"group_uuid": made["group_uuid"], "name": ""})
    named = call("rename_group", {"group_uuid": made["group_uuid"], "name": "Cloth"})
    texts = [made.get("message", ""), renamed.get("message", ""), named.get("message", "")]
    mcp_check(result, "B_unnamed_group_messages_are_whole",
              all(t.strip() and t.strip()[-1] not in ":'" for t in texts[:2])
              and "''" not in "".join(texts[:2])
              and "Group N" in texts[0]
              and "Cloth" in texts[2],
              {"messages": texts})

    # C
    def gaps(message, value):
        quoted = "'%s'" % value if value else "''"
        return quoted not in message or "  " in message
    offenders = []
    checked = 0
    for name, tool in sorted(tools.items()):
        if SKIP.match(name):
            continue
        props = tool["inputSchema"].get("properties", {})
        required = tool["inputSchema"].get("required", [])
        for arg in ("group_uuid", "object_name", "object_names"):
            if arg not in props:
                continue
            for value in ("no-such-xyz", ""):
                args = {}
                for req in required:
                    kind = props[req].get("type")
                    args[req] = ("x" if kind == "string" else
                                 [] if kind == "array" else
                                 0 if kind in ("integer", "number") else
                                 False if kind == "boolean" else {})
                if "group_uuid" in args and arg != "group_uuid":
                    args["group_uuid"] = made["group_uuid"]
                args[arg] = [value] if arg == "object_names" else value
                payload = call(name, args)
                message = str(payload.get("message", ""))
                if payload.get("status") != "error":
                    continue
                if not re.search(r"not found|No such|not active", message):
                    continue
                checked += 1
                if gaps(message, value):
                    offenders.append([name, arg, value, message[:160]])
    mcp_check(result, "C_generated_not_found_refusals_name_the_value",
              checked > 40 and not offenders,
              {"checked": checked, "offenders": offenders[:20]})

    # D
    long_text = "q" * 200
    envelope, _ = mcp_call(pkg, url, "prompts/get",
                           {"name": "run_simulation", "arguments": {"frames": long_text}},
                           request_id=990)
    prompt_message = str((envelope.get("error") or {}).get("message"))
    tool_reply = call("set_scene_parameters", {"frame_count": long_text})
    tool_message = str(tool_reply.get("message"))
    mcp_check(result, "D_long_values_in_refusals_say_they_are_cut",
              "(200 characters in all)" in prompt_message
              and "(200 characters in all)" in tool_message
              and long_text not in prompt_message + tool_message,
              {"prompt": prompt_message, "tool": tool_message})

    call("clear_merge_pairs")
    mcp_mod.stop_mcp_server()

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = ml.MCP_LIB + "\nimport traceback\n" + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 300.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
