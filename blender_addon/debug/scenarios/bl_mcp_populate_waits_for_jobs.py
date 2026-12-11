# File: scenarios/bl_mcp_populate_waits_for_jobs.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Populate waits for a job that reads the scene across timer ticks, from the
# panel and over MCP alike.
#
# Background: Populate (the Examples panel's button and the populate_example
# tool) replaces objects and meshes by name and, into the current scene,
# clears the solver setup. Both ran while a bake, a capture, an encode,
# Render Animation or a Resolve run was reading the scene, which the buttons
# that rewrite a mesh already wait for.
#
#   A. button_waits_for_a_job -- while a pin capture runs, the poll of
#      examples.populate is false, bpy.ops refuses it, and the shared
#      populate_example() raises naming the capture; no scene is added.
#   B. tool_waits_for_a_job -- over MCP, populate_example is refused naming the
#      capture, and the scenes and objects read back from Blender are as before.
#   C. free_after -- with the job over, the poll is true and populate_example
#      over MCP adds the example's scene, read back from Blender.
#
# No server, no solver.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)

# macOS GitHub-hosted runners block loopback HTTP from urllib to Blender's
# in-process MCP server, so the rig does not select this scenario there.
PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
import traceback
result.setdefault("errors", [])
result.setdefault("checks", {})


def call(url, name, arguments, request_id):
    # (payload, refused, text) of one tools/call.
    envelope, _resp = mcp_call(pkg, url, "tools/call",
                               {"name": name, "arguments": arguments},
                               request_id=request_id, timeout=120.0)
    if "error" in envelope:
        return {}, True, str(envelope["error"])
    res = envelope.get("result") or {}
    text = " ".join(c.get("text", "") for c in res.get("content") or []
                    if isinstance(c, dict))
    return mcp_tool_payload(envelope), bool(res.get("isError")), text


def world():
    return (sorted(s.name for s in bpy.data.scenes),
            sorted(o.name for o in bpy.data.objects))


try:
    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    pins = imp(".ui.dynamics.pin_capture_ops")
    examples = imp(".ui.examples")
    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    small = {"mesh_res": 1, "n_stack": 1}

    before = world()
    pins._capture_job["active"] = True
    try:
        busy_poll = bool(bpy.ops.examples.populate.poll())
        try:
            bpy.ops.examples.populate("EXEC_DEFAULT")
            op_error = ""
        except RuntimeError as exc:
            op_error = str(exc)
        try:
            examples.populate_example(bpy.context, examples.find_example("cards"),
                                      small, "NEW")
            direct = ""
        except RuntimeError as exc:
            direct = str(exc)
        after_button = world()
        _p, refused, text = call(url, "populate_example",
                                 {"example": "cards", "parameters": small}, 2)
        after_tool = world()
    finally:
        pins._reset_job()

    mcp_check(result, "A_button_waits_for_a_job",
              not busy_poll and op_error != "" and "pin" in direct.lower()
              and after_button == before,
              {"poll": busy_poll, "operator_error": op_error[:300],
               "direct": direct[:300], "world": after_button, "before": before})
    mcp_check(result, "B_tool_waits_for_a_job",
              refused and "pin" in text.lower() and after_tool == before,
              {"refused": refused, "text": text[:300], "world": after_tool})

    free_poll = bool(bpy.ops.examples.populate.poll())
    done, refused, text = call(url, "populate_example",
                               {"example": "cards", "parameters": small}, 3)
    scenes = sorted(s.name for s in bpy.data.scenes)
    mcp_check(result, "C_free_after",
              free_poll and not refused and done.get("scene") in scenes
              and len(scenes) == len(before[0]) + 1
              and len(bpy.data.scenes[done["scene"]].objects) > 0,
              {"poll": free_poll, "refused": refused, "text": text[:300],
               "scenes": scenes})
    mcp_mod.stop_mcp_server()
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return ml.MCP_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
