# File: scenarios/bl_mcp_pin_keyframe_waits_for_render.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Make Keyframe on a pin, and its tool add_pin_keyframe, wait for Render
# Animation as they wait for a bake and a capture.
#
# Background: the buttons that key "the current frame" poll on
# poll_timeline_idle, which refuses while a bake, a capture or Render
# Animation steps the frame. Make Keyframe on a pin polled on
# scene_job_refusal, which leaves Render Animation out, so a key made during a
# Debug Render (from the panel or over MCP, which runs the operator) landed on
# whatever frame the render was on.
#
#   A. button_waits_for_render -- while a Debug Render runs, the Make Keyframe
#      poll is false.
#   B. tool_waits_for_render -- add_pin_keyframe over MCP is refused naming
#      the render, and the mesh carries no key read back from Blender.
#   C. tool_keys_after -- with the render over, add_pin_keyframe keys the
#      current frame, read back from the mesh's fcurves.
#
# No server, no solver, no render: the render's running flag is set by hand.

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
                               request_id=request_id, timeout=60.0)
    if "error" in envelope:
        return {}, True, str(envelope["error"])
    res = envelope.get("result") or {}
    text = " ".join(c.get("text", "") for c in res.get("content") or []
                    if isinstance(c, dict))
    return mcp_tool_payload(envelope), bool(res.get("isError")), text


def keyed_frames(obj):
    ad = obj.data.animation_data
    if ad is None or ad.action is None:
        return []
    frames = set()
    for layer in getattr(ad.action, "layers", []):
        for strip in layer.strips:
            for bag in strip.channelbags:
                for fc in bag.fcurves:
                    frames |= {int(k.co[0]) for k in fc.keyframe_points}
    for fc in getattr(ad.action, "fcurves", []) or []:
        frames |= {int(k.co[0]) for k in fc.keyframe_points}
    return sorted(frames)


try:
    debug_ops = __import__(pkg + ".ui.debug_ops", fromlist=["x"])
    pin_ops = __import__(pkg + ".ui.dynamics.pin_ops", fromlist=["x"])
    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.ops.mesh.primitive_plane_add(size=1.0)
    plane = bpy.context.active_object
    plane.name = "KeyPlane"
    plane.vertex_groups.new(name="corner").add([0], 1.0, "REPLACE")
    created, _raw = mcp_tool(pkg, url, "create_group", {"name": "Cloth", "type": "SHELL"},
                             request_id=1)
    uuid = created.get("group_uuid") or (created.get("group") or {}).get("uuid")
    mcp_tool(pkg, url, "add_objects_to_group",
             {"group_uuid": uuid, "object_names": ["KeyPlane"]}, request_id=2)
    mcp_tool(pkg, url, "add_pin_vertex_group",
             {"group_uuid": uuid, "vertex_group_identifier": "KeyPlane::corner"},
             request_id=3)
    bpy.context.scene.frame_set(7)
    args = {"group_uuid": uuid, "vertex_group_identifier": "KeyPlane::corner"}

    debug_ops._render_anim_state["running"] = True
    try:
        busy_poll = bool(pin_ops.OBJECT_OT_MakePinKeyframe.poll(bpy.context))
        _p, refused, text = call(url, "add_pin_keyframe", args, 4)
        busy_keys = keyed_frames(plane)
    finally:
        debug_ops._render_anim_state["running"] = False

    mcp_check(result, "A_button_waits_for_render", not busy_poll, {"poll": busy_poll})
    mcp_check(result, "B_tool_waits_for_render",
              refused and "render" in text.lower() and busy_keys == [],
              {"refused": refused, "text": text[:300], "keys": busy_keys})

    _p, refused, text = call(url, "add_pin_keyframe", args, 5)
    keys = keyed_frames(plane)
    mcp_check(result, "C_tool_keys_after", not refused and keys == [7],
              {"refused": refused, "text": text[:300], "keys": keys})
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
