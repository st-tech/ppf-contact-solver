# File: scenarios/bl_mcp_set_current_frame.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# set_current_frame moves the timeline as scrubbing it does, over MCP.
#
#   A. moves_the_timeline: the scene is on the frame asked for, inside and
#      outside the playback range, and get_scene_info reports it.
#   B. tools_read_the_new_frame: add_pin_keyframe keys the frame just set.
#   C. negative_as_the_preference_says: frame 0 is taken; -1 is refused,
#      nothing moved, unless Allow Negative Frames is on.
#   D. past_the_timeline_refused: 1048575 and -10^12 are refused, nothing moved.
#   E. refused_during_a_scene_job: refused while the scene is being encoded.

from __future__ import annotations

from . import _driver_lib as dl
from . import _mcp_lib as m
from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_BODY = r"""
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    dh = DriverHelpers(pkg, result)
    progress = __import__(pkg + ".core.encode_progress", fromlist=["x"])
    groups = __import__(pkg + ".models.groups", fromlist=["x"])
    dh.reset_scene_to_pinned_plane(name="Sheet")
    dh.save_blend(PROBE_DIR, "mcp_current_frame.blend")
    dh.configure_state(project_name="current_frame", frame_count=10)
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add("Sheet")
    obj = bpy.data.objects["Sheet"]
    cloth.create_pin("Sheet", obj.vertex_groups[0].name)
    uuid = next(g.uuid for g in groups.iterate_active_object_groups(bpy.context.scene))
    scene = bpy.context.scene

    port, mcp_mod = mcp_start_server(pkg, mcp_alloc_free_port())
    url = "http://127.0.0.1:%d/mcp" % port

    def call(tool, args=None):
        envelope, _ = mcp_call(pkg, url, "tools/call",
                               {"name": tool, "arguments": args or {}})
        reply = envelope.get("result") or {}
        return {"error": bool(reply.get("isError")) or "error" in envelope,
                "payload": mcp_tool_payload(envelope), "raw": envelope}

    def move(frame):
        reply = call("set_current_frame", {"frame": frame})
        return {"refused": reply["error"], "scene": scene.frame_current,
                "reply": str(reply["payload"])[:200]}

    rows = [move(7), move(500)]
    info = call("get_scene_info")["payload"]["scene"]["frame_current"]
    dh.record("A_moves_the_timeline",
              [x["scene"] for x in rows] == [7, 500]
              and not any(x["refused"] for x in rows)
              and scene.frame_end < 500 and info == 500,
              {"rows": rows, "info": info})

    move(4)
    keyed = call("add_pin_keyframe", {
        "group_uuid": uuid,
        "vertex_group_identifier": "Sheet::" + obj.vertex_groups[0].name})
    frames = set()
    action = obj.data.animation_data.action if obj.data.animation_data else None
    if action is not None:
        for layer in action.layers:
            for strip in layer.strips:
                for bag in strip.channelbags:
                    for fc in bag.fcurves:
                        frames.update(round(k.co[0]) for k in fc.keyframe_points)
    dh.record("B_tools_read_the_new_frame",
              not keyed["error"] and frames == {4},
              {"reply": str(keyed["payload"])[:300], "frames": sorted(frames)})

    prefs = bpy.context.preferences.edit
    prefs.use_negative_frames = False
    zero, negative = move(0), move(-1)
    prefs.use_negative_frames = True
    allowed = move(-1)
    prefs.use_negative_frames = False
    dh.record("C_negative_as_the_preference_says",
              not zero["refused"] and zero["scene"] == 0
              and negative["refused"] and negative["scene"] == 0
              and not allowed["refused"] and allowed["scene"] == -1,
              {"zero": zero, "negative": negative, "allowed": allowed})

    move(3)
    last = move(1048574)
    move(3)
    past = move(1048575)
    before = move(-10**12)
    dh.record("D_past_the_timeline_refused",
              not last["refused"] and last["scene"] == 1048574
              and past["refused"] and past["scene"] == 3
              and before["refused"] and before["scene"] == 3,
              {"last": last, "past": past, "before": before})

    progress.begin(1, "rig")
    try:
        busy = move(9)
    finally:
        progress.end()
    after = move(9)
    dh.record("E_refused_during_a_scene_job",
              busy["refused"] and busy["scene"] == 3
              and "being encoded" in busy["reply"] + str(busy)
              and not after["refused"] and after["scene"] == 9,
              {"busy": busy, "after": after})
    mcp_mod.stop_mcp_server()
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + m.MCP_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
