# File: scenarios/bl_mcp_edits_under_pin_capture_and_render.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A pin capture is not written when its pin was given other vertices while it
# ran, and the snap waits for Render Animation and an encode.
#
# Background: the pin capture read the vertices a pin holds once, at its
# start. create_vertex_group with replace (or Create Pin Vertex Group over the
# same name, or Blender's own vertex group tools) could give the pin other
# vertices meanwhile, and the capture wrote the old vertices' motion as the
# pin's cache, played on the new ones; with the same count nothing later
# could tell. And the snap (Snap A to B, Re-snap, snap_to_vertices,
# resnap_merge_pair) waited on scene_job_refusal, which leaves Render
# Animation and a staged encode out: it snapped an object to where a Debug
# Render had stepped it, and moved it under an encode.
#
#   A. regrouped_pin_is_not_written -- create_vertex_group over MCP gives the
#      pin two other vertices mid-capture; the capture ends with the reason
#      and no cache exists, read back from Blender.
#   B. same_vertices_is_written -- create_vertex_group with replace and the
#      SAME vertices mid-capture changes nothing, and the capture writes.
#   F. follow_set_mid_capture -- set_pin_settings makes the pin follow a
#      surface mid-capture; the capture ends with the reason and writes
#      nothing. The capture's start refuses a following pin, and Follow
#      Surface refuses a captured one; only mid-job did both get through.
#   C. snap_waits_for_render -- while Render Animation runs, the Snap A to B
#      and Re-snap polls are false, snap_to_vertices and resnap_merge_pair are
#      refused naming it, and object A has not moved.
#   D. snap_waits_for_encode -- the same while an encode is staged.
#   E. snap_free_after -- with both over, both polls are true and
#      snap_to_vertices moves object A.
#
# No server, no solver, no render: the render and encode flags are set by
# hand.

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


def _set_position_group(name, offset):
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT",
                            socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT",
                            socket_type="NodeSocketGeometry")
    gin = ng.nodes.new("NodeGroupInput")
    gout = ng.nodes.new("NodeGroupOutput")
    sp = ng.nodes.new("GeometryNodeSetPosition")
    sp.inputs["Offset"].default_value = offset
    ng.links.new(gin.outputs[0], sp.inputs["Geometry"])
    ng.links.new(sp.outputs["Geometry"], gout.inputs[0])
    return ng


try:
    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    pc = imp(".ui.dynamics.pin_capture_ops")
    pc2 = imp(".core.pc2")
    dbg = imp(".ui.debug_ops")
    encode_progress = imp(".core.encode_progress")
    snap_ops = imp(".mesh_ops.snap_ops")
    cleaning = imp(".mesh_ops.cleaning_ops")
    solver_api = imp(".ops.api").solver
    ctx = bpy.context
    scene = ctx.scene

    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene.frame_start = 1
    scene.frame_end = 4
    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(3.0, 0.0, 0.0))
    cloth = ctx.active_object
    cloth.name = "PinCloth"
    cloth.modifiers.new("Deform", "NODES").node_group = _set_position_group(
        "_p21_deform", (0.0, 0.0, 0.5))
    cloth.vertex_groups.new(name="PinVG").add([0, 1], 1.0, "REPLACE")
    ctx.view_layer.update()
    group = solver_api.create_group("PinClothG", "SHELL")
    group.add(cloth.name)
    group.create_pin(cloth.name, "PinVG")

    def members():
        vg = cloth.vertex_groups["PinVG"]
        return [v.index for v in cloth.data.vertices
                if any(g.group == vg.index for g in v.groups)]

    def pin_run(indices, request_id):
        ok, err = pc.start_capture_for_pins(ctx, pc.collect_capturable_pins(ctx))
        if not ok:
            return {"start": err}
        # A 1 ms tick records a frame or a few, so the edit lands mid-capture.
        pc._tick_job(ctx, budget_ms=1)
        _p, refused, text = call(url, "create_vertex_group",
                                 {"object_name": "PinCloth", "name": "PinVG",
                                  "indices": indices, "replace": True}, request_id)
        more, aborted, error = pc.advance_pin_capture(ctx)
        n = 0
        while more and n < 2000:
            more, aborted, error = pc.advance_pin_capture(ctx)
            n += 1
        written = pc.finalize_pin_capture(ctx) if not aborted else (0, 0)
        pc.cleanup_pin_capture(ctx)
        return {"edit": [refused, text[:200]], "aborted": aborted, "error": error,
                "written": list(written), "members": members(),
                "cache": bool(pc2.has_pin_anim_pc2(cloth, "PinVG"))}

    a = pin_run([2, 3], 2)
    mcp_check(result, "A_regrouped_pin_is_not_written",
              a.get("aborted") is True and a["edit"][0] is False
              and "other vertices" in a.get("error", "")
              and a.get("cache") is False and a.get("members") == [2, 3], a)

    b = pin_run([2, 3], 3)
    mcp_check(result, "B_same_vertices_is_written",
              b.get("aborted") is False and b["edit"][0] is False
              and b.get("written", [0])[0] == 1 and b.get("cache") is True
              and b.get("members") == [2, 3], b)

    bpy.ops.mesh.primitive_plane_add(size=4.0, location=(3.0, 0.0, -1.0))
    ctx.active_object.name = "Floor"
    floor_group = solver_api.create_group("FloorG", "STATIC")
    floor_group.add("Floor")
    pc2.remove_pin_anim_pc2(cloth, "PinVG")
    pin = imp(".models.groups").get_active_group_by_uuid(
        scene, group.uuid).pin_vertex_groups[0]
    pin.has_captured_anim = False
    pin.operations.clear()
    ok, err = pc.start_capture_for_pins(ctx, pc.collect_capturable_pins(ctx))
    pc._tick_job(ctx, budget_ms=1)
    _p, refused, text = call(url, "set_pin_settings",
                             {"group_uuid": group.uuid,
                              "vertex_group_identifier": "PinCloth::PinVG",
                              "follow_surface": "Floor"}, 60)
    more, aborted, error = pc.advance_pin_capture(ctx)
    n = 0
    while more and n < 2000:
        more, aborted, error = pc.advance_pin_capture(ctx)
        n += 1
    if not aborted:
        pc.finalize_pin_capture(ctx)
    pc.cleanup_pin_capture(ctx)
    mcp_check(result, "F_follow_set_mid_capture",
              ok and not refused and aborted and "follows a surface" in error
              and not pc2.has_pin_anim_pc2(cloth, "PinVG")
              and not pin.has_captured_anim,
              {"start": err, "reply": text[:200], "aborted": aborted,
               "error": error, "cache": bool(pc2.has_pin_anim_pc2(cloth, "PinVG"))})

    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0.0, 0.0, 2.0))
    ctx.active_object.name = "SnapA"
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0.0, 0.0, 0.0))
    ctx.active_object.name = "SnapB"
    snap_group = solver_api.create_group("SnapG", "SHELL")
    snap_group.add("SnapA")
    snap_group.add("SnapB")
    _p, pair_refused, pair_text = call(
        url, "add_merge_pair", {"object_a": "SnapA", "object_b": "SnapB"}, 4)
    snap_a = bpy.data.objects["SnapA"]
    home = tuple(snap_a.location)
    # The Snap A to B poll also needs both pulldowns set.
    uuids = imp(".core.uuid_registry")
    snap_state = imp(".models.groups").get_addon_data(scene).state
    snap_state.snap_object_a = uuids.get_object_uuid(snap_a)
    snap_state.snap_object_b = uuids.get_object_uuid(bpy.data.objects["SnapB"])
    rid = [10]

    def busy_run(label, on, off):
        on()
        try:
            snap_poll = bool(snap_ops.OBJECT_OT_SnapToVertices.poll(ctx))
            resnap_poll = bool(snap_ops.OBJECT_OT_ResnapMergePair.poll(ctx))
            reason = cleaning.mesh_edit_refusal()
            rid[0] += 1
            _p, snap_refused, snap_text = call(
                url, "snap_to_vertices", {"object_a": "SnapA", "object_b": "SnapB"}, rid[0])
            rid[0] += 1
            _p, resnap_refused, resnap_text = call(
                url, "resnap_merge_pair", {"object_a": "SnapA", "object_b": "SnapB"}, rid[0])
        finally:
            off()
        moved = tuple(snap_a.location) != home
        snap_a.location = home
        ctx.view_layer.update()
        return {"label": label, "snap_poll": snap_poll, "resnap_poll": resnap_poll,
                "reason": reason, "snap": [snap_refused, snap_text[:200]],
                "resnap": [resnap_refused, resnap_text[:200]], "moved": moved}

    def refused_by(run, word):
        return (not run["snap_poll"] and not run["resnap_poll"]
                and word in run["reason"] and run["snap"][0] and run["resnap"][0]
                and word in run["snap"][1] and word in run["resnap"][1]
                and not run["moved"])

    c = busy_run("render",
                 lambda: dbg._render_anim_state.__setitem__("running", True),
                 lambda: dbg._render_anim_state.__setitem__("running", False))
    mcp_check(result, "C_snap_waits_for_render",
              not pair_refused and refused_by(c, "Render Animation"),
              dict(c, pair=[pair_refused, pair_text[:200]]))
    d = busy_run("encode", lambda: encode_progress.begin(3, "Encoding"),
                 encode_progress.end)
    mcp_check(result, "D_snap_waits_for_encode", refused_by(d, "encoded"), d)

    free_reason = cleaning.mesh_edit_refusal()
    free_polls = [bool(snap_ops.OBJECT_OT_SnapToVertices.poll(ctx)),
                  bool(snap_ops.OBJECT_OT_ResnapMergePair.poll(ctx))]
    _p, snap_refused, snap_text = call(
        url, "snap_to_vertices", {"object_a": "SnapA", "object_b": "SnapB"}, 50)
    mcp_check(result, "E_snap_free_after",
              free_reason == "" and free_polls == [True, True] and not snap_refused
              and tuple(snap_a.location) != home,
              {"reason": free_reason, "polls": free_polls, "snap": [snap_refused, snap_text[:200]],
               "location": list(snap_a.location), "home": list(home)})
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
