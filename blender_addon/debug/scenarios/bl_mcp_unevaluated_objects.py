# File: scenarios/bl_mcp_unevaluated_objects.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Snap and Convert To Particle Mesh refuse an object Blender does not place.
#
# Background: an object disabled in viewports or excluded from the view layer
# keeps its last world matrix. A snap moved it, answered success and built
# the stitch from where it had been, with no stitch point; the particle
# conversion failed with Blender's own "has no usable mesh data".
#
#   A. <how>_snap_refused: neither object moves and no pair is made.
#   B. <how>_convert_refused: the reply says why and the mesh keeps its faces.
#   C. enabled_accepted: both succeed once the object is enabled, and the
#      snap builds stitch points.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

BACKENDS = ("real",)

NEEDS_BLENDER = True

# macOS GitHub-hosted runners block loopback HTTP to Blender's MCP server.
PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
import os, tempfile, traceback
import numpy as np

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    solver = __import__(pkg + ".ops.api", fromlist=["solver"]).solver
    groups_mod = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])
    work = tempfile.mkdtemp()
    for old in list(bpy.data.objects):
        bpy.data.objects.remove(old)

    def link(obj):
        bpy.context.scene.collection.objects.link(obj)
        bpy.context.view_layer.update()
        return obj

    def quad(name, x=0.0):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [],
                         [(0, 1, 2, 3)])
        obj = bpy.data.objects.new(name, mesh)
        obj.location.x = x
        return obj

    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    counter = [100]

    def call(name, arguments=None):
        counter[0] += 1
        envelope, _resp = mcp_call(pkg, url, "tools/call",
                                   {"name": name, "arguments": arguments or {}},
                                   request_id=counter[0], timeout=60.0)
        res = envelope.get("result") or {}
        failed = bool(res.get("isError") or envelope.get("error"))
        payload = envelope.get("error") or mcp_tool_payload(envelope)
        return failed, payload, json.dumps(payload)

    for name, x in (("Left", 0.0), ("Right", 2.0)):
        link(quad(name, x))
    cube = bpy.data.meshes.new("Cube")
    import bmesh
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=2.0)
    bm.to_mesh(cube)
    bm.free()
    solid = link(bpy.data.objects.new("Solid", cube))
    aside = bpy.data.collections.new("Aside")
    bpy.context.scene.collection.children.link(aside)
    for name in ("Left", "Solid"):
        aside.objects.link(bpy.data.objects[name])
        bpy.context.scene.collection.objects.unlink(bpy.data.objects[name])
    group = solver.create_group("Cloths", "SHELL")
    group.add("Right")
    bpy.context.view_layer.update()
    group.add("Left")
    left = bpy.data.objects["Left"]
    state = groups_mod.get_addon_data(bpy.context.scene).state

    def snapshot():
        return (list(left.location), len(state.merge_pairs),
                len(solid.data.polygons))

    before = snapshot()

    def disable(on):
        left.hide_viewport = solid.hide_viewport = on

    def exclude(on):
        bpy.context.view_layer.layer_collection.children["Aside"].exclude = on

    for how, switch in (("disabled", disable), ("excluded", exclude)):
        switch(True)
        bpy.context.view_layer.update()
        failed, _p, text = call("snap_to_vertices", {
            "object_a": "Left", "object_b": "Right"})
        mcp_check(result, "A_%s_snap_refused" % how,
                  failed and "so where it is cannot be read" in text
                  and snapshot() == before,
                  {"reply": text[:600], "state": snapshot()})
        failed, _p, text = call("convert_to_particle_mesh", {
            "object_name": "Solid", "grain_radius": 0.3})
        mcp_check(result, "B_%s_convert_refused" % how,
                  failed and "so its shape cannot be read" in text
                  and snapshot() == before,
                  {"reply": text[:600], "state": snapshot()})
        switch(False)
        bpy.context.view_layer.update()

    snapped_failed, _p, snapped = call("snap_to_vertices", {
        "object_a": "Left", "object_b": "Right"})
    _f, pairs, listed = call("list_merge_pairs")
    converted_failed, _p, converted = call("convert_to_particle_mesh", {
        "object_name": "Solid", "grain_radius": 0.3})
    mcp_check(result, "C_enabled_accepted",
              not snapped_failed and not converted_failed
              and pairs["pairs"][0]["stitch_row_count"] > 0
              and len(solid.data.polygons) == 0,
              {"snap": snapped[:300], "pairs": listed[:600],
               "convert": converted[:300]})

    mcp_mod.stop_mcp_server()

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return ml.MCP_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
