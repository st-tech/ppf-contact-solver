# File: scenarios/bl_mcp_vertex_group_view_layer.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# create_vertex_group on an object the shown view layer does not reach. The
# panel's Create button works from the object being edited in the shown view
# layer, and the mesh-repair tools refuse an object outside it; the tool wrote
# the group on an object of another scene, or one its collection excludes.
#
# Assertions:
#   A. ``other_scene_object_is_refused`` -- an object linked only into another
#      scene is refused by name and gains no vertex group.
#   B. ``excluded_collection_is_refused`` -- an object whose collection the
#      view layer excludes is refused and gains no vertex group.
#   C. ``shown_object_is_accepted`` -- an object of the shown view layer still
#      gets its group, and once its scene is shown so does the first one.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

BACKENDS = ("real",)
NEEDS_BLENDER = True
PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

_rid = [400]


def call(name, args=None):
    _rid[0] += 1
    payload, _raw = mcp_tool(pkg, url, name, args or {}, request_id=_rid[0])
    return payload


try:
    scene1 = bpy.context.scene
    window = bpy.context.window_manager.windows[0]
    scene2 = bpy.data.scenes.new("second")
    other = bpy.data.objects.new("Other", bpy.data.meshes.new("OtherMesh"))
    other.data.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
    scene2.collection.objects.link(other)
    hidden_coll = bpy.data.collections.new("Excluded")
    scene1.collection.children.link(hidden_coll)
    mesh = bpy.data.meshes.new("InMesh")
    mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
    inside = bpy.data.objects.new("Inside", mesh)
    hidden_coll.objects.link(inside)
    shown_mesh = bpy.data.meshes.new("ShownMesh")
    shown_mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
    shown = bpy.data.objects.new("Shown", shown_mesh)
    scene1.collection.objects.link(shown)
    bpy.context.view_layer.update()

    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port

    args = {"name": "P", "indices": [0, 1]}
    ra = call("create_vertex_group", dict(args, object_name="Other"))
    mcp_check(result, "A_other_scene_object_is_refused",
              ra.get("status") == "error" and "Other" in ra.get("message", "")
              and "view layer" in ra.get("message", "")
              and len(other.vertex_groups) == 0, {"reply": ra})

    layer_coll = bpy.context.view_layer.layer_collection.children["Excluded"]
    layer_coll.exclude = True
    bpy.context.view_layer.update()
    rb = call("create_vertex_group", dict(args, object_name="Inside"))
    mcp_check(result, "B_excluded_collection_is_refused",
              rb.get("status") == "error" and "Inside" in rb.get("message", "")
              and "view layer" in rb.get("message", "")
              and len(inside.vertex_groups) == 0, {"reply": rb})

    rc = call("create_vertex_group", dict(args, object_name="Shown"))
    window.scene = scene2
    bpy.context.view_layer.update()
    rc2 = call("create_vertex_group", dict(args, object_name="Other"))
    mcp_check(result, "C_shown_object_is_accepted",
              rc.get("status") == "success" and len(shown.vertex_groups) == 1
              and rc2.get("status") == "success" and len(other.vertex_groups) == 1,
              {"shown": rc, "other_when_shown": rc2})
    window.scene = scene1

    call("clear_solver")
    mcp_mod.stop_mcp_server()

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = ml.MCP_LIB + "\nimport traceback\n" + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
