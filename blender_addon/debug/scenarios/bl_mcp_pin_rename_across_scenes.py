# File: scenarios/bl_mcp_pin_rename_across_scenes.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A vertex group belongs to the object, and a Linked Copy of a scene shares
# the object, so a pin naming it in another scene follows a rename.
#
# Background: rename_pin_vertex_group renamed the group and the pin of the
# one group it was called on. The pin of the same object in another scene's
# group kept the old name until a panel drew, and list_pins read it as
# "(Missing)". A vertex group renamed outside the add-on (Object Data
# properties) was read the same way by every pin tool.
#
#   A. rename_follows_other_scene: after the rename the other scene's
#      list_pins reports the new name.
#   B. outside_rename_followed: after a rename made directly on the vertex
#      group, list_pins reports the new name with no "(Missing)" note, and
#      remove_pin_vertex_group takes the pin by its new name.
#
# Pure UI scenario: no server, no solver, no transfer.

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

_rid = [950]


def call(name, args=None):
    _rid[0] += 1
    payload, _raw = mcp_tool(pkg, url, name, args or {}, request_id=_rid[0])
    return payload


try:
    import json
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    s1 = bpy.context.scene
    s2 = bpy.data.scenes.new("second")
    window = bpy.context.window
    mesh = bpy.data.meshes.new("M")
    mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
    obj = bpy.data.objects.new("A", mesh)
    s1.collection.objects.link(obj)
    s2.collection.objects.link(obj)
    obj.vertex_groups.new(name="hold").add([0], 1.0, "ADD")
    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port

    def show(scene):
        window.scene = scene
        bpy.context.view_layer.update()

    def names(group):
        return [p["vertex_group_identifier"]
                for p in call("list_pins", {"group_uuid": group})["pins"]]

    show(s1)
    call("clear_solver")
    g1 = call("create_group", {"type": "SHELL"})["group_uuid"]
    call("add_objects_to_group", {"group_uuid": g1, "object_names": ["A"]})
    call("add_pin_vertex_group", {"group_uuid": g1, "vertex_group_identifier": "A::hold"})
    show(s2)
    call("clear_solver")
    g2 = call("create_group", {"type": "SHELL"})["group_uuid"]
    call("add_objects_to_group", {"group_uuid": g2, "object_names": ["A"]})
    call("add_pin_vertex_group", {"group_uuid": g2, "vertex_group_identifier": "A::hold"})
    show(s1)
    renamed = call("rename_pin_vertex_group",
                   {"group_uuid": g1, "vertex_group_identifier": "A::hold",
                    "new_name": "top"})
    here = names(g1)
    show(s2)
    there = names(g2)
    mcp_check(result, "A_rename_follows_other_scene",
              renamed.get("status") == "success" and here == ["A::top"]
              and there == ["A::top"], {"here": here, "there": there})

    show(s1)
    obj.vertex_groups[0].name = "free"
    listed = call("list_pins", {"group_uuid": g1})["pins"]
    removed = call("remove_pin_vertex_group",
                   {"group_uuid": g1, "vertex_group_identifier": "A::free"})
    mcp_check(result, "B_outside_rename_followed",
              [p["vertex_group_identifier"] for p in listed] == ["A::free"]
              and not any(n["level"] == "error" for n in listed[0]["notes"])
              and removed.get("status") == "success" and names(g1) == [],
              {"listed": listed, "removed": removed})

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
