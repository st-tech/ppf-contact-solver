# File: scenarios/bl_mcp_pin_select_edit_session.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# select_pin_vertices (and the pin list's Select button, which is the same
# operator) selects the vertices the pin holds NOW, including a membership
# written in the Edit Mode session that is open.
#
# Background: a vertex group edited in Edit Mode (Ctrl+G, Assign) lives in the
# edit mesh until it is written back. The operator read the membership from the
# mesh data, so a vertex added to the group in that session was not selected
# and one removed in it still was.
#
#   A. added_in_session_is_selected: a vertex put in the pin's group in the
#      open edit session is selected by the tool.
#   B. removed_in_session_is_not_selected: one taken out of it is not.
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

_rid = [3300]


def call(name, args=None):
    _rid[0] += 1
    payload, _raw = mcp_tool(pkg, url, name, args or {}, request_id=_rid[0])
    return payload


try:
    import bmesh
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    bpy.ops.mesh.primitive_cube_add(size=1)
    cloth = bpy.context.object
    cloth.name = "Cloth"
    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    call("clear_solver")
    group = call("create_group", {"type": "SHELL"})["group_uuid"]
    call("add_objects_to_group", {"group_uuid": group, "object_names": ["Cloth"]})
    vg = cloth.vertex_groups.new(name="hold")
    vg.add([0, 1], 1.0, "REPLACE")
    added = call("add_pin_vertex_group",
                 {"group_uuid": group, "vertex_group_identifier": "Cloth::hold"})

    bpy.context.view_layer.objects.active = cloth
    bpy.ops.object.mode_set(mode="EDIT")
    bm = bmesh.from_edit_mesh(cloth.data)
    bm.verts.ensure_lookup_table()
    layer = bm.verts.layers.deform.verify()
    bm.verts[5][layer][vg.index] = 1.0
    del bm.verts[0][layer][vg.index]
    for v in bm.verts:
        v.select = False
    bm.select_flush_mode()
    bmesh.update_edit_mesh(cloth.data)

    reply = call("select_pin_vertices",
                 {"group_uuid": group, "vertex_group_identifier": "Cloth::hold"})
    bm = bmesh.from_edit_mesh(cloth.data)
    picked = sorted(v.index for v in bm.verts if v.select)
    bpy.ops.object.mode_set(mode="OBJECT")
    mcp_check(result, "A_added_in_session_is_selected",
              reply.get("status") == "success" and 5 in picked,
              {"reply": reply, "picked": picked, "added": added})
    mcp_check(result, "B_removed_in_session_is_not_selected",
              0 not in picked and picked == [1, 5],
              {"picked": picked})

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
