# File: scenarios/bl_pick_vertex_center_other_object.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The Pick Vertex button of a spin or scale operation stores a vertex index
# that counts the vertices of the PIN's object. It is refused when another
# object is in Edit Mode, and taken when the pin's own object is.
#
# Background: the operator took the single selected vertex of whatever mesh
# was the active edit object, so the operation then centred on another point
# of the pin's mesh (or on none).
#
#   A. other_object_is_refused: with a second mesh in Edit Mode the operation
#      keeps its center vertex.
#   B. own_object_is_taken: with the pin's object in Edit Mode the selected
#      vertex becomes the center vertex.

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

_rid = [3400]


def call(name, args=None):
    _rid[0] += 1
    payload, _raw = mcp_tool(pkg, url, name, args or {}, request_id=_rid[0])
    return payload


try:
    import bmesh
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, 0))
    cloth = bpy.context.object
    cloth.name = "Cloth"
    bpy.ops.mesh.primitive_cube_add(size=1, location=(5, 0, 0))
    other = bpy.context.object
    other.name = "Other"
    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    call("clear_solver")
    group = call("create_group", {"type": "SHELL"})["group_uuid"]
    call("add_objects_to_group", {"group_uuid": group, "object_names": ["Cloth"]})
    cloth.vertex_groups.new(name="hold").add([0, 1], 1.0, "REPLACE")
    call("add_pin_vertex_group",
         {"group_uuid": group, "vertex_group_identifier": "Cloth::hold"})
    added = call("add_pin_operation", {
        "group_uuid": group, "vertex_group_identifier": "Cloth::hold",
        "op_type": "SPIN", "spin_center_mode": "VERTEX", "spin_center_vertex": 2})
    scene = bpy.context.scene
    groups_mod = __import__(pkg + ".models.groups", fromlist=["x"])
    rna = groups_mod.get_active_group_by_uuid(scene, group)
    rna.pin_vertex_groups_index = 0
    pin = rna.pin_vertex_groups[0]
    pin.operations_index = 0
    slot = groups_mod.get_group_slot_index(scene, group)

    def pick_in(obj, vertex):
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.mode_set(mode="EDIT")
        bm = bmesh.from_edit_mesh(obj.data)
        bm.verts.ensure_lookup_table()
        for v in bm.verts:
            v.select = False
        bm.verts[vertex].select = True
        bm.select_flush_mode()
        bmesh.update_edit_mesh(obj.data)
        try:
            done = list(bpy.ops.object.pick_vertex_center(
                "EXEC_DEFAULT", group_index=slot, target="spin"))
        except RuntimeError as exc:
            done = ["CANCELLED", str(exc)]
        bpy.ops.object.mode_set(mode="OBJECT")
        return done

    refused = pick_in(other, 6)
    after_other = pin.operations[0].spin_center_vertex
    mcp_check(result, "A_other_object_is_refused",
              added.get("status") == "success" and "CANCELLED" in refused
              and after_other == 2,
              {"added": added, "refused": refused, "after": after_other})
    taken = pick_in(cloth, 6)
    after_own = pin.operations[0].spin_center_vertex
    mcp_check(result, "B_own_object_is_taken",
              "FINISHED" in taken and after_own == 6,
              {"taken": taken, "after": after_own})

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
