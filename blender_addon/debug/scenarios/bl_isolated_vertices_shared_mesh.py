# File: scenarios/bl_isolated_vertices_shared_mesh.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Remove Isolated Vertices deletes a stray vertex once per mesh datablock,
# however many assigned STATIC colliders share that mesh.
#
# Background: the scan was keyed by object, so two colliders sharing one mesh
# (Object > Link/Transfer Data after assignment) ran the deletion twice, the
# second time through the indices read before the first one renumbered the
# vertices. That deleted a vertex that belongs to a face, and the face with it.
#
#   A. operator_deletes_once_per_mesh: the panel operator on two colliders
#      sharing a mesh with one triangle, one stray vertex and a second
#      triangle leaves both triangles and removes one vertex.
#   B. mcp_tool_deletes_once_per_mesh: the same through the MCP
#      remove_isolated_static_vertices handler, which also reports one
#      vertex removed.
#   C. detect_counts_once_per_mesh: detect_isolated_static_vertices counts
#      the stray vertex once.
#   D. mcp_tool_returns_to_edit_mode: called with the collider in Edit Mode,
#      the MCP tool removes the vertex and returns the collider to Edit Mode,
#      as the other MCP mesh repairs do; it used to leave it in Object Mode.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_BODY = r"""
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    dh = DriverHelpers(pkg, result)
    uuid_mod = __import__(pkg + ".core.uuid_registry",
                          fromlist=["get_or_create_object_uuid"])
    obj_ops = __import__(pkg + ".mcp.handlers.object_ops",
                         fromlist=["remove_isolated_static_vertices"])

    dh.reset_scene_to_pinned_plane(name="IsoBase")
    root = dh.configure_state(project_name="iso_shared", frame_count=2)
    dh.api.solver.create_group("Colliders", "STATIC")
    group = root.object_group_0

    def setup(tag):
        while len(group.assigned_objects):
            group.assigned_objects.remove(len(group.assigned_objects) - 1)
        # Triangle (0, 1, 2), stray vertex 3, triangle (4, 5, 6).
        co = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (5, 5, 5),
              (2, 0, 0), (3, 0, 0), (2, 1, 0)]
        me = bpy.data.meshes.new(tag + "Mesh")
        me.from_pydata(co, [], [(0, 1, 2), (4, 5, 6)])
        me.update()
        objs = []
        for name in (tag + "A", tag + "B"):
            ob = bpy.data.objects.new(name, me)
            bpy.context.collection.objects.link(ob)
            item = group.assigned_objects.add()
            item.name = ob.name
            item.uuid = uuid_mod.get_or_create_object_uuid(ob)
            objs.append(ob)
        return me

    def shape(me):
        return {"verts": len(me.vertices), "faces": len(me.polygons)}

    me_a = setup("Op")
    op = bpy.ops.ssh.remove_isolated_vertices()
    dh.record("A_operator_deletes_once_per_mesh",
              op == {"FINISHED"} and shape(me_a) == {"verts": 6, "faces": 2},
              {"op": list(op), "after": shape(me_a)})

    me_c = setup("Det")
    det = obj_ops.detect_isolated_static_vertices({})
    dh.record("C_detect_counts_once_per_mesh",
              det.get("status") == "success" and det.get("total_isolated") == 1,
              {"reply": det})

    rep = obj_ops.remove_isolated_static_vertices({})
    dh.record("B_mcp_tool_deletes_once_per_mesh",
              rep.get("status") == "success" and rep.get("removed_total") == 1
              and shape(me_c) == {"verts": 6, "faces": 2},
              {"reply": rep, "after": shape(me_c)})

    me_d = setup("Edit")
    view_layer = bpy.context.view_layer
    ob_d = bpy.data.objects["EditA"]
    for o in view_layer.objects:
        o.select_set(False)
    view_layer.objects.active = ob_d
    ob_d.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    rep_d = obj_ops.remove_isolated_static_vertices({})
    mode_after = ob_d.mode
    if ob_d.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    dh.record("D_mcp_tool_returns_to_edit_mode",
              rep_d.get("status") == "success" and mode_after == "EDIT"
              and shape(me_d) == {"verts": 6, "faces": 2},
              {"reply": rep_d, "mode_after": mode_after,
               "after": shape(me_d)})
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
