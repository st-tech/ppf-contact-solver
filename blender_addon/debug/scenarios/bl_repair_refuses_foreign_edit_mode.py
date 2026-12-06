# File: scenarios/bl_repair_refuses_foreign_edit_mode.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The mesh repairs refuse, before writing anything, when a mesh they would
# write is held in Edit Mode by an object that is not the active one.
#
# Background: each repair left Edit Mode by switching the ACTIVE object to
# Object Mode, and checked for Edit Mode through ``context.mode``, which only
# describes the active object. An assigned collider can stay in Edit Mode while
# another object is active, and Blender refuses to write a mesh in Edit Mode.
# The repair then failed with a raw error on that mesh after it had already
# rewritten the meshes before it, so one click half-applied.
#
#   A. isolated_operator_refuses_whole: Remove Isolated Vertices on two
#      STATIC colliders, the second held in Edit Mode while a third object is
#      active, is refused and leaves the first collider's stray vertex.
#   B. triangulate_operator_refuses_whole: Triangulate Faces on the same
#      arrangement with two degenerate quads leaves the first quad untouched.
#   C. mcp_isolated_tool_refuses_whole: the MCP
#      remove_isolated_static_vertices tool answers with an error naming the
#      collider and writes nothing.
#   D. mesh_repair_refuses_whole: Remove Loose Vertices from the Mesh Repair
#      panel, with both meshes selected and the second held in Edit Mode, is
#      refused and leaves the first mesh's stray vertex.
#   E. symmetric_triangulate_refuses_whole: Symmetric Triangulate on the same
#      selection leaves the first quad unpoked.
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

    dh.reset_scene_to_pinned_plane(name="EditElsewhereBase")
    root = dh.configure_state(project_name="edit_elsewhere", frame_count=2)
    view_layer = bpy.context.view_layer

    def leave_edit_mode():
        for o in list(view_layer.objects):
            if o.mode == "EDIT":
                view_layer.objects.active = o
                bpy.ops.object.mode_set(mode="OBJECT")

    def make(names, coords, faces):
        leave_edit_mode()
        objs = []
        for name in names:
            me = bpy.data.meshes.new(name + "Mesh")
            me.from_pydata(coords, [], faces)
            me.update()
            ob = bpy.data.objects.new(name, me)
            bpy.context.collection.objects.link(ob)
            objs.append(ob)
        view_layer.update()
        return objs

    def hold_in_edit_mode(held, other):
        for o in view_layer.objects:
            o.select_set(False)
        view_layer.objects.active = held
        held.select_set(True)
        bpy.ops.object.mode_set(mode="EDIT")
        view_layer.objects.active = other
        return bpy.context.mode, held.mode

    def assign(group, objs):
        while len(group.assigned_objects):
            group.assigned_objects.remove(len(group.assigned_objects) - 1)
        for ob in objs:
            item = group.assigned_objects.add()
            item.name = ob.name
            item.uuid = uuid_mod.get_or_create_object_uuid(ob)

    def shape(me):
        return {"verts": len(me.vertices), "faces": len(me.polygons)}

    def call(fn):
        try:
            return repr(fn()), ""
        except Exception as exc:
            return "", type(exc).__name__ + ": " + str(exc)

    # Triangle (0, 1, 2) plus stray vertex 3.
    iso_co = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (5, 5, 5)]
    dh.api.solver.create_group("Colliders", "STATIC")
    group = root.object_group_0
    first, held, other = make(["IsoFirst", "IsoHeld", "IsoOther"],
                              iso_co, [(0, 1, 2)])
    assign(group, [first, held])
    modes = hold_in_edit_mode(held, other)
    status, error = call(lambda: bpy.ops.ssh.remove_isolated_vertices())
    after = shape(first.data)
    dh.record("A_isolated_operator_refuses_whole",
              modes == ("OBJECT", "EDIT") and status == ""
              and held.name in error and "Traceback" not in error
              and after == {"verts": 4, "faces": 1},
              {"modes": list(modes), "status": status, "error": error,
               "first_after": after})

    c_first, c_held, c_other = make(["McpFirst", "McpHeld", "McpOther"],
                                    iso_co, [(0, 1, 2)])
    assign(group, [c_first, c_held])
    hold_in_edit_mode(c_held, c_other)
    rep = obj_ops.remove_isolated_static_vertices({})
    after_c = shape(c_first.data)
    dh.record("C_mcp_isolated_tool_refuses_whole",
              rep.get("status") != "success"
              and c_held.name in str(rep) and "is in editmode" not in str(rep)
              and after_c == {"verts": 4, "faces": 1},
              {"reply": rep, "first_after": after_c})

    # The selection-driven repairs: both meshes selected, the held one in
    # Edit Mode, a third object active.
    d_first, d_held, d_other = make(["LooseFirst", "LooseHeld", "LooseOther"],
                                    iso_co, [(0, 1, 2)])
    hold_in_edit_mode(d_held, d_other)
    d_first.select_set(True)
    status_d, error_d = call(lambda: bpy.ops.object.remove_loose_vertices(
        "EXEC_DEFAULT", acknowledge=True))
    after_d = shape(d_first.data)
    dh.record("D_mesh_repair_refuses_whole",
              status_d == "" and d_held.name in error_d
              and "Traceback" not in error_d
              and after_d == {"verts": 4, "faces": 1},
              {"status": status_d, "error": error_d, "first_after": after_d})

    # Vertex 1 sits on the straight edge from vertex 0 to vertex 2.
    quad_co = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0), (0.0, 2.0, 0.0)]
    objs = make(["QuadFirst", "QuadHeld"], quad_co, [(0, 1, 2, 3)])
    (other_b,) = make(["QuadOther"], [], [])
    group.object_type = "SHELL"
    assign(group, objs)
    modes_b = hold_in_edit_mode(objs[1], other_b)
    status_b, error_b = call(lambda: bpy.ops.ssh.triangulate_degenerate_faces())
    after_b = shape(objs[0].data)
    dh.record("B_triangulate_operator_refuses_whole",
              modes_b == ("OBJECT", "EDIT") and status_b == ""
              and objs[1].name in error_b and "Traceback" not in error_b
              and after_b == {"verts": 4, "faces": 1},
              {"modes": list(modes_b), "status": status_b, "error": error_b,
               "first_after": after_b})

    e_first, e_held, e_other = make(["PokeFirst", "PokeHeld", "PokeOther"],
                                    quad_co, [(0, 1, 2, 3)])
    hold_in_edit_mode(e_held, e_other)
    e_first.select_set(True)
    status_e, error_e = call(lambda: bpy.ops.object.symmetric_triangulate())
    after_e = shape(e_first.data)
    dh.record("E_symmetric_triangulate_refuses_whole",
              status_e == "" and e_held.name in error_e
              and "Traceback" not in error_e
              and after_e == {"verts": 4, "faces": 1},
              {"status": status_e, "error": error_e, "first_after": after_e})
    leave_edit_mode()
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
