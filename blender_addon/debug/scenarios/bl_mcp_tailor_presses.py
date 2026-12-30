# File: scenarios/bl_mcp_tailor_presses.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Buttons of the Tailor, Stitch Lines and node panels that had no tool, or a
# tool that could not take what the button takes. Judged by what is read back
# from Blender.
#
#   A. make_cloth_and_body: the Cloth and Body buttons' groups, the thread UV
#      map of a flat piece and the fabric; a curve refuses and writes nothing.
#   B. finished_views_are_listed: the views, their look and their problem.
#   C. select_seam: the panel's seam and the edges of both pieces.
#   D. select_fold_lines: the edges of one angle, and Fold's angle.
#   E. select_stitch_line: the edges of one line.
#   F. select_node_objects: the objects a node lists.
#   G. tacks_by_vertices: a bar tack and a buttonhole from two vertices land
#      where the points of the flat pattern do.
#   H. bar_tack_node_takes_vertices: so does the Bar Tack node, and one with
#      neither ends nor vertices is an error of Check.
#
# Pure UI scenario: no server, no solver.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = (
    "A_make_cloth_and_body",
    "B_finished_views_are_listed",
    "C_select_seam",
    "D_select_fold_lines",
    "E_select_stitch_line",
    "F_select_node_objects",
    "G_tacks_by_vertices",
    "H_bar_tack_node_takes_vertices",
)

_DRIVER_BODY = r"""
def grid(name, x0):
    mesh = bpy.data.meshes.new(name)
    verts = [(x0 + 0.5 * i, 0.5 * j, 0.0) for j in range(3) for i in range(3)]
    mesh.from_pydata(verts, [], [(j * 3 + i, j * 3 + i + 1, j * 3 + i + 4, j * 3 + i + 3)
                                 for j in range(2) for i in range(2)])
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def sheet(name, x0):
    mesh = bpy.data.meshes.new(name)
    verts = [(x0 + 0.02 * i, 0.02 * j, 0.0) for j in range(5) for i in range(5)]
    mesh.from_pydata(verts, [], [(j * 5 + i, j * 5 + i + 1, j * 5 + i + 6, j * 5 + i + 5)
                                 for j in range(4) for i in range(4)])
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def refused(reply, *words):
    return reply.get("status") == "error" and all(w in reply.get("message", "") for w in words)


def leave_edit():
    active = bpy.context.view_layer.objects.active
    if active is not None and active.mode != "OBJECT":
        mod("core.selection").set_mode("OBJECT")


def picked(obj):
    leave_edit()
    return sorted(sorted(e.vertices) for e in obj.data.edges if e.select)


try:
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    scene = bpy.context.scene
    a, b, body = grid("A", 0.0), grid("B", 1.2), grid("Body", 3.0)
    bpy.data.objects.new("Line", bpy.data.curves.new("Line", "CURVE"))
    state = mod("models.groups").get_addon_data(scene).state

    bad = tool("make_cloth", object_names=["A", "Line"])
    untouched = not must("get_active_groups")["groups"] and not a.data.uv_layers
    made = must("make_cloth", object_names="A, B")
    held = must("make_body", object_names=["Body"])
    kinds = {g.name: (g.object_type, sorted(o.name for o in g.assigned_objects))
             for g in mod("models.groups").iterate_active_object_groups(scene)}
    fabric = must("get_group_material_properties", group_uuid=made["group_uuid"])
    record("A_make_cloth_and_body",
           refused(bad, "Line") and untouched and made["group"] == "Cloth" and held["group"] == "Body"
           and kinds == {"Cloth": ("SHELL", ["A", "B"]), "Body": ("STATIC", ["Body"])}
           and len(a.data.uv_layers) == 1 and len(b.data.uv_layers) == 1 and not body.data.uv_layers,
           {"bad": bad, "made": made, "held": held, "kinds": kinds, "fabric": fabric})

    none = must("list_finished_views")
    must("sew_seam", object_a="A", vertices_a=[2, 5, 8], object_b="B", vertices_b=[0, 3, 6])
    view = must("add_finished_view", objects=["A"], thickness=0.004, view_name="Coat")["object"]
    listed = must("list_finished_views")
    bpy.data.objects.remove(bpy.data.objects[view])
    gone = must("list_finished_views")
    must("remove_finished_view")
    row = (listed["views"] or [{}])[0]
    record("B_finished_views_are_listed",
           none["count"] == 0 and none["deleted_view"] is None and listed["count"] == 1
           and row.get("name") == "Coat" and sorted(row.get("pieces", [])) == ["A", "B"]
           and abs(row.get("thickness", 0.0) - 0.004) < 1e-6 and row.get("problem") is None
           and gone["count"] == 0 and bool(gone["deleted_view"]),
           {"none": none, "listed": listed, "gone": gone})

    for obj in (a, b):
        for elems in (obj.data.vertices, obj.data.edges, obj.data.polygons):
            for e in elems:
                e.select = False
    state.merge_pairs_index = -1
    bad = tool("select_seam", object_a="A", object_b="B", index=3)
    got = tool("select_seam", object_a="B", object_b="A", index=0)
    record("C_select_seam",
           refused(bad, "no seam 3") and got.get("status") == "success"
           and picked(a) == [[2, 5], [5, 8]] and picked(b) == [[0, 3], [3, 6]]
           and state.merge_pairs_index == 0 and state.merge_pairs[0].seams_index == 0,
           {"got": got, "a": picked(a), "b": picked(b)})

    must("set_fold_lines", group_uuid=made["group_uuid"], object_name="A", runs=[[3, 4, 5]], angle=120.0)
    bad = tool("select_fold_lines", group_uuid=made["group_uuid"], object_name="A", angle=90.0)
    got = tool("select_fold_lines", group_uuid=made["group_uuid"], object_name="A", angle=120.0)
    record("D_select_fold_lines",
           refused(bad, "no fold line") and got.get("status") == "success" and a.mode == "EDIT"
           and picked(a) == [[3, 4], [4, 5]] and abs(math.degrees(state.fold_line_angle) - 120.0) < 1e-3,
           {"got": got, "a": picked(a)})

    must("add_stitch_line", object_name="B", edges=[[1, 4], [4, 7]], name="Hem")
    bad = tool("select_stitch_line", object_name="B", line="Nope")
    got = tool("select_stitch_line", object_name="B", line="Hem")
    held = picked(b)
    record("E_select_stitch_line",
           refused(bad, "Nope") and got.get("status") == "success"
           and len(held) == 2 and {v for e in held for v in e} == {1, 4, 7},
           {"got": got, "bad": bad, "b": held})

    graph("G", [node("m", "objects", names=["B", "Body"])], [])
    bad = tool("select_node_objects", name="G", node="absent")
    got = tool("select_node_objects", name="G", node="m")
    chosen = sorted(o.name for o in bpy.context.view_layer.objects if o.select_get())
    record("F_select_node_objects",
           refused(bad, "absent") and sorted(got.get("objects", [])) == ["B", "Body"] and chosen == ["B", "Body"]
           and bpy.context.view_layer.objects.active == b, {"got": got, "chosen": chosen})

    def placed(name):
        obj = bpy.data.objects[name]
        return [tuple(round(c, 6) for c in v.co) for v in obj.data.vertices]

    # A buttonhole has to lie wholly on the cloth, so its slit is inside.
    c = sheet("C", 9.0)
    pattern = mod("mesh_ops.stitch_ops").places(scene, c, [6, 7])
    shapes = {}
    for tool_name in ("bar_tack", "buttonhole"):
        by_vertex = must(tool_name, piece="C", vertices=[6, 7], width=0.002, name="V " + tool_name)
        by_point = must(tool_name, piece="C", a=pattern[0], b=pattern[1], width=0.002, name="P " + tool_name)
        shapes[tool_name] = placed("V " + tool_name) == placed("P " + tool_name) != []
        shapes[tool_name + " both"] = refused(
            tool(tool_name, piece="C", vertices=[6, 7], a=pattern[0], b=pattern[1]), "not both")
        shapes[tool_name + " neither"] = refused(tool(tool_name, piece="C"), "vertices")
        shapes[tool_name + " outside"] = refused(tool(tool_name, piece="C", vertices=[0, 99]), "no vertex 99")
    record("G_tacks_by_vertices", all(shapes.values()), shapes)

    # ----- the Bar Tack node takes the vertices too -----------------
    graph("N", [node("c", "objects", names=["C"]), node("t", "bar_tack", vertices="6,7", name="N tack")],
          [("c.objects", "t.objects"), ("t.scene", "Setup.scene")])
    must("apply_node_graph", name="N")
    by_node = placed("N tack") == placed("V bar_tack")
    edit("N", {"op": "set", "id": "t", "values": {"vertices": None}})
    errors = must("check_node_graph", name="N")["errors"]
    record("H_bar_tack_node_takes_vertices",
           by_node and any("two vertices" in e["message"] for e in errors), {"by_node": by_node, "errors": errors})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver("import math\n" + _DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS)
