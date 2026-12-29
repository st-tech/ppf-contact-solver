# File: scenarios/bl_nodes_tailor_edits.py
# Code: Claude Code
# License: GPL-3.0-or-later
#
# Editing the seams and holds of an applied graph, and filling a tailoring
# node's inputs from an Edit Mode selection.
#
#   A. seam_kept_when_refused: a Sew Seam that cannot be sewn leaves the seam
#      the pair had.
#   B. holds_kept_when_refused: a Hold Edge that cannot hold leaves the holds.
#   C. values_refused_first: a value a tool refuses is refused by Check, and
#      Apply writes nothing.
#   D. topstitch_adds_only: the Topstitch node has no input that takes thread
#      off, which removing the node does.
#   E. picked_from_selection: runs, one vertex, a place and a path are taken
#      from the Edit Mode selection, on the node's own object only.
#
# Pure UI scenario: no server, no solver.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = ("A_seam_kept_when_refused", "B_holds_kept_when_refused", "C_values_refused_first",
           "D_topstitch_adds_only", "E_picked_from_selection")

_DRIVER_BODY = r"""
try:
    import bmesh

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    scene = bpy.context.scene
    NX, NZ = 4, 6
    W = NX + 1

    def strip(name, x0):
        flat = [(0.01 * i + x0, -0.01 * j) for j in range(NZ + 1) for i in range(W)]
        faces = [(j * W + i, (j + 1) * W + i, (j + 1) * W + i + 1, j * W + i + 1)
                 for j in range(NZ) for i in range(NX)]
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata([(x, 0.0, z) for x, z in flat], [], faces)
        uv = mesh.uv_layers.new(name="Pattern").uv
        for loop in mesh.loops:
            uv[loop.index].vector = flat[loop.vertex_index]
        obj = bpy.data.objects.new(name, mesh)
        scene.collection.objects.link(obj)
        return obj

    a, b = strip("A", 0.0), strip("B", 0.041)
    bpy.ops.mesh.primitive_cube_add(size=0.02, location=(0.02, 0.03, 0.0))
    bpy.context.object.name = "Body"
    bpy.context.view_layer.update()
    right = ", ".join(str(j * W + NX) for j in range(W))
    left = ", ".join(str(j * W) for j in range(W))
    top = ", ".join(map(str, range(W)))
    graph("G", [
        node("A", "objects", names=["A"]), node("B", "objects", names=["B"]), node("Body", "objects", names=["Body"]),
        node("both", "objects", names=["A", "B"]),
        node("Cloth", "group", {"object_type": "SHELL"}), node("Static", "group", {"object_type": "STATIC"}),
        node("sew", "seam", vertices_a=right, vertices_b=left, name="side"),
        node("waist", "hold_edge", vertices=top, body_name="Body"),
        node("tk", "tack", at_a=[0.01, -0.02], at_b=[0.05, -0.02]),
        node("bar", "bar_tack", name="Bar", a=[0.01, -0.03], b=[0.02, -0.03]),
    ], [("Cloth.group", "Setup.groups"), ("Static.group", "Setup.groups"), ("both.objects", "Cloth.objects"),
        ("Body.objects", "Static.objects"), ("A.objects", "sew.a"), ("B.objects", "sew.b"),
        ("A.objects", "waist.objects"), ("A.objects", "tk.a"), ("B.objects", "tk.b"),
        ("A.objects", "bar.objects"), ("bar.scene", "Setup.scene"), ("sew.scene", "Setup.scene"), ("waist.scene", "Setup.scene"), ("tk.scene", "Setup.scene")])
    must("apply_node_graph", name="G")

    def seams():
        return [(s["name"], s["a"], s["b"]) for p in must("list_seams")["pairs"] for s in p["seams"]]

    def holds():
        return [(h["body"], h["vertices"]) for h in must("list_held_edges")["held"]]

    def put(node_id, **values):
        edit("G", {"op": "set", "id": node_id, "values": values})

    before = seams(), holds()
    put("sew", vertices_b="0, 1000")
    reply = tool("apply_node_graph", name="G")
    record("A_seam_kept_when_refused", reply["status"] == "error" and seams() == before[0] and len(before[0]) == 1,
           {"reply": str(reply)[:600], "seams": seams(), "before": before[0]})
    put("sew", vertices_b=left)

    put("waist", body_name="A")
    reply = tool("apply_node_graph", name="G")
    record("B_holds_kept_when_refused", reply["status"] == "error" and holds() == before[1] and len(before[1]) == 1,
           {"reply": str(reply)[:600], "holds": holds(), "before": before[1]})
    put("waist", body_name="Body")

    put("sew", name="renamed")
    put("bar", material="nope")
    checked = must("check_node_graph", name="G")
    reply = tool("apply_node_graph", name="G")
    record("C_values_refused_first",
           not checked["valid"] and reply["status"] == "error" and seams() == before[0],
           {"check": checked["errors"], "reply": str(reply)[:400], "seams": seams()})

    widgets, tree_mod = mod("nodes.widgets"), mod("nodes.tree")
    window = bpy.context.window_manager.windows[0]
    area = max(window.screen.areas, key=lambda x: x.width * x.height)
    area.ui_type = tree_mod.TREE_ID
    space = area.spaces.active
    region = next(x for x in area.regions if x.type == "WINDOW")
    tree = tree_mod.find_tree("G")
    space.node_tree = tree
    graph("R", [node("o", "objects", names=["A"]), node("row", "topstitch", runs="0, 1", path="0,0; 0.01,0"), node("bar", "bar_tack", a=[0, 0], b=[0, 0]),
                node("sew", "seam"), node("tk", "tack", vertex_a=0)],
          [("o.objects", "row.objects"), ("o.objects", "bar.objects"), ("o.objects", "sew.a"),
           ("o.objects", "tk.a")])
    tree = tree_mod.find_tree("R")
    space.node_tree = tree

    def value(node_id, name):
        return next((n for n in must("get_node_graph", name="R")["graph"]["nodes"]
                     if n["id"] == node_id))["values"].get(name)

    inputs = list(mod("nodes.facts").catalog().inputs("topstitch", {}))
    record("D_topstitch_adds_only", "stitch_line" in inputs and "remove" not in inputs, {"inputs": inputs})

    def select(obj, verts, edges=False):
        if bpy.context.object and bpy.context.object.mode == "EDIT":
            bpy.ops.object.mode_set(mode="OBJECT")
        bpy.context.view_layer.objects.active = obj
        for o in bpy.context.view_layer.objects:
            o.select_set(o == obj)
        bpy.ops.object.mode_set(mode="EDIT")
        bm = bmesh.from_edit_mesh(obj.data)
        bm.verts.ensure_lookup_table()
        for seq in (bm.faces, bm.edges, bm.verts):
            for item in seq:
                item.select = False
        bm.select_history.clear()
        for i in verts:
            bm.verts[i].select = True
            bm.select_history.add(bm.verts[i])
        if edges:
            for e in bm.edges:
                e.select = e.verts[0].index in verts and e.verts[1].index in verts
        bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)

    def pick(node_id, socket):
        name = next(n.name for n in tree.nodes if n.name.endswith(node_id) or n.name == node_id)
        with bpy.context.temp_override(window=window, area=area, region=region, space_data=space):
            try:
                return str(bpy.ops.ppf_nodes.pick_from_selection(node=name, socket=socket))
            except RuntimeError as exc:
                return str(exc)

    said = {}
    select(a, [0, 1, 2], edges=True)
    said["runs"] = pick("row", "runs")
    said["run"] = pick("sew", "vertices_a")
    select(a, [7, 3])
    said["path"] = pick("row", "path")
    select(a, [6])
    said["place"] = pick("bar", "a")
    said["vertex"] = pick("tk", "vertex_a")
    select(b, [6])
    said["other"] = pick("bar", "b")
    bpy.ops.object.mode_set(mode="OBJECT")
    got = {"runs": value("row", "runs"), "run": value("sew", "vertices_a"), "path": value("row", "path"),
           "place": value("bar", "a"), "vertex": value("tk", "vertex_a"), "other": value("bar", "b")}
    near = lambda v, w: v is not None and len(v) == 2 and all(abs(x - y) < 1e-6 for x, y in zip(v, w))
    record("E_picked_from_selection",
           got["runs"] in ("0, 1, 2", "2, 1, 0") and got["run"] == got["runs"]
           and got["path"] is not None and got["path"].count(";") == 1 and got["path"].startswith("0.0199999")
           and near(got["place"], (0.01, -0.01)) and got["vertex"] == 6 and got["other"] == [0, 0]
           and "Select on one object" in said["other"], {"got": got, "said": said})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS, timeout=240.0)
