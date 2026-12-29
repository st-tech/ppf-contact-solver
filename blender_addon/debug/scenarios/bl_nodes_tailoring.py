# File: scenarios/bl_nodes_tailoring.py
# Code: Claude Code
# License: GPL-3.0-or-later
#
# The tailoring that stays on the file, made by nodes: a row of topstitching, a
# bar tack, a buttonhole, a fastened button, a turned edge, a held edge and a
# finished view.
#
#   A. apply_makes_them: each node writes what its tool writes.
#   B. applied_once: a second Apply has nothing to do.
#   C. read_back: a graph made from the scene holds a node for each, leaves
#      none out, and has nothing to apply.
#   D. removed_with_their_nodes: without its node each is gone.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = ("A_apply_makes_them", "B_applied_once", "C_read_back", "D_removed_with_their_nodes")

_DRIVER_BODY = r"""
try:
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    scene = bpy.context.scene
    NX, NZ = 8, 12

    def add(name, mesh):
        obj = bpy.data.objects.new(name, mesh)
        scene.collection.objects.link(obj)
        return obj

    flat = [(0.01 * i, -0.01 * j) for j in range(NZ + 1) for i in range(NX + 1)]
    faces = [(j * (NX + 1) + i, (j + 1) * (NX + 1) + i, (j + 1) * (NX + 1) + i + 1, j * (NX + 1) + i + 1)
             for j in range(NZ) for i in range(NX)]
    mesh = bpy.data.meshes.new("Strap")
    mesh.from_pydata([(x, 0.0, z) for x, z in flat], [], faces)
    uv = mesh.uv_layers.new(name="Pattern").uv
    for loop in mesh.loops:
        uv[loop.index].vector = flat[loop.vertex_index]
    add("Strap", mesh)
    bpy.ops.mesh.primitive_cylinder_add(radius=0.005, depth=0.002, location=(1.0, 0.0, 0.0))
    bpy.context.object.name = "Button"
    bpy.ops.mesh.primitive_cube_add(size=0.05, location=(0.04, 0.04, 0.0))
    bpy.context.object.name = "Body"
    bpy.context.view_layer.update()

    top = list(range(NX + 1))
    bottom = [NZ * (NX + 1) + i for i in top]
    side = [j * (NX + 1) for j in range(NZ + 1)]
    nodes = [
        node("Strap", "objects", names=["Strap"]), node("Body", "objects", names=["Body"]),
        node("Button", "objects", names=["Button"]),
        node("Cloth", "group", {"object_type": "SHELL"}), node("Static", "group", {"object_type": "STATIC"}),
        node("hem", "turn_edge", runs=", ".join(map(str, bottom)), width=0.012, layers=3.0),
        node("row", "topstitch", name="Row", runs=", ".join(map(str, side)), offset=0.004),
        node("tack", "bar_tack", name="Bar", a=[0.02, -0.02], b=[0.03, -0.02]),
        node("hole", "buttonhole", name="Hole", a=[0.04, -0.05], b=[0.04, -0.065]),
        node("button", "fasten", at=[0.05, -0.08], lift=0.001),
        node("waist", "hold_edge", vertices=", ".join(map(str, top)), body_name="Body"),
        node("view", "finished_view", thickness=0.003),
    ]
    links = [
        ("Cloth.group", "Setup.groups"), ("Static.group", "Setup.groups"),
        ("Strap.objects", "Cloth.objects"), ("Body.objects", "Static.objects"),
        ("hem.setting", "Cloth.settings"),
        ("Strap.objects", "row.objects"), ("Strap.objects", "tack.objects"), ("Strap.objects", "hole.objects"),
        ("Button.objects", "button.a"), ("Strap.objects", "button.b"),
        ("Strap.objects", "waist.objects"), ("Strap.objects", "view.objects"),
    ]
    sources = ("row", "tack", "hole", "button", "waist", "view")
    links += [(n + ".scene", "Setup.scene") for n in sources]
    graph("G", nodes, links)

    stitches = mod("mesh_ops.stitch_ops")
    finished = mod("mesh_ops.finished_ops")

    def scene_holds():
        return {
            "rows": sorted(n for n in ("Row", "Bar", "Hole") if n in scene.objects and stitches.told(scene.objects[n])),
            "button": [f["piece"] for f in must("list_fastened")["fastened"] if f["object"] == "Button"],
            "turned": [(t["width"], t["layers"]) for t in must("list_turned_edges", object_name="Strap")["turned"]],
            "held": [(h["body"], h["vertices"]) for h in must("list_held_edges")["held"]],
            "views": [round(v.ppf_finished.thickness, 4) for v in finished.finished_views(scene)],
        }

    must("apply_node_graph", name="G")
    bpy.context.view_layer.update()
    want = {"rows": ["Bar", "Hole", "Row"], "button": ["Strap"], "turned": [(0.012, 3.0)],
            "held": [("Body", top)], "views": [0.003]}
    record("A_apply_makes_them", scene_holds() == want, {"holds": scene_holds()})
    again = changes("G")
    record("B_applied_once", not again, {"changes": again})

    made = must("node_graph_from_scene", name="H")
    kinds = sorted(n["type"] for n in must("get_node_graph", name="H")["graph"]["nodes"])
    wanted = ("turn_edge", "topstitch", "bar_tack", "buttonhole", "fasten", "hold_edge", "finished_view")
    left = made.get("not_in_graph")
    pending = changes("H")
    record("C_read_back", all(kinds.count(k) == 1 for k in wanted) and "pin" not in kinds and not left and not pending,
           {"kinds": kinds, "not_in_graph": left, "changes": pending})

    edit("G", *({"op": "remove", "id": n} for n in ("hem", *sources)))
    removed = must("apply_node_graph", name="G")
    record("D_removed_with_their_nodes", not any(scene_holds().values()), {"holds": scene_holds(), "applied": str(removed)[:900]})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS, timeout=240.0)
