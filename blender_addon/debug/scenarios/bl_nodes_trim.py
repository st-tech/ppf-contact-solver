# File: scenarios/bl_nodes_trim.py
# Code: Claude Code
# License: GPL-3.0-or-later
#
# A node graph made from a scene keeps its sewing: ``solver.clear()`` drops the
# trimmings' and the seams', and applying the graph sews them again.
#
# Subtests:
#   A. graph_holds_it
#         one Sewn Trimming node for each, and nothing is left out.
#   B. apply_sews_again
#         after a clear, Apply gives the same stitch entries, and the objects
#         have not moved.
#   C. applied_once
#         a second Apply has nothing left to do.
#   D. removed_with_its_node
#         without its node the trimming is no longer simulated.
#   E. seams_come_back
#         the whole stitch list of a welded and a plain seam is the same after
#         Clear and Apply.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX


NEEDS_BLENDER = True
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import traceback

import bmesh
import numpy as np

result.setdefault("errors", [])

try:
    dh = DriverHelpers(pkg, result)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene
    solver = dh.api.solver
    NX, NZ = 8, 20

    def strap(name, x0):
        flat = [(0.005 * i, -0.005 * j) for j in range(NZ + 1) for i in range(NX + 1)]
        faces = [(j * (NX + 1) + i, (j + 1) * (NX + 1) + i, (j + 1) * (NX + 1) + i + 1, j * (NX + 1) + i + 1)
                 for j in range(NZ) for i in range(NX)]
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata([(x0 + x, 0.0, z) for x, z in flat], [], faces)
        of = [loop.vertex_index for loop in mesh.loops]
        mesh.uv_layers.new(name="Pattern").uv.foreach_set("vector", np.array(flat)[of].astype("f4").ravel())
        obj = bpy.data.objects.new(name, mesh)
        scene.collection.objects.link(obj)
        obj.vertex_groups.new(name="top").add(list(range(NX + 1)), 1.0, "REPLACE")
        return obj

    def buckle(name, x0):
        # A plate 20 mm square and 2 mm thick, its near face 2.5 mm off the strap.
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        bmesh.ops.scale(bm, vec=(0.02, 0.002, 0.02), verts=bm.verts)
        bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=2, use_grid_fill=True)
        bmesh.ops.triangulate(bm, faces=list(bm.faces))
        mesh = bpy.data.meshes.new(name)
        bm.to_mesh(mesh)
        bm.free()
        obj = bpy.data.objects.new(name, mesh)
        scene.collection.objects.link(obj)
        obj.location = (x0 + 0.02, -0.0035, -0.06)
        return obj

    names = ("One", "Two")
    for k, name in enumerate(names):
        strap(name + "Strap", 0.1 * k)
        buckle(name + "Buckle", 0.1 * k)
    bpy.context.view_layer.update()
    dh.save_blend(PROBE_DIR, "nodes_trim.blend")
    cloth = solver.create_group("Cloth", "SHELL")
    for name in names:
        cloth.add(name + "Strap")
        cloth.create_pin(name + "Strap", "top")
    encoder = __import__(pkg + ".core.encoder.params", fromlist=["x"])

    def seams():
        return sorted(str(sorted((k, np.round(np.asarray(v, float), 5).tolist() if k == "w" else v)
                                 for k, v in entry.items())) for entry in encoder._encode_cross_stitch(bpy.context))

    for name, x in (("Left", 0.3), ("Mid", 0.34), ("Right", 0.38)):
        strap(name, x)
        cloth.add(name)
    near, far = [j * (NX + 1) for j in range(NZ + 1)], [j * (NX + 1) + NX for j in range(NZ + 1)]
    solver.sew_seam("Left", far, "Mid", near, welded=True)
    solver.sew_seam("Mid", far, "Right", near)
    sewn = seams()
    solver.fasten("OneBuckle", "OneStrap", simulate=True, keep_place=True, grams=4.0, thread=0.001)
    # Placed by a spot on the pattern, so it was fastened first.
    solver.fasten("TwoBuckle", "TwoStrap", at=(0.02, -0.05), simulate=True, stiffness=2.0)

    trims = __import__(pkg + ".mesh_ops.trim_ops", fromlist=["x"])
    handlers = __import__(pkg + ".mcp.handlers.nodes", fromlist=["x"])

    run_inline = __import__(pkg + ".mcp.deferred", fromlist=["x"]).run_inline

    def call(f, *a, **k):
        return run_inline(getattr(f, "__wrapped__", f)(*a, **k))

    def sewing():
        return sorted((e["source_uuid"], e["target_uuid"], str(e.get("rest_length")), e["stitch_stiffness"],
                       tuple(tuple(int(v) for v in row) for row in e["ind"]),
                       tuple(round(float(v), 4) for row in e["w"] for v in row)) for e in trims.encoded(scene))

    def places():
        return [round(v, 6) for name in names for row in bpy.data.objects[name + "Buckle"].matrix_world for v in row]

    before, stood = sewing(), places()
    whole = seams()
    made = call(handlers.node_graph_from_scene, "G")
    graph = call(handlers.get_node_graph, "G")["graph"]
    held = [n for n in graph["nodes"] if n["type"] == "trim"]
    dh.record("A_graph_holds_it", len(before) == 2 and len(held) == 2 and not made.get("not_in_graph"),
              {"nodes": len(held), "not_in_graph": made.get("not_in_graph")})

    solver.clear()
    cleared = len(trims.encoded(scene))
    applied = call(handlers.apply_node_graph, "G")
    bpy.context.view_layer.update()
    dh.record("B_apply_sews_again", cleared == 0 and sewing() == before and places() == stood,
              {"cleared": cleared, "same_stitches": sewing() == before, "same_places": places() == stood,
               "applied": str(applied)[:600]})

    dh.record("E_seams_come_back", len(sewn) > 0 and seams() == whole,
              {"before": len(whole), "after": len(seams()),
               "lost": [e[:300] for e in whole if e not in seams()][:2],
               "gained": [e[:300] for e in seams() if e not in whole][:2]})

    again = call(handlers.apply_node_graph, "G")
    dh.record("C_applied_once", "sewing" not in str(again) and sewing() == before, {"applied": str(again)[:600]})

    tree = bpy.data.node_groups["G"]
    for node in [n for n in tree.nodes if n.label.startswith("OneBuckle sewn") or n.name.startswith("OneBuckle sewn")]:
        tree.nodes.remove(node)
    last = call(handlers.apply_node_graph, "G")
    dh.record("D_removed_with_its_node",
              trims.held(bpy.data.objects["OneBuckle"]) is None and trims.held(bpy.data.objects["TwoBuckle"]) is not None,
              {"applied": str(last)[:600]})
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
