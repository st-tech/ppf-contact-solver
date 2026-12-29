# File: scenarios/bl_tailor_render_spikes.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The finished view as a RENDER gets it: a seam that runs into a turned rim at the
# corner of a flat bag, with the cloth folded over sharply there. A step that adds
# points to the garment must leave them on it. The viewport draws a coarser mesh, and
# some steps not at all, so no other scenario sees it. No solve is needed.
#
#   A. it_is_folded_sharply: the corner has edges that a careless step would throw off.
#   B. no_edge_stands_out: no edge is much longer than those round it.
#   C. all_points_on_the_cloth: with the lines beside the seams and without, each point
#      lies on the garment without that step.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)

_DRIVER_BODY = r"""
import traceback
import numpy as np
from mathutils.bvhtree import BVHTree

result.setdefault("errors", [])

try:
    scene = bpy.context.scene
    mod = lambda n: __import__(pkg + "." + n, fromlist=["x"])
    ops, seams = mod("mesh_ops.finished_ops"), mod("mesh_ops.seam_ops")
    solver = mod("ops.api").solver
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)

    # Two walls of a bag, 4 mm apart, sewn along both sides, a little crumpled. The
    # front has a seam down its middle as well.
    shake = np.random.default_rng(3)
    pieces, wide, high, cell = [], 16, 24, 0.004
    for name, y, first, last in (("Front", -0.002, 0, 8), ("Front Right", -0.002, 8, 16), ("Back", 0.002, 0, 16)):
        flat = [(cell * i, cell * j) for i in range(first, last + 1) for j in range(high + 1)]
        at = []
        for u, v in flat:
            side = min(u, cell * wide - u) / cell
            at.append((u, y * min(1.0, side / 2.0) + 0.0012 * np.sin(150.0 * v + 40.0 * u), v))
        at = np.array(at) + shake.normal(0.0, 0.0004, (len(at), 3))
        faces = [t for i in range(last - first) for j in range(high) for a in [(high + 1) * i + j]
                 for t in ([a, a + high + 1, a + high + 2], [a, a + high + 2, a + 1])]
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(at.tolist(), [], faces)
        layer = mesh.uv_layers.new(name="UVMap")
        for loop in mesh.loops:
            layer.data[loop.index].uv = flat[loop.vertex_index]
        obj = bpy.data.objects.new(name, mesh)
        scene.collection.objects.link(obj)
        pieces.append(obj)
    solver.create_group("Bag", type="SHELL").add(*(obj.name for obj in pieces))
    left, right, back = pieces
    for k in range(high + 1):           # one line for both sides of the seam in the middle
        right.data.vertices[k].co = left.data.vertices[(high + 1) * 8 + k].co
    bpy.context.view_layer.update()
    run = lambda i: [(high + 1) * i + j for j in range(high + 1)]
    for a, at_a, b, at_b in ((left, 0, back, 0), (right, 8, back, 16), (left, 8, right, 0)):
        seams.add_seam(scene, a, run(at_a), b, run(at_b), name="%s %s" % (a.name, b.name))
    for obj, across in ((left, 8), (right, 8), (back, 16)):
        solver.turn_edge(obj.name, [(high + 1) * i + high for i in range(across + 1)], width=0.008)
    solver.add_finished_view(["Front"], smoothness=1, thickness=0.0016)
    view = ops.finished_view(scene, pieces[0])

    got = {}

    class Reads(bpy.types.RenderEngine):
        bl_idname, bl_label = "PPF_READS", "Reads the mesh of a render"

        def render(self, depsgraph):
            for one in depsgraph.object_instances:
                if one.object.original == view:
                    mesh = one.object.data
                    co, edges = np.empty(3 * len(mesh.vertices), dtype=np.float32), np.empty(2 * len(mesh.edges), dtype=np.int32)
                    mesh.vertices.foreach_get("co", co)
                    mesh.edges.foreach_get("vertices", edges)
                    got["mesh"] = co.reshape(-1, 3), edges.reshape(-1, 2), [tuple(p.vertices) for p in mesh.polygons]

    camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    scene.collection.objects.link(camera)
    scene.camera = camera
    bpy.utils.register_class(Reads)
    scene.render.engine = "PPF_READS"
    scene.render.resolution_x = scene.render.resolution_y = 16

    def rendered():
        bpy.ops.render.render()
        return got.pop("mesh")

    def longest(mesh):
        return float(np.linalg.norm(mesh[0][mesh[1][:, 0]] - mesh[0][mesh[1][:, 1]], axis=1).max())

    step = view.modifiers["Seam Sides"]
    told = {}
    for lines in (False, True):
        view.ppf_finished.seam_lines = lines
        whole = rendered()
        shown = {m: m.show_render for m in view.modifiers}
        for m in list(view.modifiers)[list(view.modifiers).index(step):]:
            m.show_render = False
        plain = rendered()
        for m, on in shown.items():
            m.show_render = on
        tree = BVHTree.FromPolygons(plain[0].tolist(), plain[2])
        off = max(tree.find_nearest(p)[3] for p in whole[0].tolist())
        told["lines" if lines else "plain"] = {"points": [len(plain[0]), len(whole[0])], "longest": [longest(plain), longest(whole)], "off": off}
    normals = {}
    corner = [np.cross(plain[0][f[1]] - plain[0][f[0]], plain[0][f[2]] - plain[0][f[0]]) for f in plain[2]]
    for f, normal in zip(plain[2], corner):
        size = np.linalg.norm(normal)
        for a, b in zip(f, f[1:] + f[:1]):
            normals.setdefault((min(a, b), max(a, b)), []).append(normal / max(size, 1e-20))
    folded = sum(1 for pair in normals.values() if len(pair) == 2 and pair[0] @ pair[1] < np.cos(1.7))
    told["folded"] = folded
    mcp_check(result, "A_it_is_folded_sharply", folded > 20, told)
    mcp_check(result, "B_no_edge_stands_out", all(told[k]["longest"][1] < 1.5 * told[k]["longest"][0] for k in ("plain", "lines")), told)
    mcp_check(result, "C_all_points_on_the_cloth", told["lines"]["points"][1] > told["lines"]["points"][0]
              and all(told[k]["off"] < 0.0008 for k in ("plain", "lines")), told)

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return ml.MCP_LIB + "\n" + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 120.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
