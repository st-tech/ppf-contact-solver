# File: scenarios/bl_tailor_strip_border.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The border of a hem and of a seam allowance in the finished view, where a
# material reads that a strip of more layers ends (``ppf_strip_depth`` and
# ``ppf_allowance_depth`` pass 0). It runs beside the edge at the width of the
# strip, on the pattern, whatever the cells are: here they are 10 mm, uneven, and
# wider than the strip. Judged by the mesh Blender evaluates. No solve is needed.
#
#   A. beside_a_straight_edge: off by less than 0.1 mm.
#   B. beside_a_curved_edge: by less than 0.2 mm. The depth is known at the points of
#      the simulated mesh and even between them, which alone is off by 0.18 mm here.
#   C. around_a_corner: as A beside both edges of a hem that turns a corner. In the
#      cells at the corner itself the border cuts it short. The simulated
#      mesh alone is off by 1.4 mm there, and the smooth one by 2.6 mm: it moves
#      points past the line where the depth turns from one edge to the other. This
#      holds it under a third of a cell, and is no claim that the corner is right.
#   D. each_side_of_a_seam: the piece with the allowance has the border, the
#      other has none, though both are joined there.
#   E. each_part_of_a_piece: a part without a turned edge has no strip, beside one
#      with it in the same object.
#   F. on_quads: as A, where Subdivision Surface makes the view.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)

_DRIVER_BODY = r"""
import traceback
import numpy as np

result.setdefault("errors", [])
NX, NY, CELL, WIDE = 12, 8, 0.01, 0.006


def _sheet(name, x0=0.0, quads=False, bent=0.0, parts=1):
    # Rows of uneven cells. *bent*: the edge at the bottom is an arc of this radius.
    # *parts*: as many sheets in one object, side by side.
    chance = np.random.default_rng(7)
    j, i = (g.ravel() for g in np.mgrid[:NY + 1, :NX + 1])
    inside = (i > 0) & (i < NX) & (j > 0) & (j < NY)
    flat = np.stack([i, j], axis=1) * CELL + chance.uniform(-0.3, 0.3, (len(i), 2)) * CELL * inside[:, None]
    if bent:
        turn, out = (flat[:, 0] - 0.5 * NX * CELL) / bent, bent + flat[:, 1]
        flat = np.stack([out * np.sin(turn), out * np.cos(turn) - bent], axis=1)
    k = lambda i, j: j * (NX + 1) + i
    one = []
    for j in range(NY):
        for i in range(NX):
            q = (k(i, j), k(i + 1, j), k(i + 1, j + 1), k(i, j + 1))
            one += [q] if quads else [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
    count = len(flat)
    flat = np.concatenate([flat + (x0 + 0.2 * p, 0.0) for p in range(parts)])
    mesh = bpy.data.meshes.new(name + "_mesh")
    mesh.from_pydata([(x, y, 0.0) for x, y in flat], [], [tuple(v + p * count for v in f) for p in range(parts) for f in one])
    uv = mesh.uv_layers.new(name="UVMap")
    for loop in mesh.loops:
        uv.data[loop.index].uv = flat[loop.vertex_index]
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj, k


def told(view, name):
    # Each face as triangles: the places of its corners on the pattern, and the number there.
    bpy.context.view_layer.update()
    got = view.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = got.to_mesh()
    mesh.calc_loop_triangles()
    uv, value = np.empty(2 * len(mesh.loops), "f4"), np.empty(len(mesh.loops), "f4")
    mesh.uv_layers["UVMap"].data.foreach_get("uv", uv)
    mesh.attributes[name].data.foreach_get("value", value)
    tris = np.array([t.loops[:] for t in mesh.loop_triangles])
    got.to_mesh_clear()
    return uv.reshape(-1, 2)[tris].astype(float), value[tris].astype(float)


def border(places, depth, path):
    # Where the border is, and how far that is from where it belongs, in mm: *WIDE*
    # beside *path*, the edge on the pattern.
    line = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        over = (depth[:, a] > 0.0) != (depth[:, b] > 0.0)
        t = (depth[over, a] / (depth[over, a] - depth[over, b]))[:, None]
        line.append(places[over, a] * (1.0 - t) + places[over, b] * t)
    line, path = np.concatenate(line), np.asarray(path)
    a, way = path[:-1], path[1:] - path[:-1]
    t = np.clip(((line[:, None] - a) * way).sum(-1) / (way * way).sum(-1), 0.0, 1.0)
    away = np.linalg.norm(line[:, None] - a - t[..., None] * way, axis=-1).min(axis=1)
    return line, 1000.0 * (away - WIDE)


def along(obj, path):
    return [obj.data.vertices[v].co[:2] for v in path]


def says(off):
    return {"points": len(off), "worst_mm": float(np.abs(off).max()) if len(off) else None}


def clean(off, limit=0.1):
    return len(off) > 40 and float(np.abs(off).max()) < limit


try:
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    mod = lambda n: __import__(pkg + "." + n, fromlist=["x"])
    groups, registry = mod("models.groups"), mod("core.uuid_registry")
    seams, turning, ops = mod("mesh_ops.seam_ops"), mod("mesh_ops.turn_edge_ops"), mod("mesh_ops.finished_ops")
    scene = bpy.context.scene
    bpy.ops.object.create_group()
    group = next(groups.iterate_active_object_groups(scene))
    group.object_type = "SHELL"

    def shown(objs, name, kind="NODES", smoothness=2):
        ops.add_finished_view(scene, objs, thickness=0.0, smoothness=smoothness)
        view = ops.finished_view(scene)
        got = told(view, name), view.modifiers["Smooth"].type == kind
        ops.remove_finished_view(scene)
        return got

    def assign(*objs):
        group.assigned_objects.clear()
        for obj in objs:
            item = group.assigned_objects.add()
            item.name, item.uuid = obj.name, registry.get_or_create_object_uuid(obj)
        bpy.context.view_layer.update()

    # ----- A, B, F: one hem -------------------------------------------
    for check, how, kind in (("A_beside_a_straight_edge", {}, "NODES"), ("B_beside_a_curved_edge", {"bent": 0.12}, "NODES"),
                             ("F_on_quads", {"quads": True}, "SUBSURF")):
        cloth, k = _sheet(check, **how)
        assign(cloth)
        path = [k(i, 0) for i in range(NX + 1)]
        turning.turn(scene, cloth, [path], width=WIDE, layers=3.0, turned_over=False)
        (places, depth), as_meant = shown([cloth], "ppf_strip_depth", kind)
        off = border(places, depth, along(cloth, path))[1]
        mcp_check(result, check, as_meant and clean(off, 0.2 if how.get("bent") else 0.1), says(off))

    # ----- C ----------------------------------------------------------
    cloth, k = _sheet("Corner")
    assign(cloth)
    turning.turn(scene, cloth, [[k(i, 0) for i in range(NX + 1)], [k(NX, j) for j in range(NY + 1)]], width=WIDE, layers=3.0,
                 turned_over=False)
    (places, depth), _ = shown([cloth], "ppf_strip_depth")
    path = [(0.0, 0.0), (NX * CELL, 0.0), (NX * CELL, NY * CELL)]
    line, off = border(places, depth, path)
    beyond = np.linalg.norm(line - (NX * CELL, 0.0), axis=1) > 2.5 * CELL
    (places, depth), _ = shown([cloth], "ppf_strip_depth", smoothness=0)
    cells = float(np.abs(border(places, depth, path)[1]).max())
    mcp_check(result, "C_around_a_corner", clean(off[beyond]) and float(np.abs(off).max()) < 3.3,
              {"beside": says(off[beyond]), "at the corner": says(off[~beyond]), "there without smoothing": cells})

    # ----- D ----------------------------------------------------------
    (one, k), (two, _) = _sheet("With"), _sheet("Without", x0=NX * CELL + 0.001)
    assign(one, two)
    seams.add_seam(scene, one, [k(NX, j) for j in range(NY + 1)], two, [k(0, j) for j in range(NY + 1)], name="Joined",
                   allowance="felled", allowance_width=WIDE, allowance_on="a")
    (places, depth), _ = shown([one, two], "ppf_allowance_depth")
    left = places[:, :, 0].mean(axis=1) < NX * CELL + 0.0005
    off = border(places[left], depth[left], [(NX * CELL, 0.0), (NX * CELL, NY * CELL)])[1]
    mcp_check(result, "D_each_side_of_a_seam", clean(off) and float(depth[~left].max()) < 0.0,
              {**says(off), "deepest beyond": float(depth[~left].max())})

    # ----- E ----------------------------------------------------------
    cloth, k = _sheet("Parts", parts=2)
    assign(cloth)
    turning.turn(scene, cloth, [[k(i, 0) for i in range(NX + 1)]], width=WIDE, layers=3.0, turned_over=False)
    (places, depth), _ = shown([cloth], "ppf_strip_depth")
    first = places[:, :, 0].mean(axis=1) < 0.16
    off = border(places[first], depth[first], [(0.0, 0.0), (NX * CELL, 0.0)])[1]
    mcp_check(result, "E_each_part_of_a_piece", clean(off) and float(depth[~first].max()) < 0.0,
              {**says(off), "deepest beyond": float(depth[~first].max())})

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = ml.MCP_LIB + "\n" + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
