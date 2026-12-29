# File: scenarios/bl_tailor_tack_reads.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# How often the tack tools read a piece, and how much of the mesh the finished
# view measures.
#
# Finding a tack's place reads the whole flat pattern of its piece, and the
# distance of each point to a seam is measured segment by segment. Both once
# grew with tacks times vertices, or segments times vertices, which holds
# Blender for seconds on a dense piece, so this counts instead of timing.
#
# Subtests:
#   A. tack_reads_each_piece_once: the MCP tack list, the overlay's marks and
#      what Transfer sends read each piece once, and the drawn points once,
#      however many tacks, and answer as one tack read on its own does.
#   B. tack_tool_reads_once: the MCP tack tool reads each of its pieces once.
#   C. panel_asks_once: redraws of the Tailor panel check the active tack once,
#      and again when its place is changed.
#   D. distances_exact_and_few: the distance to the nearest segment is that of
#      measuring every segment, bit for bit, ties and empty sides included,
#      while a small part of the point-segment pairs is measured.
#   E. stitches_beside_the_edge: the side the cloth is on is that of walking
#      every triangle, while only those along the run are walked.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

# Reads geometry; the solver steps nothing.
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import traceback

import numpy as np

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})


def _grid(name, n, z):
    mesh = bpy.data.meshes.new(name)
    verts = [(i / (n - 1), k / (n - 1), z) for k in range(n) for i in range(n)]
    faces = [(k * n + i, k * n + i + 1, (k + 1) * n + i + 1, (k + 1) * n + i)
             for k in range(n - 1) for i in range(n - 1)]
    mesh.from_pydata(verts, [], faces)
    uv = mesh.uv_layers.new(name="UVMap")
    uv.uv.foreach_set("vector", [x for loop in mesh.loops for x in verts[loop.vertex_index][:2]])
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


try:
    dh = DriverHelpers(pkg, result)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    def mod(name):
        return __import__(pkg + "." + name, fromlist=["_"])

    tack_ops = mod("mesh_ops.tack_ops")
    stitch_ops = mod("mesh_ops.stitch_ops")
    finished = mod("core.finished")
    mcp = mod("mcp.handlers.seam")
    groups = mod("models.groups")
    panel = mod("ui.dynamics.tailor_panel")
    scene = bpy.context.scene

    n = 9
    a, b = _grid("PieceA", n, 0.0), _grid("PieceB", n, 0.004)
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    for obj in (a, b):
        cloth.add(obj.name)
    bpy.context.view_layer.update()

    built = []
    real_piece = tack_ops._Piece

    class Counted(real_piece):
        def __init__(self, scene, obj):
            built.append(obj.name)
            real_piece.__init__(self, scene, obj)

    tack_ops._Piece = Counted

    def reads(call):
        del built[:]
        got = call()
        return got, sorted(built)

    once, tool = ["PieceA", "PieceB"], []
    for k in range(4):
        said, seen = reads(lambda: mcp.tack({"object_a": "PieceA", "object_b": "PieceB",
                                              "at_a": [0.2 + 0.2 * k, 0.5], "at_b": [0.2 + 0.2 * k, 0.5]}))
        tool.append((said.get("status"), seen))
    dh.record("B_tack_tool_reads_once", tool == [("success", once)] * 4, {"tool": tool})

    held = tack_ops.tacks(scene)
    alone = [tack_ops.problem(scene, t) or "" for t in held]
    alone_rows = [tack_ops.rows(scene, t) for t in held]
    listed, list_reads = reads(lambda: mcp.list_tacks({}))
    drawn = []

    def points_of(obj):
        drawn.append(obj.name)
        return np.array([tuple(obj.matrix_world @ v.co) for v in obj.data.vertices])

    marks, mark_reads = reads(lambda: tack_ops.marks(scene, points_of))
    sent, sent_reads = reads(lambda: tack_ops.encoded(scene))
    ends_right = len(marks) == 4 and all(
        abs(marks[k][0][0] - (0.2 + 0.2 * k)) < 1e-6 and abs(marks[k][1][2] - 0.004) < 1e-6 for k in range(4))
    rows_same = [(e["ind"], e["w"]) for e in sent] == [(r_[0], r_[1]) for r_ in alone_rows]

    # A piece that cannot be read is said for every tack, and read once.
    layer = a.data.uv_layers["UVMap"]
    a.data.uv_layers.remove(layer)
    a.rotation_euler.x = 0.0
    bent = a.data.vertices[0].co.z
    a.data.vertices[0].co.z = 0.3
    refused, refused_reads = reads(lambda: mcp.list_tacks({}))
    refused_alone = [tack_ops.problem(scene, t) or "" for t in held]
    a.data.vertices[0].co.z = bent
    uv = a.data.uv_layers.new(name="UVMap")
    uv.uv.foreach_set("vector", [x for loop in a.data.loops for x in a.data.vertices[loop.vertex_index].co[:2]])
    dh.record(
        "A_tack_reads_each_piece_once",
        list_reads == once and mark_reads == once and sent_reads == once and sorted(drawn) == once
        and [t["problem"] for t in listed["tacks"]] == alone == [""] * 4 and ends_right and rows_same
        and refused_reads == ["PieceA"] and [t["problem"] for t in refused["tacks"]] == refused_alone
        and all(refused_alone),
        {"list": list_reads, "marks": mark_reads, "sent": sent_reads, "drawn": drawn, "rows_same": rows_same,
         "ends_right": ends_right, "refused_reads": refused_reads, "refused": refused_alone[:1]},
    )

    class Layout:
        # Stands for the panel's layout: every call and attribute is taken.
        def __getattr__(self, name):
            return lambda *args, **kwargs: Layout()

        def __setattr__(self, name, value):
            pass

    state = groups.get_addon_data(scene).state
    state.tacks_index = 0
    getattr(panel, "_tack_cache", {}).clear()
    asked = []
    real_problem = tack_ops.problem
    tack_ops.problem = lambda *args, **kwargs: asked.append(1) or real_problem(*args, **kwargs)
    for _ in range(5):
        panel._draw_tacks(Layout(), bpy.context, state)
    first = len(asked)
    held[0].point_a = (0.3, 0.3)
    panel._draw_tacks(Layout(), bpy.context, state)
    tack_ops.problem = real_problem
    dh.record("C_panel_asks_once", first == 1 and len(asked) == 2, {"asked": [first, len(asked)]})
    tack_ops._Piece = real_piece

    def every(flat, islands, edges):
        best = np.full(len(flat), finished.FAR)
        edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
        for part in np.unique(islands[edges[:, 0]]) if len(edges) else ():
            mine = np.flatnonzero(islands == part)
            p, q = (flat[edges[islands[edges[:, 0]] == part, k]] for k in (0, 1))
            way = q - p
            size = np.maximum((way * way).sum(axis=1), 1e-30)
            off = flat[mine][:, None] - p
            t = np.clip((off * way).sum(axis=2) / size, 0.0, 1.0)
            best[mine] = np.minimum(best[mine], np.linalg.norm(off - t[..., None] * way, axis=2).min(axis=1))
        return best

    pairs = []

    class Counting:
        # numpy, noting how many point-segment pairs are measured
        def __getattr__(self, name):
            return getattr(np, name)

        def clip(self, value, *args):
            if np.ndim(value) == 2:
                pairs.append(np.size(value))
            return np.clip(value, *args)

    rng = np.random.default_rng(3)
    wrong = []
    for k in range(60):
        count = int(rng.integers(2, 1500))
        flat = rng.random((count, 2 + k % 2))
        if k % 3 == 0:
            flat = np.round(flat * 10) / 10                  # ties and doubles
        islands = rng.integers(0, 1 + k % 3, count)
        edges = rng.integers(0, count, (int(rng.integers(0, 120)), 2))
        if every(flat, islands, edges).tobytes() != finished._to_lines(flat, islands, edges).tobytes():
            wrong.append(k)
    parts = {}
    for side in (60, 120):
        flat = np.stack(np.meshgrid(np.linspace(0, 1, side), np.linspace(0, 1, side)), axis=-1).reshape(-1, 2)
        at = np.arange(side * side).reshape(side, side)
        loop = np.r_[at[0], at[1:, -1], at[-1, -2::-1], at[-2:0:-1, 0], at[0, 0]]
        edges = np.stack([loop[:-1], loop[1:]], axis=1)
        islands = np.zeros(len(flat), dtype=np.int64)
        del pairs[:]
        finished.np = Counting()
        try:
            got = finished._to_lines(flat, islands, edges)
        finally:
            finished.np = np
        if got.tobytes() != every(flat, islands, edges).tobytes():
            wrong.append(side)
        parts[side] = sum(pairs) / (len(flat) * len(edges))
    dh.record("D_distances_exact_and_few", not wrong and 0 < parts[120] < parts[60] < 0.35 and parts[120] < 0.2,
              {"wrong": wrong, "measured_part": parts})

    def every_side(run, flat, tri):
        third = {}
        for x, y, z in tri.tolist():
            for p, q, r_ in ((x, y, z), (y, z, x), (z, x, y)):
                third[(min(p, q), max(p, q))] = r_
        side = 0.0
        for p, q in zip(run, run[1:]):
            (ux, uy), (vx, vy) = flat[q] - flat[p], flat[third[(min(p, q), max(p, q))]] - flat[p]
            side += ux * vy - uy * vx
        return 1.0 if side >= 0.0 else -1.0

    _per, _corners, flat, tri = stitch_ops._pattern(scene, a)
    borders = finished.boundary(*mod("mesh_ops.finished_ops")._mesh_arrays(a))[0]
    edge_runs = [list(range(n)), [k * n + n - 1 for k in range(n)], [k * n for k in range(n)]]
    runs = edge_runs + [run[::-1] for run in edge_runs]
    walked = []

    class Rows(np.ndarray):
        # triangles, noting how many are walked one by one
        def tolist(self):
            walked.append(len(self))
            return np.asarray(self).tolist()

    got = [stitch_ops._toward_cloth(run, flat, tri.view(Rows), borders) for run in runs]
    dh.record("E_stitches_beside_the_edge",
              got == [every_side(run, flat, tri) for run in runs] and set(got) == {1.0, -1.0}
              and len(walked) == len(runs) and max(walked) < len(tri) / 3,
              {"sides": got, "walked": max(walked, default=0), "triangles": len(tri)})
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
