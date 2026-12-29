# File: scenarios/bl_tailor_seam_layers_cost.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What a seam allowance and a sewn seam cost at Transfer and at fetch, counted:
#
#   A. factors_measure_near_the_strip: the vertex-to-edge distances measured for
#      the layer factors stay far below vertices times strip edges.
#   B. transfer_steps_between_pieces: the parameter encode yields between the
#      factors of one piece and the next, so the staged Transfer keeps drawing.
#   C. topology_read_as_layers: the encode and a fetched frame read the edges
#      of each piece as one block, not element by element.
#   D. edges_are_numbered: the pattern's edges are told apart by one number
#      each, not by sorting pairs.
#   E. tacks_read_each_piece_once: the parameter encode, the marks in the view
#      and the list of tacks read a piece once, however many tacks it has.
#   F. a_place_is_measured_near_it: a place is found against the triangles
#      around it, with the answer every triangle gives.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

# No solve: everything here happens in Blender.
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import os
import traceback

import numpy as np

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
STEP = 0.002


def _grid(name, n, x0):
    verts = [(x0 + i * STEP, k * STEP, 0.0) for k in range(n + 1) for i in range(n + 1)]
    at = lambda i, k: k * (n + 1) + i
    faces = [(at(i, k), at(i + 1, k), at(i + 1, k + 1), at(i, k + 1)) for k in range(n) for i in range(n)]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


class Counting:
    # numpy as one module sees it, with one function watched.
    def __init__(self, name, seen):
        self.name, self.seen = name, seen

    def __getattr__(self, name):
        real = getattr(np, name)
        if name != self.name:
            return real

        def watched(values, *args, **kwargs):
            self.seen.append((np.size(values), kwargs.get("axis")))
            return real(values, *args, **kwargs)

        return watched


try:
    dh = DriverHelpers(pkg, result)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    mod = lambda name: __import__(pkg + "." + name, fromlist=["x"])
    finished, layers, topology = mod("core.finished"), mod("core.seam_layers"), mod("core.numpy_mesh_utils")
    factors_mod, params, client, pattern = (mod("core.encoder.seam_factors"), mod("core.encoder.params"),
                                            mod("core.client"), mod("core.pattern"))
    uuid_of = mod("core.uuid_registry").get_object_uuid
    scene, solver = bpy.context.scene, dh.api.solver
    N = 60
    a, b = _grid("Left", N, -N * STEP), _grid("Right", N, 0.0005)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(os.path.dirname(PROBE_DIR), "seam_cost.blend"))
    dh.configure_state(project_name="seam_cost", frame_count=10)
    cloth = solver.create_group("Cloth", "SHELL")
    cloth.add(a.name)
    cloth.add(b.name)
    solver.sew_seam("Left", [k * (N + 1) + N for k in range(N + 1)], "Right", [k * (N + 1) for k in range(N + 1)],
                    allowance="open", allowance_width=0.005)

    # ----- A, B ---------------------------------------------------
    measured, log = [], []
    real_factors = layers.factors

    def noted(*args):
        log.append("factors")
        finished.np = Counting("clip", measured)
        try:
            return real_factors(*args)
        finally:
            finished.np = np

    layers.factors = noted
    try:
        for _ in params.encode_param_steps(bpy.context):
            log.append("step")
    finally:
        layers.factors = real_factors
    pairs, verts = sum(size for size, _axis in measured), len(a.data.vertices)
    dh.record("A_factors_measure_near_the_strip", 0 < pairs < 2 * verts * N / 4, {"pairs": pairs, "all": 2 * verts * N})
    at = [i for i, what in enumerate(log) if what == "factors"]
    between = log[at[0]:at[1]].count("step") if len(at) == 2 else 0
    dh.record("B_transfer_steps_between_pieces", between >= 1, {"pieces": len(at), "steps_between": between})

    # ----- C ------------------------------------------------------
    read = []
    real_read = topology.edge_vertex_indices

    def reading(mesh):
        read.append(mesh.name)
        return real_read(mesh)

    topology.edge_vertex_indices = factors_mod.edge_vertex_indices = reading
    try:
        params.compute_param_hash(bpy.context)
        encode = sorted(set(read))
        read.clear()
        world = {}
        for obj in (a, b):
            world[uuid_of(obj)] = topology.mesh_vertex_positions(obj.data).astype(np.float64)
        client._apply_post_snap_closure(bpy.context, world)
        fetch = sorted(set(read))
    finally:
        topology.edge_vertex_indices = factors_mod.edge_vertex_indices = real_read
    closed = world[uuid_of(a)][N, 0] - world[uuid_of(b)][0, 0]
    dh.record("C_topology_read_as_layers", encode == ["Left", "Right"] and fetch == ["Left", "Right"]
              and abs(closed) < 0.0004, {"encode": encode, "fetch": fetch, "closed": float(closed)})

    # ----- D ------------------------------------------------------
    points = topology.mesh_vertex_positions(a.data).astype(np.float64)
    tri = topology.loop_triangle_indices(a.data).astype(np.int64)
    sorts = []
    pattern.np = Counting("unique", sorts)
    try:
        edges, ratio = pattern.edge_stretch(points, points, tri)
    finally:
        pattern.np = np
    dh.record("D_edges_are_numbered", [axis for _size, axis in sorts] == [None]
              and len(edges) == 3 * N * N + 2 * N and bool(np.all(ratio == 1.0)),
              {"sorts": sorts, "edges": len(edges)})

    # ----- E, F ---------------------------------------------------
    tack_ops = mod("mesh_ops.tack_ops")
    side = N * STEP
    for k in range(5):
        y = (k + 0.5) * side / 5
        solver.tack("Left", (-0.5 * side, y), "Right", (0.5 * side, y), radius=0.01, name=f"t{k}")
    made, real_init = [], tack_ops._Piece.__init__

    def init(piece, scene_, obj):
        made.append(obj.name)
        real_init(piece, scene_, obj)

    tack_ops._Piece.__init__ = init
    try:
        reads = {}
        for label, call in (("encode", lambda: params.compute_param_hash(bpy.context)),
                            ("marks", lambda: tack_ops.marks(scene, lambda o: np.zeros((len(o.data.vertices), 3)))),
                            ("list", solver.get_tacks)):
            made.clear()
            out = call()
            reads[label] = sorted(made)
        listed = [row["problem"] for row in out]
    finally:
        tack_ops._Piece.__init__ = real_init
    dh.record("E_tacks_read_each_piece_once", all(v == ["Left", "Right"] for v in reads.values())
              and listed == [""] * 5, {"reads": reads, "problems": listed})

    piece = tack_ops._Piece(scene, a)
    total, measured = len(piece.area), []
    rng = np.random.default_rng(5)
    low, high = piece.uv.reshape(-1, 2).min(axis=0), piece.uv.reshape(-1, 2).max(axis=0)
    clusters = [low + rng.random(2) * (high - low) + rng.random((19, 2)) * 0.02 for _ in range(40)]
    # Over the edge, and far from every triangle.
    clusters += [low + rng.random((19, 2)) * 0.02 - 0.01, high + 1.0 + rng.random((3, 2))]
    same = True
    for spots in clusters:
        want = piece._among(spots, slice(None))
        same = same and all(np.array_equal(x, y) for x, y in zip(piece.find(spots), want))
    real_among = tack_ops._Piece._among

    def among(piece_, spots, some):
        measured.append(len(piece_.area[some]) * len(spots))
        return real_among(piece_, spots, some)

    tack_ops._Piece._among = among
    try:
        piece.find(clusters[0] * 0.0 + (low + high) * 0.5 + np.arange(19)[:, None] * 0.0005)
    finally:
        tack_ops._Piece._among = real_among
    dh.record("F_a_place_is_measured_near_it", same and sum(measured) < 19 * total / 8,
              {"same": bool(same), "measured": sum(measured), "all": 19 * total})

except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 120.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
