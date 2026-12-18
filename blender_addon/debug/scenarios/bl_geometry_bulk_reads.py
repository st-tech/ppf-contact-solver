# File: scenarios/bl_geometry_bulk_reads.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Geometry the encoder and every fetched frame read is read IN BULK.
#
# The bounding-box diagonal of each object (which sizes a relative contact gap
# and offset) and the loose stitch edges of each mesh are read on every encode
# and, with Post Snap Exactly on, on every frame a fetch applies. Walking the
# vertices one by one, or copying the face corners through the loop
# collection, costs many times the whole rest of a fetched frame, so this
# counts the reads rather than timing them, and compares each answer with the
# one the element-by-element read gives.
#
# Subtests:
#   A. diagonal_reads_no_vertex_one_by_one: the diagonal of a mesh is measured
#      without iterating or indexing its vertex collection.
#   B. diagonal_matches_per_vertex: it is the per-vertex value bit for bit, on
#      plain, transformed, parented, one-vertex, empty and non-finite meshes.
#   C. stitch_reads_no_loop_or_edge_collection: stitch and hanging-stitch
#      detection copy no loop or edge collection in Object Mode.
#   D. stitch_matches_per_element: the same edges and vertices as reading the
#      collections, on random meshes with loose edges, and in Edit Mode.
#   E. diagonal_reduces_along_rows: the box is reduced over one contiguous
#      row per axis (a reduction down the rows of an (N, 3) array is about 200
#      times slower, which a fetch with stitches paid per object per frame),
#      and a curve and a Hair Curves object give the same diagonal as the
#      per-point value.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

# Reads geometry and encodes nothing the solver steps.
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import random
import traceback

import bmesh
import mathutils
import numpy as np

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})


class CountingCollection:
    def __init__(self, real, counts, name):
        self.real, self.counts, self.name = real, counts, name

    def __len__(self):
        return len(self.real)

    def __iter__(self):
        self.counts[self.name + ".iter"] = self.counts.get(self.name + ".iter", 0) + 1
        return iter(self.real)

    def __getitem__(self, i):
        self.counts[self.name + ".item"] = self.counts.get(self.name + ".item", 0) + 1
        return self.real[i]

    def foreach_get(self, prop, out):
        self.counts[self.name + ".get"] = self.counts.get(self.name + ".get", 0) + 1
        self.real.foreach_get(prop, out)


class CountingMesh:
    def __init__(self, mesh, counts):
        self.vertices = CountingCollection(mesh.vertices, counts, "vertices")
        self.edges = CountingCollection(mesh.edges, counts, "edges")
        self.loops = CountingCollection(mesh.loops, counts, "loops")
        self.polygons = mesh.polygons
        self.attributes = mesh.attributes


class CountingObject:
    type = "MESH"

    def __init__(self, obj, counts):
        self.matrix_world = obj.matrix_world
        self.data = CountingMesh(obj.data, counts)


def per_vertex_diagonal(obj, floor):
    points = [obj.matrix_world @ v.co for v in obj.data.vertices]
    if not points:
        return floor
    low = points[0].copy()
    high = points[0].copy()
    for p in points[1:]:
        for i in range(3):
            low[i] = min(low[i], p[i])
            high[i] = max(high[i], p[i])
    return max((high - low).length, floor)


def per_element_stitches(mesh):
    n_edges = len(mesh.edges)
    faces = set()
    for poly in mesh.polygons:
        verts = list(poly.vertices)
        for i in range(len(verts)):
            faces.add(frozenset((verts[i], verts[(i + 1) % len(verts)])))
    loose = [tuple(sorted(e.vertices)) for e in mesh.edges
             if frozenset(e.vertices) not in faces] if n_edges else []
    face_verts = {v for p in mesh.polygons for v in p.vertices}
    hanging = sorted({v for pair in loose for v in pair} - face_verts)
    return loose, hanging


def stitches(mod_mesh, mesh):
    found = mod_mesh.detect_stitch_edges(mesh)
    loose = [] if found is None else [(int(a), int(b)) for a, b in found[0][:, :2]]
    return loose, mod_mesh.detect_hanging_stitch_vertices(mesh)


def link(name, verts, edges=(), faces=()):
    mesh = bpy.data.meshes.new(name + "Mesh")
    mesh.from_pydata(list(verts), list(edges), list(faces))
    mesh.update(calc_edges=True)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


try:
    dh = DriverHelpers(pkg, result)
    mesh_mod = __import__(pkg + ".core.encoder.mesh",
                          fromlist=["detect_stitch_edges"])
    floor = mesh_mod.MIN_OBJECT_DIAGONAL
    rng = random.Random(5)

    def pts(n, scale=1.0):
        return [(rng.uniform(-scale, scale), rng.uniform(-scale, scale),
                 rng.uniform(-scale, scale)) for _ in range(n)]

    bpy.ops.mesh.primitive_grid_add(x_subdivisions=12, y_subdivisions=12)
    grid = bpy.context.active_object

    counts = {}
    counted = mesh_mod.compute_object_bounding_box_diagonal(
        CountingObject(grid, counts))
    walked = {k: v for k, v in counts.items()
              if k.startswith("vertices.") and k != "vertices.get"}
    dh.record("A_diagonal_reads_no_vertex_one_by_one",
              not walked and counts.get("vertices.get", 0) == 1
              and counted == per_vertex_diagonal(grid, floor),
              {"reads": counts, "diagonal": counted})

    parent = bpy.data.objects.new("Parent", None)
    bpy.context.collection.objects.link(parent)
    parent.scale = (0.3, 2.0, 5.0)
    parent.rotation_euler = (0.4, -1.1, 0.7)
    nan, inf = float("nan"), float("inf")
    cases = [
        link("Plain", pts(40)),
        link("Far", [(x + 1000.0, y, z) for x, y, z in pts(40, 0.001)]),
        link("Moved", pts(60, 3.0)),
        link("One", [(1.0, 2.0, 3.0)]),
        link("Empty", []),
        link("Coincident", [(0.5, 0.5, 0.5)] * 4),
        link("NanFirst", [(nan, 0.0, 0.0)] + pts(3)),
        link("NanLater", pts(2) + [(nan, 0.0, 0.0)] + pts(2)),
        link("Infinite", [(inf, 0.0, 0.0)] + pts(3)),
    ]
    cases[2].location = (4.0, -2.0, 9.0)
    cases[2].rotation_euler = (1.0, 0.2, -0.4)
    cases[2].scale = (-2.0, 0.01, 7.0)
    cases[2].parent = parent
    bpy.context.view_layer.update()
    differs = {}
    for obj in cases:
        got = mesh_mod.compute_object_bounding_box_diagonal(obj)
        want = per_vertex_diagonal(obj, floor)
        if repr(got) != repr(want):
            differs[obj.name] = (got, want)
    dh.record("B_diagonal_matches_per_vertex", not differs, {"differs": differs})

    loose_mesh = link(
        "Seamed", pts(8), edges=[(0, 4), (1, 6), (6, 7)],
        faces=[(0, 1, 2, 3), (2, 3, 5)])
    counts = {}
    got = stitches(mesh_mod, CountingMesh(loose_mesh.data, counts))
    copied = {k: v for k, v in counts.items()
              if k.startswith(("loops.", "edges."))}
    dh.record("C_stitch_reads_no_loop_or_edge_collection",
              not copied and got == per_element_stitches(loose_mesh.data)
              and got[0] and got[1],
              {"reads": counts, "found": got})

    differs = []
    for k in range(60):
        n = rng.randint(2, 20)
        edges = [tuple(rng.sample(range(n), 2)) for _ in range(rng.randint(0, 9))]
        faces = [tuple(rng.sample(range(n), rng.randint(3, min(n, 5))))
                 for _ in range(rng.randint(0, 4))] if n >= 3 else []
        obj = link(f"R{k}", pts(n), edges, faces)
        if stitches(mesh_mod, obj.data) != per_element_stitches(obj.data):
            differs.append(obj.name)
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = grid
    grid.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bm = bmesh.from_edit_mesh(grid.data)
    bm.verts.ensure_lookup_table()
    bm.edges.new((bm.verts[0], bm.verts[30]))
    bmesh.update_edit_mesh(grid.data)
    # What obj.data holds in Edit Mode is the mesh as it was on entering it.
    edit_stale = stitches(mesh_mod, grid.data) == ([], [])
    bpy.ops.object.mode_set(mode="OBJECT")
    after = stitches(mesh_mod, grid.data)
    dh.record("D_stitch_matches_per_element",
              not differs and edit_stale
              and after == per_element_stitches(grid.data) and len(after[0]) == 1,
              {"differs": differs, "edit_mode_stale": edit_stale, "after": after})

    axes = mesh_mod._world_vertex_axes(cases[2].data, cases[2].matrix_world)
    want = np.array([[cases[2].matrix_world @ v.co for v in cases[2].data.vertices]],
                    dtype=np.float32)[0].T
    layout_ok = (axes.shape == (3, len(cases[2].data.vertices))
                 and axes.flags.c_contiguous and axes.dtype == np.float32
                 and axes.tobytes() == np.ascontiguousarray(want).tobytes())

    curve_data = bpy.data.curves.new("BulkCurve", "CURVE")
    spline = curve_data.splines.new("POLY")
    spline.points.add(3)
    for i, pt in enumerate(spline.points):
        pt.co = (i * 1.5, (i % 2) * 2.0, -i, 1.0)
    curve = bpy.data.objects.new("BulkCurve", curve_data)
    bpy.context.collection.objects.link(curve)
    curve.rotation_euler = (0.3, 0.2, 1.1)
    curve.scale = (2.0, 1.0, 0.5)
    bpy.context.view_layer.update()
    corners = [curve.matrix_world @ mathutils.Vector(c) for c in curve.bound_box]
    low = [min(p[i] for p in corners) for i in range(3)]
    high = [max(p[i] for p in corners) for i in range(3)]
    got_curve = mesh_mod.compute_object_bounding_box_diagonal(curve)
    want_curve = max(float(np.linalg.norm(np.array(high, np.float32)
                                          - np.array(low, np.float32))), floor)

    hair_data = bpy.data.hair_curves.new("BulkHair")
    hair_data.add_curves([3, 3])
    hair_data.points.foreach_set("position", np.array(
        [0, 0, 0, 0, 0, 1, 0, 0, 2, 1, 1, 0, 1, 1, 1, 2, 1.5, 3],
        dtype=np.float32))
    hair = bpy.data.objects.new("BulkHair", hair_data)
    bpy.context.collection.objects.link(hair)
    hair.location = (1.0, 2.0, 3.0)
    hair.rotation_euler = (0.5, 0.1, 0.9)
    bpy.context.view_layer.update()
    pos = np.array([hair.matrix_world @ mathutils.Vector(p.position)
                    for p in hair.data.points], dtype=np.float64)
    want_hair = max(float(np.linalg.norm(pos.max(axis=0) - pos.min(axis=0))), floor)
    got_hair = mesh_mod.compute_object_bounding_box_diagonal(hair)
    dh.record("E_diagonal_reduces_along_rows",
              layout_ok and abs(got_curve - want_curve) <= 1e-6 * want_curve
              and abs(got_hair - want_hair) <= 1e-5 * want_hair,
              {"layout_ok": layout_ok, "curve": [got_curve, want_curve],
               "hair": [got_hair, want_hair]})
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
