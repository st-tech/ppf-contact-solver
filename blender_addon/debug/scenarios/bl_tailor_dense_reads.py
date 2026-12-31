# File: scenarios/bl_tailor_dense_reads.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# How often the Tailor buttons walk a whole mesh, counted instead of timed, and that what
# replaced a walk gives the same.
#
# Subtests:
#   A. a_line_walks_the_mesh_a_few_times: every operator of bmesh.ops visits the whole mesh.
#      Cutting a line runs as many of them for 28 points as for 7.
#   B. the_cut_is_that_of_the_operators: each merge and each face divided leaves the vertices,
#      faces, UVs, weights and edge values of bmesh.ops.weld_verts and bmesh.ops.triangulate.
#   C. buttons_sync_once: Sew and Hold in Edit Mode write the mesh out once, and again
#      after a change.
#   D. stored_selection: selecting in Object Mode selects what a bmesh would, and nothing hidden.
#   E. members_alike: the held vertices and their hash are the same in both modes, before
#      Edit Mode is left.
#   F. list_seams_walks_the_groups_once.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r

NEEDS_BLENDER = True

# Reads and cuts meshes; the solver steps nothing.
BACKENDS = ("real",)

_DRIVER_BODY = r"""
import math
import traceback
from types import SimpleNamespace as NS

import bmesh
import numpy as np
from mathutils import Vector

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})


def mod(name):
    return __import__(pkg + "." + name, fromlist=["_"])


dh = DriverHelpers(pkg, result)
cut, tidy = mod("mesh_ops.stitch_cut"), mod("mesh_ops.stitch_tidy")
seams, hold = mod("mesh_ops.seam_ops"), mod("mesh_ops.hold_ops")
edit_sync, groups = mod("core.edit_sync"), mod("models.groups")
registry, tools = mod("core.uuid_registry"), mod("mcp.handlers.seam")
ops = bpy.ops.object


def height(x, y, wave):
    return wave * math.sin(6 * x) * math.cos(5 * y)


def sheet(n, wave, seed):
    rng = np.random.default_rng(seed)
    bm = bmesh.new()
    uv, value = bm.loops.layers.uv.new("UVMap"), bm.edges.layers.float.new("value")
    weights, line = bm.verts.layers.deform.verify(), bm.edges.layers.int.new("line")
    rows = []
    for j in range(n + 1):
        rows.append([])
        for i in range(n + 1):
            off = (rng.random(2) - 0.5) * 0.3 / n * (0 < i < n) * (0 < j < n)
            x, y = i / n + off[0], j / n + off[1]
            rows[-1].append(bm.verts.new((x, y, height(x, y, wave))))
    for j in range(n):
        for i in range(n):
            f = bm.faces.new((rows[j][i], rows[j][i + 1], rows[j + 1][i + 1], rows[j + 1][i]))
            f.material_index, f.smooth = int(i > n // 2), bool(j % 2)
            for corner in f.loops:
                corner[uv].uv = corner.vert.co.xy
    for v in bm.verts:
        v[weights][0] = v.co.x
    for e in bm.edges:
        e[value] = e.verts[0].co.x
    bm.verts.index_update()
    return bm, uv, value, weights, line


def path(count, wave, seed):
    out = []
    for t in np.linspace(0.0, 1.0, count):
        x = 0.1 + 0.8 * t
        y = 0.35 + 0.25 * math.sin(4 * t + seed)
        out.append(Vector((x, y, height(x, y, wave))))
    return out


def run(bm, line, points):
    steps = cut.cut(bm, [(points, False)], line, 7, (0,))
    while True:
        try:
            next(steps)
        except StopIteration as stop:
            return stop.value


def digest(bm, uv, value, weights, line):
    rounded = lambda v: tuple(round(float(x), 3) + 0.0 for x in v)
    at = lambda v: rounded(v.co)
    return (sorted((at(v), round(v[weights].get(0, -1.0), 3)) for v in bm.verts),
            sorted((sorted(map(at, e.verts)), e[line], round(e[value], 3), e.seam, e.smooth) for e in bm.edges),
            sorted((sorted((at(k.vert), rounded(k[uv].uv)) for k in f.loops), f.material_index, f.smooth) for f in bm.faces))


class Counted:
    # ``bmesh`` with the operators run on *bm* counted.
    def __init__(self, bm, calls):
        self._bm, self._calls = bm, calls
        self.ops = NS(**{name: self._counting(name) for name in ("triangulate", "weld_verts", "beautify_fill")})

    def _counting(self, name):
        real = getattr(bmesh.ops, name)

        def op(bm, **given):
            if bm is self._bm:
                self._calls.append(name)
            return real(bm, **given)
        return op

    def __getattr__(self, name):
        return getattr(bmesh, name)


def a_and_b():
    counts, merges = {}, [0]
    real_weld, real_cut = tidy.Tidy._weld, cut.Cutter._triangulate

    def weld(self, gone, stays):
        merges[0] += 1
        real_weld(self, gone, stays)

    tidy.Tidy._weld = weld
    try:
        for count in (7, 28):
            sheet_ = sheet(16, 0.0, 1)
            calls = []
            cut.bmesh = tidy.bmesh = Counted(sheet_[0], calls)
            merges[0] = 0
            run(sheet_[0], sheet_[4], path(count, 0.0, 1))
            counts[count] = (len(calls), merges[0])
            sheet_[0].free()
    finally:
        cut.bmesh = tidy.bmesh = bmesh
        tidy.Tidy._weld = real_weld
    dh.record("A_a_line_walks_the_mesh_a_few_times",
              counts[7][0] == counts[28][0] <= 4 and counts[28][1] > 5, {"operators, merges": counts})

    # Each step beside the operator's on a copy, corner for corner.
    seen, differ = {"weld": 0, "triangulate": 0}, []

    def beside(name, layers, bm, own, operator):
        copy = bm.copy()
        numbers = [{v: k for k, v in enumerate(b.verts)} for b in (bm, copy)]
        copy.verts.ensure_lookup_table()
        copy.faces.ensure_lookup_table()
        operator(copy, numbers[0])
        own()
        got = [digest(b, *[getattr(getattr(b, kind).layers, what).active for kind, what in layers]) for b in (bm, copy)]
        rings = [sorted([n[v] for v in f.verts] for f in b.faces) for b, n in zip((bm, copy), numbers)]
        seen[name] += 1
        if got[0] != got[1] or rings[0] != rings[1]:
            differ.append([name, seen[name], [r_ for r_ in rings[0] if r_ not in rings[1]][:3]])
        copy.free()

    layers = (("loops", "uv"), ("edges", "float"), ("verts", "deform"), ("edges", "int"))

    def weld(self, gone, stays):
        beside("weld", layers, self.bm, lambda: real_weld(self, gone, stays), lambda copy, number: bmesh.ops.weld_verts(
            copy, targetmap={copy.verts[number[gone]]: copy.verts[number[stays]]}))

    def triangulate(self, face, index):
        at = next(k for k, f in enumerate(self.bm.faces) if f == face)
        beside("triangulate", layers, self.bm, lambda: real_cut(self, face, index),
               lambda copy, _numbers: bmesh.ops.triangulate(copy, faces=[copy.faces[at]]))

    tidy.Tidy._weld, cut.Cutter._triangulate = weld, triangulate
    try:
        for wave, seed in ((0.0, 0), (0.1, 1)):
            sheet_ = sheet(12, wave, seed)
            run(sheet_[0], sheet_[4], path(14, wave, seed))
            sheet_[0].free()
    finally:
        tidy.Tidy._weld, cut.Cutter._triangulate = real_weld, real_cut
    dh.record("B_the_cut_is_that_of_the_operators", min(seen.values()) > 5 and not differ,
              {"steps": seen, "differ": differ[:5]})


N = 6


def piece(name, x, group):
    verts = [(x + 0.5 * i / N, j / N, 0.0) for j in range(N + 1) for i in range(N + 1)]
    faces = [(k, k + 1, k + N + 2, k + N + 1) for j in range(N) for k in range(j * (N + 1), j * (N + 1) + N)]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    row = group.assigned_objects.add()
    row.name, row.uuid = obj.name, registry.get_or_create_object_uuid(obj)
    return obj


def edit(*pieces, vertices=()):
    if bpy.context.object is not None and bpy.context.object.mode != "OBJECT":
        ops.mode_set(mode="OBJECT")
    ops.select_all(action="DESELECT")
    for obj in pieces:
        obj.select_set(True)
        for e in obj.data.edges:
            e.select = all(v in vertices[obj.name] for v in e.vertices)
        for v in obj.data.vertices:
            v.select = v.index in vertices[obj.name]
        for f in obj.data.polygons:
            f.select = False
    bpy.context.view_layer.objects.active = pieces[0]
    bpy.context.tool_settings.mesh_select_mode = (False, True, False)
    ops.mode_set(mode="EDIT")


def selected(obj):
    mesh = obj.data
    return ({v.index for v in mesh.vertices if v.select}, {tuple(sorted(e.vertices)) for e in mesh.edges if e.select},
            {f.index for f in mesh.polygons if f.select})


def c_to_f():
    scene = bpy.context.scene
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    group = next(groups.iterate_active_object_groups(scene))
    a, b, c = piece("A", 0.0, group), piece("B", 0.51, group), piece("C", 1.02, group)
    right, left = [j * (N + 1) + N for j in range(N + 1)], [j * (N + 1) for j in range(N + 1)]

    # -- C
    written = [0]
    fake = NS(mode="EDIT", session_uid=-7, update_from_editmode=lambda: written.__setitem__(0, written[0] + 1))
    counts = []
    for work in (lambda: None, lambda: edit_sync.changed(fake)):
        written[0] = 0
        with edit_sync.once():
            for _ in range(3):
                edit_sync.sync(fake)
            work()
            edit_sync.sync(fake)
        counts.append(written[0])
    written[0] = 0
    edit_sync.sync(fake)
    edit_sync.sync(fake)
    counts.append(written[0])
    inside = {}

    def watch(owner, name):
        real = getattr(owner, name)

        def watched(*args, **kwargs):
            inside[name] = edit_sync._done[0] is not None
            return real(*args, **kwargs)
        setattr(owner, name, watched)
        return real

    reals = watch(seams, "add_seam"), watch(hold, "hold")
    edit(a, b, vertices={"A": right, "B": left})
    sewn = ops.tailor_sew_selected("EXEC_DEFAULT")
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.2, location=(0.0, 0.5, -0.4))
    ball = bpy.context.object
    body = dh.api.solver.create_group("Body", "STATIC")
    body.add(ball.name)
    edit(a, vertices={"A": left})
    held = ops.tailor_hold("EXEC_DEFAULT")
    seams.add_seam, hold.hold = reals

    # -- E, still in Edit Mode
    names = {g.name for g in a.vertex_groups}
    in_edit = hold._members(a, names), {n: hold._hash_of(a, n) for n in names}
    ops.mode_set(mode="OBJECT")
    in_object = hold._members(a, names), {n: hold._hash_of(a, n) for n in names}
    stored = {p.vg_hash for p in group.pin_vertex_groups}
    dh.record("C_buttons_sync_once",
              counts == [1, 2, 2] and inside == {"add_seam": True, "hold": True}
              and sewn == held == {"FINISHED"} and edit_sync._done[0] is None,
              {"counts": counts, "inside": inside, "sewn": str(sewn), "held": str(held)})
    dh.record("E_members_alike",
              in_edit == in_object and in_edit[0] == set(left) and stored == set(in_edit[1].values())
              and stored == {str(mod("core.uuid_registry").compute_vg_hash(a, n)) for n in names},
              {"edit": str(in_edit), "object": str(in_object), "stored": sorted(stored)})

    # -- D
    chain = [(0, 1), (2, 1), (8, 9), (900, 901)]
    alone = [30, 900]
    c.data.vertices[9].hide = True
    for e in c.data.edges:
        e.hide = 9 in e.vertices
    c.data.polygons[4].select = True
    seams.select_edges(c, chain, alone)
    stored = selected(c)
    c.data.polygons[4].select = True
    bm = bmesh.new()                                # by the element, as in Edit Mode
    bm.from_mesh(c.data)
    for e in (*bm.verts, *bm.edges, *bm.faces):
        e.select_set(False)
    bm.verts.ensure_lookup_table()
    bm.verts[30].select_set(True)
    for e in bm.edges:
        if {v.index for v in e.verts} in ({0, 1}, {1, 2}, {8, 9}):
            e.select_set(True)
    bm.to_mesh(c.data)
    bm.free()
    edited = selected(c)
    dh.record("D_stored_selection", stored == edited == ({0, 1, 2, 30}, {(0, 1), (1, 2)}, set()),
              {"stored": str(stored), "by_element": str(edited)})

    # -- F
    seams.add_seam(scene, b, right, c, left)
    depth = []
    real_read = seams.read_seams

    def reading(pair):
        depth.append(groups._members.depth)
        return real_read(pair)
    seams.read_seams = reading
    try:
        listed = tools.list_seams({})
    finally:
        seams.read_seams = real_read
    dh.record("F_list_seams_walks_the_groups_once",
              listed["status"] == "success" and len(listed["pairs"]) == 2 and bool(depth) and min(depth) >= 1
              and groups._members.depth == 0, {"depth": depth, "pairs": len(listed.get("pairs", ()))})


try:
    ops.select_all(action="SELECT")
    ops.delete(use_global=False)
    a_and_b()
    c_to_f()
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
