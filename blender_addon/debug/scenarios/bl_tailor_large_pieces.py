# File: scenarios/bl_tailor_large_pieces.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The tailoring tools read a large piece in Edit Mode as arrays, and leave the
# finished view alone while they do: evaluating it takes a second on 80,000 vertices.
# Counts, no times. No solve is needed.
#
#   A. edit_mode_reads_agree: UVs, edges and turned edges changed in Edit Mode are read
#      as the edit mesh has them, element by element, also behind a subdivision.
#   B. view_not_evaluated: reading where a piece in Edit Mode is evaluates nothing, and
#      gives what an evaluation gives. With a deforming modifier or a shape key it is
#      evaluated, and the positions are those of the evaluation.
#   C. stitches_look_beside_them: a topstitch, a bar tack and a buttonhole look for
#      cloth among the triangles near them, a small part of a piece.
#   D. line_from_everything_selected: a stitch line along each selected edge marks all
#      of them, and is known again by the same key as ever.
#   E. folds_written: fold lines set, added to and replaced in Edit Mode are those asked for.
#   F. same_cloth_found: the search of C finds what one of the whole piece finds, beside
#      the piece and on its border too.

from __future__ import annotations

from . import _finished_lib as fl
from . import _mcp_lib as ml
from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)

_DRIVER_BODY = r"""
try:
    import hashlib
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    pattern, edit_sync = mod("core.pattern"), mod("core.edit_sync")
    fasten_ops, stitch_ops = mod("mesh_ops.fasten_ops"), mod("mesh_ops.stitch_ops")
    turn_ops, fold_ops = mod("mesh_ops.turn_edge_ops"), mod("mesh_ops.fold_ops")
    fold_lines, stitch_lines = mod("core.fold_lines"), mod("core.stitch_lines")
    N = 40
    big, col_big = _sheet("Big", 2.0, 3.0, N, N, bulge=0.01)
    assign(big)
    layer = big.data.uv_layers.new(name="Pattern")
    for loop in big.data.loops:
        layer.uv[loop.index].vector = big.data.vertices[loop.vertex_index].co[:2]
    seams.add_seam(scene, a, col_a(4), b, col_b(0), name="ab")
    ops.add_finished_view(scene)

    def edit(obj, on=True):
        bpy.context.view_layer.objects.active = obj
        for o in scene.objects:
            o.select_set(o is obj)
        bpy.ops.object.mode_set(mode="EDIT" if on else "OBJECT")

    # ----- A --------------------------------------------------------
    turn_ops.turn(scene, big, [col_big(0)])
    agree = {}
    for kind in ("plain", "subdivided"):
        if kind == "subdivided":
            big.modifiers.new("Sub", "SUBSURF")
        edit(big)
        bm = bmesh.from_edit_mesh(big.data)
        uv = bm.loops.layers.uv["Pattern"]
        for face in bm.faces:
            for loop in face.loops:
                loop[uv].uv.x += 0.02 * loop[uv].uv.y
        edit_sync.sync(big)
        want = np.array([loop[uv].uv[:] for f in bm.faces for loop in f.loops], dtype=np.float32)
        agree[kind + " uv"] = pattern.corner_uvs(big, "Pattern").tobytes() == want.tobytes()
        ends = np.array([[v.index for v in e.verts] for e in bm.edges])
        got = ops._mesh_arrays(big)
        agree[kind + " edges"] = np.array_equal(np.asarray(got[0]).reshape(-1, 2), ends)
        agree[kind + " corners"] = (np.array_equal(got[1], [loop.edge.index for f in bm.faces for loop in f.loops])
                                    and np.array_equal(got[2], [loop.vert.index for f in bm.faces for loop in f.loops]))
        read_ends, wide, _layers, _stiff = turn_ops.read(big)
        held = bm.edges.layers.float.get(turn_ops.WIDTH)
        turned = {tuple(sorted(e)): w for e, w in zip(read_ends.tolist(), wide.tolist()) if w}
        asked = {tuple(sorted(v.index for v in e.verts)): e[held] for e in bm.edges if e[held]} if held else {}
        agree[kind + " turned"] = turned == asked and bool(held)
        edit(big, False)
    big.modifiers.clear()
    mcp_check(result, "A_edit_mode_reads_agree", all(agree.values()), agree)

    # ----- B --------------------------------------------------------
    updates = []
    count = lambda *_: updates.append(1)
    bpy.app.handlers.depsgraph_update_post.append(count)

    def evaluated_places(obj):
        mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        local = np.array([v.co[:] for v in mesh.vertices])
        return local @ np.array(obj.matrix_world)[:3, :3].T + np.array(obj.matrix_world)[:3, 3]

    seen = {}
    for kind in ("plain", "bent", "keyed"):
        if kind == "bent":
            bend = a.modifiers.new("Bend", "SIMPLE_DEFORM")
            bend.deform_method, bend.angle = "BEND", 0.5
        if kind == "keyed":
            a.modifiers.clear()
            a.shape_key_add(name="Basis")
            a.shape_key_add(name="Up", from_mix=False).value = 0.5
            for point in a.data.shape_keys.key_blocks["Up"].data:
                point.co.z += 0.02
        edit(a)
        bm = bmesh.from_edit_mesh(a.data)
        bm.verts.ensure_lookup_table()
        bm.verts[7].co.z += 0.003
        bmesh.update_edit_mesh(a.data)
        bpy.context.view_layer.update()
        updates.clear()
        places = [seams._world_array(scene, a) for _ in range(3)]
        asked = len(updates)
        off = float(np.abs(places[-1] - evaluated_places(a)).max())
        seen[kind] = {"evaluations": asked, "off": off}
        edit(a, False)
    a.shape_key_clear()
    bpy.app.handlers.depsgraph_update_post.remove(count)
    mcp_check(result, "B_view_not_evaluated",
              seen["plain"]["evaluations"] == 0 and all(s["off"] < 1e-6 for s in seen.values()), seen)

    # ----- C --------------------------------------------------------
    asked_of = []

    class Counting:
        @staticmethod
        def FromPolygons(points, faces, **how):
            asked_of.append(len(faces))
            return BVHTree.FromPolygons(points, faces, **how)

    stitch_ops.BVHTree = Counting
    total = 2 * N * N
    looked = {}
    for name, call in {
        "topstitch": lambda: stitch_ops.topstitch(scene, big, runs=[col_big(20)[:9]], name=""),
        "bar_tack": lambda: stitch_ops.bar_tack(scene, big, (2.3, 0.3), (2.32, 0.3)),
        "buttonhole": lambda: stitch_ops.buttonhole(scene, big, (2.6, 0.5), (2.63, 0.5)),
    }.items():
        asked_of.clear()
        call()
        looked[name] = max(asked_of, default=0)
    stitch_ops.BVHTree = BVHTree
    few = all(0 < n < total / 8 for n in looked.values())
    mcp_check(result, "C_stitches_look_beside_them", few, {"triangles": total, "looked at": looked})

    # ----- D --------------------------------------------------------
    edges = sorted({(min(e.vertices), max(e.vertices)) for e in big.data.edges})
    key = hashlib.sha256(str(edges).encode()).hexdigest()
    edit(big)
    bpy.ops.mesh.select_all(action="SELECT")
    done = bpy.ops.object.stitch_line_from_selection()
    if big.mode == "EDIT":
        edit(big, False)
    known = [line.drawn_along for line in big.ppf_stitch_lines]
    marks = np.zeros(len(big.data.edges), dtype=np.int32)
    held = big.data.attributes.get(stitch_lines.ATTRIBUTE)
    if held is not None:
        held.data.foreach_get("value", marks)
    mcp_check(result, "D_line_from_everything_selected",
              known == [key] and "FINISHED" in done and bool(marks.all()),
              {"done": sorted(done), "marked": int((marks != 0).sum()), "of": len(edges), "key": known == [key]})

    # ----- E --------------------------------------------------------
    edit(b)
    count_b = len(b.data.vertices)
    fold_key = lambda e: min(e) * count_b + max(e)
    one, two = list(zip(col_b(1), col_b(1)[1:])), list(zip(col_b(2), col_b(2)[1:]))

    def folds():
        bm = bmesh.from_edit_mesh(b.data)
        held = bm.edges.layers.float.get(fold_lines.ATTRIBUTE)
        return {fold_key([v.index for v in e.verts]): round(e[held], 5) for e in bm.edges if held and e[held]}

    steps = []
    for wanted, replace in (({fold_key(e): 0.5 for e in one}, False), ({fold_key(e): -1.5 for e in two}, False),
                            ({fold_key(e): 0.25 for e in two[:3]}, True)):
        fold_ops._write_folds(b, wanted, replace)
        steps.append(folds())
    edit(b, False)
    first, second = {fold_key(e): 0.5 for e in one}, {fold_key(e): -1.5 for e in two}
    mcp_check(result, "E_folds_written",
              steps == [first, {**first, **second}, {fold_key(e): 0.25 for e in two[:3]}],
              {"counts": [len(s) for s in steps]})

    # ----- F --------------------------------------------------------
    corners = stitch_ops._pattern(scene, big)[1]
    whole = BVHTree.FromPolygons([(*p, 0.0) for p in corners.reshape(-1, 2).tolist()],
                                 np.arange(3 * len(corners)).reshape(-1, 3).tolist())
    rng = np.random.default_rng(2)
    low, high = corners.reshape(-1, 2).min(axis=0), corners.reshape(-1, 2).max(axis=0)
    same = {}
    for kind, spots in {
        "wide": low - 0.3 + rng.random((500, 2)) * (high - low + 0.6),
        "corners": corners.reshape(-1, 2)[::37],
        "border": np.stack([np.full(50, low[0]), np.linspace(low[1], high[1], 50)], axis=1),
        "beyond": np.stack([np.full(50, low[0] - 1e-3), np.linspace(low[1], high[1], 50)], axis=1),
        "one": corners[3].mean(axis=0)[None],
        "none": np.zeros((0, 2)),
    }.items():
        want = np.array([whole.find_nearest(Vector((*s, 0.0)))[3] < 1e-6 for s in spots.tolist()], dtype=bool)
        same[kind] = np.array_equal(stitch_ops._off_cloth(corners, spots) < 1e-6, want)
    mcp_check(result, "F_same_cloth_found", all(same.values()), same)
except Exception:
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return ml.MCP_LIB + fl.FINISHED_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 120.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
