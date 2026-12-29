# File: scenarios/bl_tailor_reads.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What the tailoring tools read, and how often.
#
# Sewing, the seam list's figures, Find Seams and Tailor mode all need the
# world position of every vertex of the pieces, and Tailor mode walks a run of
# edges under the cursor. On a dense piece a per-vertex Python loop, or a walk
# on every mouse move, stops the viewport, so this counts them rather than
# timing them and compares each answer with the element-by-element one.
#
# Subtests:
#   A. world_array_matches: the positions are ``matrix_world @ co`` bit for
#      bit on rotated, mirrored, parented and deformed pieces.
#   B. seams_read_in_bulk: sewing, rebuilding, the figures, Find Seams and
#      starting Tailor mode never walk the vertices one by one.
#   C. hover_walks_once_per_edge: mouse moves over one edge walk its run once,
#      and the edges at each vertex are collected once per piece.
#   D. face_edge_matches: the edge of a face is the mesh's edge between those
#      two vertices, on triangles, quads and n-gons.
#   E. rows_read_each_piece_once: a redraw of the Tailor panel and the MCP
#      seam list read each piece once, however many seams, and the figures
#      are those of one seam read on its own.
#   F. pattern_checked_once: an unchanged UV map is not checked again, and an
#      edit of the UVs, the scale or the mesh is read anew.
#   G. edit_mode_reads: in Edit Mode the panel redraws, the figures, the
#      rebuild and the MCP seam list answer, and a UV moved there is seen.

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


def _grid(name, n, x0):
    mesh = bpy.data.meshes.new(name)
    verts = [(x0 + i / (n - 1), k / (n - 1), 0.01 * ((i * k) % 3))
             for k in range(n) for i in range(n)]
    faces = [(k * n + i, k * n + i + 1, (k + 1) * n + i + 1, (k + 1) * n + i)
             for k in range(n - 1) for i in range(n - 1)]
    mesh.from_pydata(verts, [], faces)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def counting(module, name, counts):
    real = getattr(module, name)

    def wrapped(*args, **kwargs):
        counts[name] = counts.get(name, 0) + 1
        return real(*args, **kwargs)

    setattr(module, name, wrapped)
    return real


try:
    dh = DriverHelpers(pkg, result)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    snap_ops = __import__(pkg + ".mesh_ops.snap_ops", fromlist=["drain"])
    seam_ops = __import__(pkg + ".mesh_ops.seam_ops", fromlist=["add_seam"])
    tailor = __import__(pkg + ".ui.dynamics.tailor_mode", fromlist=["TailorSession"])
    pick = __import__(pkg + ".core.seam_pick", fromlist=["grow_run"])
    scene = bpy.context.scene

    n = 9
    a = _grid("PieceA", n, 0.0)
    b = _grid("PieceB", n, 1.3)
    c = _grid("PieceC", n, 2.6)
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    for obj in (a, b, c):
        cloth.add(obj.name)

    # Rotated, mirrored, parented and bent (with a subdivision behind it).
    a.rotation_euler = (0.3, -1.2, 2.0)
    a.location = (0.1, 0.2, 0.7)
    b.scale = (1.7, 0.4, -1.3)
    b.parent = a
    bend = c.modifiers.new("Bend", "SIMPLE_DEFORM")
    bend.deform_method = "BEND"
    bend.angle = 1.1
    c.modifiers.new("Sub", "SUBSURF")
    c.rotation_euler = (1.0, 0.4, 0.2)
    bpy.context.view_layer.update()

    detail = {}
    ok = True
    for obj in (a, b, c):
        want = np.array([p[:] for p in snap_ops._shipped_world_points(scene, obj)],
                        dtype=np.float64)
        got = seam_ops._world_array(scene, obj)
        detail[obj.name] = got.shape == want.shape and got.tobytes() == want.tobytes()
        ok = ok and detail[obj.name]
    dh.record("A_world_array_matches", ok, detail)

    counts = {}
    real_walk = counting(snap_ops, "_shipped_world_point_steps", counts)
    right = [k * n + n - 1 for k in range(n)]
    left = [k * n for k in range(n)]
    pair, index = seam_ops.add_seam(scene, a, right, b, left)
    seam_ops.update_seam(scene, pair, index, stride=2)
    stats = seam_ops.seam_stats(scene, pair, index)
    found = seam_ops.suggest_seams(scene)
    session = tailor.TailorSession(scene)
    setattr(snap_ops, "_shipped_world_point_steps", real_walk)
    dh.record(
        "B_seams_read_in_bulk",
        not counts and stats["ties"] == (n + 1) // 2 and len(found) > 0
        and len(session.pieces) == 3,
        {"per_vertex_walks": counts, "ties": stats["ties"], "found": len(found),
         "pieces": sorted(session.pieces)},
    )

    piece = session.pieces["PieceA"]
    walks = {}
    real_grow = counting(pick, "grow_run", walks)
    real_adjacency = (counting(pick, "kind_adjacency", walks)
                      if hasattr(pick, "kind_adjacency") else None)
    # Faces of one row inland: moving inside a face's edge and then to the
    # next edge, over three interior edges.
    hovered = []
    for face in (2 * (n - 1) + 2, 3 * (n - 1) + 2, 4 * (n - 1) + 2):
        pts = piece.pos[list(piece.polys[face])]
        near = pts[0] * 0.5 + pts[1] * 0.5
        for step in range(10):
            loc = near + (pts.mean(axis=0) - near) * (0.01 * step)
            session.set_hover(("PieceA", piece.edge_at(face, loc)))
        hovered.append(session.hover[1])
    setattr(pick, "grow_run", real_grow)
    if real_adjacency is not None:
        setattr(pick, "kind_adjacency", real_adjacency)
    dh.record(
        "C_hover_walks_once_per_edge",
        walks.get("grow_run") == 3 and walks.get("kind_adjacency") == 1
        and len(set(hovered)) == 3,
        {"walks": walks, "edges": hovered},
    )

    mixed = bpy.data.meshes.new("Mixed")
    mixed.from_pydata(
        [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (2, 0, 0), (2.5, 0.7, 0),
         (2, 1, 0), (0.5, 2, 0)],
        [], [(0, 1, 2, 3), (1, 4, 5, 6, 2), (3, 2, 7)])
    mixed_obj = bpy.data.objects.new("Mixed", mixed)
    bpy.context.collection.objects.link(mixed_obj)
    bpy.context.view_layer.update()
    shaped = tailor._Piece(scene, mixed_obj)
    by_ends = {frozenset(e.vertices): e.index for e in mixed.edges}
    wrong = []
    for face, poly in enumerate(mixed.polygons):
        verts = list(poly.vertices)
        for k, i in enumerate(verts):
            j = verts[(k + 1) % len(verts)]
            mid = (shaped.pos[i] + shaped.pos[j]) * 0.5
            if shaped.edge_at(face, mid) != by_ends[frozenset((i, j))]:
                wrong.append([face, i, j])
    dh.record("D_face_edge_matches", not wrong and len(mixed.polygons) == 3,
              {"wrong": wrong})

    class Layout:
        # Stands for the panel's layout: every call and attribute is taken.
        def __getattr__(self, name):
            return lambda *args, **kwargs: Layout()

        def __setattr__(self, name, value):
            pass

        def panel(self, *args, **kwargs):
            return Layout(), Layout()

    panel = __import__(pkg + ".ui.dynamics.tailor_panel", fromlist=["TAILOR_PT_Tailor"])
    pattern = __import__(pkg + ".core.pattern", fromlist=["read_pattern"])
    mcp = __import__(pkg + ".mcp.handlers.seam", fromlist=["list_seams"])
    groups = __import__(pkg + ".models.groups", fromlist=["iterate_active_object_groups"])
    cut = []
    for k, name in enumerate(("CutA", "CutB")):
        obj = _grid(name, n, 5.0 + 1.3 * k)
        uv = obj.data.uv_layers.new(name="UVMap")
        co = [obj.data.vertices[loop.vertex_index].co for loop in obj.data.loops]
        uv.uv.foreach_set("vector", [v for p in co for v in (p[0] - 5.0 - 1.3 * k, p[1])])
        cloth.add(name)
        cut.append(obj)
    for group in groups.iterate_active_object_groups(scene):
        for assigned in group.assigned_objects:
            if assigned.name.startswith("Cut"):
                assigned.rest_shape_source = "UV_PATTERN"
                assigned.pattern_uv_map = "UVMap"
                assigned.pattern_scale = 1.0
    bpy.context.view_layer.update()
    state = groups.get_addon_data(scene).state
    state.merge_pairs.clear()
    for k in range(0, n - 1, 2):
        cut_pair, _index = seam_ops.add_seam(
            scene, cut[0], right[k:k + 3], cut[1], left[k:k + 3])
    seams = len(seam_ops.read_seams(cut_pair))
    alone = [seam_ops.seam_stats(scene, cut_pair, i) for i in range(seams)]

    class Self:
        layout = Layout()

    reads = {}
    real_arrays = counting(seam_ops, "_piece_arrays", reads)
    panel._info_cache.clear()
    panel.TAILOR_PT_Tailor.draw(Self(), bpy.context)
    drawn = reads.pop("_piece_arrays", 0)
    rows = panel._info_cache[0][2]["stats"]
    listed = mcp.list_seams({})
    listed_reads = reads.pop("_piece_arrays", 0)
    setattr(seam_ops, "_piece_arrays", real_arrays)
    said = [{key: row.get(key) for key in alone[0] if key not in ("pleated", "notches", "ease")}
            for row in listed.get("pairs", [{"seams": []}])[0]["seams"]]
    dh.record(
        "E_rows_read_each_piece_once",
        seams == 4 and drawn == 2 and listed_reads == 2 and rows == alone
        and said == [{key: one[key] for key in said[0]} for one in alone],
        {"seams": seams, "drawn": drawn, "listed": listed_reads, "status": listed.get("status"),
         "rows_match": rows == alone},
    )

    checks = {}
    real_split = counting(pattern, "split_vertices", checks)

    def read(scale=1.0):
        before = checks.get("split_vertices", 0)
        got = pattern.read_pattern(cut[0], "UVMap", scale)
        return got, checks.get("split_vertices", 0) - before

    getattr(pattern, "_read", {}).clear()
    first, a = read()
    first[0][:] = 0.0          # a caller's copy, not the one kept
    again, b = read()
    scaled, c = read(2.0)
    layer = cut[0].data.uv_layers["UVMap"]
    layer.uv[0].vector = (layer.uv[0].vector[0] - 0.01, layer.uv[0].vector[1])
    for loop in cut[0].data.loops:
        if loop.vertex_index == cut[0].data.loops[0].vertex_index:
            layer.uv[loop.index].vector = layer.uv[0].vector
    moved, d = read()
    cut[0].data.flip_normals()
    flipped, e = read()
    setattr(pattern, "split_vertices", real_split)
    dh.record(
        "F_pattern_checked_once",
        [a, b, c, d, e] == [1, 0, 1, 1, 1] and np.abs(again[0]).max() > 0.5
        and np.allclose(scaled[0], 2.0 * again[0]) and not np.array_equal(moved[0], again[0])
        and not np.array_equal(flipped[1], moved[1]),
        {"checks": [a, b, c, d, e], "max": float(np.abs(again[0]).max())},
    )

    import bmesh

    bpy.ops.object.select_all(action="DESELECT")
    cut[0].select_set(True)
    bpy.context.view_layer.objects.active = cut[0]
    bpy.ops.object.mode_set(mode="EDIT")
    before = pattern.read_pattern(cut[0], "UVMap", 1.0)[0]
    bm = bmesh.from_edit_mesh(cut[0].data)
    held = bm.loops.layers.uv["UVMap"]
    bm.verts.ensure_lookup_table()
    for loop in bm.verts[right[1]].link_loops:
        loop[held].uv.x += 0.02
    bmesh.update_edit_mesh(cut[0].data)
    after = pattern.read_pattern(cut[0], "UVMap", 1.0)[0]
    said = {}
    for what, call in (
        ("stats", lambda: seam_ops.seam_stats(scene, cut_pair, 0)),
        ("rebuild", lambda: seam_ops.rebuild_pair(scene, cut_pair)),
        ("list", lambda: mcp.list_seams({})),
        ("draw", lambda: (panel._info_cache.clear(), panel.TAILOR_PT_Tailor.draw(Self(), bpy.context))),
    ):
        try:
            got = call()
            said[what] = "error" if what == "list" and got.get("status") != "success" else "ok"
        except Exception as exc:
            said[what] = f"{type(exc).__name__}: {exc}"
    rows = panel._info_cache.get(0, (0, 0, {"stats": [None]}))[2]["stats"]
    bpy.ops.object.mode_set(mode="OBJECT")
    moved_by = float(np.abs(after - before).max())
    dh.record(
        "G_edit_mode_reads",
        set(said.values()) == {"ok"} and abs(moved_by - 0.02) < 1e-5
        and bool(rows[0]) and "error" not in rows[0]
        and np.array_equal(pattern.read_pattern(cut[0], "UVMap", 1.0)[0], after),
        {"said": said, "moved_by": moved_by, "row": str(rows[0])[:200]},
    )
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
