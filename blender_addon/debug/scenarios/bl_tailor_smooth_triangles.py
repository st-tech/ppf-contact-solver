# File: scenarios/bl_tailor_smooth_triangles.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The finished view of cloth made of triangles, whose smooth surface is laid
# with nodes. Judged by the mesh Blender evaluates. No solve is needed.
#
#   A. folds_do_not_ripple: over a round fold of triangles the normals waver by
#      less than half of what Subdivision Surface gives. In the view, that moves the
#      points out first, the radius is kept.
#   B. edges_stay_straight: a straight open edge is straight, and the ends stay.
#   C. seams_stay_closed: runs with different vertex counts leave no gap.
#   D. a_crease_holds: an edge marked as sharp keeps its line, a half marked one
#      lies between, and a marked point stays.
#   E. zero_is_the_simulated_mesh: smoothness 0 adds no point and moves none.
#   F. same_points_in_motion: a moved piece gives the same faces, and the
#      pattern's UV map runs on evenly.
#   H. a_half_sharp_line_is_even: a crease of any strength is as high at the
#      points of the mesh as between them.
#   I. a_tight_fold_is_whole: one tighter than a cell, across the triangles, does
#      not bulge or tear where its angle passes that of a crease.
#   J. a_pressed_pleat_is_straight: a fold along the mesh is one crease, though it
#      is folded a little more at one point than at the next.
#   K. the_pattern_stays_on_the_cloth: flat cloth of uneven cells keeps its UV,
#      also beside a cut in the map.
#   L. a_corner_of_the_pattern_stays: also at the end of a cut in the map, where the
#      border of the cloth runs straight on.
#   M. no_nick_on_a_tight_ridge: also at points with four or eight edges the
#      surface has no kink, and its faces are cut across for the renderer.
#   G. which_surface: mostly triangles get this one, also with quads among
#      them; mostly quads keep Subdivision Surface.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)

_DRIVER_BODY = r"""
import traceback
import numpy as np

result.setdefault("errors", [])
R = 0.015


def _sheet(name, x0, x1, nx, ny, quads=0, bend=0.0):
    # Rows of triangles; the first *quads* rows are quads. *bend*: rolled over a fold of this radius.
    verts = []
    for j, i in np.ndindex(ny + 1, nx + 1):
        x, y = x0 + (x1 - x0) * i / nx, 0.2 * j / ny
        if bend:
            t = min(max((y - 0.1) / bend, -np.pi / 2), np.pi / 2)
            down = max(abs(y - 0.1) - bend * np.pi / 2, 0.0)
            verts.append((x, bend * np.sin(t), bend * np.cos(t) - down))
        else:
            verts.append((x, y, 0.0))
    k = lambda i, j: j * (nx + 1) + i
    faces = []
    for j in range(ny):
        for i in range(nx):
            q = (k(i, j), k(i + 1, j), k(i + 1, j + 1), k(i, j + 1))
            faces += [q] if j < quads else [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
    mesh = bpy.data.meshes.new(name + "_mesh")
    mesh.from_pydata(verts, [], faces)
    uv = mesh.uv_layers.new(name="UVMap")
    for loop in mesh.loops:
        i, j = loop.vertex_index % (nx + 1), loop.vertex_index // (nx + 1)
        uv.data[loop.index].uv = (i / nx, j / ny)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj, (lambda i: [k(i, j) for j in range(ny + 1)])


def drawn(obj):
    bpy.context.view_layer.update()
    got = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = got.to_mesh()
    pts = np.array([v.co[:] for v in mesh.vertices])
    normals = np.array([v.normal[:] for v in mesh.vertices])
    faces = [tuple(p.vertices) for p in mesh.polygons]
    use = {}
    for p in mesh.polygons:
        for e in p.edge_keys:
            use[e] = use.get(e, 0) + 1
    rim = [e for e, n in use.items() if n == 1]
    uvs = np.array([(*pts[l.vertex_index], *mesh.uv_layers[0].data[l.index].uv) for l in mesh.loops])
    got.to_mesh_clear()
    return pts, normals, faces, rim, uvs


def wavers(pts, normals):
    # On the round part: how far the normals are off the fold's, and its radius.
    turn = np.arctan2(pts[:, 1], pts[:, 2])
    on = (np.abs(turn) < np.radians(50)) & (np.abs(pts[:, 0] - 0.1) < 0.06)
    off = np.degrees(np.arctan2(normals[on, 1], normals[on, 2]) - turn[on])
    off = (off + 90.0) % 180.0 - 90.0
    return float(off.std()), float(np.hypot(pts[on, 1], pts[on, 2]).mean())


try:
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    mod = lambda n: __import__(pkg + "." + n, fromlist=["x"])
    groups = mod("models.groups")
    registry = mod("core.uuid_registry")
    seams = mod("mesh_ops.seam_ops")
    ops = mod("mesh_ops.finished_ops")
    surface = mod("mesh_ops.loop_surface")
    scene = bpy.context.scene
    bpy.ops.object.create_group()
    group = next(groups.iterate_active_object_groups(scene))
    group.object_type = "SHELL"
    state = groups.get_addon_data(scene).state

    def assign(*objs):
        group.assigned_objects.clear()
        for obj in objs:
            item = group.assigned_objects.add()
            item.name = obj.name
            item.uuid = registry.get_or_create_object_uuid(obj)

    # ----- M: points with four and eight edges on a tight ridge -------------
    def nick():
        # A roof of 110 degrees whose cells are halved in turn one way and the other.
        n, cell, lean = 12, 0.0136, np.radians(55.0)
        verts = [(cell * i, cell * (j - 6) * np.cos(lean), -cell * abs(j - 6) * np.sin(lean)) for j in range(13) for i in range(n + 1)]
        faces = []
        for j in range(12):
            for i in range(n):
                a, b, c, d = (q * (n + 1) + p for p, q in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)))
                faces += [(a, b, c), (a, c, d)] if (i + j) % 2 else [(a, b, d), (b, c, d)]
        mesh = bpy.data.meshes.new("Roof")
        mesh.from_pydata(verts, [], faces)
        roof = bpy.data.objects.new("Roof", mesh)
        scene.collection.objects.link(roof)
        roof.modifiers.new("S", "NODES").node_group = tree = surface.surface_nodes(ops._Nodes("Smooth Roof"))
        found = {}
        for level in (2, 5):
            surface.set_level(tree, level, level)
            roof.update_tag()
            bpy.context.view_layer.update()
            got = roof.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
            got.calc_loop_triangles()
            inner = [6 * (n + 1) + i for i in range(2, n - 1)]          # on the ridge
            at = {v: [] for v in inner}
            for t in got.loop_triangles:                                # as a renderer cuts them
                for v in t.vertices:
                    if v in at:
                        at[v].append((tuple(t.vertices), np.array(t.normal[:])))
            if level == 2:
                around = np.bincount(np.array([e.vertices[:] for e in mesh.edges]).ravel(), minlength=len(verts))
                found["cut along"] = sum(len(at[v]) - int(around[v]) for v in inner)
            else:
                found["kink"] = round(max(float(np.degrees(np.arccos(np.clip(one[1] @ two[1], -1.0, 1.0))))
                                          for v in inner for one in at[v] for two in at[v] if len(set(one[0]) & set(two[0])) == 2), 1)
            roof.to_mesh_clear()
        bpy.data.objects.remove(roof)
        return found

    nicks = nick()
    mcp_check(result, "M_no_nick_on_a_tight_ridge", nicks["cut along"] == 0 and nicks["kink"] < 8.0, nicks)

    # ----- A: the surface alone, against the modifier it stands in for ------
    fold, _ = _sheet("Fold", 0.0, 0.2, 20, 20, bend=R)
    def alone(obj):
        tree = surface.surface_nodes(ops._Nodes("Smooth Alone"))        # goes with the next view
        surface.set_level(tree, 2, 2)
        obj.modifiers.new("S", "NODES").node_group = tree
        got = drawn(obj)
        obj.modifiers.clear()
        return got

    laid = wavers(*alone(fold)[:2])
    fold.modifiers.new("S", "SUBSURF").levels = 2
    divided = wavers(*drawn(fold)[:2])
    fold.modifiers.clear()
    assign(fold)
    bpy.context.view_layer.update()
    ops.add_finished_view(scene, [fold], thickness=0.0, smoothness=2)
    shown = wavers(*drawn(ops.finished_view(scene))[:2])
    ops.remove_finished_view(scene)
    mcp_check(result, "A_folds_do_not_ripple",
              laid[0] < 0.5 * divided[0] and 0.9 * R < laid[1] < 1.001 * R
              and shown[0] < 0.5 * divided[0] and 0.98 * R < shown[1] < 1.02 * R, {"shown": shown, "laid": laid, "divided": divided})

    # ----- B --------------------------------------------------------
    flat, _ = _sheet("Flat", 0.0, 0.2, 10, 10)
    assign(flat)
    bpy.context.view_layer.update()
    ops.add_finished_view(scene, [flat], thickness=0.0, smoothness=2)
    pts, _, _, rim, _ = drawn(ops.finished_view(scene))
    kind = ops.finished_view(scene).modifiers["Smooth"].type
    ops.remove_finished_view(scene)
    edge = pts[sorted({v for e in rim for v in e})]
    away = np.minimum(np.minimum(np.abs(edge[:, 0]), np.abs(edge[:, 0] - 0.2)),
                      np.minimum(np.abs(edge[:, 1]), np.abs(edge[:, 1] - 0.2)))
    ends = [float(np.linalg.norm(pts - np.array(c), axis=1).min())
            for c in ((0, 0, 0), (0.2, 0, 0), (0, 0.2, 0), (0.2, 0.2, 0))]
    mcp_check(result, "B_edges_stay_straight", kind == "NODES" and away.max() < 1e-6 and max(ends) < 1e-6,
              {"off the edge": float(away.max()), "corners": ends})

    # ----- D --------------------------------------------------------
    ridge, _ = _sheet("Ridge", 0.0, 0.2, 10, 10)
    for v in ridge.data.vertices:
        v.co.z = -abs(v.co.y - 0.1)
    sharp = ridge.data.attributes.new("crease_edge", "FLOAT", "EDGE")
    line = [e.index for e in ridge.data.edges if all(abs(ridge.data.vertices[v].co.y - 0.1) < 1e-6 for v in e.vertices)]
    tops = []
    for value in (0.0, 0.5, 1.0):
        for k in line:
            sharp.data[k].value = value
        pts = alone(ridge)[0]
        tops.append(float(pts[np.abs(pts[:, 0] - 0.1) < 0.03][:, 2].max()))
    for k in line:
        sharp.data[k].value = 0.0
    held = ridge.data.attributes.new("crease_vert", "FLOAT", "POINT")
    middle = min(ridge.data.vertices, key=lambda v: abs(v.co.x - 0.1) + abs(v.co.y - 0.1))
    held.data[middle.index].value = 1.0
    near = float(np.linalg.norm(alone(ridge)[0] - np.array(middle.co[:]), axis=1).min())
    mcp_check(result, "D_a_crease_holds",
              abs(tops[2]) < 1e-6 and tops[0] < tops[1] < tops[2] and near < 1e-6, {"tops": tops, "point": near})

    # ----- H --------------------------------------------------------
    held.data[middle.index].value = 0.0
    waves = {}
    for value in (0.25, 0.5, 0.75):
        for k in line:
            sharp.data[k].value = value
        pts = alone(ridge)[0]
        on = pts[(np.abs(pts[:, 1] - 0.1) < 1e-5) & (np.abs(pts[:, 0] - 0.1) < 0.05)]
        waves[str(value)] = [len(on), float(np.ptp(on[:, 2]))]
    mcp_check(result, "H_a_half_sharp_line_is_even",
              all(count > 10 and wave < 1e-5 for count, wave in waves.values()), waves)

    # ----- I --------------------------------------------------------
    cell, tight, n, turn = 0.01, 0.003, 40, np.radians(15.0)
    j, i = (g.ravel() for g in np.mgrid[:n + 1, :n + 1])
    flat_xy = np.stack([(i + 0.5 * (j % 2)) * cell, j * cell * np.sqrt(0.75)], axis=1)
    flat_xy -= flat_xy.mean(axis=0)
    u = flat_xy @ np.array([np.cos(turn), np.sin(turn)])
    w = flat_xy @ np.array([-np.sin(turn), np.cos(turn)])
    round_ = np.clip(u / tight, -np.pi / 2, np.pi / 2)
    at = np.stack([tight * np.sin(round_), w,
                   tight * np.cos(round_) - np.maximum(np.abs(u) - tight * np.pi / 2, 0.0)], axis=1)
    faces = []
    for row in range(n):
        for col in range(n):
            q = [row * (n + 1) + col, row * (n + 1) + col + 1, (row + 1) * (n + 1) + col + 1, (row + 1) * (n + 1) + col]
            faces += [(q[0], q[1], q[3]), (q[1], q[2], q[3])] if row % 2 == 0 else [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
    mesh = bpy.data.meshes.new("Tight")
    mesh.from_pydata(at.tolist(), [], faces)
    layer = mesh.uv_layers.new(name="UVMap")
    for loop in mesh.loops:
        layer.data[loop.index].uv = flat_xy[loop.vertex_index]
    tight_fold = bpy.data.objects.new("Tight", mesh)
    scene.collection.objects.link(tight_fold)
    assign(tight_fold)
    bpy.context.view_layer.update()
    ops.add_finished_view(scene, [tight_fold], thickness=0.002, smoothness=2)
    pts = drawn(ops.finished_view(scene))[0]
    ops.remove_finished_view(scene)
    tops = [float(pts[np.abs(pts[:, 1] - y) < 0.002][:, 2].max()) for y in np.arange(-0.098, 0.1, 0.004)]
    mcp_check(result, "I_a_tight_fold_is_whole", np.ptp(tops) < 0.00085, {"ridge waves by": float(np.ptp(tops))})

    # ----- J --------------------------------------------------------
    rows, cols = 40, 21
    j, i = (g.ravel() for g in np.mgrid[:rows + 1, :cols])
    side = (i - cols // 2) * cell
    steep = np.radians(55.0 + 9.0 * np.sin(2.0 * np.pi * j / 8.0))
    at = np.stack([side * np.cos(steep), j * cell, -np.abs(side) * np.sin(steep)], axis=1)
    faces = []
    for row in range(rows):
        for col in range(cols - 1):
            q = [row * cols + col, row * cols + col + 1, (row + 1) * cols + col + 1, (row + 1) * cols + col]
            faces += [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
    mesh = bpy.data.meshes.new("Pleat")
    mesh.from_pydata(at.tolist(), [], faces)
    layer = mesh.uv_layers.new(name="UVMap")
    for loop in mesh.loops:
        layer.data[loop.index].uv = (side[loop.vertex_index], j[loop.vertex_index] * cell)
    pleat = bpy.data.objects.new("Pleat", mesh)
    scene.collection.objects.link(pleat)
    assign(pleat)
    bpy.context.view_layer.update()
    ops.add_finished_view(scene, [pleat], smoothness=2)
    pts = drawn(ops.finished_view(scene))[0]
    ops.remove_finished_view(scene)
    tops = [float(pts[np.abs(pts[:, 1] - y) < 0.0015][:, 2].max()) for y in np.arange(0.06, 0.34, 0.005)]
    mcp_check(result, "J_a_pressed_pleat_is_straight", np.ptp(tops) < 0.0005, {"edge waves by": float(np.ptp(tops))})

    # ----- K --------------------------------------------------------
    n = 20
    j, i = (g.ravel().astype(float) for g in np.mgrid[:n + 1, :n + 1])
    inner = (i > 0) & (i < n) & (j > 0) & (j < n) & (i != n // 2)
    uneven = np.random.default_rng(1).uniform(-0.35, 0.35, (len(i), 2)) * inner[:, None]
    xy = (np.stack([i, j], axis=1) + uneven) * cell
    faces = []
    for row in range(n):
        for col in range(n):
            q = [row * (n + 1) + col, row * (n + 1) + col + 1, (row + 1) * (n + 1) + col + 1, (row + 1) * (n + 1) + col]
            faces += [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
    mesh = bpy.data.meshes.new("Uneven")
    mesh.from_pydata([(x, y, 0.0) for x, y in xy], [], faces)
    layer = mesh.uv_layers.new(name="Pattern")
    aside = np.array([1.0, 0.0])            # the right half is drawn elsewhere on the map
    for poly in mesh.polygons:
        right = np.mean([xy[v][0] for v in poly.vertices]) > n * cell / 2
        for k in poly.loop_indices:
            layer.data[k].uv = xy[mesh.loops[k].vertex_index] + aside * right
    uneven_cloth = bpy.data.objects.new("Uneven", mesh)
    scene.collection.objects.link(uneven_cloth)
    tree = surface.surface_nodes(ops._Nodes("Smooth With Pattern"), "Pattern")
    surface.set_level(tree, 2, 2)
    uneven_cloth.modifiers.new("Smooth", "NODES").node_group = tree
    bpy.context.view_layer.update()
    got = uneven_cloth.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    off = []
    for poly in got.polygons:
        place = np.array([got.vertices[v].co[:2] for v in poly.vertices])
        uv = np.array([got.uv_layers["Pattern"].data[k].uv[:] for k in poly.loop_indices])
        right = place[:, 0].mean() > n * cell / 2
        inside = (np.minimum(place, n * cell - place).min(axis=1) > 1.5 * cell) & (np.abs(place[:, 0] - n * cell / 2) > 1.5 * cell)
        off += (np.linalg.norm(place + aside * right - uv, axis=1) * np.where(inside, 1.0, 1.0j)).tolist()
    off = np.array(off)
    away, near = float(off.real.max()), float(off.imag.max())
    mcp_check(result, "K_the_pattern_stays_on_the_cloth", len(got.polygons) == 15 * len(faces) and away < 1e-5 and near < 0.0025,
              {"off by": away, "beside an edge or a cut": near})
    # Where the cut ends, the border of the cloth runs straight on and the pattern has a corner.
    drawn_at = np.array([d.uv[:] for d in got.uv_layers["Pattern"].data])
    short = [float(np.linalg.norm(drawn_at - [n * cell / 2 + way, y], axis=1).min()) for way in (0.0, 1.0) for y in (0.0, n * cell)]
    mcp_check(result, "L_a_corner_of_the_pattern_stays", max(short) < 1e-5, {"short of it by": short})
    bpy.data.objects.remove(uneven_cloth)

    # ----- C, E, F: in the view, with a seam of 20 against 30 edges -
    a, col_a = _sheet("A", 0.0, 0.1, 10, 20, bend=0.05)
    b, col_b = _sheet("B", 0.1005, 0.2, 10, 30, bend=0.05)
    assign(a, b)
    bpy.context.view_layer.update()
    seams.add_seam(scene, a, col_a(10), b, col_b(0), name="ab")
    ops.add_finished_view(scene, thickness=0.0, smoothness=2)
    view = ops.finished_view(scene)
    pts, _, faces, rim, uvs = drawn(view)
    gaps = [e for e in rim if all(abs(pts[v][0] - 0.10025) < 0.002 for v in e)]
    mcp_check(result, "C_seams_stay_closed", view.modifiers["Smooth"].type == "NODES" and not gaps,
              {"kind": view.modifiers["Smooth"].type, "open": len(gaps)})
    # The pattern runs with the cloth: across the pieces u grows with x alone.
    mine = uvs[(uvs[:, 0] < 0.09)]
    slip = float(np.abs(mine[:, 3] - mine[:, 0] / 0.1).max())
    for v in a.data.vertices:               # the seam stays closed
        v.co.z += 0.01 * np.sin(np.pi * v.co.x / 0.1)
    a.data.update()
    moved = drawn(view)
    mcp_check(result, "F_same_points_in_motion",
              moved[2] == faces and float(np.abs(moved[0] - pts).max()) > 1e-3 and slip < 0.05,
              {"faces": len(faces), "slip": slip})
    view.ppf_finished.smoothness = 0
    plain = drawn(view)[0]
    for m in view.modifiers:
        m.show_viewport = m.name == "Sew"
    sewn = drawn(view)[0]
    mcp_check(result, "E_zero_is_the_simulated_mesh",
              len(plain) == len(sewn) and float(np.abs(plain - sewn).max()) < 1e-7, [len(plain), len(sewn)])
    ops.remove_finished_view(scene)

    # ----- G --------------------------------------------------------
    kinds = {}
    for rows in (0, 3, 9):
        p, col_p = _sheet("P%d" % rows, 1.0, 1.1, 5, 10, quads=rows)
        q, col_q = _sheet("Q%d" % rows, 1.1005, 1.2, 5, 10, quads=rows)
        assign(p, q)
        bpy.context.view_layer.update()
        seams.add_seam(scene, p, col_p(5), q, col_q(0), name="pq%d" % rows)
        ops.add_finished_view(scene, [p, q], smoothness=1)
        view = ops.finished_view(scene)
        kinds[str(rows)] = [view.modifiers["Smooth"].type, len(drawn(view)[0]) > 0]
        ops.remove_finished_view(scene)
    mcp_check(result, "G_which_surface",
              kinds == {"0": ["NODES", True], "3": ["NODES", True], "9": ["SUBSURF", True]}, kinds)

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = ml.MCP_LIB + "\n" + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
