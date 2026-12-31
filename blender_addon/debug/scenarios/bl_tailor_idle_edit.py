# File: scenarios/bl_tailor_idle_edit.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The Tailor tools while a piece is in Edit Mode and nothing is being done.
#
# Reading a mesh in Edit Mode writes it (``update_from_editmode``), which
# Blender reports as an update of the object and redraws for. A viewport
# overlay or a panel that does that on every draw redraws itself for ever, and
# with the finished view on, each round evaluates it anew.
#
# Subtests:
#   A. overlay_settles: redraws of a tacked piece in Edit Mode report no
#      update once the first one has read it.
#   B. panel_settles: redraws of the Tailor panel report none either.
#   C. edit_is_seen: a vertex moved in Edit Mode is read by the next draw,
#      which then settles again.
#   D. operators_read_now: outside a draw the mesh is written on every call,
#      also for an edit no update was reported for.
#   E. select_all_measures_two_runs: with every edge selected the step strip
#      measures the two runs it shows, and counts them all.
#   F. tacks_read_each_piece_once: the marks of several tacks read each piece
#      once, and are those of one tack at a time.
#   G. undo_and_redo_are_seen: the next draw reads the mesh an undo or a redo
#      brought back.
#   H. overlay_built_after_an_edit_only: the lines and the pin dots are built
#      by the first draw after an edit, where the edit left them, and idle
#      redraws of a piece in Edit Mode build nothing.
#   I. selection_read_once: the step strip reads what is selected once after each
#      change of it or of a piece, and shows what a fresh read finds.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

# It redraws a window (wm.redraw_timer), which a background Blender has not.
NEEDS_EVENT_LOOP = True

# Reads geometry; the solver steps nothing.
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import traceback

import numpy as np

result.setdefault("errors", [])
result.setdefault("checks", {})


def imp(name):
    return __import__(pkg + "." + name, fromlist=["x"])


def _grid(name, n, x0):
    mesh = bpy.data.meshes.new(name)
    verts = [(x0 + i / (n - 1), k / (n - 1), 0.0) for k in range(n) for i in range(n)]
    faces = [(k * n + i, k * n + i + 1, (k + 1) * n + i + 1, (k + 1) * n + i)
             for k in range(n - 1) for i in range(n - 1)]
    mesh.from_pydata(verts, [], faces)
    uv = mesh.uv_layers.new(name="UVMap")
    co = [verts[loop.vertex_index] for loop in mesh.loops]
    uv.uv.foreach_set("vector", [v for p in co for v in (p[0] - x0, p[1])])
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


class Layout:
    # Stands for the panel's layout: every call and attribute is taken.
    def __getattr__(self, name):
        return lambda *args, **kwargs: Layout()

    def __setattr__(self, name, value):
        pass

    def panel(self, *args, **kwargs):
        return Layout(), Layout()


class Self:
    layout = Layout()


try:
    import bmesh

    dh = DriverHelpers(pkg, result)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    seam_ops = imp("mesh_ops.seam_ops")
    tack_ops = imp("mesh_ops.tack_ops")
    seam_math = imp("core.seam")
    panel = imp("ui.dynamics.tailor_panel")
    groups = imp("models.groups")
    scene = bpy.context.scene

    n = 9
    a = _grid("PieceA", n, 0.0)
    b = _grid("PieceB", n, 1.3)
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add(a.name)
    cloth.add(b.name)
    bpy.context.view_layer.update()
    seam_ops.add_seam(scene, a, [k * n + n - 1 for k in range(n)], b, [k * n for k in range(n)])
    for at in (0.3, 0.5, 0.7):
        dh.api.solver.tack(a.name, (at, at), b.name, (at, at))
    bpy.ops.object.select_all(action="DESELECT")
    a.select_set(True)
    bpy.context.view_layer.objects.active = a
    bpy.ops.object.mode_set(mode="EDIT")

    updates = []

    def note(_scene, depsgraph):
        updates.extend(u.id.name for u in depsgraph.updates if u.is_updated_geometry)

    def redraw(times=1):
        areas = [x for x in bpy.context.window.screen.areas if x.type == "VIEW_3D"]
        if not areas:
            raise RuntimeError("no 3D view in this screen; the overlay never draws")
        for _ in range(times):
            for area in bpy.context.window.screen.areas:
                area.tag_redraw()
            bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=1)
            bpy.context.view_layer.update()

    def draw_panel(times=1):
        for _ in range(times):
            panel.TAILOR_PT_Tailor.draw(Self(), bpy.context)
            bpy.context.view_layer.update()

    bpy.app.handlers.depsgraph_update_post.append(note)
    try:
        redraw(2)
        updates.clear()
        redraw(5)
        dh.record("A_overlay_settles", not updates, {"updates": updates[:8]})

        draw_panel(2)
        redraw(2)
        updates.clear()
        for _ in range(4):
            draw_panel()
            redraw()
        dh.record("B_panel_settles", not updates, {"updates": updates[:8]})

        def held_x(vertex):
            return round(a.data.vertices[vertex].co.x, 5)

        def move(vertex, dx, tell=True):
            bm = bmesh.from_edit_mesh(a.data)
            bm.verts.ensure_lookup_table()
            bm.verts[vertex].co.x += dx
            if tell:
                bmesh.update_edit_mesh(a.data)
            return round(bm.verts[vertex].co.x, 5)

        moved = move(0, -0.25)
        bpy.context.view_layer.update()
        redraw()
        seen = held_x(0)
        updates.clear()
        redraw(4)
        dh.record(
            "C_edit_is_seen",
            seen == moved and not updates,
            {"moved_to": moved, "read": seen, "updates": updates[:8]},
        )

        # Undo and redo replace the mesh: the next draw reads it again.
        bpy.ops.ed.undo_push(message="before")
        move(0, -0.25)
        bpy.ops.ed.undo_push(message="moved")
        redraw()
        replayed = {}
        for name, step in (("undo", bpy.ops.ed.undo), ("redo", bpy.ops.ed.redo)):
            step()
            a = bpy.data.objects["PieceA"]
            redraw()
            bm = bmesh.from_edit_mesh(a.data)
            bm.verts.ensure_lookup_table()
            replayed[name] = (held_x(0), round(bm.verts[0].co.x, 5))
        updates.clear()
        redraw(3)
        dh.record(
            "G_undo_and_redo_are_seen",
            all(read == edit for read, edit in replayed.values())
            and replayed["undo"] != replayed["redo"] and not updates,
            {"read_and_edit": replayed, "updates": updates[:8]},
        )

        silent = move(0, -0.25, tell=False)
        before = held_x(0)
        seam_ops._sync_edit(a)
        dh.record(
            "D_operators_read_now",
            before != silent and held_x(0) == silent,
            {"before": before, "after": held_x(0), "edit": silent},
        )
        # What the overlay draws on the cloth is built anew after an edit, not
        # on each redraw: a fold line and a pinned vertex, moved in the ways an
        # artist moves them.
        overlay = imp("ui.dynamics.overlay")
        imp("mesh_ops.fold_ops")._write_folds(a, {n * n * k + k + n: 90.0 for k in range(0, n * 3, n)}, False)
        bpy.ops.mesh.select_all(action="DESELECT")
        bm = bmesh.from_edit_mesh(a.data)
        bm.verts.ensure_lookup_table()
        bm.verts[0].select = True
        bmesh.update_edit_mesh(a.data)
        a.vertex_groups.new(name="Held")
        bpy.ops.object.vertex_group_assign()
        cloth.create_pin(a.name, "Held")
        built, real_build = [], overlay._build_snap_batches

        def counting_build(*args):
            built.append(1)
            return real_build(*args)

        def dot():
            return np.array(next(iter(overlay._overlay_cache["pin_data"]))[0])

        def pinned_at():
            bm = bmesh.from_edit_mesh(a.data)
            bm.verts.ensure_lookup_table()
            return np.array(a.matrix_world @ bm.verts[0].co)

        overlay._build_snap_batches = counting_build
        try:
            redraw(3)
            built.clear()
            redraw(6)
            idle, follows = len(built), {}
            for name, step in {
                "bmesh": lambda: move(0, 0.1),
                "translate": lambda: bpy.ops.transform.translate(value=(0.0, 0.0, 0.2)),
                "undo": lambda: bpy.ops.ed.undo(),
            }.items():
                bpy.ops.ed.undo_push(message="before " + name)
                if name == "undo":
                    move(0, 0.3)
                    bpy.ops.ed.undo_push(message="to undo")
                    redraw()
                built.clear()
                step()
                a = bpy.data.objects["PieceA"]
                bpy.context.view_layer.update()
                redraw(3)
                follows[name] = (len(built), float(np.abs(dot() - pinned_at()).max()))
        finally:
            overlay._build_snap_batches = real_build
        dh.record(
            "H_overlay_built_after_an_edit_only",
            idle == 0 and all(1 <= count < 3 and off < 1e-5 for count, off in follows.values()),
            {"idle": idle, "follows": follows},
        )
    finally:
        bpy.app.handlers.depsgraph_update_post.remove(note)

    walks, real_chains = [], seam_math.chains_from_edges

    def counting_chains(edges):
        walks.append(1)
        return real_chains(edges)

    def same_runs(one, two):
        return one[1] == two[1] and len(one[0]) == len(two[0]) and all(
            x[:4] == y[:4] and np.array_equal(x[4], y[4]) for x, y in zip(one[0], two[0]))

    def select_edge(number):
        bm = bmesh.from_edit_mesh(a.data)
        bm.edges.ensure_lookup_table()
        for edge in bm.edges:
            edge.select = False
        bm.edges[number].select = True
        bmesh.update_edit_mesh(a.data, loop_triangles=False, destructive=False)

    seam_math.chains_from_edges = counting_chains
    reads = {}
    try:
        for name, change in {
            "all": lambda: bpy.ops.mesh.select_all(action="SELECT"),
            "one": lambda: select_edge(3),
            "another": lambda: select_edge(40),
            "more": lambda: bpy.ops.mesh.select_more(),
            "invert": lambda: bpy.ops.mesh.select_all(action="INVERT"),
            "edited": lambda: bpy.ops.transform.translate(value=(0.1, 0.0, 0.0)),
            "scaled": lambda: setattr(a, "scale", (2.0, 1.0, 1.0)),
            "undo": lambda: (bpy.ops.ed.undo_push(message="one"), select_edge(5),
                             bpy.ops.ed.undo_push(message="two"), bpy.ops.ed.undo()),
        }.items():
            change()
            a = bpy.data.objects["PieceA"]
            walks.clear()
            shown = [panel.selection_runs(bpy.context) for _ in range(4)]
            times = len(walks)
            getattr(panel, "_runs_cache", {}).clear()
            fresh = panel.selection_runs(bpy.context)
            reads[name] = (times, len(fresh[0]), all(same_runs(s, fresh) for s in shown))
    finally:
        seam_math.chains_from_edges = real_chains
    dh.record("I_selection_read_once", all(t == 1 and n and same for t, n, same in reads.values()), reads)

    bpy.ops.mesh.select_all(action="SELECT")
    measured = []
    real_length = seam_math.chain_length

    def counting_length(points):
        measured.append(len(points))
        return real_length(points)

    seam_math.chain_length = counting_length
    try:
        runs, why = panel.selection_runs(bpy.context)
    finally:
        seam_math.chain_length = real_length
    bm = bmesh.from_edit_mesh(a.data)
    chains = seam_math.chains_from_edges([(e.verts[0].index, e.verts[1].index) for e in bm.edges])
    dh.record(
        "E_select_all_measures_two_runs",
        not why and len(chains) > 2 and len(runs) == len(chains) and len(measured) == 2
        and all(run[1] > 0.0 for run in runs[:2]),
        {"why": why, "runs": len(runs), "chains": len(chains), "measured": len(measured)},
    )

    bpy.ops.object.mode_set(mode="OBJECT")

    def points_of(obj):
        return seam_ops._world_array(scene, obj)

    built = []
    real_piece = tack_ops._Piece

    def counting_piece(scene_, obj):
        built.append(obj.name)
        return real_piece(scene_, obj)

    tack_ops._Piece = counting_piece
    try:
        marks = tack_ops.marks(scene, points_of)
    finally:
        tack_ops._Piece = real_piece
    state = groups.get_addon_data(scene).state
    alone = []
    for tack in state.tacks:
        ends = []
        for obj, spot in zip(tack_ops.pieces(tack), (tack.point_a, tack.point_b)):
            piece = real_piece(scene, obj)
            face, weights, _ = piece.find([tuple(spot)])
            ends.append(weights[0] @ np.asarray(points_of(obj), dtype=np.float64)[piece.tri[face[0]]])
        alone.append(ends)
    dh.record(
        "F_tacks_read_each_piece_once",
        sorted(built) == ["PieceA", "PieceB"] and len(marks) == 3 and np.array_equal(marks, alone),
        {"built": built, "marks": len(marks)},
    )
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
