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
    finally:
        bpy.app.handlers.depsgraph_update_post.remove(note)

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
