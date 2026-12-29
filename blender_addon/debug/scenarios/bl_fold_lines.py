# File: scenarios/bl_fold_lines.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Fold lines inside a piece: edges of a cloth mesh that rest at an angle of
# their own, held on the mesh and shipped with the scene.
#
#   A. set_and_listed: runs as lists and as text, the back side, 0 to take a
#      line off, and replace; the tool lists what the API set.
#   B. refusals: no such edge, a cut edge, faces that disagree, an angle past
#      half a turn, a group that is not Shell; each leaves the lines as they were.
#   C. follows_the_mesh: the lines stay on their edges when an edge is cut in
#      two, when other points are deleted, through undo and in a saved file.
#      A mesh linked from another file is refused.
#   D. stale_refused: with the cloth gone on one side of a line, the tool names
#      the problem and Transfer refuses.
#   E. buttons: Fold, Flip, Select and Remove in Edit Mode and out of it.
#   F. encoded: the payload carries the edges and angles, also for a piece
#      whose twin has the same mesh and no line, and its hash follows them.
#   G. arcs: the arc of a line lies on the side it folds to.
#   H. node_graph: a graph made from the scene writes the lines again, and an
#      edge no longer in the graph is plain cloth.
#   I. rebuilt_exactly: the graph of a scene writes odd angles again to the
#      last bit, two that are nearly the same included.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_BODY = r"""
import math
import os
import traceback

import bmesh
import numpy as np

result.setdefault("errors", [])
# Vertex i + ACROSS * j. The line of column i goes i, i + 5, i + 10, i + 15.
ACROSS, DOWN = 5, 4


def sheet(name, x=0.0, turned=()):
    vert = [(x + 0.1 * i, 0.1 * j, 0.0) for j in range(DOWN) for i in range(ACROSS)]
    face = []
    for j in range(DOWN - 1):
        for i in range(ACROSS - 1):
            a = i + ACROSS * j
            q = (a, a + 1, a + ACROSS + 1, a + ACROSS)
            face.append(q[::-1] if len(face) in turned else q)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vert, [], face)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def column(i):
    return [i + ACROSS * j for j in range(DOWN)]


try:
    dh = DriverHelpers(pkg, result)
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    from importlib import import_module
    fold_ops = import_module(pkg + ".mesh_ops.fold_ops")
    call = import_module(pkg + ".nodes.apply").call
    solver = dh.api.solver
    obj = sheet("Cloth")
    sheet("Mixed", 1.0, turned=(0,))
    sheet("Wall", 2.0)
    group = solver.create_group("Shell", "SHELL")
    group.add("Cloth", "Mixed")
    static = solver.create_group("Static", "STATIC")
    static.add("Wall")
    dh.save_blend(PROBE_DIR, "fold_lines.blend")
    root = dh.configure_state(project_name="fold_lines", frame_count=2, frame_rate=30)
    state = root.state
    gid = group.uuid

    def held(name="Cloth"):
        rows = call("list_fold_lines", group_uuid=gid, object_name=name)["lines"]
        return sorted((row["angle"], row["vertices"]) for row in rows)

    def refusal(fn, *args, **kwargs):
        try:
            fn(*args, **kwargs)
        except Exception as exc:
            return str(exc)
        return ""

    def put(runs, **kwargs):
        return solver.set_fold_lines(gid, "Cloth", runs, **kwargs)

    def only(obj, mode="OBJECT"):
        if bpy.context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        for o in bpy.data.objects:
            o.select_set(o == obj)
        bpy.context.view_layer.objects.active = obj
        if mode != "OBJECT":
            bpy.ops.object.mode_set(mode=mode)

    # ----- A
    seen = {"answer": put([column(1), column(3)], angle=168)}
    seen["two"] = held()
    put("2, 7, 12, 17", angle=90, side="back")
    seen["text"] = held()
    put([column(3)[:2]], angle=0)
    seen["shorter"] = held()
    put([column(1)], replace=True)
    seen["replaced"] = held()
    put([], replace=True)
    seen["none"] = [held(), obj.data.attributes.get("ppf_fold_angle") is None]
    dh.record("A_set_and_listed",
              seen["answer"]["edges"] == 6 and seen["answer"]["line_count"] == 2
              and seen["two"] == [(168.0, column(1)), (168.0, column(3))]
              and seen["text"][0] == (-90.0, column(2)) and len(seen["text"]) == 3
              and seen["shorter"][-1] == (168.0, column(3)[1:])
              and seen["replaced"] == [(170.0, column(1))] and seen["none"] == [[], True], seen)

    # ----- B
    put([column(1)], angle=100)
    said = {
        "edge": refusal(put, [[1, 12]]),
        "vertex": refusal(put, [[1, 400]]),
        "cut": refusal(put, [column(2), column(0)]),
        "angle": refusal(put, [column(2)], angle=181),
        "nan": refusal(put, [column(2)], angle=float("nan")),
        "side": refusal(put, [column(2)], side="up"),
        "short": refusal(put, [[7]]),
        "empty": refusal(put, []),
        "turned": refusal(solver.set_fold_lines, gid, "Mixed", [column(1)]),
        "static": refusal(solver.set_fold_lines, static.uuid, "Wall", [column(1)]),
    }
    words = {"edge": "no edge", "vertex": "400", "cut": "one side", "angle": "180", "nan": "nan",
             "side": "side", "short": "two vertices", "empty": "no line", "turned": "opposite sides", "static": "SHELL"}
    dh.record("B_refusals", all(words[k] in said[k] for k in words)
              and held() == [(100.0, column(1))] and held("Mixed") == [], said)

    # ----- C
    put([column(1)], angle=168, replace=True)
    put([column(3)], angle=-120)
    def places():
        # Where the lines lie, whatever their points are numbered.
        edges, angles = fold_ops.read_folds(obj)
        at = np.array([v.co[:] for v in obj.data.vertices])
        return sorted((round(float(a), 1), round(float(at[e, 0].mean()), 3),
                       round(float(np.linalg.norm(at[e[0]] - at[e[1]])), 3)) for e, a in zip(edges, angles))
    before = places()
    path = os.path.join(PROBE_DIR, "fold_saved.blend")
    bpy.ops.wm.save_as_mainfile(filepath=path, copy=True)
    with bpy.data.libraries.load(path) as (inside, wanted):
        wanted.objects = ["Cloth"]
    saved = [tuple(round(float(x), 1) for x in part.ravel()) for part in fold_ops.read_folds(wanted.objects[0])]
    now = [tuple(round(float(x), 1) for x in part.ravel()) for part in fold_ops.read_folds(obj)]
    bpy.data.objects.remove(wanted.objects[0])
    with bpy.data.libraries.load(path, link=True) as (inside, wanted):
        wanted.meshes = [obj.data.name]
    own, obj.data = obj.data, wanted.meshes[0]
    only(obj)
    linked = [refusal(put, [column(2)]), refusal(bpy.ops.object.tailor_select_fold_lines, angle=168.0),
              len(held())]
    obj.data = own
    dh.record("C_linked_mesh_refused", all("linked from another" in why for why in linked[:2])
              and linked[2] == 2 and bpy.context.mode == "OBJECT", linked)
    only(obj, "EDIT")
    bm = bmesh.from_edit_mesh(obj.data)
    bm.edges.ensure_lookup_table()
    edge = next(e for e in bm.edges if {v.index for v in e.verts} == {6, 11})
    bmesh.ops.subdivide_edges(bm, edges=[edge], cuts=1, use_grid_fill=True)
    bmesh.update_edit_mesh(obj.data)
    bpy.ops.object.mode_set(mode="OBJECT")
    cut = places()
    bpy.ops.ed.undo_push(message="cut")
    solver.set_fold_lines(gid, "Cloth", [column(2)], angle=33)
    bpy.ops.ed.undo_push(message="line")
    with_third = places()
    bpy.ops.ed.undo()
    obj = bpy.data.objects["Cloth"]
    state = dh.groups.get_addon_data(bpy.context.scene).state
    undone = places()
    only(obj, "EDIT")
    bm = bmesh.from_edit_mesh(obj.data)
    corner = min(bm.verts, key=lambda v: v.co.x + v.co.y)
    bmesh.ops.delete(bm, geom=[corner], context="VERTS")
    bmesh.update_edit_mesh(obj.data)
    in_edit = len(fold_ops.read_folds(obj)[0])
    bpy.ops.object.mode_set(mode="OBJECT")
    dh.record("C_follows_the_mesh",
              saved == now and len(before) == 6
              and sorted(p[2] for p in cut if p[0] == 168.0) == [0.05, 0.05, 0.1, 0.1]
              and all(p[1] == 0.1 for p in cut if p[0] == 168.0)
              and len(with_third) == 10 and undone == cut and in_edit == 7,
              {"before": before, "cut": cut, "third": with_third, "undone": undone, "in_edit": in_edit,
               "saved": saved, "now": now})

    # ----- D: the corner took the cloth off one side of the first line.
    listed = call("list_fold_lines", group_uuid=gid, object_name="Cloth")
    why = refusal(dh.encoder_mesh.encode_obj, bpy.context)
    dh.record("D_stale_refused", "one side" in str(listed["problem"]) and "one side" in why
              and "Cloth" in why, {"listed": listed, "why": why})
    fresh = sheet("Fresh")
    obj.data = fresh.data
    bpy.data.objects.remove(fresh)
    clean = call("list_fold_lines", group_uuid=gid, object_name="Cloth")

    # ----- E
    only(obj, "EDIT")
    import_module(pkg + ".mesh_ops.seam_ops").select_edges(obj, list(zip(column(1), column(1)[1:])))
    state.fold_line_angle = math.radians(150.0)
    answers = [bpy.ops.object.tailor_set_fold_lines()]
    buttons = {"edit": held()}
    answers.append(bpy.ops.object.tailor_flip_fold_lines(angle=150.0))
    buttons["flip"] = held()
    import_module(pkg + ".mesh_ops.seam_ops").select_edges(obj, [])
    state.fold_line_angle = 0.0
    bpy.ops.object.mode_set(mode="OBJECT")
    buttons["object"] = held()
    answers.append(bpy.ops.object.tailor_select_fold_lines(angle=-150.0))
    buttons["mode"] = bpy.context.mode
    buttons["picked"] = sorted(sorted(v.index for v in e.verts)
                               for e in bmesh.from_edit_mesh(obj.data).edges if e.select)
    buttons["angle"] = round(math.degrees(state.fold_line_angle), 2)
    bpy.ops.object.mode_set(mode="OBJECT")
    greyed = not bpy.ops.object.tailor_set_fold_lines.poll()
    answers.append(bpy.ops.object.tailor_remove_fold_lines(angle=-150.0))
    buttons["removed"] = held()
    dh.record("E_buttons",
              clean["problem"] is None and clean["lines"] == [] and all(a == {"FINISHED"} for a in answers)
              and buttons["edit"] == [(150.0, column(1))] and buttons["flip"] == buttons["object"] == [(-150.0, column(1))]
              and buttons["mode"] == "EDIT_MESH" and buttons["angle"] == -150.0
              and buttons["picked"] == [list(e) for e in zip(column(1), column(1)[1:])]
              and greyed and buttons["removed"] == [], buttons)

    # ----- F
    twin = bpy.data.objects.new("Twin", obj.data.copy())
    twin.location.x = 3.0
    bpy.context.collection.objects.link(twin)
    group.add("Twin")
    bpy.context.view_layer.update()
    plain = dh.encoder_mesh.encode_obj_with_hash(bpy.context)
    solver.set_fold_lines(gid, "Twin", [column(1)], angle=168)
    solver.set_fold_lines(gid, "Twin", [column(3)], angle=168, side="back")
    folded = dh.encoder_mesh.encode_obj_with_hash(bpy.context)
    def rows(blob):
        found = {}
        for g in dh.decode_addon_blob(blob):
            for o in g["object"]:
                found[o["name"]] = o
        return found
    def lines_of(row):
        if "fold_edge" not in row:
            return None
        edge, angle = row["fold_edge"], row["fold_angle"]
        return sorted([sorted(map(int, e)), float(a)] for e, a in zip(np.asarray(edge).reshape(-1, 2), angle))
    before, after = rows(plain[0]), rows(folded[0])
    want = sorted([[a, b], s * 168.0] for s, i in ((1, 1), (-1, 3)) for a, b in zip(column(i), column(i)[1:]))
    sent = {name: lines_of(row) for name, row in after.items()}
    dh.record("F_encoded",
              all(lines_of(row) is None for row in before.values()) and "mesh_ref" in before["Twin"]
              and sent["Twin"] == want and "vert" in after["Twin"]
              and sent["Cloth"] is None and sent["Mixed"] is None and sent["Wall"] is None
              and plain[1] != folded[1], {"sent": sent})

    # ----- G
    put([column(1)], angle=168)
    put([column(3)], angle=168, side="back")
    points = np.array([obj.matrix_world @ v.co for v in obj.data.vertices])
    lines, arcs = fold_ops.fold_marks(obj, points)
    sides = sorted((round(float(a[:, :, 0].mean()), 1), float(np.sign(a[:, :, 2].mean()))) for a in arcs)
    dh.record("G_arcs", len(lines) == 6 and [s for _, s in sides] == [1.0, -1.0], {"sides": sides})

    # ----- H
    group.remove("Twin")
    call("node_graph_from_scene", name="Lines")
    put([], replace=True)
    call("apply_node_graph", name="Lines", allow_cache_loss=True)
    again = held()
    graph = call("get_node_graph", name="Lines")["graph"]
    kinds = [n["type"] for n in graph["nodes"]]
    call("edit_node_graph", name="Lines", edits=[
        {"op": "remove", "id": n["id"]} for n in graph["nodes"] if n["type"] == "fold_lines"])
    call("apply_node_graph", name="Lines", allow_cache_loss=True)
    dh.record("H_node_graph", again == [(-168.0, column(3)), (168.0, column(1))]
              and kinds.count("fold_lines") == 2 and held() == [], {"again": again, "left": held(), "kinds": kinds})

    # ----- I
    def stored():
        edges, angles = fold_ops.read_folds(obj)
        return sorted((sorted(e), a) for e, a in zip(edges.tolist(), angles.tolist()))

    put([column(1)], angle=33.33333)
    put([column(3)], angle=33.33349, side="back")
    put([column(2)], angle=33.33349)
    by_hand = stored()
    call("node_graph_from_scene", name="Again")
    put([], replace=True)
    call("apply_node_graph", name="Again", allow_cache_loss=True)
    by_graph = stored()
    dh.record("I_rebuilt_exactly", len(by_hand) > 0 and by_hand == by_graph,
              {"by hand": sorted({a for _, a in by_hand}), "by graph": sorted({a for _, a in by_graph})})

except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=ctx.timeout)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
