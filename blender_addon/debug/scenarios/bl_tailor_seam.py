# File: scenarios/bl_tailor_seam.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Tailoring: a seam sews a run of edges of one SHELL piece onto a run of edges
# of another by arc length, through a merge pair (mesh_ops/seam_ops.py).
#
# Two small grids in one SHELL group. Piece A is 10% longer along the seam
# (6 vertices over 1.1 m) than piece B (8 vertices over 1.0 m), so the ease is
# real and the ties fall inside B's edges. Their outer columns are pinned; the
# seam columns start 0.3 m apart.
#
#   A. refuses_non_cloth: a seam to a STATIC object, or to an object in no
#      group, is refused, and leaves no merge pair behind.
#   B. rows_encoded: the encoded cross_stitch has one row [a, a, a, c, d, d]
#      per vertex of A's run, weights [1, 0, 0, 1 - t, t, 0], and each row's
#      target point sits at A's arc-length fraction of B's run; seam_stats
#      reports the ease.
#   C. reverse_flips: picking B's run backwards turns the direction on by
#      itself and gives the same ties; Reverse flips the ties to the far end.
#   D. notch_moves_ties: a notch pins a vertex of A to a chosen vertex of B,
#      the ties stay in order, and clearing it restores the plain ones.
#   E. ends_pull_together: a short real solve pulls the sewn edges towards each
#      other. They have not met yet, and Post Snap Exactly, which is on, shows
#      that: only a seam that has closed is drawn closed (bl_post_snap_toggle).
#   G. ease_modes: middle/start/end move the ties without breaking order or the
#      ends, uniform restores the plain ones; sewing the same runs again changes
#      the seam instead of adding a second.
#   H. gap_and_bring: stats grade the start gap; pieces placed closer than the
#      contact keep-out are flagged too_close, Bring Pieces Together puts them
#      at the keep gap (ok) and it slides nothing along the seam.
#   I. find_seams: Find Seams pairs each run once, best first (the 1.0 m sides
#      at no ease, then the 1.1 m sides at 10%),
#      leaves runs a seam uses out, and accepting sews them; auto notches are
#      refused on straight runs.
#   J. copy_and_delete: a copied piece carries no seam; a deleted piece makes a
#      rebuild refuse, naming the objects, and the listing still works.
#   K. script_sets_weld_and_stiffness: the API sets the pair's weld and stiffness,
#      a refused value writes no seam, and post_snap_exactly is a setting.
#   L. pleated_ties_where_it_lies: each vertex ties to the point of B beside it,
#      notches, reverse and ease are refused, and it can be turned off and on.
#   M. flatten_to_pattern: a quarter of a sphere is laid flat into a UV map that\n#      reads back as a pattern, by the API and by the button.\n#   N. pleated_finished_view: the folded edge lands on the band's edge, the band\n#      stays and no two layers are merged.\n#   O. pleated_either_way_round: B given backwards is read as running against A,\n#      a pair made the other way with no seam is turned, and a re-sew from
#      the other end takes the new run, its direction and the old name.\n#   P. pleats_tied_at_the_start: a keyed piece is not tied on another frame.\n#   Q. flatten_refusals: a taken map name and a mesh in Edit Mode are refused.\n#   R. no_notches_on_pleats: auto_notch says why.
#   S. pleats_tie_alike_wherever_they_lie: the piece laid flat away from the band gets
#      the ties it gets at the band, and a run it does not cover is refused.
#   F. stale_mesh_refused: B loses its last four rows of vertices after sewing; the seam is
#      reported stale and a rebuild is refused, not encoded.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX


NEEDS_BLENDER = True

# The solve is real: its stitch pulls the edges together.
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import os
import traceback

import numpy as np

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>

FRAME_COUNT = 6
NA, NB = 6, 8          # vertices along the seam on A and B
LEN_A, LEN_B = 1.1, 1.0
GAP = 0.3


def _grid(name, xs, ys, x0):
    # Vertex k * len(xs) + i sits at (x0 + xs[i], ys[k], 0).
    mesh = bpy.data.meshes.new(name + "_mesh")
    verts = [(x0 + x, y, 0.0) for y in ys for x in xs]
    nx = len(xs)
    faces = [(k * nx + i, k * nx + i + 1, (k + 1) * nx + i + 1, (k + 1) * nx + i)
             for k in range(len(ys) - 1) for i in range(nx - 1)]
    mesh.from_pydata(verts, [], faces)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def _tie_points(entry, pts_b):
    # Target point of each encoded row: weights 3 and 4 on B's two vertices.
    out = []
    for ind, w in zip(entry["ind"], entry["w"]):
        out.append(w[3] * pts_b[ind[3]] + w[4] * pts_b[ind[4]])
    return np.array(out)


try:
    dh = DriverHelpers(pkg, result)
    dh.log("setup_start")
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    seam_ops = __import__(pkg + ".mesh_ops.seam_ops", fromlist=["add_seam"])
    uuid_mod = __import__(pkg + ".core.uuid_registry",
                          fromlist=["get_or_create_object_uuid"])
    scene = bpy.context.scene

    ys_a = np.linspace(0.0, LEN_A, NA)
    ys_b = np.linspace(0.0, LEN_B, NB)
    xs = np.arange(6) * 0.2
    mesh_a = _grid("PieceA", xs - 1.0, ys_a, 0.0)       # seam column x = 0
    mesh_b = _grid("PieceB", xs, ys_b, GAP)             # seam column x = 0.3
    chain_a = [j * 6 + 5 for j in range(NA)]
    chain_b = [k * 6 for k in range(NB)]
    pb = np.array([v.co[:] for v in mesh_b.data.vertices], dtype=float)
    pa = np.array([v.co[:] for v in mesh_a.data.vertices], dtype=float)

    vg_a = mesh_a.vertex_groups.new(name="OuterPinA")
    vg_a.add([j * 6 for j in range(NA)], 1.0, "REPLACE")
    vg_b = mesh_b.vertex_groups.new(name="OuterPinB")
    vg_b.add([k * 6 + 5 for k in range(NB)], 1.0, "REPLACE")
    wall = _grid("Wall", [0.0, 1.0], [0.0, 1.0], 5.0)
    loose = _grid("Loose", [0.0, 1.0], [0.0, 1.0], 8.0)

    blend_path = os.path.join(os.path.dirname(PROBE_DIR), "tailor_seam.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    root = dh.configure_state(project_name="tailor_seam", frame_count=FRAME_COUNT)
    state = dh.groups.get_addon_data(scene).state

    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add(mesh_a.name)
    cloth.add(mesh_b.name)
    cloth.create_pin(mesh_a.name, "OuterPinA")
    cloth.create_pin(mesh_b.name, "OuterPinB")
    floor = dh.api.solver.create_group("Floor", "STATIC")
    floor.add(wall.name)

    # ----- A: seams join cloth to cloth only ----------------------
    refusals = {}
    for label, other in (("static", wall), ("no_group", loose)):
        try:
            seam_ops.add_seam(scene, mesh_a, chain_a[:2], other, [0, 1])
            refusals[label] = "ACCEPTED"
        except ValueError as exc:
            refusals[label] = str(exc)
    try:
        dh.api.solver.sew_seam(mesh_a.name, "5, 11", wall.name, "0, 1")
        refusals["api_static"] = "ACCEPTED"
    except Exception as exc:
        refusals["api_static"] = str(exc)
    dh.record(
        "A_refuses_non_cloth",
        all(v != "ACCEPTED" and v for v in refusals.values())
        and "Shell" in refusals["api_static"] and "Shell" in refusals["static"]
        and len(state.merge_pairs) == 0,
        {"refusals": refusals, "pairs": len(state.merge_pairs)},
    )

    # ----- B: encoded rows ----------------------------------------
    pair, index = seam_ops.add_seam(scene, mesh_a, chain_a, mesh_b, chain_b,
                                    name="Side")
    seam = seam_ops.read_seams(pair)[index]

    def encoded():
        blob = dh.decode_addon_blob(dh.encoder_param.encode_param(bpy.context))
        entries = blob.get("cross_stitch", [])
        return entries[0] if entries else None

    entry = encoded()
    ok_b = entry is not None and len(entry["ind"]) == NA
    detail = {"n_entries": 0 if entry is None else len(entry["ind"])}
    if ok_b:
        ind = [list(row) for row in entry["ind"]]
        w = [list(row) for row in entry["w"]]
        fa = ys_a / ys_a[-1]
        target = _tie_points(entry, pb)
        ok_b = all(
            row[0] == row[1] == row[2] == chain_a[j]
            and w[j][0] == 1.0 and w[j][1] == 0.0 and w[j][2] == 0.0
            and abs(w[j][3] + w[j][4] - 1.0) < 1e-6
            for j, row in enumerate(ind)
        )
        ok_b = ok_b and np.allclose(target[:, 1], fa * LEN_B, atol=1e-5)
        ok_b = ok_b and np.allclose(target[:, 0], GAP, atol=1e-6)
        # Vertex 1 of A is 1/5 of the way: 1.4 of B's 7 edges, so 0.6 / 0.4 on
        # B's edge (1, 2) along the seam column.
        row1 = ind[1]
        ok_b = ok_b and row1[3] == chain_b[1] and row1[4] == chain_b[2] and row1[5] == row1[4]
        ok_b = ok_b and abs(w[1][3] - 0.6) < 1e-5 and abs(w[1][4] - 0.4) < 1e-5
        # An end collapses to the vertex itself.
        ok_b = ok_b and ind[0][3] == ind[0][4] == chain_b[0]
        ok_b = ok_b and ind[-1][3] == ind[-1][4] == chain_b[-1]
        stats = seam_ops.seam_stats(scene, pair, index)
        ok_b = ok_b and abs(stats["ease_percent"] - 10.0) < 0.01 and stats["ties"] == NA
        detail.update(row1=row1, w1=w[1], stats=stats)
    dh.record("B_rows_encoded", ok_b, detail)

    # ----- C: reverse ---------------------------------------------
    base_target = _tie_points(entry, pb)
    seam_ops.remove_seam(scene, pair, index)
    pair, index = seam_ops.add_seam(scene, mesh_a, chain_a, mesh_b, chain_b[::-1])
    auto = seam_ops.read_seams(pair)[index]
    same = _tie_points(encoded(), pb)
    seam_ops.update_seam(scene, pair, index, reverse=not auto["reverse"])
    flipped = _tie_points(encoded(), pb)
    dh.record(
        "C_reverse_flips",
        auto["reverse"] is True
        and np.allclose(same, base_target, atol=1e-5)
        and np.allclose(flipped[:, 1], LEN_B * (1.0 - ys_a / ys_a[-1]), atol=1e-5),
        {"auto_reverse": auto["reverse"],
         "same_max_err": float(np.abs(same - base_target).max()),
         "flipped_y": [round(float(v), 4) for v in flipped[:, 1]]},
    )

    # ----- D: notch ------------------------------------------------
    # Position 2 of A (0.4 of the way) is tied to position 5 of B (5/7).
    seam_ops.remove_seam(scene, pair, index)
    pair, index = seam_ops.add_seam(scene, mesh_a, chain_a, mesh_b, chain_b,
                                    notches=[(2, 5)])
    noted = _tie_points(encoded(), pb)[:, 1]
    mono = bool(np.all(np.diff(noted) > 0.0))
    seam_ops.update_seam(scene, pair, index, notches=[])
    cleared = _tie_points(encoded(), pb)[:, 1]
    dh.record(
        "D_notch_moves_ties",
        mono and abs(noted[2] - ys_b[5]) < 1e-5
        and abs(cleared[2] - 0.4 * LEN_B) < 1e-5
        and abs(noted[0]) < 1e-6 and abs(noted[-1] - LEN_B) < 1e-5,
        {"with_notch": [round(float(v), 4) for v in noted],
         "cleared": [round(float(v), 4) for v in cleared]},
    )

    # ----- E: build, short real solve, still open -----------------
    param_bytes = dh.encoder_param.encode_param(bpy.context)
    encoder_mesh = __import__(pkg + ".core.encoder.mesh",
                              fromlist=["compute_data_hash"])
    encoder_params = __import__(pkg + ".core.encoder.params",
                                fromlist=["compute_param_hash"])
    entry = encoded()
    data_bytes, _ = dh.encode_payload()
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT,
               project_name=root.state.project_name)
    dh.build_and_wait(data_bytes, param_bytes, "tailor_seam:build", timeout=120.0)
    dh.run_and_wait(timeout=120.0)
    dh.force_frame_query(expected_frames=root.state.frame_count - 1, timeout=15.0)
    dh.settle_idle(timeout=15.0)
    dh.fetch_and_drain()
    pc2_a = dh.find_pc2_for(mesh_a)
    pc2_b = dh.find_pc2_for(mesh_b)
    ok_e, detail = False, {"pc2_a": pc2_a, "pc2_b": pc2_b}
    if pc2_a and pc2_b and os.path.isfile(pc2_a) and os.path.isfile(pc2_b):
        arr_a, arr_b = dh.read_pc2(pc2_a), dh.read_pc2(pc2_b)
        last = min(arr_a.shape[0], arr_b.shape[0]) - 1
        a_now = np.asarray(arr_a[last], dtype=np.float64)
        b_now = np.asarray(arr_b[last], dtype=np.float64)
        tgt = _tie_points(entry, b_now)
        src = a_now[[row[0] for row in entry["ind"]]]
        end_gap = float(np.linalg.norm(src - tgt, axis=1).max())
        start_gap = float(np.linalg.norm(pa[chain_a] - _tie_points(entry, pb), axis=1).min())
        ok_e = last >= 2 and 0.05 < end_gap < 0.8 * start_gap
        detail.update(end_gap=round(end_gap, 6), start_gap=round(start_gap, 4),
                      samples=last + 1, solver=dh.facade.engine.state.solver.name)
    dh.record("E_ends_pull_together", ok_e, detail)

    # ----- G: ease modes, idempotent re-sew ------------------------
    seam_ops.update_seam(scene, pair, index, notches=[], ease="middle", ease_power=2.0)
    mid = _tie_points(encoded(), pb)[:, 1]
    seam_ops.update_seam(scene, pair, index, ease="start", ease_power=2.0)
    start = _tie_points(encoded(), pb)[:, 1]
    seam_ops.update_seam(scene, pair, index, ease="uniform")
    plain = _tie_points(encoded(), pb)[:, 1]
    fa_plain = ys_a / ys_a[-1]
    seams_before = len(seam_ops.read_seams(pair))
    pair2, index2 = seam_ops.add_seam(scene, mesh_a, chain_a, mesh_b, chain_b,
                                      ease="end", notches=[(2, 5)])
    seams_after = seam_ops.read_seams(pair2)
    dh.record(
        "G_ease_modes",
        np.all(np.diff(mid) > 0.0) and abs(mid[0]) < 1e-6 and abs(mid[-1] - LEN_B) < 1e-5
        and (mid[3] - mid[2]) < (plain[3] - plain[2])      # the middle bunches
        and start[1] < plain[1]                              # the start bunches
        and np.allclose(plain, fa_plain * LEN_B, atol=1e-5)
        and len(seams_after) == seams_before == 1 and seams_after[0]["ease"] == "end"
        and index2 == index,
        {"middle": [round(float(v), 4) for v in mid],
         "start": [round(float(v), 4) for v in start],
         "uniform": [round(float(v), 4) for v in plain],
         "seams": len(seams_after), "ease": seams_after[0]["ease"]},
    )
    seam_ops.update_seam(scene, pair, index, ease="uniform")

    # ----- H: gap grading and Bring Pieces Together -----------------
    stats0 = seam_ops.seam_stats(scene, pair, index)
    keep = stats0["keep_gap"]
    mesh_a.location.x += GAP - 0.5 * keep        # 0.3 m apart -> inside the keep-out
    bpy.context.view_layer.update()
    seam_ops.rebuild_pair(scene, pair)
    close = seam_ops.seam_stats(scene, pair, index)
    loc_close = mesh_a.location.copy()
    bpy.ops.object.tailor_bring_together(pair_index=0, seam_index=index)
    moved = seam_ops.seam_stats(scene, pair, index)
    loc_moved = mesh_a.location.copy()
    dh.record(
        "H_gap_and_bring",
        keep > 0.0 and stats0["gap_status"] == "ok" and close["gap_status"] == "too_close"
        and moved["gap_status"] == "ok" and abs(moved["gap"] - keep) < 0.1 * keep + 1e-4
        and (loc_moved - loc_close).length > 0.0
        and abs(loc_moved.y - loc_close.y) < 1e-6,
        {"keep": keep, "gap_before": stats0["gap"], "close": close["gap"],
         "after": moved["gap"]},
    )
    # Back to the starting layout for what follows.
    mesh_a.location = (0.0, 0.0, 0.0)
    bpy.context.view_layer.update()
    seam_ops.rebuild_pair(scene, pair)

    # ----- I: find seams -------------------------------------------
    taken = seam_ops.suggest_seams(scene, [mesh_a, mesh_b], min_score=0.0,
                                   max_ease_percent=15.0)
    seam_ops.remove_seam(scene, pair, index)
    found = seam_ops.suggest_seams(scene, [mesh_a, mesh_b], min_score=0.0,
                                   max_ease_percent=15.0)
    runs_a, runs_b = sorted(chain_a), sorted(chain_b)
    scores = [f["score"] for f in found]
    mcp_found = dh.api.solver.suggest_seams([mesh_a.name, mesh_b.name], min_score=0.0,
                                            max_ease_percent=15.0, accept="all")
    sewn_now = seam_ops.read_seams(pair)
    # Straight runs have no corner, and get one notch at the middle.
    asked = seam_ops.auto_notch_seam(scene, pair, 0, 35.0)    # corners asked for: none
    auto = seam_ops.auto_notch_seam(scene, pair, 0)
    notched = seam_ops.read_seams(pair)[0]
    halves = [(i / (len(notched["a"]) - 1), j / (len(notched["b"]) - 1)) for i, j in notched["notches"]]
    dh.record(
        "I_find_seams",
        len(found) >= 2 and scores == sorted(scores, reverse=True)
        and abs(found[0]["ease_percent"]) < 0.01
        and abs(found[-1]["ease_percent"] - 10.0) < 0.01
        and len({tuple(sorted(f["vertices_a"])) for f in found}) == len(found)
        and len(mcp_found) == len(found) and len(sewn_now) == len(found)
        and not any(sorted(t["vertices_a"]) == runs_a for t in taken) and asked == 0 and auto == 1
        and len(halves) == 1 and max(abs(h - 0.5) for h in halves[0]) < 0.1,
        {"found": [(f["score"], round(f["ease_percent"], 2), f["object_a"], f["vertices_a"][::5], f["object_b"], f["vertices_b"][::7]) for f in found],
         "sewn": len(sewn_now), "auto_notch": auto, "halves": halves,
         "taken": [(t["object_a"], sorted(t["vertices_a"])[:2]) for t in taken],
         "mcp": len(mcp_found)},
    )
    for _ in range(len(seam_ops.read_seams(pair))):
        seam_ops.remove_seam(scene, pair, 0)
    pair, index = seam_ops.add_seam(scene, mesh_a, chain_a, mesh_b, chain_b)

    # ----- J: copies and deleted pieces ----------------------------
    copy = mesh_a.copy()
    copy.data = mesh_a.data.copy()
    copy.name = "PieceACopy"
    bpy.context.collection.objects.link(copy)
    uuid_copy = uuid_mod.get_or_create_object_uuid(copy)
    pairs_with_copy = [p for p in state.merge_pairs
                       if uuid_copy in (p.object_a_uuid, p.object_b_uuid)]
    tmp_c = _grid("TmpC", [0.0, 0.5], [0.0, 0.5], 20.0)
    tmp_d = _grid("TmpD", [0.0, 0.5], [0.0, 0.5], 20.6)
    cloth.add(tmp_c.name)
    cloth.add(tmp_d.name)
    pair_cd, _ = seam_ops.add_seam(scene, tmp_c, [1, 3], tmp_d, [0, 2])
    bpy.data.objects.remove(tmp_d, do_unlink=True)
    try:
        seam_ops.rebuild_pair(scene, pair_cd)
        gone = ""
    except ValueError as exc:
        gone = str(exc)
    listing = dh.api.solver.get_seams()
    broken = [row for p in listing for row in p["seams"] if row.get("problem")]
    dh.record(
        "J_copy_and_delete",
        copy.name != mesh_a.name and uuid_copy != uuid_mod.get_or_create_object_uuid(mesh_a)
        and not pairs_with_copy and bool(gone) and len(broken) == 1,
        {"copy_pairs": len(pairs_with_copy), "rebuild_refusal": gone,
         "listed_pairs": len(listing), "broken": len(broken)},
    )

    # ----- K: a script sets the pair's weld and stiffness ----------
    solver = dh.api.solver
    pair_names = (mesh_a.name, mesh_b.name)

    def held():
        row = state.merge_pairs[0]
        return (row.weld, round(row.stitch_stiffness, 4))

    solver.set_merge_pair_properties(*pair_names, weld=True, stitch_stiffness=5.0)
    by_call = held()
    solver.sew_seam(mesh_a.name, chain_a, mesh_b.name, chain_b, weld=False, stitch_stiffness=2.0)
    by_sew = held()
    seams_before = len(seam_ops.read_seams(state.merge_pairs[0]))
    try:
        solver.sew_seam(mesh_a.name, chain_a[:2], mesh_b.name, chain_b[:2], stitch_stiffness=-1.0)
        negative = "ACCEPTED"
    except ValueError as exc:
        negative = str(exc)
    solver.param.post_snap_exactly = True
    snapped_on = state.post_snap_exactly
    solver.param.post_snap_exactly = False
    dh.record("K_script_sets_weld_and_stiffness",
              by_call == (True, 5.0) and by_sew == (False, 2.0)
              and "0 or greater" in negative and held() == by_sew
              and len(seam_ops.read_seams(state.merge_pairs[0])) == seams_before
              and snapped_on and not state.post_snap_exactly,
              {"by_call": by_call, "by_sew": by_sew, "negative": negative})

    import json
    # ----- L: a pleated seam ties where the run lies ---------------
    def band_ties():
        rows = json.loads(state.merge_pairs[0].cross_stitch_json)
        return np.array(rows["target_points"]), np.array(rows["source_points"])

    solver.sew_seam(mesh_a.name, chain_a, mesh_b.name, chain_b, pleated=True)
    target, source = band_ties()
    # Each tie goes to the point of B beside its vertex, not along the length.
    along = np.clip(source[:, 1], 0.0, LEN_B)
    lies = bool(np.allclose(target[:, 1], along, atol=1e-5))
    listed = solver.get_seams()[0]["seams"][0]
    refused = {}
    for label, extra in (("notches", {"notches": [(1, 1)]}), ("reverse", {"reverse": True}),
                         ("ease", {"ease": "middle"})):
        try:
            solver.update_seam(mesh_a.name, mesh_b.name, 0, **extra)
            refused[label] = "ACCEPTED"
        except ValueError as exc:
            refused[label] = str(exc)
    solver.update_seam(mesh_a.name, mesh_b.name, 0, pleated=False)
    plain = solver.get_seams()[0]["seams"][0]
    spread, _ = band_ties()
    solver.update_seam(mesh_a.name, mesh_b.name, 0, pleated=True)
    dh.record("L_pleated_ties_where_it_lies",
              lies and listed["pleated"] and listed["ease_level"] == "pleated"
              and not plain["pleated"] and not np.allclose(spread, target, atol=1e-4)
              and all("pleated" in v for v in refused.values())
              and np.allclose(band_ties()[0], target, atol=1e-6),
              {"listed": listed, "refused": refused})

    # ----- M: a curved piece laid flat into a UV map ---------------
    import bmesh
    ball = bmesh.new()
    n = 20
    rows = [[ball.verts.new((0.3 * np.cos(lat) * np.cos(lon), 0.3 * np.cos(lat) * np.sin(lon), 0.3 * np.sin(lat)))
             for lon in np.linspace(0.0, 0.5 * np.pi, n + 1)] for lat in np.linspace(0.0, 0.45 * np.pi, n + 1)]
    for j in range(n):
        for i in range(n):
            ball.faces.new((rows[j][i], rows[j][i + 1], rows[j + 1][i + 1], rows[j + 1][i]))
    curved_data = bpy.data.meshes.new("Curved")
    ball.to_mesh(curved_data)
    ball.free()
    curved = bpy.data.objects.new("Curved", curved_data)
    bpy.context.scene.collection.objects.link(curved)
    bpy.context.view_layer.update()
    worst = solver.flatten_to_pattern(curved.name, uv_map="Flat")
    from_addon = __import__(pkg + ".core.pattern", fromlist=["read_pattern"])
    rest, _tri = from_addon.read_pattern(curved, "Flat", 1.0)
    edge = np.array([e.vertices for e in curved_data.edges])
    placed = np.array([v.co for v in curved_data.vertices])
    ratio = (np.linalg.norm(rest[edge[:, 0]] - rest[edge[:, 1]], axis=1).sum()
             / np.linalg.norm(placed[edge[:, 0]] - placed[edge[:, 1]], axis=1).sum())
    before = len(curved_data.uv_layers)
    bpy.context.view_layer.objects.active = curved
    pressed = bpy.ops.object.tailor_flatten(uv_map="Flat")
    try:
        solver.flatten_to_pattern("Nothing")
        missing = "ACCEPTED"
    except ValueError as exc:
        missing = str(exc)
    dh.record("M_flatten_to_pattern",
              1.0 < worst < 25.0 and abs(ratio - 1.0) < 0.02 and before == 1
              and len(curved_data.uv_layers) == 1 and pressed == {"FINISHED"} and missing != "ACCEPTED",
              {"worst": worst, "ratio": float(ratio), "missing": missing})

    # ----- N: the finished view of a pleated seam ------------------
    def strip(name, rows):
        points = [co for row in rows for co in row]
        n = len(rows[0])
        faces = [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)]
        data = bpy.data.meshes.new(name)
        data.from_pydata(points, [], faces)
        piece = bpy.data.objects.new(name, data)
        bpy.context.scene.collection.objects.link(piece)
        return piece

    # A top edge that runs forward, back and forward, 1 mm below a band.
    xs_top = [0.0, 0.03, 0.06, 0.045, 0.03, 0.055, 0.08, 0.11]
    skirt = strip("Pleats", [[(x, -0.04, 5.0 - 0.00002 * k) for k, x in enumerate(xs_top)],
                             [(x, 0.0199, 5.0 - 0.00002 * k) for k, x in enumerate(xs_top)]])
    xs_band = [-0.02, 0.01, 0.04, 0.07, 0.1, 0.13]
    band = strip("Band", [[(x, 0.02, 5.0) for x in xs_band], [(x, 0.06, 5.0) for x in xs_band]])
    bpy.context.view_layer.update()
    cloth_group = solver.get_group(cloth.uuid)
    cloth_group.add(skirt.name, band.name)
    top = list(range(len(xs_top), 2 * len(xs_top)))
    solver.sew_seam(skirt.name, top, band.name, list(range(len(xs_band))), pleated=True)
    solver.add_finished_view(objects=[skirt.name], thickness=0.0)
    view = bpy.data.objects["Finished View"]
    for modifier in view.modifiers:
        modifier.show_viewport = modifier.name == "Sew"
    bpy.context.view_layer.update()
    shown = view.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    number = {a: np.array(v.co) for a, v in zip(
        [d.value for d in shown.attributes["ppf_vertex"].data], shown.vertices)}
    names = [o for o in (skirt, band)]
    order = view.modifiers["Sew"].node_group.nodes
    if order["Piece 0"].inputs["Object"].default_value != skirt:
        names.reverse()
    first = {names[0].name: 0, names[1].name: len(names[0].data.vertices)}
    on_band = [number[first[skirt.name] + i] for i in top]
    band_moved = max(float(np.linalg.norm(number[first[band.name] + i] - np.array(v.co)))
                     for i, v in enumerate(band.data.vertices))
    off = max(float(np.linalg.norm(at - (x, 0.02, 5.0))) for at, x in zip(on_band, xs_top))
    solver.remove_finished_view()
    # The band's run given the other way, over a pair that was made band first.
    solver.remove_seam(skirt.name, band.name, 0)
    low = list(range(len(xs_band)))
    solver.sew_seam(band.name, low[:2], skirt.name, top[:2])
    solver.remove_seam(band.name, skirt.name, 0)
    solver.sew_seam(skirt.name, top, band.name, low[::-1], pleated=True)
    turned = solver.get_seams(skirt.name, band.name)[0]
    row = turned["seams"][0]
    solver.update_seam(skirt.name, band.name, 0, name="Waist", stride=1)
    solver.sew_seam(skirt.name, top, band.name, low, pleated=True)
    again = solver.get_seams(skirt.name, band.name)[0]["seams"]
    try:
        solver.update_seam(skirt.name, band.name, 0, auto_notch=True)
        said = ""
    except ValueError as exc:
        said = str(exc)
    dh.record("R_no_notches_on_pleats", "pleated seam takes no notches" in said, {"said": said})
    dh.record("O_pleated_either_way_round",
              turned["side_a"] == skirt.name and row["reverse"] and row["pleated"]
              and len(again) == 1 and again[0]["pleated"] and again[0]["name"] == "Waist"
              and not again[0]["reverse"] and again[0]["b"] == low,
              {"first": row, "again": again})
    # Laid flat elsewhere, wherever that is, it is tied as at the band; and a run it
    # does not cover is refused with both lengths.
    def places():
        rows = json.loads(state.merge_pairs[solver_pair()].seams_json)
        return np.array(rows[0]["at"])

    def solver_pair():
        # An earlier part left a pair of a deleted piece, which has no roles.
        return next(k for k, p in enumerate(state.merge_pairs)
                    if set(seam_ops.pair_roles(bpy.context.scene, p)[:2]) == {skirt, band})

    at_band, away = places(), []
    for spot in ((0.0, -0.3, 0.0), (0.05, -0.2, -0.4), (0.5, -0.1, -5.0), (-0.4, 0.3, 0.2)):
        skirt.location = spot
        bpy.context.view_layer.update()
        solver.sew_seam(skirt.name, top, band.name, low, pleated=True)
        away.append(float(np.abs(places() - at_band).max()))
    try:
        solver.sew_seam(skirt.name, top, band.name, low[:2], pleated=True)
        short = ""
    except ValueError as exc:
        short = str(exc)
    skirt.location = (0.0, 0.0, 0.0)
    bpy.context.view_layer.update()
    solver.sew_seam(skirt.name, top, band.name, low, pleated=True, name="Waist")
    dh.record("S_pleats_tie_alike_wherever_they_lie",
              max(away) < 1e-3 and "11.0 cm" in short and "3.0 cm" in short,
              {"farthest_off": away, "short": short, "at": at_band.tolist()})
    # A keyed piece is tied on the starting frame only.
    start_frame = bpy.context.scene.frame_current
    skirt.keyframe_insert("location", frame=start_frame)
    bpy.context.scene.frame_set(start_frame + 5)
    try:
        solver.sew_seam(skirt.name, top, band.name, low, pleated=True)
        refused = ""
    except Exception as exc:
        refused = str(exc)
    solver.update_seam(skirt.name, band.name, 0, name="Kept")
    kept = solver.get_seams(skirt.name, band.name)[0]["seams"][0]
    bpy.context.scene.frame_set(start_frame)
    skirt.animation_data_clear()
    dh.record("P_pleats_tied_at_the_start", "Go to frame" in refused and kept["pleated"],
              {"refused": refused, "kept": kept})

    # What a flat pattern cannot be written to is refused with a reason.
    said = {}
    for case, map_name in (("taken", "position"), ("edit", "UVMap")):
        other = None
        if case == "edit":
            other = bpy.data.objects.new("LooseTwin", loose.data)
            bpy.context.scene.collection.objects.link(other)
            bpy.context.view_layer.objects.active = loose
            loose.select_set(True)
            bpy.ops.object.mode_set(mode="EDIT")
        try:
            solver.flatten_to_pattern((other or loose).name, uv_map=map_name)
            said[case] = ""
        except ValueError as exc:
            said[case] = str(exc)
        if case == "edit":
            bpy.ops.object.mode_set(mode="OBJECT")
            bpy.data.objects.remove(other)
    dh.record("Q_flatten_refusals", "position" in said["taken"] and "Edit Mode" in said["edit"], said)

    dh.record("N_pleated_finished_view", off < 1e-6 and band_moved < 1e-6
              and len(number) == len(skirt.data.vertices) + len(band.data.vertices),
              {"off": off, "band_moved": band_moved, "points": len(number)})

    # ----- F: a stale mesh is refused -----------------------------
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(mesh_b.data)
    bm.verts.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[bm.verts[v] for v in range(24, len(bm.verts))], context="VERTS")
    bm.to_mesh(mesh_b.data)
    bm.free()
    problem = seam_ops.seam_problem(scene, pair)
    try:
        seam_ops.rebuild_pair(scene, pair)
        refused = ""
    except ValueError as exc:
        refused = str(exc)
    dh.record("F_stale_mesh_refused", bool(problem) and bool(refused),
              {"problem": problem, "rebuild": refused})

except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return (
        _DRIVER_TEMPLATE
        .replace("<<LOCAL_PATH>>", REPO_ROOT_POSIX)
        .replace("<<SERVER_PORT>>", str(ctx.server_port))
    )


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 300.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
