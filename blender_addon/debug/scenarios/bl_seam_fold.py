# File: scenarios/bl_seam_fold.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The fold of a sewn seam whose pair has Weld on: the angle it rests at, one
# per seam, positive toward the front of the cloth. Pairs of small strips lie
# flat side by side, the "Held" one pinned all over, and with no gravity the
# "Free" one turns about the seam.
#
#   A. old_files_load_flat: a seam stored without a fold has 0, and its pair
#      sends the entry it always did.
#   B. refusals: an angle past half a turn, a run on the face of a piece, a run
#      whose faces point both ways, and two fronts that look to opposite sides
#      with no side named; none leaves a seam behind.
#   C. encoded: each pair ships one entry per angle; a pair with a folded and a
#      flat seam ships two, and a flat one or one with Weld off has no angle.
#   D. panel_and_buttons: the panel's Fold reads and writes the selected seam,
#      Flip turns it, and sewing the same runs again keeps it.
#   E. from_start_pose: the fold is read from pieces that start at an angle,
#      and an angle that varies along the seam is reported.
#   F. other_readers: the finished view stays up to date when only the fold
#      changes, the direction arc lies on the side the seam folds to, a click
#      in Tailor mode flips it, and a node graph makes the fold again.
#   G. solved: the free strips turn to the side and near the angle asked for:
#      90 and -90 by the panel, the same with A and B swapped, with one front
#      flipped, and with both; a flat one stays flat, and at 180 it shuts.
#   H. closed_without_crossing: Post Snap Exactly closes each folded seam, and
#      the strip folded shut lies on the held one, never through it.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX


NEEDS_BLENDER = True

# The solver turns the strips.
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import json
import math
import traceback

import numpy as np

result.setdefault("errors", [])
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
ROWS, COLUMNS, STEP, GAP = 4, 3, 0.04, 0.002
FRAMES = 60


def strip(name, side, y0, flipped=False, mixed=False, turn=0.0, twist=0.0):
    # Vertex j + ROWS * i: row j along the seam, column i away from it. The
    # free strip (side 1) starts turned up by `turn`, and by `twist` more at
    # its far end.
    vert = []
    for i in range(COLUMNS):
        for j in range(ROWS):
            a = math.radians(turn + twist * j / (ROWS - 1))
            d = i * STEP
            vert.append((side * (GAP / 2 + d * math.cos(a)), y0 + j * STEP, d * math.sin(a)))
    face = []
    for i in range(COLUMNS - 1):
        for j in range(ROWS - 1):
            q = (i * ROWS + j, (i + 1) * ROWS + j, (i + 1) * ROWS + j + 1, i * ROWS + j + 1)
            down = (side < 0) ^ flipped ^ (mixed and j == 0)
            face.append(q[::-1] if down else q)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vert, [], face)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


RUN = list(range(ROWS))


try:
    dh = DriverHelpers(pkg, result)
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    from importlib import import_module
    seam_ops = import_module(pkg + ".mesh_ops.seam_ops")
    merge_ops = import_module(pkg + ".mesh_ops.merge_ops")
    finished = import_module(pkg + ".mesh_ops.finished_ops")
    tailor = import_module(pkg + ".ui.dynamics.tailor_mode")
    call = import_module(pkg + ".nodes.apply").call
    scene = bpy.context.scene
    solver = dh.api.solver

    #        name: (free front flipped, held front flipped, A)
    LAYOUT = {"Up": (False, False, "Free"), "Down": (False, False, "Free"),
              "Swap": (False, False, "Held"), "One": (True, False, "Free"),
              "Both": (True, True, "Free"), "Flat": (False, False, "Free"),
              "Shut": (False, False, "Free")}
    cloth = solver.create_group("Cloth", "SHELL")
    for k, (tag, (free_flip, held_flip, _a)) in enumerate(LAYOUT.items()):
        held = strip("Held" + tag, -1, 0.3 * k, flipped=held_flip)
        strip("Free" + tag, 1, 0.3 * k, flipped=free_flip)
        cloth.add("Held" + tag)
        cloth.add("Free" + tag)
        vg = held.vertex_groups.new(name="Hold")
        vg.add(list(range(ROWS * COLUMNS)), 1.0, "REPLACE")
        cloth.create_pin(held.name, "Hold")
    cloth.param.enable_strain_limit = False
    cloth.param.bend = 100.0
    cloth.param.contact_gap = 0.001

    dh.save_blend(PROBE_DIR, "seam_fold.blend")
    root = dh.configure_state(project_name="seam_fold", frame_count=FRAMES, frame_rate=30)
    state = root.state
    # The one that shuts comes to lie on its held strip.
    state.disable_contact = False
    bpy.context.view_layer.update()

    def pair_of(name):
        return next(p for p in state.merge_pairs if name in (p.object_a, p.object_b))

    def fold_of(name, index=0):
        return seam_ops.read_seams(pair_of(name))[index]["fold_angle"]

    def refusal(fn, *args, **kwargs):
        try:
            fn(*args, **kwargs)
        except Exception as exc:
            return str(exc)
        return ""

    # ----- the seams, by the panel's value or by the API
    for tag, (_f, _h, a) in LAYOUT.items():
        b = "Held" if a == "Free" else "Free"
        solver.sew_seam(a + tag, RUN, b + tag, RUN)
        pair_of("Held" + tag).weld = True

    def panel(tag, degrees):
        pair = pair_of("Held" + tag)
        pair.seams_index = 0
        pair.seam_fold = math.radians(degrees)
        return pair

    old = pair_of("HeldFlat")
    stored = json.loads(old.seams_json)
    del stored[0]["fold_angle"]
    old.seams_json = json.dumps(stored)
    dh.record("A_old_files_load_flat",
              fold_of("HeldFlat") == 0.0 and old.seam_fold == 0.0
              and merge_ops.merge_pair_problem(scene, old) is None, {})

    # ----- B
    strip("Mixed", -1, 9.0, mixed=True)
    strip("Other", 1, 9.0)
    cloth.add("Mixed")
    cloth.add("Other")
    inner = [ROWS + j for j in RUN]
    n_pairs = len(state.merge_pairs)
    said = {
        "range": refusal(solver.sew_seam, "Other", RUN, "Mixed", RUN, fold_angle=181),
        "face": refusal(solver.sew_seam, "Other", inner, "Mixed", RUN, fold_angle=90),
        "mixed": refusal(solver.sew_seam, "Mixed", RUN, "Other", RUN, fold_angle=90),
        "sides": refusal(solver.update_seam, "FreeOne", "HeldOne", 0, fold_angle=90),
        "stranger": refusal(solver.update_seam, "FreeOne", "HeldOne", 0, fold_angle=90, fold_side="Other"),
        "nan": refusal(solver.update_seam, "FreeUp", "HeldUp", 0, fold_angle=float("nan")),
    }
    words = {"range": "180", "face": "cut edge", "mixed": "both sides", "sides": "opposite sides",
             "stranger": "not a piece", "nan": "finite"}
    dh.record("B_refusals",
              all(words[k] in said[k] for k in words) and len(state.merge_pairs) == n_pairs
              and fold_of("HeldOne") == 0.0 and fold_of("HeldUp") == 0.0, said)

    # ----- D (before C, which sends what is set here)
    seen = {}
    seen["panel"] = [panel("Up", 90.0).seam_fold, fold_of("HeldUp")]
    panel("Down", 90.0)
    bpy.ops.object.tailor_flip_fold(
        pair_index=list(state.merge_pairs).index(pair_of("HeldDown")), seam_index=0)
    seen["flipped"] = fold_of("HeldDown")
    solver.sew_seam("HeldDown", RUN, "FreeDown", RUN)
    seen["sewn_again"] = [fold_of("HeldDown"), len(seam_ops.read_seams(pair_of("HeldDown")))]
    panel("Swap", 90.0)
    panel("Shut", 180.0)
    solver.update_seam("FreeOne", "HeldOne", 0, fold_angle=90, fold_side="HeldOne")
    seen["one"] = fold_of("HeldOne")
    solver.sew_seam("FreeBoth", RUN, "HeldBoth", RUN, fold_angle=90)
    seen["both"] = fold_of("HeldBoth")
    dh.record("D_panel_and_buttons",
              abs(seen["panel"][0] - math.pi / 2) < 1e-5 and seen["panel"][1] == 90.0
              and seen["flipped"] == -90.0 and seen["sewn_again"] == [-90.0, 1]
              and seen["one"] == -90.0 and seen["both"] == 90.0, seen)

    # ----- C
    _data, param = dh.encode_payload()
    sent = {}
    for cs in dh.decode_addon_blob(param)["cross_stitch"]:
        sent.setdefault(cs["source_uuid"], []).append([cs.get("bend_angle"), len(cs["ind"])])
    of = lambda name: sent.get(pair_of(name).object_a_uuid)
    # Two seams on one pair, one folded and one flat.
    solver.sew_seam("Other", RUN[:2], "Mixed", RUN[:2])
    solver.update_seam("Other", "Mixed", 0, fold_angle=0)
    solver.sew_seam("Other", RUN[2:], "Mixed", RUN[2:], fold_angle=180)
    encode = import_module(pkg + ".core.encoder.params")._encode_cross_stitch
    def entries():
        mine = pair_of("Other").object_a_uuid
        return sorted((str(cs.get("bend_angle")), [row[0] for row in cs["ind"]])
                      for cs in encode(bpy.context) if cs["source_uuid"] == mine)
    loose = entries()
    pair_of("Other").weld = True
    split = entries()
    dh.record("C_encoded",
              [of("Held" + t)[0][0] for t in LAYOUT] == [90.0, -90.0, 90.0, -90.0, 90.0, None, 180.0]
              and all(len(v) == 1 and v[0][1] == ROWS for v in sent.values())
              and loose == [("None", RUN)] and split == [("180.0", RUN[2:]), ("None", RUN[:2])],
              {"sent": sent, "loose": loose, "split": split})
    solver.remove_merge_pair("Other", "Mixed")

    # ----- E
    strip("HeldPose", -1, 12.0)
    strip("FreePose", 1, 12.0, turn=70.0)
    strip("FreeTwist", 1, 13.0, turn=20.0, twist=100.0)
    strip("HeldTwist", -1, 13.0)
    for name in ("HeldPose", "FreePose", "HeldTwist", "FreeTwist"):
        cloth.add(name)
    solver.sew_seam("FreePose", RUN, "HeldPose", RUN)
    solver.sew_seam("HeldTwist", RUN, "FreeTwist", RUN)
    pose_answer = call("update_seam", object_a="FreePose", object_b="HeldPose", index=0, fold_from_start=True)
    twist_answer = call("update_seam", object_a="FreeTwist", object_b="HeldTwist", index=0, fold_from_start=True)
    # Bring Pieces Together only slides a piece, so the fold stays.
    bpy.data.objects["FreePose"].location.x += 0.05
    bpy.context.view_layer.update()
    call("bring_pieces_together", object_a="FreePose", object_b="HeldPose", index=0)
    bpy.context.view_layer.update()
    near = call("update_seam", object_a="FreePose", object_b="HeldPose", index=0, fold_from_start=True)["seam"]
    dh.record("E_from_start_pose",
              abs(near["fold_angle"] - 70.0) < 0.2 and near["gap_status"] == "ok" and
              abs(fold_of("HeldPose") - 70.0) < 0.2 and "the mean" not in pose_answer["message"]
              and 50.0 < fold_of("HeldTwist") < 90.0 and "the mean" in twist_answer["message"]
              and twist_answer["fold_range"][0] < 45.0 < 95.0 < twist_answer["fold_range"][1],
              {"pose": pose_answer, "twist": twist_answer})
    for a, b in (("FreePose", "HeldPose"), ("FreeTwist", "HeldTwist")):
        solver.remove_merge_pair(a, b)
    for name in ("HeldPose", "FreePose", "HeldTwist", "FreeTwist", "Mixed", "Other"):
        bpy.data.objects.remove(bpy.data.objects[name])
    bpy.context.view_layer.update()

    # ----- F
    finished.add_finished_view(scene)
    fresh = finished.view_problem(scene)
    panel("Up", 60.0)
    after_fold = finished.view_problem(scene)
    panel("Up", 90.0)
    finished.remove_finished_view(scene)
    arcs = {}
    for tag in LAYOUT:
        pair = pair_of("Held" + tag)
        source = bpy.data.objects[pair.object_a]
        points = np.array([source.matrix_world @ v.co for v in source.data.vertices])
        lines = seam_ops.fold_mark(seam_ops.read_seams(pair)[0], source, points)
        arcs[tag] = None if lines is None else float(lines[:, :, 2].mean())
    session = tailor.TailorSession(scene)
    k = next(i for i, c in enumerate(session.committed) if c["pair"] == list(state.merge_pairs).index(pair_of("HeldUp")))
    session.flip_fold(k)
    flipped = [fold_of("HeldUp"), float(session.committed[k]["fold"][:, :, 2].mean())]
    session.flip_fold(k)
    call("node_graph_from_scene", name="Folds")
    solver.remove_merge_pair("FreeOne", "HeldOne")
    solver.remove_merge_pair("FreeDown", "HeldDown")
    applied = call("apply_node_graph", name="Folds", allow_cache_loss=True)
    again = [fold_of("HeldOne"), fold_of("HeldDown"), fold_of("HeldUp"), pair_of("HeldOne").weld]
    dh.record("F_other_readers",
              not fresh and not after_fold
              and arcs["Flat"] is None and arcs["Up"] > 0 and arcs["Down"] < 0 and arcs["Swap"] > 0
              and arcs["One"] > 0 and arcs["Both"] < 0
              and flipped[0] == -90.0 and flipped[1] < 0 and again == [-90.0, -90.0, 90.0, True],
              {"view": [fresh, after_fold], "arcs": arcs, "flipped": flipped, "again": again,
               "applied": str(applied)[:300]})

    # ----- G
    data, param = dh.encode_payload()
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=state.project_name)
    dh.build_and_wait(data, param, "seam_fold:build")
    dh.run_and_wait(timeout=120.0)
    dh.force_frame_query(expected_frames=FRAMES - 1, timeout=15.0)
    dh.settle_idle(timeout=15.0)
    dh.fetch_and_drain()
    turned, apart = {}, {}
    for tag in LAYOUT:
        p, held = (np.asarray(dh.read_pc2(dh.find_pc2_for(bpy.data.objects[n + tag])), dtype=float)
                   for n in ("Free", "Held"))
        apart[tag] = float(np.linalg.norm(p[-1, :ROWS] - held[-1, :ROWS], axis=1).max())
        way = p[:, -ROWS:].mean(axis=1) - p[:, :ROWS].mean(axis=1)
        turn = np.degrees(np.arctan2(way[:, 2], way[:, 0]))
        if tag == "Shut":
            turn %= 360.0
            lowest = float(p[:, ROWS:, 2].min())
        turned[tag] = [round(float(t), 1) for t in turn[::4]] + [float(turn[len(turn) // 2:].mean())]
    want = {"Up": 90.0, "Down": -90.0, "Swap": 90.0, "One": 90.0, "Both": -90.0, "Flat": 0.0, "Shut": 180.0}
    dh.record("G_solved",
              all(abs(turned[t][-1] - want[t]) < (20.0 if want[t] else 1.0) for t in want), turned)
    # Post Snap Exactly, on by default, closes the seams of the last frame.
    dh.record("H_closed_without_crossing", max(apart.values()) < 1e-4 and lowest > -1e-5,
              {"apart": apart, "lowest": lowest})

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
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
