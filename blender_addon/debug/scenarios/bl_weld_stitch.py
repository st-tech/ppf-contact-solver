# File: scenarios/bl_weld_stitch.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A welded seam bends like cloth without one. Four copies of one strip hang
# from a clamped end side by side in a single run:
#
#   Whole          the uncut strip, the reference
#   Held + Free    two halves snapped with the merge pair's Weld on
#   Cut            one mesh cut across, its loose edges welded by the group's
#                  Weld Stitches
#   Held2 + Free2  the same two halves with the soft stitch
#
# Subtests:
#   A. ``snap_closes_the_seam``: Re-snap with Weld on brings the free half
#      onto the other vertex to vertex and records one stitch per seam vertex.
#   B. ``options_encoded``: the pair's weld and the group's stitch-weld reach
#      the param payload, and the soft pair stays unwelded.
#   C. ``welded_pair_bends_as_one``, D. ``welded_cut_bends_as_one``: every
#      vertex of the welded strips follows the uncut strip in every frame.
#   E. ``soft_seam_folds``: the soft pair does not, or C and D would prove
#      nothing.
#   F. ``weld_over_saved_states_refused``: Update Params after a seam was
#      welded refuses, since the saved states hold another vertex count.
#   G. ``open_seam_refused``: a welded seam moved open is refused at build.
#   I. ``sewn_weld_bends_across``: two halves sewn while apart, with Weld on,
#      close and then fold far less at the seam than the same sewn pair without.
#   J. ``dart_closes_within_one_object``: a sheet with a wedge cut out, its two
#      legs sewn to each other with Weld on, runs and closes.
#   H. ``node_graph_welds``: a node graph taken from the scene makes the welded
#      pair again, and closes the seam.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_BODY = r"""
import json
import time
import traceback

import numpy as np

result.setdefault("errors", [])
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>

ROWS, WIDTH = 3, 0.2
COLUMNS = np.linspace(0.0, 1.2, 9)
MID = 4
FRAME_COUNT = 10


def grid(columns, y):
    vert = [(float(x), y + WIDTH * j / (ROWS - 1), 0.0)
            for x in columns for j in range(ROWS)]
    face = []
    for i in range(len(columns) - 1):
        for j in range(ROWS - 1):
            a, b = i * ROWS + j, (i + 1) * ROWS + j
            face += [(a, b, b + 1), (a, b + 1, a + 1)]
    return vert, face


def add(name, vert, edge, face):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vert, edge, face)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def clamp(group, obj):
    vg = obj.vertex_groups.new(name="Clamp")
    vg.add(list(range(2 * ROWS)), 1.0, "REPLACE")
    group.create_pin(obj.name, "Clamp")


try:
    dh = DriverHelpers(pkg, result)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    held, free = COLUMNS[:MID + 1], COLUMNS[MID:]
    v, f = grid(COLUMNS, 0.0)
    whole = add("Whole", v, [], f)
    pair_objs = {}
    for tag, y in (("", 1.0), ("2", 3.0)):
        v, f = grid(held, y)
        h = add("Held" + tag, v, [], f)
        v, f = grid(free, y)
        w = add("Free" + tag, v, [], f)
        w.location.x = 0.05
        pair_objs[tag] = (w, h)
    v, f = grid(held, 2.0)
    v2, f2 = grid(free, 2.0)
    n = len(v)
    seam = [(MID * ROWS + j, n + j) for j in range(ROWS)]
    cut = add("Cut", v + v2, seam, f + [tuple(n + i for i in t) for t in f2])

    # The sewn pairs: two halves each, apart until the run closes the seam.
    sewn_objs = {}
    for tag, y in (("Bend", 4.0), ("Limp", 5.0)):
        v, f = grid(held, y)
        h = add("Held" + tag, v, [], f)
        v, f = grid(free, y)
        w = add("Free" + tag, v, [], f)
        w.location.x = 0.08
        sewn_objs[tag] = (w, h)

    # A dart: a square with a wedge cut from its near side up to the middle.
    dart = add("Dart", [(x, y + 6.0, 0.0) for x, y in (
        (0.0, 0.0), (0.4, 0.0), (0.6, 0.0), (1.0, 0.0), (0.0, 0.5), (0.5, 0.5),
        (1.0, 0.5), (0.0, 1.0), (0.5, 1.0), (1.0, 1.0), (0.45, 0.25), (0.55, 0.25))],
        [], [(0, 1, 10), (0, 10, 4), (4, 10, 5), (2, 3, 11), (3, 6, 11),
             (11, 6, 5), (4, 5, 8), (4, 8, 7), (5, 6, 9), (5, 9, 8)])
    legs = ([1, 10, 5], [2, 11, 5])

    dh.save_blend(PROBE_DIR, "weld_stitch.blend")
    root = dh.configure_state(project_name="weld_stitch", frame_count=FRAME_COUNT,
                              frame_rate=30, gravity=(0.0, 0.0, -9.8))
    # A seam's two sides stand on each other, so contact must be on for a run
    # to show that a weld needs none there.
    root.state.disable_contact = False
    root.state.auto_save = True
    root.state.auto_save_interval = 4
    bpy.context.view_layer.update()

    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cut_group = dh.api.solver.create_group("CutCloth", "SHELL")
    for obj in (whole, *pair_objs[""], *pair_objs["2"],
                *sewn_objs["Bend"], *sewn_objs["Limp"], dart):
        cloth.add(obj.name)
    cut_group.add(cut.name)
    for group in (cloth, cut_group):
        group.param.enable_strain_limit = False
        group.param.bend = 1.0e5
    cut_group.param.stitch_weld = True
    clamp(cloth, whole)
    clamp(cloth, pair_objs[""][1])
    clamp(cloth, pair_objs["2"][1])
    clamp(cut_group, cut)
    clamp(cloth, sewn_objs["Bend"][1])
    clamp(cloth, sewn_objs["Limp"][1])
    top = dart.vertex_groups.new(name="Clamp")
    top.add([7, 8, 9], 1.0, "REPLACE")
    cloth.create_pin(dart.name, "Clamp")

    # ----- A: Weld, then Re-snap
    solver, state = dh.api.solver, root.state
    for w, h in pair_objs.values():
        solver.snap(w.name, h.name)
    state.merge_pairs[0].weld = True
    state.merge_pairs[1].stitch_stiffness = 1000.0
    solver.snap("Free", "Held")
    bpy.context.view_layer.update()
    w, h = pair_objs[""]
    ends = [np.array([o.matrix_world @ o.data.vertices[i].co for i in ids])
            for o, ids in ((w, range(ROWS)), (h, [a for a, _b in seam]))]
    rows = json.loads(state.merge_pairs[0].cross_stitch_json)["ind"]
    gap = float(np.abs(ends[0] - ends[1]).max())
    dh.record("A_snap_closes_the_seam",
              gap < 1e-6 and sorted((k[0], k[3]) for k in rows)
              == [(j, seam[j][0]) for j in range(ROWS)],
              {"gap": gap, "rows": rows})

    from importlib import import_module
    call = import_module(pkg + ".nodes.apply").call
    for tag, (w, h) in sewn_objs.items():
        call("sew_seam", object_a=w.name, vertices_a=list(range(ROWS)),
             object_b=h.name, vertices_b=[a for a, _b in seam])
        pair = next(p for p in state.merge_pairs if w.name in (p.object_a, p.object_b))
        pair.stitch_stiffness = 1000.0
        pair.weld = tag == "Bend"

    call("sew_seam", object_a="Dart", vertices_a=legs[0], object_b="Dart",
         vertices_b=legs[1])
    dart_pair = next(p for p in state.merge_pairs if p.object_a == "Dart")
    # A stiff stitch closing a gap costs the whole solve accuracy, which the
    # welded strips' comparison with the uncut one is sensitive to.
    dart_pair.stitch_stiffness = 1.0
    dart_pair.weld = True
    dart_rows = json.loads(dart_pair.cross_stitch_json)["ind"]

    # ----- B: the payload
    data, param = dh.encode_payload()
    sent = dh.decode_addon_blob(param)
    welds = [cs["weld"] for cs in sent["cross_stitch"]]
    group_welds = sorted(float(g[0]["stitch-weld"]) for g in sent["group"])
    bends = [cs["bend"] for cs in sent["cross_stitch"]]
    dh.record("B_options_encoded",
              welds == [True, False, False, False, False] and group_welds == [0.0, 1.0]
              and bends == [False, False, True, False, True],
              {"cross_stitch": welds, "bend": bends, "groups": group_welds})

    # ----- run
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT,
               project_name=state.project_name)
    dh.build_and_wait(data, param, "weld_stitch:build")
    dh.run_and_wait(timeout=120.0)
    dh.force_frame_query(expected_frames=FRAME_COUNT - 1, timeout=15.0)
    dh.settle_idle(timeout=15.0)
    dh.fetch_and_drain()

    def frames(obj, y):
        # World positions of every fetched frame, brought to Whole's place.
        local = np.asarray(dh.read_pc2(dh.find_pc2_for(obj)), dtype=np.float64)
        return local + np.array(obj.matrix_world.translation) - np.array([0.0, y, 0.0])

    ref = frames(whole, 0.0)
    drop = float(ref[0, -1, 2] - ref[-1, -1, 2])

    def apart(held_part, free_part):
        strips = np.concatenate([held_part, free_part[:, ROWS:]], axis=1)
        return float(np.linalg.norm(strips[1:] - ref[1:], axis=2).max())

    parts = {tag: (frames(h, y), frames(w, y))
             for (tag, (w, h)), y in zip(pair_objs.items(), (1.0, 3.0))}
    cut_at = frames(cut, 2.0)
    off = {"pair": apart(*parts[""]), "cut": apart(cut_at[:, :n], cut_at[:, n:]),
           "soft": apart(*parts["2"])}
    seam_gap = {
        "pair": float(np.abs(parts[""][0][:, -ROWS:] - parts[""][1][:, :ROWS]).max()),
        "cut": float(np.abs(cut_at[:, n - ROWS:n] - cut_at[:, n:n + ROWS]).max()),
    }
    detail = {"largest_distance_to_whole": off, "seam_gap": seam_gap, "tip_drop": drop,
              "frames": int(ref.shape[0])}
    ran = ref.shape[0] >= FRAME_COUNT - 1 and drop > 0.1
    dh.record("C_welded_pair_bends_as_one",
              ran and off["pair"] < 0.002 * drop and seam_gap["pair"] < 1e-5, detail)
    dh.record("D_welded_cut_bends_as_one",
              ran and off["cut"] < 0.002 * drop and seam_gap["cut"] < 1e-5, detail)
    dh.record("E_soft_seam_folds", ran and off["soft"] > 0.05 * drop, detail)

    def fold(tag, y):
        # Degrees between the held half's last column and the free half's
        # first, at the last frame.
        w, h = sewn_objs[tag]
        a, b = frames(h, y)[-1], frames(w, y)[-1]
        before = a[-ROWS + 1] - a[-2 * ROWS + 1]
        after = b[ROWS + 1] - b[1]
        cosine = before @ after / (np.linalg.norm(before) * np.linalg.norm(after))
        apart_at_end = float(np.linalg.norm(a[-ROWS:] - b[:ROWS], axis=1).max())
        return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))), apart_at_end

    bend_fold, bend_apart = fold("Bend", 4.0)
    limp_fold, limp_apart = fold("Limp", 5.0)
    dh.record("I_sewn_weld_bends_across",
              ran and bend_apart < 0.04 and limp_apart < 0.04
              and limp_fold > 10.0 and bend_fold < 0.4 * limp_fold,
              {"fold_degrees": [bend_fold, limp_fold], "apart": [bend_apart, limp_apart]})

    closed = frames(dart, 0.0)
    widths = [float(np.linalg.norm(closed[k, 1] - closed[k, 2])) for k in (0, -1)]
    inner = float(np.linalg.norm(closed[-1, 10] - closed[-1, 11]))
    dh.record("J_dart_closes_within_one_object",
              ran and len(dart_rows) == 2 and widths[0] > 0.19
              and widths[1] < 0.04 and inner < 0.04,
              {"rows": dart_rows, "mouth_first_last": widths, "inner_last": inner})

    # ----- F: the soft pair welded over the saved states
    saved = sorted(dh.com.saved_state_frames())
    state.merge_pairs[1].weld = True
    before = dh.facade.engine.state.server_upload_id
    bpy.ops.solver.update_params()
    deadline = time.time() + 60.0
    while time.time() < deadline:
        dh.facade.engine.dispatch(dh.events.PollTick())
        dh.facade.tick()
        s = dh.facade.engine.state
        if (s.activity.name == "IDLE" and s.server_upload_id != before
                and s.solver.name != "BUILDING"):
            break
        time.sleep(0.05)
    message = f"{s.server_error} {s.error}"
    dh.record("F_weld_over_saved_states_refused",
              bool(saved) and "welded or unwelded" in message
              and sorted(dh.com.saved_state_frames()) == saved,
              {"saved": saved, "solver": s.solver.name, "message": message[-600:]})
    state.merge_pairs[1].weld = False

    # ----- G: a seam moved open
    pair_objs[""][0].location.x += 0.1
    bpy.context.view_layer.update()
    solver_state, error = dh.build_verdict("weld_stitch:open")
    dh.record("G_open_seam_refused",
              solver_state == "FAILED" and "do not start together" in error,
              {"solver": solver_state, "error": error[-600:]})

    # ----- H: the node editor
    made = call("node_graph_from_scene", name="Weld")
    solver.remove_merge_pair("Free", "Held")
    applied = call("apply_node_graph", name="Weld", allow_cache_loss=True)
    bpy.context.view_layer.update()
    pair = next((p for p in state.merge_pairs if p.object_a == "Free"), None)
    w, h = pair_objs[""]
    ends = [np.array([o.matrix_world @ o.data.vertices[i].co for i in ids])
            for o, ids in ((w, range(ROWS)), (h, [a for a, _b in seam]))]
    gap = float(np.abs(ends[0] - ends[1]).max())
    dh.record("H_node_graph_welds", pair is not None and pair.weld and gap < 1e-6,
              {"gap": gap, "made": str(made)[:400], "applied": str(applied)[:400]})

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
