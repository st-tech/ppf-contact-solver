# File: bl_tailor_weld_closed.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0

# A seam that is sewn first and welds once it has closed: five pairs of strips,
# their seams 20 mm open, held at the far end of the upper one.
#
# Subtests:
#   A. ``refused``: it is refused together with welding from the start, and so is
#      a fold where the fronts of the two sides disagree; nothing is written.
#   B. ``needs_sew_first``: without Sew First the seam says so in the panel and
#      in list_seams, and the scene is not sent.
#   C. ``sent_first``: its stitches go before all others, marked to join from the
#      end of Sew First on; without the choice the scene is sent as before.
#   D. ``one_choice``: the three buttons and their tooltips; one takes the place
#      of the other.
#   E. ``welds``: after the run the two edges are one, and those of a seam that is
#      only stitched are not.
#   F. ``names_what_stayed``: a seam pinned open at three points is named with
#      them, in the panel and by get_remote_status; the closed one is not. One
#      point left of a pair with Weld on does not stop the run.
#   G. ``node``: a graph taken from the scene has the choice.
#   H. ``folds``: a seam with a Fold of 90 degrees turns toward the front once
#      it is joined.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_BODY = r"""
import traceback

import numpy as np

result.setdefault("errors", [])
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
FRAME_COUNT = 30
SEWING = 12

try:
    dh = DriverHelpers(pkg, result)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene
    get = lambda path: __import__(pkg + path, fromlist=["x"])
    panel, seam_ops, joins = get(".ui.dynamics.tailor_panel"), get(".mesh_ops.seam_ops"), get(".core.seam_joins")

    def strip(name, x0, y0):
        # 8 cells of 10 mm each way. The first and the last row of vertices.
        flat = [(x0 + 0.01 * i, y0 - 0.01 * j) for j in range(9) for i in range(9)]
        faces = [(j * 9 + i, (j + 1) * 9 + i, (j + 1) * 9 + i + 1, j * 9 + i + 1)
                 for j in range(8) for i in range(8)]
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata([(x, y, 0.0) for x, y in flat], [], faces)
        obj = bpy.data.objects.new(name, mesh)
        scene.collection.objects.link(obj)
        return obj

    FIRST, LAST = list(range(9)), list(range(72, 81))
    solver = dh.api.solver
    dh.save_blend(PROBE_DIR, "weld_closed.blend")
    root = dh.configure_state(project_name="weld_closed", frame_count=FRAME_COUNT, frame_rate=30)
    state = root.state
    state.gravity_3d = (0.0, 0.0, -9.8)
    state.post_snap_exactly = False      # Fetch would otherwise draw stitched edges joined.
    cloth = solver.create_group("Cloth", "SHELL")
    pieces = {}
    for name, x in (("Closes", 0.0), ("Stitched", 0.2), ("Held", 0.4), ("Bends", 0.6), ("Folds", 0.8)):
        top, low = strip(name + "Top", x, 0.0), strip(name + "Low", x, -0.1)
        pieces[name] = top, low
        for obj in (top, low):
            cloth.add(obj.name)
        # The seam of Held cannot close at its first three points, that of Bends at its first.
        stay = {"Held": [0, 1, 2], "Bends": [0]}.get(name, [])
        for obj, run in ((top, FIRST + [LAST[k] for k in stay]), (low, [FIRST[k] for k in stay])):
            if run:
                obj.vertex_groups.new(name="held").add(run, 1.0, "REPLACE")
                cloth.create_pin(obj.name, "held")
    bpy.context.view_layer.update()
    pair_of = lambda name: next(p for p in state.merge_pairs if p.object_a == name + "Top")
    for name, (top, low) in pieces.items():
        solver.sew_seam(top.name, LAST, low.name, FIRST, name=name)

    # ----- A
    def refused(**kwargs):
        before = [p.seams_json + p.cross_stitch_json for p in state.merge_pairs]
        try:
            solver.update_seam("ClosesTop", "ClosesLow", 0, **kwargs)
        except ValueError as exc:
            return str(exc) if before == [p.seams_json + p.cross_stitch_json for p in state.merge_pairs] else "written"
        return ""

    low = pieces["Closes"][1]
    low.data.flip_normals()
    solver.update_seam("ClosesTop", "ClosesLow", 0, fold_angle=90.0, fold_side="ClosesTop")
    said = [refused(weld_when_closed=True)]
    solver.update_seam("ClosesTop", "ClosesLow", 0, fold_angle=0.0, weld_when_closed=True)
    said += [refused(fold_angle=90.0, fold_side="ClosesTop"), refused(welded=True, weld_when_closed=True)]
    low.data.flip_normals()
    dh.record("A_refused", "cannot fold welded" in said[0] and "cannot fold welded" in said[1] and "not both" in said[2],
              {"said": said})

    # ----- C, first part: what is sent without the choice
    encode = lambda: get(".core.encoder.params")._encode_cross_stitch(bpy.context)
    params = lambda: get(".core.sew_first").solver_params(scene, 30.0)
    state.sew_first_frames = SEWING
    solver.update_seam("ClosesTop", "ClosesLow", 0, weld_when_closed=False)
    plain, plain_params = encode(), params()

    # ----- D
    button = bpy.ops.object.tailor_weld_seam
    index_of = {name: list(state.merge_pairs).index(pair_of(name)) for name in pieces}
    seen = []
    for when in ("START", "CLOSED", "STITCH", "CLOSED"):
        if when == "START":
            # It welds only where the edges meet, but the choice itself is stored.
            seam_ops.update_seam(scene, pair_of("Closes"), 0, welded=True)
        else:
            button(pair_index=index_of["Closes"], seam_index=0, when=when)
        seam = seam_ops.read_seams(pair_of("Closes"))[0]
        seen.append((when, bool(seam.get("welded")), bool(seam.get("joins"))))
    cls = seam_ops.OBJECT_OT_TailorWeldSeam

    class Props:
        when = "CLOSED"

    tip = cls.description(bpy.context, Props)
    dh.record("D_one_choice", seen == [("START", True, False), ("CLOSED", False, True), ("STITCH", False, False),
                                       ("CLOSED", False, True)] and "once it has closed" in tip,
              {"seen": seen, "tip": tip})
    for name in ("Held", "Bends", "Folds"):
        solver.update_seam(name + "Top", name + "Low", 0, weld_when_closed=True)
    solver.update_seam("FoldsTop", "FoldsLow", 0, fold_angle=90.0)
    pair_of("Bends").weld = True      # The stitches bend as cloth until they join.

    # ----- C
    sent, sent_params = encode(), params()
    dh.record("C_sent_first",
              not any("join" in e for e in plain) and "stitch-join-time" not in plain_params
              and [bool(e.get("join")) for e in sent] == [True, True, True, True, False]
              and [len(e["ind"]) for e in sent[:4]] == [9, 9, 9, 9]
              and [e["bend"] for e in sent] == [False, False, True, False, False]
              and [e.get("bend_angle") for e in sent] == [None, None, None, [90.0] * 9, None]
              and all(not e["weld"] and "joined_rows" not in e for e in sent)
              and sent_params["stitch-join-time"] == sent_params["stitch-closing"] == SEWING / 30.0
              and sent[4] == plain[1],
              {"params": [plain_params, sent_params], "kinds": [[e["weld"], e.get("join")] for e in sent]})

    # ----- B
    state.sew_first_frames = 0
    listed = {row["name"]: row.get("weld_problem", "") for p in solver.get_seams() for row in p["seams"]}
    try:
        encode()
        why = ""
    except ValueError as exc:
        why = str(exc)
    waiting = [joins.waits(scene, seam_ops.read_seams(pair_of(name))[0]) for name in pieces]
    dh.record("B_needs_sew_first", "Sew First" in listed["Closes"] and not listed["Stitched"]
              and "Turn on Sew First" in why and "Closes" in why and waiting == [True, False, True, True, True],
              {"listed": listed, "why": why, "waiting": waiting})
    state.sew_first_frames = SEWING

    # ----- G
    tree, _left = get(".nodes.scene_graph").graph_from_scene("weld_closed")
    nodes = get(".nodes.tree").read_graph(tree)["nodes"]
    marked = [n["title"] if "title" in n else n["id"] for n in nodes if n["type"] == "seam" and "'weld_when_closed': True" in str(n)]
    dh.record("G_node", len(marked) == 4, {"marked": marked, "seams": [n for n in nodes if n["type"] == "seam"]})

    # ----- E, F
    data, param = dh.encode_payload()
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=state.project_name)
    dh.build_and_wait(data, param, "weld_closed:build")
    dh.run_and_wait(timeout=200.0)
    dh.force_frame_query(expected_frames=FRAME_COUNT - 1, timeout=15.0)
    dh.settle_idle(timeout=15.0)
    dh.fetch_and_drain()
    apart, turned = {}, {}
    for name, (top, low) in pieces.items():
        at = [np.asarray(dh.read_pc2(dh.find_pc2_for(o)), dtype=np.float64)[-1] for o in (top, low)]
        apart[name] = np.linalg.norm(at[0][LAST] - at[1][FIRST], axis=1).tolist()
        # The turn at the seam, positive toward the front, which was +Z as cut.
        into = (at[0][LAST] - at[0][[v - 9 for v in LAST]]).mean(axis=0)
        out = (at[1][[v + 9 for v in FIRST]] - at[1][FIRST]).mean(axis=0)
        up = np.cross(into, [1.0, 0.0, 0.0])
        turned[name] = float(np.degrees(np.arctan2(out @ up / np.linalg.norm(up), out @ into / np.linalg.norm(into))))
    dh.record("E_welds", max(apart["Closes"]) < 1e-6 and min(apart["Stitched"]) > 1e-5
              and max(apart["Held"][4:]) < 1e-6 and min(apart["Held"][:3]) > 0.015
              and max(apart["Bends"][2:]) < 1e-6 and apart["Bends"][0] > 0.015, {"apart": apart})
    dh.record("H_folds", max(apart["Folds"]) < 1e-6 and turned["Folds"] > turned["Closes"] + 30.0, {"turned": turned})

    response = dh.com.response
    left = panel._left_stitched(bpy.context, state)
    tips = [panel._stayed_tip(row) for row in left]
    told = get(".mcp.handlers.connection")._welding(response)
    dh.record("F_names_what_stayed",
              [row["name"] for row in left] == ["Held", "Bends"] and left[0]["pair_index"] == index_of["Held"]
              and left[0]["left"]["open"] >= 3 and "points stayed stitched" in tips[0] and "did not close" in tips[0]
              and told["joined"] + sum(sum(row["left"].values()) for row in told["seams"]) == told["stitches"] == 36
              and "pair" not in told["seams"][0],
              {"tips": tips, "told": told, "raw": response.get("stitch_join")})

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
