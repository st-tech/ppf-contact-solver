# File: scenarios/bl_tailor_weld_run.py
# Code: Claude Code
# Review: Ryoichi Ando
# License: GPL-3.0-or-later
#
# A welded seam in the solver: two strips sewn end to end, held at the far end
# of one, falling from level.
#
# Subtests:
#   A. ``refused``: edges not divided alike, and a fold between pieces whose
#      fronts point opposite ways, are refused, and nothing is written.
#   B. ``sent_as_a_weld``: the welded seam ships as a weld, a stitched one of
#      the same pair as a stitch.
#   C. ``edges_stay_together``: after the run the welded edges are one, and the
#      stitched edges are not.
#   E. ``folds``: a welded seam with a fold rises toward the front, between two
#      pieces and within one, while the flat one does not.
#   D. ``start_check``: Check Start Pose takes the welded edges as one.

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
FRAME_COUNT = 10

try:
    dh = DriverHelpers(pkg, result)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene

    def strip(name, x0, y0, nx, ny=8):
        # Cells of 10 mm, nx of them across.
        flat = [(x0 + 0.08 / nx * i, y0 - 0.01 * j) for j in range(ny + 1) for i in range(nx + 1)]
        faces = [(j * (nx + 1) + i, (j + 1) * (nx + 1) + i, (j + 1) * (nx + 1) + i + 1, j * (nx + 1) + i + 1)
                 for j in range(ny) for i in range(nx)]
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata([(x, y, 0.0) for x, y in flat], [], faces)
        of = [loop.vertex_index for loop in mesh.loops]
        mesh.uv_layers.new(name="Pattern").uv.foreach_set("vector", np.array(flat)[of].astype("f4").ravel())
        obj = bpy.data.objects.new(name, mesh)
        scene.collection.objects.link(obj)
        return obj, [ny * (nx + 1) + i for i in range(nx + 1)], list(range(nx + 1))

    pieces = {}
    for name, x in (("Welded", 0.0), ("Stitched", 0.3)):
        top = strip(name + "Top", x, 0.0, 8)
        # The stitched pair starts 1 mm apart, as stitched pieces must.
        low = strip(name + "Low", x, -0.08 if name == "Welded" else -0.081, 8)
        pieces[name] = (top, low)
    for name, x in (("Folded", 0.6), ("One", 0.9)):
        pieces[name] = (strip(name + "Top", x, 0.0, 8), strip(name + "Low", x, -0.08, 8))
    # "One" is a single object holding both halves.
    (one_top, bottom_of_one, _t), (one_low, _b, top_of_one) = pieces["One"]
    shift = len(one_top.data.vertices)
    bpy.ops.object.select_all(action="DESELECT")
    one_top.select_set(True)
    one_low.select_set(True)
    bpy.context.view_layer.objects.active = one_top
    bpy.ops.object.join()
    pieces["One"] = ((one_top, bottom_of_one, _t), (one_top, _b, [shift + i for i in top_of_one]))
    flipped = strip("Flipped", 1.2, -0.09, 8)
    flipped[0].data.flip_normals()
    unflipped = strip("Unflipped", 1.2, 0.0, 8)
    coarse = strip("Coarse", 1.5, -0.09, 4)
    fine = strip("Fine", 1.5, 0.0, 8)
    bpy.context.view_layer.update()

    solver = dh.api.solver
    dh.save_blend(PROBE_DIR, "weld_run.blend")
    root = dh.configure_state(project_name="weld_run", frame_count=FRAME_COUNT, frame_rate=30)
    root.state.gravity_3d = (0.0, 0.0, -9.8)
    # Fetch would otherwise draw stitched edges joined.
    root.state.post_snap_exactly = False
    cloth = solver.create_group("Cloth", "SHELL")
    for top, low in pieces.values():
        for obj in dict.fromkeys((top[0], low[0])):
            cloth.add(obj.name)
        top[0].vertex_groups.new(name="held").add(top[2], 1.0, "REPLACE")
        cloth.create_pin(top[0].name, "held")
    cloth.add("Flipped")
    cloth.add("Unflipped")
    cloth.add("Coarse")
    cloth.add("Fine")

    def refused(*args, **kwargs):
        try:
            solver.sew_seam(*args, **kwargs)
        except ValueError as exc:
            return str(exc)
        return ""

    (top, bottom_run, _a), (low, _b, top_run) = pieces["Welded"]
    said = [refused("Fine", fine[1], "Coarse", coarse[2], welded=True),
            refused("Unflipped", unflipped[1], "Flipped", flipped[2], welded=True, fold_angle=90.0,
                    fold_side="Unflipped")]
    state = __import__(pkg + ".models.groups", fromlist=["x"]).get_addon_data(scene).state
    left = [[p.object_a, p.object_b, p.seams_json[:80]] for p in state.merge_pairs]
    dh.record("A_refused", "divided alike" in said[0] and "cannot fold welded" in said[1]
              and not left, {"said": said, "left": left})

    for name, welded, fold in (("Welded", True, 0.0), ("Stitched", False, 0.0), ("Folded", True, 90.0),
                              ("One", True, 90.0)):
        (top, bottom_run, _a), (low, _b, top_run) = pieces[name]
        # The pair's own Weld off: it has fetch move the two edges together.
        done = solver.sew_seam(top.name, bottom_run, low.name, top_run, welded=welded, weld=False, fold_angle=fold)
    merge = __import__(pkg + ".core.encoder.params", fromlist=["x"])._encode_cross_stitch(bpy.context)
    sent = [(e["weld"], e["bend"], len(e["ind"]), sorted(set(e.get("bend_angle", [])))) for e in merge]
    dh.record("B_sent_as_a_weld",
              sent == [(True, False, 9, []), (False, False, sent[1][2], []), (True, False, 9, [90.0]),
                       (True, False, 9, [90.0])],
              {"sent": sent, "done": done})

    # The welded edges touch from the start, and are one to the check too.
    checked = solver.check_start_pose()
    dh.record("D_start_check", checked.get("clean") is True, {"checked": checked})

    data, param = dh.encode_payload()
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=root.state.project_name)
    dh.build_and_wait(data, param, "weld_run:build")
    dh.run_and_wait(timeout=150.0)
    dh.force_frame_query(expected_frames=FRAME_COUNT - 1, timeout=15.0)
    dh.settle_idle(timeout=15.0)
    dh.fetch_and_drain()
    apart, fell, folded = {}, {}, {}
    for name, ((top, bottom_run, _a), (low, _b, top_run)) in pieces.items():
        at = [np.asarray(dh.read_pc2(dh.find_pc2_for(o)), dtype=np.float64)[-1] for o in (top, low)]
        apart[name] = float(np.linalg.norm(at[0][bottom_run] - at[1][top_run], axis=1).max())
        fell[name] = float(-at[1][:, 2].min())
        # The turn at the seam, from the last row of cells to the first one,
        # positive toward the front (+Z as cut).
        into = (at[0][bottom_run] - at[0][[v - 9 for v in bottom_run]]).mean(axis=0)
        out = (at[1][[v + 9 for v in top_run]] - at[1][top_run]).mean(axis=0)
        into /= np.linalg.norm(into)
        # The front of the upper piece, which may have swung past upright: the
        # seam runs along X and stays there.
        up = np.cross(into, [1.0, 0.0, 0.0])
        up /= np.linalg.norm(up)
        folded[name] = float(np.degrees(np.arctan2(out @ up, out @ into)))
    dh.record("C_edges_stay_together",
              apart["Welded"] < 1e-6 and apart["Stitched"] > 1e-4 and fell["Welded"] > 0.02,
              {"apart": apart, "fell": fell})
    dh.record("E_folds", folded["Folded"] > folded["Welded"] + 30.0 and folded["One"] > folded["Welded"] + 30.0
              and apart["Folded"] < 1e-6 and apart["One"] < 1e-6, {"folded": folded, "apart": apart})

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
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
