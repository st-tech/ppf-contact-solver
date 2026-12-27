# File: scenarios/rig_repeatable_run.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# With the session parameter `repeatable` on, the same scene solved again gives
# the same bytes in every frame (public issue 178).
#
# A symmetric sheet falls on a fixed ball. The scene amplifies a difference in the
# last bit of the first contact into different folds, so two runs that sum in a
# different order are far apart by the end. It is also run with the Schwarz
# preconditioner, whose groups are filled by the device in the order its threads
# arrive.
#
# Metal and ROCm cannot do it and must say so rather than run without it. There
# the one subtest is D.
#
# Subtests, per preconditioner:
#   A. runs_finish
#   B. runs_match: every frame of every repeat has the first run's bytes.
#   C. sheet_met_the_ball: the control. The sheet is draped over the ball, so the
#         runs compared did assemble contacts.
#   D. refused: the solve does not start, and its reason names the setting.

from __future__ import annotations

from . import _frontend_probe as probe
from . import _runner as r


BACKENDS = ("real",)


_BODY = r'''
N, SIZE, FRAMES, REPEATS = 40, 0.6, 46, 3
V, F = grid(N, SIZE)
V = V + [-SIZE / 2, 0.16, -SIZE / 2]


def run(precond, index, refused=False):
    notes = {}
    app = App.create("rig_repeatable_run_{}_{}".format(precond, index))
    app.asset.add.tri("sheet", V, F)
    app.asset.add.tri("ball", *app.mesh.icosphere(r=0.15, subdiv_count=4))
    scene = app.scene.create()
    sheet = scene.add("sheet", "sheet")
    (sheet.param.set("density", 0.2).set("young-mod", 5000.0).set("poiss-rat", 0.3)
        .set("bend", 5.0).set("friction", 0.8))
    ball = scene.add("ball", "ball")
    ball.param.set("friction", 0.8)
    ball.pin()
    fixed, session, kind = solve(app, scene, FRAMES, notes, params={"precond": precond},
                                 optional={"repeatable": True})
    if refused:
        with open(os.path.join(session.info.path, "error.log")) as log:
            return {"kind": kind, "notes": notes, "reason": log.read()}
    return {"kind": kind, "notes": notes, "frames": [raw_frame(session, f) for f in range(FRAMES)],
            "last": positions(fixed, session, "sheet", FRAMES - 1)}


backend = App.get_backend()
if backend not in ("cuda", "cpu"):
    entry = run("block-jacobi", 0, refused=True)
    record("D_refused", entry["kind"] != "finished"
           and "`repeatable` is not available on the " + backend in entry["reason"],
           {"kind": entry["kind"], "notes": entry["notes"], "reason": entry["reason"][:400]})

for precond in ("block-jacobi", "schwarz") if backend in ("cuda", "cpu") else ():
    runs = [run(precond, i) for i in range(REPEATS)]
    record("A_runs_finish_" + precond, all(entry["kind"] == "finished" for entry in runs),
           [{"kind": entry["kind"], "notes": entry["notes"]} for entry in runs])
    first = runs[0]
    details = []
    for entry in runs[1:]:
        differ = [f for f in range(FRAMES) if entry["frames"][f] != first["frames"][f]]
        details.append({
            "first_frame_that_differs": differ[0] if differ else None,
            "largest_distance_at_the_end_mm":
                1000.0 * float(np.linalg.norm(entry["last"] - first["last"], axis=1).max())})
    record("B_runs_match_" + precond,
           all(entry["first_frame_that_differs"] is None for entry in details), details)
    y = first["last"][:, 1]
    record("C_sheet_met_the_ball_" + precond, float(y.max()) > 0.14 and float(y.min()) < 0.05,
           {"highest": float(y.max()), "lowest": float(y.min())})
'''


def run(ctx: r.ScenarioContext) -> dict:
    return probe.run_probe(ctx, _BODY, "repeatable run cases")
