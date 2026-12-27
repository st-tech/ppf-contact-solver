# File: scenarios/rig_bend_creep_at_rest.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# `bend-creep-max-speed` lets the two bending rates act only where the cloth is at
# rest (public issue 180): the rates of a hinge fade as its own angle changes
# faster than the threshold.
#
# A sheet is bent and let go, with no gravity. It is held STILL while bent, or its
# edge is moved back and forth until it is let go. The distance between its two
# edges over its width says how much of the bend it kept: 1 is flat.
#
# Subtests:
#   A. runs_finish
#   B. without_a_threshold_both_take_a_set: the control, today's behavior.
#   C. moving_cloth_takes_no_set: with the threshold the moved sheet ends near flat.
#   D. still_cloth_takes_its_set: with the threshold the sheet held still keeps its
#         bend.
#   E. whole_body_motion_is_not_motion: a sheet held bent and carried along at
#         1 m/s, far from still in the world, keeps its bend as well.

from __future__ import annotations

from . import _frontend_probe as probe
from . import _runner as r


BACKENDS = ("real",)


_BODY = r'''
N, SIZE, FRAMES, HOLD = 20, 0.2, 161, 2.0
V, F = grid(N, SIZE, lambda x: 0.01 * np.sin(np.pi * x / SIZE))
left, right = np.flatnonzero(V[:, 0] < 1e-6), np.flatnonzero(V[:, 0] > SIZE - 1e-6)
# Above the ringing the held sheet settles to (0.1 rad/s) and well below what the
# back and forth turns its hinges at (2 to 6 rad/s).
MAX_SPEED = 0.4  # rad/s
PLASTICITY = 4.0


def run(name, motion, limited):
    notes = {}
    app = App.create("rig_bend_creep_at_rest_" + name)
    app.asset.add.tri("sheet", V, F)
    scene = app.scene.create()
    sheet = scene.add("sheet", "sheet")
    (sheet.param.set("density", 0.2).set("young-mod", 5000.0).set("poiss-rat", 0.3)
        .set("bend", 50.0).set("bending-damping", 0.02).set("bend-plasticity", PLASTICITY))
    if limited:
        set_or_note(sheet.param, "bend-creep-max-speed", MAX_SPEED, notes)
    inward = np.array([-0.6 * SIZE, 0.0, 0.0])
    a, b = sheet.pin(left.tolist()), sheet.pin(right.tolist())
    b.move_by(inward.tolist(), 0.0, 0.1)
    if motion == "moving":
        # Half open and bent again, without a rest between.
        steps = np.arange(0.1, HOLD - 1e-6, 0.1)
        for i, t in enumerate(steps):
            sign = -0.6 if i % 2 == 0 else 0.6
            b.move_by((sign * inward).tolist(), float(t), float(t + 0.1))
    elif motion == "carried":
        for pin in (a, b):
            pin.move_by([0.0, 0.0, HOLD - 0.1], 0.1, HOLD)
    a.unpin(HOLD)
    b.unpin(HOLD)
    fixed, session, kind = solve(app, scene, FRAMES, notes, params={"gravity": [0.0, 0.0, 0.0]})
    P = positions(fixed, session, "sheet", FRAMES - 1)
    return {"kind": kind, "notes": notes,
            "width": float(np.linalg.norm(P[right].mean(0) - P[left].mean(0))) / SIZE}


runs = {name + ("_limited" if limited else ""): run(name + str(int(limited)), name, limited)
        for name in ("still", "moving", "carried") for limited in (False, True)}
width = {name: entry["width"] for name, entry in runs.items()}
record("A_runs_finish", all(entry["kind"] == "finished" for entry in runs.values()), runs)
record("B_without_a_threshold_both_take_a_set",
       width["still"] < 0.75 and width["moving"] < 0.85, width)
record("C_moving_cloth_takes_no_set", width["moving_limited"] > 0.95, runs["moving_limited"])
record("D_still_cloth_takes_its_set",
       abs(width["still_limited"] - width["still"]) < 0.12
       and not runs["still_limited"]["notes"], runs["still_limited"])
record("E_whole_body_motion_is_not_motion",
       abs(width["carried_limited"] - width["carried"]) < 0.12
       and not runs["carried_limited"]["notes"], runs["carried_limited"])
'''


def run(ctx: r.ScenarioContext) -> dict:
    return probe.run_probe(ctx, _BODY, "bend creep at rest cases")
