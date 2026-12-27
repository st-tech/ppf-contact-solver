# File: scenarios/rig_bend_recovery.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# `bend-recovery` moves a crease that `bend-plasticity` set back to the angle the
# cloth was built with (public issue 179).
#
# A sheet is bent for one second and let go, with no gravity. The distance between
# the two edges it was held by, over the width it was cut to, says how much of the
# bend it kept: 1 is flat.
#
# Subtests:
#   A. runs_finish
#   B. plasticity_alone_keeps_the_bend: the control.
#   C. recovery_opens_it: with a recovery rate the sheet comes back near flat.
#   D. recovery_alone_does_nothing: with no plasticity there is nothing to recover,
#         and the sheet ends flat.
#   E. recovery_is_per_face: mapped onto half of the sheet, that half opens and the
#         other stays bent.
#   F. built_angle_is_the_target: a sheet built bent (`bend-rest-from-geometry`) and
#         held flat for a second recovers its bend, not flatness.

from __future__ import annotations

from . import _frontend_probe as probe
from . import _runner as r


BACKENDS = ("real",)


_BODY = r'''
N, SIZE, FRAMES = 20, 0.2, 121


def turning(P, columns):
    """The total angle, in radians, a sheet's middle row turns through over `columns`."""
    row = P.reshape(N + 1, N + 1, 3)[N // 2]
    d = np.diff(row, axis=0)[columns]
    d = d / np.linalg.norm(d, axis=1)[:, None]
    return float(np.arccos(np.clip((d[1:] * d[:-1]).sum(axis=1), -1.0, 1.0)).sum())


def run(name, plasticity, recovery, mapped=False, built_bent=False):
    notes = {}
    if built_bent:
        # An arc of 2 rad: its chord is what the pins stretch flat.
        V, F = grid(N, SIZE)
        s = (V[:, 0] / SIZE - 0.5) * 2.0
        V[:, 0], V[:, 1] = SIZE / 2.0 * np.sin(s), SIZE / 2.0 * np.cos(s)
    else:
        V, F = grid(N, SIZE, lambda x: 0.01 * np.sin(np.pi * x / SIZE))
    index = np.arange(len(V)) % (N + 1)
    left, right = np.flatnonzero(index == 0), np.flatnonzero(index == N)
    app = App.create("rig_bend_recovery_" + name)
    app.asset.add.tri("sheet", V, F)
    scene = app.scene.create()
    sheet = scene.add("sheet", "sheet")
    (sheet.param.set("density", 0.2).set("young-mod", 5000.0).set("poiss-rat", 0.3)
        .set("bend", 50.0).set("bend-plasticity", plasticity))
    if built_bent:
        sheet.param.set("bend-rest-from-geometry", 1.0)
    if mapped:
        try:
            sheet.set_param_spatial("bend-recovery", (index > N // 2).astype(float), recovery)
        except Exception as error:
            notes["not_mapped"] = str(error)[:200]
    elif recovery:
        set_or_note(sheet.param, "bend-recovery", recovery, notes)
    travel = (SIZE - np.ptp(V[:, 0])) if built_bent else -0.6 * SIZE
    sheet.pin(left.tolist()).unpin(1.0)
    sheet.pin(right.tolist()).move_to(V[right] + [travel, 0.0, 0.0], 0.0, 0.5).unpin(1.0)
    fixed, session, kind = solve(app, scene, FRAMES, notes,
                                 params={"gravity": [0.0, 0.0, 0.0]})
    P = positions(fixed, session, "sheet", FRAMES - 1)
    width = float(np.linalg.norm(P[right].mean(0) - P[left].mean(0))) / SIZE
    half = N // 2
    return {"kind": kind, "notes": notes, "width": width,
            "turning_left": turning(P, slice(0, half - 1)),
            "turning_right": turning(P, slice(half + 1, N))}


runs = {
    "set": run("set", 20.0, 0.0),
    "recovered": run("recovered", 20.0, 6.0),
    "alone": run("alone", 0.0, 6.0),
    "mapped": run("mapped", 20.0, 6.0, mapped=True),
    "bent_set": run("bent_set", 20.0, 0.0, built_bent=True),
    "bent_recovered": run("bent_recovered", 20.0, 6.0, built_bent=True),
}
record("A_runs_finish", all(entry["kind"] == "finished" for entry in runs.values()), runs)
record("B_plasticity_alone_keeps_the_bend",
       runs["set"]["width"] < 0.6 and runs["bent_set"]["turning_left"] < 0.4,
       {name: runs[name] for name in ("set", "bent_set")})
record("C_recovery_opens_it", runs["recovered"]["width"] > 0.97, runs["recovered"])
record("D_recovery_alone_does_nothing",
       abs(runs["alone"]["width"] - 1.0) < 0.03 and not runs["alone"]["notes"], runs["alone"])
record("E_recovery_is_per_face",
       runs["mapped"]["turning_right"] < 0.4 * runs["mapped"]["turning_left"], runs["mapped"])
record("F_built_angle_is_the_target",
       runs["bent_recovered"]["turning_left"] > 0.6, runs["bent_recovered"])
'''


def run(ctx: r.ScenarioContext) -> dict:
    return probe.run_probe(ctx, _BODY, "bend recovery cases")
