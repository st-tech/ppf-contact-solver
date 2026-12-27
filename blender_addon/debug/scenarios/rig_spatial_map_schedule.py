# File: scenarios/rig_spatial_map_schedule.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A material map that changes over time runs on the times it was given (public
# issue 177). `Object.set_param_spatial_anim` takes its own list of times; when
# the scene had none (`Scene.set_param_anim_times`), the schedule was dropped
# without a message and the solve ran on the map's first sample.
#
# A small sheet held along one edge sags. Its bending stiffness is constant, or
# raised from LOW to HIGH at 0.2 s in several ways.
#
# Subtests:
#   A. runs_finish
#   B. stiffness_matters: the control. LOW and HIGH end far apart, so C can fail.
#   C. map_alone_takes_effect: the map with its own times and no scene times ends
#         where the uniform schedule does.
#   D. map_samples_between_scene_times: with scene times that are coarser than the
#         map's, the map's own samples still count.
#   E. uniform_without_times_refused: `set_param_anim` has no times of its own, so
#         a scene without times is refused by name rather than run unanimated.

from __future__ import annotations

from . import _frontend_probe as probe
from . import _runner as r


BACKENDS = ("real",)


_BODY = r'''
N, SIZE, LOW, HIGH, FRAMES = 20, 0.2, 1.0, 1000.0, 61
V, F = grid(N, SIZE)
held = np.flatnonzero(V[:, 0] < 1.5 * SIZE / N)
edge = np.flatnonzero(V[:, 0] > SIZE - 1e-6)
VALUES, TIMES = [LOW, LOW, HIGH, HIGH], [0.0, 0.1, 0.2, 1.5]


def author(name, setup):
    app = App.create("rig_spatial_map_schedule_" + name)
    app.asset.add.tri("sheet", V, F)
    scene = app.scene.create()
    sheet = scene.add("sheet", "sheet")
    (sheet.param.set("density", 0.2).set("young-mod", 5000.0).set("poiss-rat", 0.3)
        .set("bend", LOW))
    setup(scene, sheet)
    sheet.pin(held.tolist())
    return app, scene


def run(name, setup):
    notes = {}
    app, scene = author(name, setup)
    fixed, session, kind = solve(app, scene, FRAMES, notes)
    P = positions(fixed, session, "sheet", FRAMES - 1)
    return {"kind": kind, "notes": notes,
            "drop_mm": 1000.0 * float(P[held, 1].mean() - P[edge, 1].mean())}


def spatial(sheet):
    sheet.set_param_spatial_anim(
        "bend", [np.full(len(V), (b - LOW) / (HIGH - LOW)) for b in VALUES], TIMES, HIGH)


def uniform(scene, sheet):
    sheet.set_param_anim("bend", VALUES)
    scene.set_param_anim_times(TIMES)


def coarse(scene, sheet):
    scene.set_param_anim_times([0.0, 1.5])
    spatial(sheet)


runs = {
    "low": run("low", lambda scene, sheet: None),
    "high": run("high", lambda scene, sheet: sheet.param.set("bend", HIGH)),
    "uniform": run("uniform", uniform),
    "map": run("map", lambda scene, sheet: spatial(sheet)),
    "coarse": run("coarse", coarse),
}
drop = {name: entry["drop_mm"] for name, entry in runs.items()}
span = drop["low"] - drop["high"]
record("A_runs_finish", all(entry["kind"] == "finished" for entry in runs.values()), runs)
record("B_stiffness_matters", span > 30.0 and drop["low"] - drop["uniform"] > 0.5 * span, drop)
record("C_map_alone_takes_effect", abs(drop["map"] - drop["uniform"]) < 0.1 * span, drop)
record("D_map_samples_between_scene_times",
       abs(drop["coarse"] - drop["uniform"]) < 0.1 * span, drop)

message = ""
try:
    app, scene = author("refused", lambda scene, sheet: sheet.set_param_anim("bend", VALUES))
    scene.build(quiet=True)
except ValueError as error:
    message = str(error)
record("E_uniform_without_times_refused",
       "set_param_anim_times" in message and "bend" in message, {"message": message})
'''


def run(ctx: r.ScenarioContext) -> dict:
    return probe.run_probe(ctx, _BODY, "spatial map schedule cases")
