# File: scenarios/rig_fold_restart.py
# Code: Claude Code
# License: GPL-3.0-or-later
#
# A scene that starts from a solved frame, with the folds pressed so far:
# `SessionGet.fold_angles` into `set_rest_angle_map`.
#
# NO BLENDER. The scene is authored through `frontend` directly, in a
# SUBPROCESS, for the reason `rig_rod_fixed_clamp` states.
#
# Flat strips are wound on a cylinder of 30 mm, held and let go. The second scene
# starts at the vertices of a frame, has the flat strip as its rest shape and takes
# the frame's angles. The whole turn from end to end is compared.
#
# Subtests:
#   rests_<share>_from_<frame>
#         started where the hold ends, or once the strip rests, it comes to rest
#         within 3 percent of the unbroken run.
#   needs_the_angles
#         without them the strip opens flat.
#   on_a_map
#         angles over a map the first scene has already: the two are added. Within 5
#         percent.
#   wound_again_<share>
#         wound and let go once more it keeps the same with a share of 1,
#         within 5 percent. A
#         smaller share is then taken of the rest from the new start, so it keeps
#         more; the unbroken run would keep what it had.
#   lists_the_creeping
#         a strip with no bend plasticity is not in the files and is refused by
#         name; a scene of such strips writes none.

from __future__ import annotations

import json
import os
import subprocess
import sys

from . import REPO_ROOT_POSIX
from . import _runner as r


BACKENDS = ("real",)


_PROBE = r"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])

from frontend._debug_runtime_ import install_debug_patches
install_debug_patches()

from frontend import App

app = App.create("rig_fold_restart")
cases = {}
FPS, FRAMES, WOUND, LET_GO, KEYS = 20, 60, 0.8, 1.0, 40
N, ROWS, H, CYLINDER, DEAD = 21, 4, 0.006, 0.030, 1.0 / 0.060
V = np.array([[i * H, j * H, 0.0] for i in range(N) for j in range(ROWS)])
F = []
for i in range(N - 1):
    for j in range(ROWS - 1):
        a, b = i * ROWS + j, (i + 1) * ROWS + j
        F += [[a, b, b + 1], [a, b + 1, a + 1]]
F = np.array(F, dtype=np.uint32)
app.asset.add.tri("flat", V, F)


def record(name, ok, **details):
    cases[name] = {"ok": bool(ok), "details": details}


def material(strip, share):
    strip.param.set("bend", 20.0).set("bending-damping", 0.02).set("young-mod", 5000.0)
    if share is not None:
        strip.param.set("bend-plasticity", 1000.0).set("bend-plasticity-curvature", DEAD)
        strip.param.set("bend-plasticity-share", share)


# Wind the strip on the cylinder a little at a time, hold it and let go. `at` is
# where the flat strip lies in the object's own coordinates.
def wind(strip, at=0.0):
    free = np.arange(ROWS, len(V))
    strip.pin(list(range(ROWS)))
    pin = strip.pin(free.tolist())
    for q in range(1, KEYS + 1):
        k, X = q / KEYS / CYLINDER, V[free].copy()
        X[:, 0], X[:, 2] = np.sin(k * V[free, 0]) / k, (1.0 - np.cos(k * V[free, 0])) / k
        pin.move_to(X + at, WOUND * (q - 1) / KEYS, WOUND * q / KEYS)
    pin.unpin(LET_GO)


def solve(scene, name):
    fixed = scene.build(quiet=True)
    session = app.session.create(fixed, name)
    for key, value in {"dt": 5e-3, "fps": FPS, "frames": FRAMES, "gravity": [0.0, 0.0, 0.0],
                       "disable-contact": True}.items():
        session.param.set(key, value)
    session = session.build()
    session.start(blocking=True)
    return fixed, session


def vertices(run, name, frame):
    fixed, session = run
    return session.get.vertex(frame)[0][np.array(fixed._map_by_name[name], dtype=int)].astype(float)


# How far the strip turns from end to end, degrees.
def turn(run, name):
    d = np.diff(vertices(run, name, FRAMES).reshape(N, ROWS, 3).mean(axis=1), axis=0)
    angle = np.unwrap(np.arctan2(d[:, 2], d[:, 0]))
    return float(np.degrees(abs(angle[-1] - angle[0])))


STRIPS = {"1": 1.0, "0.2": 0.2, "mapped": 1.0, "springs": None}
AT = {name: np.array([0.0, 0.1 * k, 0.0]) for k, name in enumerate(STRIPS)}
CREASE = [[10 * ROWS + j, 10 * ROWS + j + 1] for j in range(ROWS - 1)]
scene = app.scene.create()
for name, share in STRIPS.items():
    strip = scene.add("flat", name).at(*AT[name])
    material(strip, share)
    wind(strip)
    if name == "mapped":
        strip.set_rest_angle_map(CREASE, 30.0)
first = solve(scene, "first")
whole = {name: turn(first, name) for name in STRIPS}


# The strips from a frame of the first run, each `label: (strip, with its angles)`.
def restart(title, frame, strips, again=False):
    scene = app.scene.create()
    for k, (label, (name, folds)) in enumerate(strips.items()):
        aside = np.array([0.0, 0.1 * k, 0.0]) - AT[name]
        X, at = vertices(first, name, frame) + aside, AT[name] + aside
        app.asset.add.tri(f"{title}_{label}", X, F)
        strip = scene.add(f"{title}_{label}", label).at(0.0, 0.0, 0.0)
        strip.set_rest_vert(V + at).set_bend_rest_vert(V + at)
        material(strip, STRIPS[name])
        if folds:
            edge, angle = first[1].get.fold_angles(name, frame)
            if name == "mapped":
                own = {tuple(sorted(e)) for e in CREASE}
                angle = angle + np.array([30.0 * (tuple(e) in own) for e in edge.tolist()])
            strip.set_rest_angle_map(edge, angle)
        if again:
            wind(strip, at)
        else:
            strip.pin(list(range(ROWS)))
    return solve(scene, title)


SHARES = ("1", "0.2")
HELD = int(LET_GO * FPS)
for frame in (HELD, FRAMES):
    strips = {f"{s}": (s, True) for s in SHARES}
    if frame == HELD:
        strips.update(mapped=("mapped", True), bare=("1", False))
    run = restart(f"from_{frame}", frame, strips)
    for s in SHARES:
        end = turn(run, s)
        record(f"rests_{s}_from_{frame}", abs(end - whole[s]) < 0.03 * whole[s] and whole[s] > 15.0, end=end, unbroken=whole[s])
    if frame == HELD:
        end = turn(run, "mapped")
        record("on_a_map", abs(end - whole["mapped"]) < 0.05 * whole["mapped"], end=end, unbroken=whole["mapped"])
        record("needs_the_angles", turn(run, "bare") < 0.7 * whole["1"], end=turn(run, "bare"), unbroken=whole["1"])
run = restart("again", FRAMES, {s: (s, True) for s in SHARES}, again=True)
ends = {s: turn(run, s) for s in SHARES}
record("wound_again_1", abs(ends["1"] - whole["1"]) < 0.05 * whole["1"], end=ends["1"], once=whole["1"])
record("wound_again_0.2", ends["0.2"] > whole["0.2"] + 5.0, end=ends["0.2"], once=whole["0.2"])

listed = np.fromfile(os.path.join(first[1].info.path, "output", "fold_edge.bin"), dtype=np.uint32).reshape(-1, 2)
springs = np.isin(listed, first[0]._map_by_name["springs"])
try:
    first[1].get.fold_angles("springs", FRAMES)
    refused = ""
except ValueError as e:
    refused = str(e)
scene = app.scene.create()
material(scene.add("flat", "springs").at(0.0, 0.0, 0.0), None)
none = os.listdir(os.path.join(solve(scene, "none")[1].info.path, "output"))
record("lists_the_creeping", len(listed) and not springs.any() and "no bend plasticity" in refused
       and not [f for f in none if f.startswith("fold")], edges=len(listed), refused=refused)
print("PPFRESULT" + json.dumps(cases))
"""


def run(ctx: r.ScenarioContext) -> dict:
    env = dict(os.environ)
    env["PPF_CTS_DATA_ROOT"] = ctx.workspace
    env["PYTHONPATH"] = REPO_ROOT_POSIX
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE, REPO_ROOT_POSIX],
        capture_output=True,
        text=True,
        env=env,
        timeout=max(ctx.timeout, 600.0),
    )
    marker = [
        line for line in proc.stdout.splitlines() if line.startswith("PPFRESULT")
    ]
    if not marker:
        return r.failed([
            "probe produced no result marker; "
            f"rc={proc.returncode} stderr={proc.stderr[-800:]!r}"
        ])
    cases = json.loads(marker[-1][len("PPFRESULT"):])
    return r.report_named_checks(cases, label="fold restart")
