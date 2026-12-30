# File: scenarios/rig_fold_lines.py
# Code: Claude Code
# License: GPL-3.0-or-later
#
# Chosen edges inside a shell rest folded (`Object.set_fold_lines`). A flat
# strip is held on one side of a line of edges. With no gravity the other side
# must turn about the line to the angle asked for: up, the side the normals
# point to, for a positive angle, and down for a negative one.
#
# One strip per case, all in one scene, apart enough never to touch. The free
# side swings before it settles, so the last tenth of the run is averaged.
#
# NO BLENDER. The scene is authored through `frontend` directly, in a
# SUBPROCESS, for the reason `rig_rod_fixed_clamp` states.
#
# Subtests:
#   rests_at_<angle>
#         the fold settles at the angle asked for.
#   over_a_reference, over_an_animated_reference
#         the line wins over a flat bending reference, and over an animated
#         one, which rewrites every other rest angle each step.
#   beside_a_pattern
#         it holds on a shell with a rest shape of its own.
#   without_lines
#         the same strip with none stays flat.
#   with_ease_in
#         it holds on a shell that starts past its strain limit and eases onto
#         its pattern.
#   with_bend_plasticity
#         held flat by its far edge from the start, a fold keeps its angle, and
#         opens to it once let go.
#   same_when_resumed
#         a run of the two above resumed while the folds still move goes on as
#         the whole run did. The bound is four times what a second whole run
#         differs by: that is one sample of the GPU's run-to-run noise, and a
#         resume can differ by more than twice it.
#   comes_back_from_past_half_a_turn
#         a strip that starts folded 20 degrees past half a turn, with contact
#         off, goes back the short way and never opens.

from __future__ import annotations

import json
import os
import subprocess
import sys

from . import REPO_ROOT_POSIX
from . import _runner as r


BACKENDS = ("real",)


_PROBE = r'''
import json
import os
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])

from frontend._debug_runtime_ import install_debug_patches
install_debug_patches()

from frontend import App

WIDTH, LENGTH, STEP = 0.2, 0.1, 0.02
FRAMES = 600
SETTLED = FRAMES // 10
CASES = {
    "rests_at_60": 60.0, "rests_at_-60": -60.0, "rests_at_170": 170.0,
    "over_a_reference": 60.0, "over_an_animated_reference": -60.0,
    "beside_a_pattern": 60.0, "without_lines": None,
}

xs = np.linspace(-LENGTH, LENGTH, 2 * round(LENGTH / STEP) + 1)
ys = np.linspace(0.0, WIDTH, round(WIDTH / STEP) + 1)
rows, middle = len(ys), len(xs) // 2
V = np.array([[x, y, 0.0] for x in xs for y in ys])
F = []
for i in range(len(xs) - 1):
    for j in range(rows - 1):
        a, b = i * rows + j, (i + 1) * rows + j
        F += [[a, b, b + 1], [a, b + 1, a + 1]]
line = np.array([[middle * rows + j, middle * rows + j + 1] for j in range(rows - 1)])
# Either order names an edge.
line[::2] = line[::2, ::-1]

app = App.create("rig_fold_lines")
app.asset.add.tri("strip", V, np.array(F, dtype=np.uint32))
app.asset.add.tri("long", V * (1.0, 1.15, 1.0), np.array(F, dtype=np.uint32))
over = np.radians(200.0)
turned = np.array([[x, y, 0.0] if x <= 0.0 else [x * np.cos(over), y, x * np.sin(over)] for x, y, _ in V])
app.asset.add.tri("pressed", turned, np.array(F, dtype=np.uint32))
HELD = [v for v in range(len(V)) if V[v, 0] < 0.5 * STEP]
cases = {}


def session_of(scene, name, frames, **params):
    fixed = scene.build(quiet=True)
    session = app.session.create(fixed, name)
    session.param.set("dt", 5e-3).set("fps", 60.0).set("frames", frames).set("gravity", [0.0, 0.0, 0.0])
    for key, value in params.items():
        session.param.set(key.replace("_", "-"), value)
    return fixed, session.build()


def poses(session, frames):
    return np.array([
        np.fromfile(
            os.path.join(session.info.path, "output", f"vert_{f}.bin"), dtype=np.float32
        ).reshape(-1, 3)
        for f in range(frames + 1)
    ])


def folds(fixed, P, name):
    """The angle the free side of a strip stands at, per frame, in degrees."""
    X = P[:, np.array(fixed._map_by_name[name], dtype=int)]
    way = X[:, -rows:].mean(axis=1) - X[:, middle * rows:(middle + 1) * rows].mean(axis=1)
    return np.degrees(np.arctan2(way[:, 2], way[:, 0]))


def along(fold):
    return [round(float(a), 1) for a in fold[:: max(1, len(fold) // 12)]]


scene = app.scene.create()
for k, (name, angle) in enumerate(CASES.items()):
    strip = scene.add("strip", name).at(0.0, 2.0 * WIDTH * k, 0.0)
    strip.pin(HELD)
    if angle is not None:
        strip.set_fold_lines(line, angle)
    flat = strip.vertex(True)
    if name == "over_a_reference":
        strip.set_bend_rest_vert(flat)
    if name == "over_an_animated_reference":
        strip.set_bend_rest_vert_anim([0.0, 1.0], [flat, flat])
    if name == "beside_a_pattern":
        strip.set_rest_vert(V)
fixed, session = session_of(scene, "angles", FRAMES)
session.start(blocking=True)
P = poses(session, FRAMES)
for name, angle in CASES.items():
    fold = folds(fixed, P, name)
    reached = float(fold[-SETTLED:].mean())
    asked = 0.0 if angle is None else angle
    cases[name] = {
        "ok": abs(reached - asked) < (1.0 if angle is None else 8.0),
        "details": {"asked": asked, "reached": reached, "on_the_way": along(fold)},
    }

# ----- the rest shape and the rest angles that move during a run
MOVING = 300  # the last half is averaged, over a few swings
AUTO_SAVE = 10
RESUME_AT = AUTO_SAVE - 1  # its first state
LET_GO, GIVES = 0.5, 30.0
scene = app.scene.create()
eased = scene.add("long", "with_ease_in")
eased.set_rest_vert(V).set_fold_lines(line, 60.0)
eased.param.set("strain-limit", 0.05).set("ease-rest-shape", 1.0)
eased.pin([v for v in HELD if V[v, 0] < -0.5 * LENGTH and abs(V[v, 1] - 0.5 * WIDTH) < 0.6 * STEP])
creased = scene.add("strip", "with_bend_plasticity").at(0.0, 3.0 * WIDTH, 0.0)
creased.set_fold_lines(line, 60.0)
creased.param.set("bend-plasticity", 20.0).set("bend-plasticity-threshold", np.radians(GIVES))
creased.pin(HELD)
# By its far edge only: a hinge with every vertex pinned does not creep.
creased.pin([v for v in range(len(V)) if V[v, 0] > LENGTH - 0.5 * STEP]).unpin(LET_GO)
saving = {"auto_save": AUTO_SAVE, "keep_states": 100}
fixed, session = session_of(scene, "moving", MOVING, **saving)
_, second = session_of(scene, "moving_again", MOVING, **saving)
session.start(blocking=True)
second.start(blocking=True)
whole, control = poses(session, MOVING), poses(second, MOVING)
fold = folds(fixed, whole, "with_bend_plasticity")
reached = float(fold[-MOVING // 2:].mean())
cases["with_bend_plasticity"] = {
    "ok": abs(reached - 60.0) < 8.0,
    "details": {"asked": 60.0, "reached": reached, "on_the_way": along(fold)},
}
# The eased strip is held at two points only, so its fold is read between its
# own two sides.
X = whole[:, np.array(fixed._map_by_name["with_ease_in"], dtype=int)].astype(float)
at = [X[:, i * rows:(i + 1) * rows].mean(axis=1) for i in (0, middle, 2 * middle)]
one, two = at[1] - at[0], at[2] - at[1]
cos = (one * two).sum(axis=1) / np.linalg.norm(one, axis=1) / np.linalg.norm(two, axis=1)
fold = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
reached = float(fold[-MOVING // 2:].mean())
with open(os.path.join(session.info.path, "output", "rest_easing.json"), encoding="utf-8") as handle:
    report = json.load(handle)
cases["with_ease_in"] = {
    "ok": abs(reached - 60.0) < 8.0 and report["started"] > 0 and report["waiting"] == 0,
    "details": {"reached": reached, "started": report["started"], "waiting": report["waiting"],
                "on_the_way": along(fold)},
}
session.resume(frame=RESUME_AT, blocking=True)
again = poses(session, MOVING)
apart = float(np.abs(again - whole).max())
noise = float(np.abs(control - whole).max())
step = float(np.spacing(np.float32(np.abs(whole).max())))
moved = float(np.abs(whole[-1] - whole[RESUME_AT]).max())
bound = max(4.0 * noise, step) if noise else 0.0
cases["same_when_resumed"] = {
    "ok": apart <= bound and moved > max(0.01, 10.0 * bound) and session.finished(),
    "details": {"from_frame": RESUME_AT, "apart": apart, "two_whole_runs_apart": noise, "moved": moved},
}

# ----- past half a turn
scene = app.scene.create()
pressed = scene.add("pressed", "comes_back_from_past_half_a_turn")
pressed.set_rest_vert(V).set_fold_lines(line, 170.0)
pressed.pin(HELD)
fixed, session = session_of(scene, "past", MOVING, disable_contact=True)
session.start(blocking=True)
fold = folds(fixed, poses(session, MOVING), "comes_back_from_past_half_a_turn") % 360.0
reached = float(fold[-MOVING // 2:].mean())
cases["comes_back_from_past_half_a_turn"] = {
    "ok": bool(abs(fold[0] - 200.0) < 1.0 and abs(reached - 170.0) < 8.0
               and 90.0 < fold.min() and fold.max() < 270.0),
    "details": {"asked": 170.0, "reached": reached, "on_the_way": along(fold)},
}
print("PPFRESULT" + json.dumps(cases))
'''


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
    return r.report_named_checks(cases, label="fold line cases")
