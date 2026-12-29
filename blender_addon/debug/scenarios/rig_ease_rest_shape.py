# File: scenarios/rig_ease_rest_shape.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A shell that starts stretched past its strain limit eases onto the flat
# pattern it was given (`ease-rest-shape`). A sheet starts 30% longer than its
# pattern under a 5% strain limit, without gravity.
#
# NO BLENDER. The scene is authored through `frontend` directly, in a
# SUBPROCESS, for the reason `rig_rod_fixed_clamp` states.
#
# Subtests:
#   A. refused_without_the_switch
#         the same start is refused, and the refusal names the switch.
#   B. arrives_at_the_pattern
#         no triangle is left waiting and every edge has its pattern length.
#   C. same_at_another_frame_rate
#         half the frame rate gives the same poses at the frames both write.
#   D. same_when_resumed_while_easing
#         a run resumed from a checkpoint taken while the sheet still eases
#         ends where the uninterrupted one does.
#   E. held_open_waits_and_is_reported
#         the same sheet pinned at both ends cannot follow: the run finishes,
#         the report counts its triangles and their stretch over the pattern,
#         and the log warns of them at the end.
#   F. arrives_under_a_pull
#         a tie cut in one with a square, held 4 mm too far out and turned, so it
#         pulls at its corner: every triangle arrives, none is left at rest
#         between the pull and an enlarged rest shape.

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

STRETCH, LIMIT = 1.3, 0.05
FPS, FRAMES = 60, 90
AUTO_SAVE = 6
RESUME_AT = AUTO_SAVE - 1  # its first state, 0.083 s, while the sheet still eases
CELLS = 10

line = np.linspace(-0.15, 0.15, CELLS + 1)
FLAT = np.array([[x, y, 0.0] for x in line for y in line])
FACE = np.array([f for i in range(CELLS) for j in range(CELLS)
                 for a in [i * (CELLS + 1) + j] for b in [a + CELLS + 1]
                 for f in ([a, b, b + 1], [a, b + 1, a + 1])], dtype=np.uint32)
EDGE = np.unique(np.sort(np.vstack([FACE[:, [0, 1]], FACE[:, [1, 2]], FACE[:, [2, 0]]]), axis=1), axis=0)


def make(name, fps, frames, held=False, ease=1.0):
    app = App.create(name)
    app.asset.add.tri("sheet", FLAT * (STRETCH, 1.0, 1.0), FACE)
    scene = app.scene.create()
    sheet = scene.add("sheet")
    sheet.set_rest_vert(FLAT)
    sheet.param.set("strain-limit", LIMIT).set("contact-gap", 1e-3).set("ease-rest-shape", ease)
    if held:
        sheet.pin(np.flatnonzero(np.abs(FLAT[:, 0]) > 0.149).tolist())
    fixed = scene.build(quiet=True)
    session = app.session.create(fixed)
    session.param.set("dt", 5e-3).set("fps", float(fps)).set("frames", frames).set(
        "gravity", [0.0, 0.0, 0.0]).set("auto-save", AUTO_SAVE).set("keep-states", 100)
    return fixed, session.build()


def poses(fixed, session, frames):
    rows = np.array(fixed._map_by_name["sheet"], dtype=int)
    out = os.path.join(session.info.path, "output")
    pose = [np.fromfile(os.path.join(out, f"vert_{f}.bin"), dtype=np.float32).reshape(-1, 3)[rows]
            for f in range(frames + 1)]
    with open(os.path.join(out, "rest_easing.json"), encoding="utf-8") as handle:
        return np.array(pose, dtype=np.float64), json.load(handle)


cases = {}


# How far two runs of one scene may land apart. The CUDA backend's runs are not
# bit identical: on a T4 the two comparisons below read up to 2.8e-5 m apart
# between correct runs. A sheet that eased differently is off by millimetres.
SAME = 1e-4


def record(name, ok, details):
    cases[name] = {"ok": bool(ok), "details": details}


try:
    make("rig_ease_off", FPS, FRAMES, ease=0.0)
    said = "accepted"
except ValueError as error:
    said = str(error)
record("A_refused_without_the_switch", "ease-rest-shape" in said, said)

fixed, session = make("rig_ease", FPS, FRAMES)
session.start(blocking=True)
whole, report = poses(fixed, session, FRAMES)


def length(x):
    return np.linalg.norm(x[EDGE[:, 0]] - x[EDGE[:, 1]], axis=1)


over = [float((length(p) / length(FLAT)).max() - 1.0) for p in whole]
record("B_arrives_at_the_pattern",
       report["started"] == len(FACE) and report["waiting"] == 0 and abs(over[-1]) < 2e-3
       and over[0] > 0.2,
       {"report": report, "longest_edge_over_every_6": over[::6]})

fixed2, session2 = make("rig_ease_half", FPS // 2, FRAMES // 2)
session2.start(blocking=True)
half, _ = poses(fixed2, session2, FRAMES // 2)
apart = float(np.abs(half - whole[::2]).max())
record("C_same_at_another_frame_rate", apart < SAME, {"apart": apart})

session.resume(frame=RESUME_AT, blocking=True)
again, report = poses(fixed, session, FRAMES)
apart = float(np.abs(again - whole).max())
record("D_same_when_resumed_while_easing",
       apart < SAME and report["waiting"] == 0, {"apart": apart, "report": report})

fixed, session = make("rig_ease_held", FPS, FRAMES, held=True)
session.start(blocking=True)
_, report = poses(fixed, session, FRAMES)
warned = False
for folder, _, names in os.walk(session.info.path):
    for name in names:
        if name.endswith((".log", ".out")):
            with open(os.path.join(folder, name), encoding="utf-8", errors="replace") as handle:
                warned = warned or "never reached their rest shape" in handle.read()
record("E_held_open_waits_and_is_reported",
       session.finished() and report["frame"] == FRAMES and report["waiting"] > 0
       and 0.25 < report["worst_stretch"] < 0.4 and warned,
       {**{k: report[k] for k in ("frame", "started", "waiting", "worst_stretch")}, "warned": warned})

# ----- a square of N cells and a tie of 5 x LONG cells
N, LONG, CELL, SHORT, LIMIT = 20, 30, 0.005, 0.004, 0.04
at = {(i, j): i * (N + 1) + j for i in range(N + 1) for j in range(N + 1)}
for i in range(N + 1, N + LONG + 1):
    for j in range(8, 14):
        at[i, j] = len(at)
FLAT = CELL * np.array([[i, j, 0.0] for i, j in at])
FACE = []
for i, j in at:
    cell = [at.get(q) for q in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))]
    if None not in cell:
        a, b, c, d = cell
        FACE += [[a, b, c], [a, c, d]]
FACE = np.array(FACE, dtype=np.uint32)
TIE = np.arange((N + 1) ** 2, len(FLAT))
END = [at[N + LONG, j] for j in range(8, 14)]


def longest(x):
    side = lambda p: np.stack([p[FACE[:, 1]] - p[FACE[:, 0]], p[FACE[:, 2]] - p[FACE[:, 0]]], 2)
    return float(np.linalg.svd(side(x) @ np.linalg.inv(side(FLAT)[:, :2]), compute_uv=False).max() - 1.0)


# Turned about its lower corner, which stretches the cloth at the upper one.
corner, turn = FLAT[at[N, 8]], np.arcsin(0.36 / 5.0)
START, away = FLAT.copy(), FLAT[TIE] - corner
x = away[:, 0] * (1.0 + SHORT / (LONG * CELL))
START[TIE, 0] = corner[0] + np.cos(turn) * x + np.sin(turn) * away[:, 1]
START[TIE, 1] = corner[1] + np.cos(turn) * away[:, 1] - np.sin(turn) * x
app = App.create("rig_ease_tie")
app.asset.add.tri("tie", START, FACE)
scene = app.scene.create()
tie = scene.add("tie", "sheet")
tie.set_rest_vert(FLAT)
for key, value in {"young-mod": 8000.0, "density": 0.35, "bend": 8.0, "shear-scale": 0.216, "strain-limit": LIMIT,
                   "ease-rest-shape": 1.0, "contact-gap": 1.2e-3}.items():
    tie.param.set(key, value)
tie.set_uv([FLAT[f, :2].astype(np.float32) for f in FACE])
tie.pin(list(range(N + 1)) + END)
fixed = scene.build(quiet=True)
session = app.session.create(fixed)
for key, value in {"dt": 5e-3, "fps": FPS, "frames": FRAMES, "gravity": [0.0, 0.0, 0.0]}.items():
    session.param.set(key, value)
session = session.build()
session.start(blocking=True)
P, report = poses(fixed, session, FRAMES)
record("F_arrives_under_a_pull",
       report["started"] > 0 and report["waiting"] == 0 and longest(P[0]) > 0.3 and longest(P[-1]) < LIMIT + 1e-4,
       {"report": report, "longest_every_15": [longest(x) for x in P[::15]]})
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
    return r.report_named_checks(cases, label="ease onto rest shape cases")
