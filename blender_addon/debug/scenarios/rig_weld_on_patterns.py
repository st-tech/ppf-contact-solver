# File: scenarios/rig_weld_on_patterns.py
# Code: Claude Code
# License: GPL-3.0-or-later
#
# Welded pieces that each rest in a flat pattern of their own (`set_rest_vert`).
#
# NO BLENDER. The scene is authored through `frontend` directly, in a
# SUBPROCESS, for the reason `rig_rod_fixed_clamp` states.
#
# Two squares lie edge to edge. Their patterns are 2 % smaller, the right one
# turned by 90 degrees and laid elsewhere, so that a vertex on the seam rests in
# two places.
#
# Subtests:
#   each_half_takes_its_pattern
#         both end as wide as their patterns, with no gap at the seam.
#   a_half_without_one_rests_as_it_starts
#         only the left one has a pattern; the right one keeps its size.
#   hangs_as_the_uncut_sheet
#         hung by its corners it takes the pose of one uncut sheet on one pattern.
#   a_tube_sewn_to_itself
#         a flat piece whose own two edges are welded: every edge round the tube
#         has the length it has in the pattern.
#   a_flap_sewn_to_the_seam
#         a flap stands on the welded seam, stitched to it and bending with the
#         half it is sewn to: it falls away from that half, over the other one.
#         Stitched without bending it stays upright.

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

app = App.create("rig_weld_on_patterns")
cases = {}
N, H, SMALLER, FPS, FRAMES = 12, 0.008, 0.98, 30, 45


def record(name, ok, **details):
    cases[name] = {"ok": bool(ok), "details": details}


def grid(columns, rows):
    V = np.array([[i * H, j * H, 0.0] for i in range(columns) for j in range(rows)])
    F = []
    for i in range(columns - 1):
        for j in range(rows - 1):
            a, b = i * rows + j, (i + 1) * rows + j
            F += [[a, b, b + 1], [a, b + 1, a + 1]]
    return V, np.array(F, dtype=np.uint32)


# The pattern of `V`: smaller, turned in its plane and laid somewhere else.
def pattern(V, degrees, at):
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return SMALLER * V @ np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]]) + at


def solved(scene, name, gravity):
    fixed = scene.build(quiet=True)
    session = app.session.create(fixed, name)
    for key, value in dict(dt=5e-3, fps=FPS, frames=FRAMES, gravity=[0.0, 0.0, gravity]).items():
        session.param.set(key, value)
    session = session.build()
    session.start(blocking=True)
    P = np.fromfile(os.path.join(session.info.path, "output", f"vert_{FRAMES}.bin"), dtype=np.float32)
    P = P.reshape(-1, 3).astype(float)
    return {name: P[np.array(rows, dtype=int)] for name, rows in fixed._map_by_name.items()}


def dressed(part, limit=0.05):
    part.param.set("young-mod", 5000.0).set("bend", 20.0).set("contact-gap", 1e-3).set("strain-limit", limit)
    return part


HALF, F = grid(N + 1, N + 1)
WHOLE, WF = grid(2 * N + 1, N + 1)
SHIFT = np.array([N * H, 0.0, 0.0])
app.asset.add.tri("left", HALF, F)
app.asset.add.tri("right", HALF + SHIFT, F)
app.asset.add.tri("whole", WHOLE, WF)
END, START = np.arange(N * (N + 1), (N + 1) ** 2), np.arange(N + 1)
SEAM = [[a, a, a, b, b, b] for a, b in zip(END, START)]
ONE = [[1, 0, 0, 1, 0, 0]] * (N + 1)


def halves(turned=90.0):
    scene = app.scene.create()
    dressed(scene.add("left")).set_rest_vert(pattern(HALF, 0.0, (0.0, 0.0, 0.0)))
    right = dressed(scene.add("right"))
    if turned is not None:
        right.set_rest_vert(pattern(HALF, turned, (0.7, -0.4, 0.0)))
    scene.cross_stitch("left", "right", SEAM, ONE, weld=True)
    return scene


X = solved(halves(), "drawn_in", 0.0)
wide = [float(np.linalg.norm(X[k][N * (N + 1):] - X[k][:N + 1], axis=1).mean()) for k in ("left", "right")]
apart = float(np.linalg.norm(X["left"][END] - X["right"][START], axis=1).max())
record("each_half_takes_its_pattern", max(abs(w - SMALLER * N * H) for w in wide) < 2e-5 and apart == 0.0,
       wide_mm=[1000.0 * w for w in wide], asked_mm=1000.0 * SMALLER * N * H, seam_mm=1000.0 * apart)

# A half without a pattern rests in the pose it starts in.
X = solved(halves(None), "one_pattern", 0.0)
far = lambda k: float(np.linalg.norm(X[k][N * (N + 1):] - X[k][:N + 1], axis=1).mean())
free = abs(np.linalg.norm(X["right"][-1] - X["right"][-1 - N]) - N * H)
record("a_half_without_one_rests_as_it_starts", abs(far("left") - SMALLER * N * H) < 3e-4 and free < 1e-4,
       left_mm=1000.0 * far("left"), right_free_edge_off_mm=1000.0 * float(free))

# Hung from one corner of each short side, under gravity.
one = app.scene.create()
dressed(one.add("whole")).set_rest_vert(pattern(WHOLE, 30.0, (0.0, 0.0, 0.0)))
one.select("whole").pin([0, 1, 2 * N * (N + 1), 2 * N * (N + 1) + 1])
uncut = solved(one, "uncut", -9.8)["whole"]
two = halves()
two.select("left").pin([0, 1])
two.select("right").pin([N * (N + 1), N * (N + 1) + 1])
X = solved(two, "hung", -9.8)
sewn = np.vstack([X["left"], X["right"][N + 1:]])
off = float(np.linalg.norm(sewn - uncut, axis=1).max())
fell = float(np.linalg.norm(uncut - WHOLE, axis=1).max())
record("hangs_as_the_uncut_sheet", off < 0.01 * fell and fell > 0.02, off_mm=1000.0 * off, moved_mm=1000.0 * fell)

# A flat piece sewn to itself into a tube, which starts 2 % too wide.
ROUND = 24
V, F = grid(ROUND + 1, 6)
turn = 2.0 * np.pi * V[:, 0] / (ROUND * H)
radius = ROUND * H / (2.0 * np.pi)
app.asset.add.tri("tube", np.stack([radius * np.cos(turn), radius * np.sin(turn), V[:, 1]], axis=1), F)
scene = app.scene.create()
tube = dressed(scene.add("tube"))
tube.set_rest_vert(pattern(V, 0.0, (0.0, 0.0, 0.0)))
last = np.arange(ROUND * 6, (ROUND + 1) * 6)
scene.cross_stitch("tube", "tube", [[a, a, a, b, b, b] for a, b in zip(last, np.arange(6))],
                   [[1, 0, 0, 1, 0, 0]] * 6, weld=True)
X = solved(scene, "tube", 0.0)["tube"].reshape(ROUND + 1, 6, 3)
step = np.linalg.norm(np.diff(X, axis=0), axis=2)
record("a_tube_sewn_to_itself", np.abs(step / (SMALLER * H) - 1.0).max() < 0.003
       and np.abs(X[0] - X[-1]).max() == 0.0,
       least=float(step.min() / (SMALLER * H)), most=float(step.max() / (SMALLER * H)))
# A flap standing on the seam, sewn along the middle of it.
V, F = grid(7, 5)
app.asset.add.tri("flap", np.stack([np.full(len(V), N * H), V[:, 1] + 4 * H, V[:, 0] + 1.5e-3], axis=1), F)


def lean(half, bend):
    scene = halves()
    dressed(scene.add("flap"))
    foot = (END if half == "left" else START)[4:9]
    scene.cross_stitch("flap", half, [[a, a, a, b, b, b] for a, b in zip(range(5), foot)], ONE[:5], bend=bend)
    X = solved(scene, f"flap_{half}_{bend}", 0.0)["flap"]
    along = X[-5:].mean(axis=0) - X[:5].mean(axis=0)
    return float(np.degrees(np.arctan2(along[0], along[2])))


turned = {f"{half}_{bend}": lean(half, bend) for half in ("left", "right") for bend in (True, False)}
record("a_flap_sewn_to_the_seam", turned["left_True"] > 30.0 and turned["right_True"] < -30.0
       and abs(turned["left_False"]) < 5.0 and abs(turned["right_False"]) < 5.0, lean_degrees=turned)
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
    marker = [line for line in proc.stdout.splitlines() if line.startswith("PPFRESULT")]
    if not marker:
        return r.failed([
            f"probe produced no result marker; rc={proc.returncode} stderr={proc.stderr[-800:]!r}"
        ])
    cases = json.loads(marker[-1][len("PPFRESULT"):])
    return r.report_named_checks(cases, label="weld on patterns")
