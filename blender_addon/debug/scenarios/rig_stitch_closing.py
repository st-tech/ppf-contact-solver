# File: scenarios/rig_stitch_closing.py
# Code: Claude Code
# License: GPL-3.0-or-later
#
# Seams that start apart and close at a chosen pace (`stitch-closing`).
#
# NO BLENDER. The scene is authored through `frontend` directly, in a
# SUBPROCESS, for the reason `rig_rod_fixed_clamp` states.
#
# Two panels lie 100 mm apart, stitched edge to edge.
#
# Subtests:
#   closes_over_the_time
#         from 1 to 0 in a second, the gap is never over the value, runs ahead
#         of it by the panels' own speed at most, and closes.
#   the_log_tells_the_widest_gap
#         `stitch-gap` holds a row per frame, the gap past the rest length.
#   same_when_resumed
#         a run resumed while the seam is open goes on as the whole run did.
#   without_it_closes_at_once
#         at the default 0 the seam closes within a few frames, as ever.
#   a_blocked_seam_is_told
#         with the far edges held the seam stays open, and `stitch-gap-vertex`
#         names a vertex on it.
#   slack_while_nearer
#         panels that move together by themselves are not slowed by the stitch.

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

app = App.create("rig_stitch_closing")
cases = {}
N, H, APART, FPS, FRAMES, CLOSED = 9, 0.0125, 0.1, 24, 36, 1.0


def record(name, ok, **details):
    cases[name] = {"ok": bool(ok), "details": details}


V = np.array([[i * H, j * H, 0.0] for i in range(N) for j in range(N)])
F = []
for i in range(N - 1):
    for j in range(N - 1):
        a, b = i * N + j, (i + 1) * N + j
        F += [[a, b, b + 1], [a, b + 1, a + 1]]
app.asset.add.tri("panel", V, np.array(F, dtype=np.uint32))
WIDTH = (N - 1) * H
EDGE, FAR = np.arange((N - 1) * N, N * N), np.arange(N)
app.asset.add.tri("block", *app.mesh.box(0.03, 0.04, 0.04))


# Two panels in a row, APART from each other, stitched edge to edge. With
# `held`, the outer edges stay where they are, so the seam cannot close.
def two_panels(held=False):
    scene = app.scene.create()
    left = scene.add("panel", "left")
    right = scene.add("panel", "right").at(WIDTH + APART, 0.0, 0.0)
    for part in (left, right):
        part.param.set("young-mod", 5000.0).set("contact-gap", 1e-3)
    if held:
        left.pin(FAR.tolist())
        right.pin(EDGE.tolist())
    rows = [[a, a, a, b, b, b] for a, b in zip(EDGE, FAR)]
    scene.cross_stitch("left", "right", rows, [[1, 0, 0, 1, 0, 0]] * N)
    return scene


def begin(scene, name, closing=None, **params):
    fixed = scene.build(quiet=True)
    session = app.session.create(fixed, name)
    for key, value in dict(dict(dt=2e-3, fps=FPS, frames=FRAMES, gravity=[0.0, 0.0, 0.0]), **params).items():
        session.param.set(key.replace("_", "-"), value)
    if closing == "over_time":
        session.param.set("stitch-closing", 1.0)
        session.param.dyn("stitch-closing").time(CLOSED).change(0.0)
    elif closing is not None:
        session.param.set("stitch-closing", closing)
    return fixed, session.build()


def poses(session):
    return np.array([
        np.fromfile(os.path.join(session.info.path, "output", f"vert_{f}.bin"), dtype=np.float32).reshape(-1, 3)
        for f in range(FRAMES + 1)
    ]).astype(float)


def gaps(P, fixed):
    a = P[:, np.array(fixed._map_by_name["left"])[EDGE]]
    b = P[:, np.array(fixed._map_by_name["right"])[FAR]]
    return np.linalg.norm(a - b, axis=2)


TIMES = np.arange(FRAMES + 1) / FPS
AIM = APART * np.clip(1.0 - TIMES / CLOSED, 0.0, 1.0)

fixed, session = begin(two_panels(), "steady", "over_time", auto_save=10, keep_states=10)
session.start(blocking=True)
whole = poses(session)
gap = gaps(whole, fixed)
before = TIMES < CLOSED
ahead = AIM[before, None] - gap[before]
record("closes_over_the_time", ahead.min() > -0.03 * APART and ahead.max() < 0.2 * APART
       and gap[TIMES >= CLOSED + 0.1].max() < 1.5e-3,
       most_ahead_mm=1000.0 * float(ahead.max()), most_behind_mm=-1000.0 * float(ahead.min()),
       end_mm=1000.0 * float(gap[-1].max()))
said = np.array(session.get.log.numbers("stitch-gap"), dtype=float)
record("the_log_tells_the_widest_gap", len(said) == FRAMES + 1
       and np.abs(said[:, 1] - np.maximum(gap.max(axis=1) - 1e-3, 0.0)).max() < 1e-5,
       rows=len(said), last=said[-1].tolist())
session.resume(frame=9, blocking=True)
again = poses(session)
# The panels are compared while the seam is open: once they meet, two whole runs
# on a backend that does not repeat itself end more than 1 mm apart.
still = slice(0, 21)
record("same_when_resumed", np.abs(again[still] - whole[still]).max() < 1e-4,
       apart=float(np.abs(again[still] - whole[still]).max()), at_the_end=float(np.abs(again - whole).max()))

fixed, session = begin(two_panels(), "at_once")
session.start(blocking=True)
fast = poses(session)
record("without_it_closes_at_once", gaps(fast, fixed)[4].max() < 0.2 * APART,
       fourth_frame_mm=1000.0 * float(gaps(fast, fixed)[4].max()))

# The far edges are held, so the panels would have to stretch by the gap.
fixed, session = begin(two_panels(held=True), "blocked", "over_time")
session.start(blocking=True)
gap = gaps(poses(session), fixed)
said = np.array(session.get.log.numbers("stitch-gap"), dtype=float)
vertex = int(np.array(session.get.log.numbers("stitch-gap-vertex"), dtype=float)[-1, 1])
with open(os.path.join(session.info.path, "output", "stitch_gap.json")) as f:
    report = json.load(f)
record("a_blocked_seam_is_told", report["frame"] == FRAMES and report["vertex"] == vertex
       and abs(report["gap"] - said[-1, 1]) < 1e-9 and report["object"] == "left" and report["closing"] == 0.0 and said[-1, 1] > 0.01 and vertex in np.array(fixed._map_by_name["left"])[EDGE],
       left_mm=1000.0 * float(said[-1, 1]), vertex=vertex, report=report)

# Panels that meet by themselves are not held apart by a stitch still open.
scene = two_panels()
for name, way in (("left", 1.0), ("right", -1.0)):
    scene.select(name).velocity(way * 0.2, 0.0, 0.0)
fixed, session = begin(scene, "meeting", 1.0)
session.start(blocking=True)
P = poses(session)
turn = P[1:, np.array(fixed._map_by_name["left"]), 0].mean(axis=1) - P[:-1, np.array(fixed._map_by_name["left"]), 0].mean(axis=1)
early = turn[1:5] * FPS
record("slack_while_nearer", np.abs(early - 0.2).max() < 0.02, speeds=early.tolist())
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
    return r.report_named_checks(cases, label="stitch closing")
