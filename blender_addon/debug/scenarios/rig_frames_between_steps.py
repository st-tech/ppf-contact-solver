# File: scenarios/rig_frames_between_steps.py
# Code: Claude Code
# License: GPL-3.0-or-later
#
# A written frame is free of contact whenever the steps around it are.
#
# NO BLENDER. The scene is authored through `frontend` directly, in a
# SUBPROCESS, for the reason `rig_rod_fixed_clamp` states.
#
# A cloth lies between two held plates 3 mm apart that speed up together over
# three frames. A frame inside a step shows the plates on their path and the
# cloth on the line between two steps, so the step has to end at the frame.
#
# Subtests:
#   default_step, long_step, short_step
#         no written frame shows the cloth beyond a plate.
#   wall_<transition>_<step>, sphere_linear_long_step
#         the same for a keyed invisible wall that comes up below the cloth,
#         starting between two frames, and for an inverted sphere: neither is in
#         the frame's file, so its place is taken from its keys.
#   at_rest_takes_whole_steps
#         plates that stay take no more steps than the step size asks for.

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

app = App.create("rig_frames_between_steps")
cases = {}
APART, FPS, FRAMES, AT, TAKES = 0.003, 60, 24, 0.2, 0.05


def grid(n, h):
    V = np.array([[i * h, j * h, 0.0] for i in range(n) for j in range(n)])
    F = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b = i * n + j, (i + 1) * n + j
            F += [[a, b, b + 1], [a, b + 1, a + 1]]
    return V - V.mean(axis=0), np.array(F, dtype=np.uint32)


PLATE = grid(2, 0.3)
app.asset.add.tri("plate", *PLATE)
app.asset.add.tri("cloth", *grid(13, 0.0125))


# Speeds up for TAKES seconds from AT on, and goes on at that speed.
def height(speeding, t):
    s = min(max(t - AT, 0.0), TAKES)
    return speeding * (0.5 * s * s + TAKES * max(t - AT - TAKES, 0.0))


# The least height between the cloth and a plate in every frame, and the steps.
def solved(name, speeding, dt):
    scene = app.scene.create()
    for k, z in enumerate((-0.5 * APART, 0.5 * APART)):
        plate = scene.add("plate", f"plate{k}").at(0.0, 0.0, z)
        pin = plate.pin(list(range(4)))
        for f in range(FRAMES):
            up = np.array([0.0, 0.0, height(speeding, (f + 1) / FPS)])
            pin.move_to(PLATE[0] + up, f / FPS, (f + 1) / FPS)
    scene.add("cloth").param.set("contact-gap", 1e-3).set("young-mod", 5000.0)
    fixed = scene.build(quiet=True)
    session = app.session.create(fixed, name)
    for key, value in dict(dt=dt, fps=FPS, frames=FRAMES, gravity=[0.0, 0.0, -9.8]).items():
        session.param.set(key, value)
    session = session.build()
    session.start(blocking=True)
    out = os.path.join(session.info.path, "output")
    rows = {n: np.array(fixed._map_by_name[n], dtype=int) for n in ("plate0", "plate1", "cloth")}
    room = []
    for f in range(FRAMES + 1):
        X = np.fromfile(os.path.join(out, f"vert_{f}.bin"), dtype=np.float32).reshape(-1, 3).astype(float)
        low, high, z = X[rows["plate0"], 2].max(), X[rows["plate1"], 2].min(), X[rows["cloth"], 2]
        room.append(min(z.min() - low, high - z.max()))
    with open(os.path.join(out, "data", "advance.dt.out")) as file:
        steps = sum(1 for line in file if line.strip())
    return np.array(room), steps


for name, dt in (("default_step", 0.01), ("long_step", 0.02), ("short_step", 0.002)):
    room, steps = solved(name, 100.0, dt)
    cases[name] = {"ok": bool(room.min() > 0.0),
                   "details": {"least_mm": 1000.0 * float(room.min()), "frame": int(room.argmin()), "steps": steps}}


# A cloth lies on a wall, or near the bottom of an inverted sphere, that starts
# up at START and goes on at RISE. The least height over it in every frame.
START, RISE, BALL = 0.2071, 3.0, 1.0


def lifted(name, kind, transition, dt):
    scene = app.scene.create()
    scene.add("cloth").param.set("contact-gap", 1e-3).set("young-mod", 5000.0)
    end = FRAMES / FPS + 0.1
    up = RISE * (end - START)
    if kind == "wall":
        held = scene.add.invisible.wall([0.0, 0.0, -0.0015], [0.0, 0.0, 1.0])
        held.move_to([0.0, 0.0, -0.0015], START).move_to([0.0, 0.0, -0.0015 + up], end)
    else:
        low = BALL - 0.008
        held = scene.add.invisible.sphere([0.0, 0.0, low], BALL).invert()
        held.move_to([0.0, 0.0, low], START).move_to([0.0, 0.0, low + up], end)
    held.interp(transition).param.set("contact-gap", 1e-3)
    fixed = scene.build(quiet=True)
    session = app.session.create(fixed, name)
    for key, value in dict(dt=dt, fps=FPS, frames=FRAMES, gravity=[0.0, 0.0, -9.8]).items():
        session.param.set(key, value)
    session = session.build()
    session.start(blocking=True)
    room = []
    for f in range(FRAMES + 1):
        w = min(max(f / FPS - START, 0.0) / (end - START), 1.0)
        w = w * w * (3.0 - 2.0 * w) if transition == "smooth" else w
        X = session.get.vertex(f)[0].astype(float)
        if kind == "wall":
            room.append((X[:, 2] - (-0.0015 + up * w)).min())
        else:
            room.append(BALL - np.linalg.norm(X - [0.0, 0.0, low + up * w], axis=1).max())
    return np.array(room)


for kind, transition, label, dt in (("wall", "linear", "default_step", 0.01), ("wall", "linear", "long_step", 0.02),
                                    ("wall", "smooth", "long_step", 0.02), ("sphere", "linear", "long_step", 0.02)):
    room = lifted(f"{kind}_{transition}_{label}", kind, transition, dt)
    cases[f"{kind}_{transition}_{label}"] = {"ok": bool(room.min() > 0.0),
                                             "details": {"least_mm": 1000.0 * float(room.min()), "frame": int(room.argmin())}}
room, steps = solved("at_rest", 0.0, 0.01)
cases["at_rest_takes_whole_steps"] = {"ok": steps <= round(FRAMES / FPS / 0.01) + 1, "details": {"steps": steps}}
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
    return r.report_named_checks(cases, label="frames between steps")
