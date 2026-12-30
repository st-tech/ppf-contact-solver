# File: scenarios/rig_slender_pierce.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# A ring rests 6 um above the rim of a tube whose side faces are slender,
# 53 mm by 1.6 mm. Nothing touches, so the run must start and finish. An
# inside test that solves a 2x2 system for barycentric weights reports the
# ring's edges as crossing those faces in fp32, and the solver then refuses
# the scene (GitHub issue #181).
#
# The host gate `tests/kernels/pierce_slender.cpp` covers the predicate
# itself. This covers it where it is compiled for the device and called.
#
# NO BLENDER. The scene is authored through `frontend` directly, in a
# SUBPROCESS, for the reason `rig_rod_fixed_clamp` states.
#
# Subtests:
#   ring_over_a_tube
#         the run reaches its last frame.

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
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])

from frontend._debug_runtime_ import install_debug_patches
install_debug_patches()

from frontend import App

N, FRAMES = 40, 3


def turn(c, s, i, j):
    m = np.eye(3)
    m[i, i], m[i, j], m[j, i], m[j, j] = c, -s, s, c
    return m


x, y = np.radians(17.0), np.radians(11.0)
TILT = turn(np.cos(x), np.sin(x), 1, 2) @ turn(np.cos(y), np.sin(y), 2, 0)


def circle(radius, height, shift=0.0):
    a = 2.0 * np.pi * np.arange(N) / N + shift
    return np.stack([radius * np.cos(a), radius * np.sin(a), np.full(N, height)], axis=1)


def band(rows):
    """Triangles between `rows` successive circles."""
    out = []
    for k in range(rows - 1):
        for i in range(N):
            j = (i + 1) % N
            a, b, c, d = k * N + i, k * N + j, (k + 1) * N + j, (k + 1) * N + i
            out.append((a, b, c, d))
    return out


def upright(V):
    """Tilted, then from a z-up description to the solver's y-up."""
    V = V @ TILT.T
    return np.stack([V[:, 0], V[:, 2], -V[:, 1]], axis=1)


tube = upright(np.concatenate([circle(0.010, -0.053), circle(0.010, 0.0)]))
tube_faces = [f for a, b, c, d in band(2) for f in ((a, b, c), (a, c, d))]
shift = 0.37 * np.pi / N
ring = upright(np.concatenate([circle(radius, 6e-6, shift) for radius in (0.0085, 0.0115, 0.0145)]))
ring_faces = [f for a, b, c, d in band(3) for f in ((a, d, c), (a, c, b))]

app = App.create("rig_slender_pierce")
app.asset.add.tri("tube", tube, np.array(tube_faces, dtype=np.uint32))
app.asset.add.tri("ring", ring, np.array(ring_faces, dtype=np.uint32))
scene = app.scene.create()
for name in ("tube", "ring"):
    part = scene.add(name)
    part.param.set("contact-gap", 1e-6).set("contact-offset", 0.0)
    if name == "tube":
        part.pin()
fixed = scene.build(quiet=True)
session = app.session.create(fixed, "resting")
session.param.set("dt", 1e-3).set("fps", 60.0).set("frames", FRAMES)
session = session.build()
session.start(blocking=True)
print("PPFRESULT" + json.dumps({
    "ring_over_a_tube": {"ok": bool(session.finished()), "details": {"frames": FRAMES}},
}))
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
        timeout=max(ctx.timeout, 300.0),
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
    return r.report_named_checks(cases, label="slender pierce cases")
