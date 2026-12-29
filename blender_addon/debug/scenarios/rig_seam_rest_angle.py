# File: scenarios/rig_seam_rest_angle.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A sewn seam rests at the angle it is given (`Scene.cross_stitch(...,
# bend=True, bend_angle=...)`). Two flat sheets lie side by side, sewn along
# one edge, one of them pinned. With no gravity the free one must turn about
# the seam to `bend_angle`: up, the side the pinned sheet's normals point to,
# for a positive angle, down for a negative one, onto the pinned sheet at half
# a turn, and not at all at zero.
#
# One pair per angle, all in one scene, apart enough never to touch. The free
# sheets swing about their angle before they settle, so the run is long enough
# for that and the last tenth of it is averaged.
#
# NO BLENDER. The scene is authored through `frontend` directly, in a
# SUBPROCESS, for the reason `rig_rod_fixed_clamp` states.
#
# Subtests:
#   rests_at_<angle>
#         the fold settles at the angle asked for, and set off toward its side.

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
GAP = 2e-3
FRAMES = 600
ANGLES = [0.0, 60.0, -60.0, 120.0, 180.0, -180.0]


def sheet(x0, x1, y0):
    xs = np.linspace(x0, x1, round(LENGTH / STEP) + 1)
    ys = y0 + np.linspace(0.0, WIDTH, round(WIDTH / STEP) + 1)
    rows = len(ys)
    V = np.array([[x, y, 0.0] for x in xs for y in ys])
    F = []
    for i in range(len(xs) - 1):
        for j in range(rows - 1):
            a, b = i * rows + j, (i + 1) * rows + j
            F += [[a, b, b + 1], [a, b + 1, a + 1]]
    return V, np.array(F, dtype=np.uint32), rows


app = App.create("rig_seam_rest_angle")
scene = app.scene.create()
for k, angle in enumerate(ANGLES):
    V, F, rows = sheet(-LENGTH, 0.0, 2.0 * WIDTH * k)
    app.asset.add.tri(f"held{k}", V, F)
    W, G, _ = sheet(GAP, GAP + LENGTH, 2.0 * WIDTH * k)
    app.asset.add.tri(f"free{k}", W, G)
    for key in (f"held{k}", f"free{k}"):
        scene.add(key).param.set("bend", 100.0).set("contact-gap", 1e-3)
    scene.select(f"held{k}").pin()
    last = len(V) - rows
    ind = [[last + j] * 3 + [j] * 3 for j in range(rows)]
    w = [[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]] * rows
    scene.cross_stitch(
        f"held{k}", f"free{k}", ind, w, stiffness=1.0, bend=True, bend_angle=angle
    )
fixed = scene.build()
session = app.session.create(fixed)
session.param.set("dt", 1e-2).set("fps", 60.0).set("frames", FRAMES).set(
    "gravity", [0.0, 0.0, 0.0]
)
session = session.build()
session.start(blocking=True)
assert session.finished(), "the run did not finish its frames"

frames = []
for frame in range(FRAMES + 1):
    path = os.path.join(session.info.path, "output", f"vert_{frame}.bin")
    frames.append(np.fromfile(path, dtype=np.float32).reshape(-1, 3))
frames = np.array(frames)
cases = {}
for k, angle in enumerate(ANGLES):
    P = frames[:, np.array(fixed._map_by_name[f"free{k}"], dtype=int)]
    way = P[:, -rows:].mean(axis=1) - P[:, :rows].mean(axis=1)
    fold = np.degrees(np.arctan2(way[:, 2], way[:, 0]))
    if abs(angle) == 180.0:
        fold = np.sign(angle) * (fold * np.sign(angle) % 360.0)
    reached = float(fold[-FRAMES // 10 :].mean())
    swing = float(np.ptp(fold[-FRAMES // 10 :]))
    # Which way it set off: half a turn must not be reached from the wrong side.
    side = float(P[: FRAMES // 10, -rows:, 2].sum())
    cases[f"rests_at_{angle:g}"] = {
        "ok": abs(reached - angle) < (1.0 if angle == 0.0 else 8.0) and side * angle >= 0.0,
        "details": {"asked": angle, "reached": reached, "swing": swing, "set_off": side,
                    "on_the_way": [round(float(a), 1) for a in fold[:: FRAMES // 12]]},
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
    return r.report_named_checks(cases, label="seam rest-angle cases")
