# File: scenarios/rig_opening_folds.py
# Code: Claude Code
# License: GPL-3.0-or-later
#
# Bend plasticity beside a pressed fold on a part that starts flat.
#
# NO BLENDER. The scene is authored through `frontend` directly, in a
# SUBPROCESS, for the reason `rig_rod_fixed_clamp` states.
#
# Strips and cords rest folded by 60 degrees across the middle and start flat (a
# cord a little bent, or it had no side to bend to). There is no gravity.
#
# Subtests:
#   strip_opens_as_far, cord_opens_as_far
#         with bend plasticity the fold opens as far as without it, within 10
#         degrees. Plasticity took the flat start for a bend and left 10 degrees
#         of the strip's fold and 27 of the cord's.
#   a_share_opens_as_far
#         the same for a strip that keeps a share of what it bends.
#   plasticity_keyed_on_late_lets_it_open
#         turned on by a key while the fold opens, it does not stop it there.
#   same_when_resumed
#         a run resumed while the folds open goes on as the whole run did.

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

app = App.create("rig_opening_folds")
cases = {}
FPS, FRAMES, ASKED, H, COLUMNS, ROWS = 30, 150, 60.0, 0.005, 25, 4
MIDDLE, LATE = COLUMNS // 2, 1.0


def record(name, ok, **details):
    cases[name] = {"ok": bool(ok), "details": details}


V = np.array([[i * H, j * H, 0.0] for i in range(COLUMNS) for j in range(ROWS)])
F = []
for i in range(COLUMNS - 1):
    for j in range(ROWS - 1):
        a, b = i * ROWS + j, (i + 1) * ROWS + j
        F += [[a, b, b + 1], [a, b + 1, a + 1]]
app.asset.add.tri("strip", V, np.array(F, dtype=np.uint32))
# `X` folded by `degrees` across the middle.
def folded(X, degrees):
    a, past = np.radians(degrees), X[:, 0] - MIDDLE * H
    out, far = X.copy(), past > 0.0
    out[far, 0] = MIDDLE * H + past[far] * np.cos(a)
    out[far, 2] = past[far] * np.sin(a)
    return out


LINE = np.array([[i * H, 0.0, 0.0] for i in range(COLUMNS)])
# A straight cord has no side to bend to.
app.asset.add.rod("cord", folded(LINE, 20.0), np.array([[i, i + 1] for i in range(COLUMNS - 1)]))


KEEPS = {"bend-plasticity": 1000.0, "bend-plasticity-curvature": 25.0}
ROD_KEEPS = {"bend-plasticity": 1000.0, "bend-plasticity-threshold": np.radians(5.0)}
scene = app.scene.create()
kinds = {}


def add(name, asset, params):
    X = V if asset == "strip" else LINE
    part = scene.add(asset, name).at(0.0, 0.05 * len(kinds), 0.0)
    held = np.flatnonzero(X[:, 0] < 1.5 * H)
    part.pin(held.tolist())
    part.param.set("bend", 6.2 if asset == "strip" else 20.0).set("young-mod", 5000.0 if asset == "strip" else 1e5)
    part.param.set("density", 1.0 if asset == "strip" else 0.01)
    part.param.set("bending-damping", 0.1)
    for key, value in params.items():
        part.param.set(key, value)
    at = np.array([0.0, 0.05 * len(kinds), 0.0])
    kinds[name] = asset
    # The reference lies where the part does.
    part.set_bend_rest_vert(folded(X, ASKED) + at)
    return part


for asset, keeps in (("strip", KEEPS), ("cord", ROD_KEEPS)):
    add(f"{asset}_springs", asset, {})
    add(f"{asset}_keeps", asset, keeps)
late = add("strip_keeps_late", "strip", KEEPS)
add("strip_keeps_some", "strip", {**KEEPS, "bend-plasticity-share": 0.4})
scene.set_param_anim_times([0.0, LATE, LATE + 0.1])
late.set_param_anim("bend-plasticity", [0.0, 0.0, 1000.0])
fixed = scene.build(quiet=True)


def begin(name):
    session = app.session.create(fixed, name)
    for key, value in {"dt": 5e-3, "fps": FPS, "frames": FRAMES, "gravity": [0.0, 0.0, 0.0],
                       "isotropic-air-friction": 1e-2, "auto-save": 30, "keep-states": 20}.items():
        session.param.set(key, value)
    return session.build()


def poses(session):
    return np.array([np.fromfile(os.path.join(session.info.path, "output", f"vert_{f}.bin"), dtype=np.float32)
                     .reshape(-1, 3) for f in range(FRAMES + 1)]).astype(float)


# The angle at the fold, degrees.
def turn(P, name):
    X = P[:, np.array(fixed._map_by_name[name], dtype=int)]
    C = X.reshape(len(X), COLUMNS, -1, 3).mean(axis=2)
    d = np.diff(C, axis=1)
    d = d[:, MIDDLE - 1:MIDDLE + 1] / np.linalg.norm(d[:, MIDDLE - 1:MIDDLE + 1], axis=2, keepdims=True)
    return np.degrees(np.arccos(np.clip((d[:, 0] * d[:, 1]).sum(axis=1), -1.0, 1.0)))


session = begin("whole")
session.start(blocking=True)
whole = poses(session)
some = turn(whole, "strip_keeps_some")
record("a_share_opens_as_far", abs(some[-1] - turn(whole, "strip_springs")[-1]) < 10.0, end=float(some[-1]))
for asset in ("strip", "cord"):
    free, keeps = turn(whole, f"{asset}_springs"), turn(whole, f"{asset}_keeps")
    record(f"{asset}_opens_as_far", abs(keeps[-1] - free[-1]) < 10.0 and free[-1] > 40.0,
           end=float(keeps[-1]), without_plasticity=float(free[-1]), apart=float(np.abs(keeps - free).max()))
free, late = turn(whole, "strip_springs"), turn(whole, "strip_keeps_late")
record("plasticity_keyed_on_late_lets_it_open", late[-1] > late[int(LATE * FPS)] + 5.0,
       end=float(late[-1]), when_it_began=float(late[int(LATE * FPS)]))
session.resume(frame=29, blocking=True)
again = poses(session)
record("same_when_resumed", np.abs(again - whole).max() < 1e-4, apart=float(np.abs(again - whole).max()),
       moved=float(np.abs(whole[-1] - whole[29]).max()))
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
    return r.report_named_checks(cases, label="opening folds")
