# File: scenarios/rig_preset_fold_radius.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The Fold Radius that the docs give for the woven presets, whose Keeps Folds is
# off. A preset writes no value that its own switches hide.
#
# NO BLENDER. The scene is authored through `frontend` directly, in a
# SUBPROCESS, for the reason `rig_rod_fixed_clamp` states.
#
# Strips with a preset's stiffness are wound on a cylinder, held and let go
# without gravity. Bend Friction, which holds a soft bend by design, is left out.
#
# Subtests, for each of the two:
#   <preset>_flute_leaves_no_crease
#         wound to the tightest bend the cloth hangs in by its own weight (22 mm
#         for the suiting, 26 mm for the poplin, measured on hanging discs, near
#         the rim), the strip gets flat again.
#   <preset>_sleeve_crease_stays
#         wound to a crease of 7 mm, as at a bent elbow, it stays creased.
#   <preset>_40_mm_would_crease
#         the first strip with a Fold Radius of 40 mm does keep a crease, so the
#         first subtest can tell.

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
import tomllib

import numpy as np

sys.path.insert(0, sys.argv[1])

from frontend._debug_runtime_ import install_debug_patches
install_debug_patches()

from frontend import App

app = App.create("rig_preset_fold_radius")
cases = {}


def record(name, ok, **details):
    cases[name] = {"ok": bool(ok), "details": details}


# A flat strip with its columns at `along`.
def flat_strip(along, rows, across):
    V, F = grid(len(along), rows, 1.0)
    return V * (0.0, across, 1.0) + np.repeat(along, rows)[:, None] * (1.0, 0.0, 0.0), F


def grid(columns, rows, h):
    F = []
    for i in range(columns - 1):
        for j in range(rows - 1):
            a, b = i * rows + j, (i + 1) * rows + j
            F += [[a, b, b + 1], [a, b + 1, a + 1]]
    V = np.array([[i * h, j * h, 0.0] for i in range(columns) for j in range(rows)])
    return V, np.array(F, dtype=np.uint32)


def session_of(scene, name, **params):
    fixed = scene.build(quiet=True)
    session = app.session.create(fixed, name)
    for key, value in params.items():
        session.param.set(key.replace("_", "-"), value)
    return fixed, session


def poses(session, frames):
    return np.array([
        np.fromfile(
            os.path.join(session.info.path, "output", f"vert_{f}.bin"), dtype=np.float32
        ).reshape(-1, 3)
        for f in range(frames + 1)
    ]).astype(float)


def columns(P, fixed, name, rows):
    X = P[:, np.array(fixed._map_by_name[name], dtype=int)]
    return X.reshape(len(X), -1, rows, 3).mean(axis=2)


def turns(C):
    d = np.diff(C, axis=1)
    return np.diff(np.unwrap(np.arctan2(d[..., 2], d[..., 0]), axis=1), axis=1)


# The curvature between the columns at the end, without the outer ones.
def kept_curvature(session, fixed, name, along, rows, frames, scale=1.0):
    bent = turns(columns(poses(session, frames), fixed, name, rows)[-1:])[0]
    width = 0.5 * (along[2:] - along[:-2]) * scale
    return (np.abs(bent) / width)[2:-2]


# The tightest bend of the hanging cloth, measured on solved 30 cm drape discs, and
# the Fold Radius in the docs (params/material.md and params/fabric_presets.md).
HANGS = {"Wool Suiting": 0.022, "Cotton Poplin": 0.026}
FOLD_RADIUS = {"Wool Suiting": 0.015, "Cotton Poplin": 0.017}
CREASE, WRONG = 0.007, 0.040
CELL, ROWS, FPS, FRAMES, WOUND, LET_GO, KEYS = 0.003, 4, 20, 60, 0.8, 1.0, 40
with open(os.path.join(sys.argv[1], "blender_addon", "presets", "materials.toml"), "rb") as fh:
    presets = tomllib.load(fh)

scene = app.scene.create()
strips = {}
for name in HANGS:
    p = presets[name]
    for kind, bend, radius in (("flute", HANGS[name], FOLD_RADIUS[name]), ("crease", CREASE, FOLD_RADIUS[name]),
                               ("wrong", HANGS[name], WRONG)):
        label = f"{name.lower().replace(' ', '_')}_{kind}"
        along = np.arange(13 if kind == "crease" else 31) * CELL
        V, F = flat_strip(along, ROWS, CELL)
        app.asset.add.tri(label, V, F)
        strip = scene.add(label, label).at(0.0, 0.1 * len(strips), 0.0)
        for key, value in {"density": p["shell_density"], "young-mod": p["shell_young_modulus"],
                           "poiss-rat": p["shell_poisson_ratio"], "bend": p["bend"], "bending-damping": 0.02,
                           "bend-plasticity": 1000.0, "bend-plasticity-curvature": 1.0 / radius}.items():
            strip.param.set(key, value)
        # Wind it a little at a time, hold it and let go.
        strip.pin(np.flatnonzero(V[:, 0] < 1e-9).tolist())
        free = np.flatnonzero(V[:, 0] > 1e-9)
        pin = strip.pin(free.tolist())
        for q in range(1, KEYS + 1):
            k = q / KEYS / bend
            X = V[free].copy()
            X[:, 0], X[:, 2] = np.sin(k * V[free, 0]) / k, (1.0 - np.cos(k * V[free, 0])) / k
            pin.move_to(X, WOUND * (q - 1) / KEYS, WOUND * q / KEYS)
        pin.unpin(LET_GO)
        strips[label] = (kind, bend, radius, along)
fixed, session = session_of(scene, "presets", dt=5e-3, fps=FPS, frames=FRAMES, gravity=[0.0, 0.0, 0.0],
                            disable_contact=True)
session = session.build()
session.start(blocking=True)
for label, (kind, bend, radius, along) in strips.items():
    kept = float(kept_curvature(session, fixed, label, along, ROWS, FRAMES).mean())
    asked = max(1.0 / bend - 1.0 / radius, 0.0)
    details = dict(wound_to=1.0 / bend, fold_radius=radius, kept=kept, asked=asked)
    # Curvatures in 1/m. 2 is a bend of half a meter: flat to the eye.
    if kind == "flute":
        record(f"{label}_leaves_no_crease", kept < 2.0, **details)
    elif kind == "crease":
        record(f"{label}_stays".replace("_crease_", "_sleeve_crease_"), kept > 0.8 * asked > 40.0, **details)
    else:
        record(label.replace("_wrong", "_40_mm_would_crease"), kept > 10.0, **details)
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
    return r.report_named_checks(cases, label="preset fold radius cases")
