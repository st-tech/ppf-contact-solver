# File: scenarios/rig_fold_curvature.py
# Code: Claude Code
# License: GPL-3.0-or-later
#
# The folds a shell keeps: `bend-plasticity-curvature`, and a welded seam's
# `bend_angle`.
#
# NO BLENDER. The scene is authored through `frontend` directly, in a
# SUBPROCESS, for the reason `rig_rod_fixed_clamp` states.
#
# Subtests:
#   keeps_<cells>
#         a flat strip is wound on a cylinder of 30 mm, held and let go. With a
#         dead zone of 1 / 60 mm it keeps the difference of the two curvatures,
#         a radius of 60 mm, whatever its cells: fine, coarse, both in one
#         strip, or longer one way. Within 10 percent on the whole: an edge that
#         runs askew takes part of the curvature and has the whole dead zone.
#   springs_back
#         a strip whose dead zone is above the cylinder's curvature keeps none.
#   keeps_a_share_<percent>
#         with a `bend-plasticity-share` a strip keeps that share of the
#         difference on the whole, also where what springs back is more than the
#         dead zone.
#   adds_to_the_angle
#         an angle threshold takes its own share of the curvature beside it.
#   scaled_plasticity, scaled_friction
#         strips drawn 100 times as large under a World Scaling of 0.01, with the
#         same material values, keep the same shape. A material's curvature is
#         that of the real cloth.
#   welded_<angle>
#         two halves welded with an angle rest folded by it, and a seam within
#         one object too. Without one the seam rests flat.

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

app = App.create("rig_fold_curvature")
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


CYLINDER, RADIUS, LONG = 0.030, 0.060, 0.12
FINE, COARSE = np.arange(21) * 0.006, np.arange(11) * 0.012
CELLS = {
    "fine": (FINE, 0.006), "coarse": (COARSE, 0.012),
    "graded": (np.concatenate([FINE[:11], COARSE[6:]]), 0.006),
    "long": (COARSE, 0.004), "wide": (FINE, 0.015),
}
FPS, FRAMES, WOUND, LET_GO, KEYS = 20, 60, 0.8, 1.0, 40


# Wind the strip on the cylinder a little at a time, hold it and let go.
def wind(strip, V, scale=1.0):
    first = V[:, 0] < V[:, 0].min() + 1e-9
    strip.pin(np.flatnonzero(first).tolist())
    free = np.flatnonzero(~first)
    pin = strip.pin(free.tolist())
    for q in range(1, KEYS + 1):
        k = q / KEYS / (CYLINDER * scale)
        X = V[free].copy()
        X[:, 0], X[:, 2] = np.sin(k * V[free, 0]) / k, (1.0 - np.cos(k * V[free, 0])) / k
        pin.move_to(X, WOUND * (q - 1) / KEYS, WOUND * q / KEYS)
    pin.unpin(LET_GO)


# Wind strips named `label: (along, across, params)`; what each keeps.
def wound(name, strips, scale=1.0):
    scene = app.scene.create()
    for k, (label, (along, across, params)) in enumerate(strips.items()):
        V, F = flat_strip(along * scale, 4, across * scale)
        app.asset.add.tri(f"{name}_{label}", V, F)
        strip = scene.add(f"{name}_{label}", label).at(0.0, 0.1 * k * scale, 0.0)
        strip.param.set("bend", 20.0).set("bending-damping", 0.02).set("young-mod", 5000.0)
        for key, value in params.items():
            strip.param.set(key, value)
        wind(strip, V, scale)
    fixed, session = session_of(scene, name, dt=5e-3, fps=FPS, frames=FRAMES, gravity=[0.0, 0.0, 0.0],
                                disable_contact=True, world_scaling=1.0 / scale)
    session = session.build()
    session.start(blocking=True)
    return {label: kept_curvature(session, fixed, label, along, 4, FRAMES)
            for label, (along, _, _) in strips.items()}


CREEP = {"bend-plasticity": 1000.0, "bend-plasticity-curvature": 1.0 / RADIUS}
ASKED = 1.0 / CYLINDER - 1.0 / RADIUS
strips = {label: (along, across, CREEP) for label, (along, across) in CELLS.items()}
strips["stiff"] = (FINE, 0.006, {**CREEP, "bend-plasticity-curvature": 40.0})
strips["angle"] = (FINE, 0.006, {**CREEP, "bend-plasticity-threshold": 5.0 * 0.006})
TIGHT = {**CREEP, "bend-plasticity-curvature": 5.0}
SHARES = {"0": (0.0, CREEP), "50": (0.5, CREEP), "30": (0.3, TIGHT)}
for label, (share, params) in SHARES.items():
    strips[f"share_{label}"] = (FINE, 0.006, {**params, "bend-plasticity-share": share})
kept = wound("wound", strips)
for label in CELLS:
    k = kept[label]
    record(f"keeps_{label}", abs(k.mean() - ASKED) < 0.1 * ASKED and np.abs(k - ASKED).max() < 0.25 * ASKED,
           asked=ASKED, mean=float(k.mean()), least=float(k.min()), most=float(k.max()))
for label, (share, params) in SHARES.items():
    k, want = kept[f"share_{label}"], share * (1.0 / CYLINDER - params["bend-plasticity-curvature"])
    record(f"keeps_a_share_{label}", abs(k.mean() - want) < 0.5 and np.abs(k - want).max() < 2.0,
           asked=want, mean=float(k.mean()), least=float(k.min()), most=float(k.max()))
record("springs_back", kept["stiff"].max() < 1.0, most=float(kept["stiff"].max()))
record("adds_to_the_angle", abs(kept["angle"].mean() - (ASKED - 5.0)) < 0.05 * ASKED,
       asked=ASKED - 5.0, mean=float(kept["angle"].mean()))

# ----- the same cloth drawn 100 times as large
RUBS = {"bend-friction": 12.0, "bend-friction-range": 5.0}
pair = {"plasticity": (FINE, 0.006, CREEP), "friction": (FINE, 0.006, RUBS)}
plain, large = wound("plain", pair), wound("large", pair, 100.0)
for label in pair:
    a, b = plain[label], large[label]
    record(f"scaled_{label}", np.abs(a - b).max() < 0.05 * a.mean() and a.mean() > 2.0,
           plain=float(a.mean()), large=float(b.mean()), apart=float(np.abs(a - b).max()))

# ----- a welded seam that rests folded
ROWS, STEP = 5, 0.01
V, F = flat_strip(np.arange(5) * STEP, ROWS, STEP)
end, start = np.arange(4 * ROWS, 5 * ROWS), np.arange(ROWS)
app.asset.add.tri("left", V, F)
app.asset.add.tri("right", V + (4 * STEP, 0.0, 0.0), F)
app.asset.add.tri("cut", np.vstack([V, V + (4 * STEP, 0.0, 0.0)]), np.vstack([F, F + len(V)]))
scene = app.scene.create()
SEAMS = {"none": None, "flat": 0.0, "up": 60.0, "down": -120.0, "one_object": 60.0}
for k, (label, angle) in enumerate(SEAMS.items()):
    one = label == "one_object"
    names = [label] * 2 if one else [f"{label}_left", f"{label}_right"]
    for name, mesh in dict(zip(names, ["cut"] if one else ["left", "right"])).items():
        part = scene.add(mesh, name).at(0.0, 0.1 * k, 0.0)
        part.param.set("bend", 20.0).set("bending-damping", 0.02).set("young-mod", 5000.0)
        if mesh != "right":
            part.pin(list(range(2 * ROWS)))
    other = start + len(V) if one else start
    scene.cross_stitch(*names, [[a, a, a, b, b, b] for a, b in zip(end, other)],
                       [[1, 0, 0, 1, 0, 0]] * ROWS, weld=True, bend_angle=angle)
fixed, session = session_of(scene, "welded", dt=5e-3, fps=FPS, frames=FRAMES, gravity=[0.0, 0.0, 0.0],
                            disable_contact=True)
session = session.build()
session.start(blocking=True)
P = poses(session, FRAMES)
for label, angle in SEAMS.items():
    halves = [label] if label == "one_object" else [f"{label}_left", f"{label}_right"]
    C = np.concatenate([columns(P[-1:], fixed, name, ROWS) for name in halves], axis=1)[0]
    C = np.delete(C, 5, axis=0)  # the seam stands in both halves
    bent = np.degrees(turns(C[None])[0])
    want = np.zeros(len(bent))
    want[3] = angle or 0.0
    record(f"welded_{label}", np.abs(bent - want).max() < 2.0, asked=angle, across_the_seam=float(bent[3]),
           elsewhere=float(np.abs(np.delete(bent, 3)).max()))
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
    return r.report_named_checks(cases, label="fold curvature cases")
