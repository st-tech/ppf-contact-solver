# File: scenarios/rig_stiff_solid_stop.py
# Code: Claude Code
# License: GPL-3.0-or-later
#
# A small solid too stiff for its size at the step stops the run with a report
# that names it, and never hangs in the air in a run that reports success.
#
# NO BLENDER. The scene is authored through `frontend` directly, in a
# SUBPROCESS, for the reason `rig_rod_fixed_clamp` states.
#
# The solid is a button, 15 mm across and 3 mm thick, in free fall and spin.
# Its inertia is below the round-off of its elasticity in single precision at
# young-mod 1e6 and dt 2e-3, so conjugate gradients cannot find its motion.
#
# Subtests:
#   stops_*
#         that button, through each solve that can meet it: the plain one with
#         each preconditioner, the locked one (another object is locked), and
#         the one with Cosserat rods. The run stops in the first frame, the
#         error names the button and the three remedies.
#   rests
#         that button with no gravity and no spin: nothing asks it to move, so
#         the run completes and it stays.
#   falls_*
#         young-mod 1e4, and the stiff button as a rigid body: they fall as the
#         step says to 0.1 percent and turn 90 degrees to 1.5. The solid takes
#         two Newton iterations a step: with one, the default, a spinning solid
#         turns up to 9 degrees short of that on such meshes.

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

DT, FRAMES, FPS, SPIN = 2e-3, 15, 60.0, 2.0 * np.pi
AROUND, RADII = 12, (0.004, 0.0075)  # edges of 2 to 4 mm
app = App.create("rig_stiff_solid_stop")
cases = {}


def button():
    """A disc about the z axis: vertices, surface and tetrahedra."""
    P, T = [[0.0, 0.0]], []
    for radius in RADII:
        P += [[radius * np.cos(2 * np.pi * k / AROUND), radius * np.sin(2 * np.pi * k / AROUND)] for k in range(AROUND)]
    for k in range(AROUND):
        j = (k + 1) % AROUND
        T.append([0, 1 + k, 1 + j])
        for ring in range(len(RADII) - 1):
            a, b = 1 + ring * AROUND + k, 1 + ring * AROUND + j
            T += [[a, a + AROUND, b + AROUND], [a, b + AROUND, b]]
    n = len(P)
    V = np.concatenate([np.column_stack([P, np.full(n, z)]) for z in (-1.5e-3, 1.5e-3)])
    tets = []
    for t in T:
        a, b, c = sorted(t)  # one global order gives matching diagonals
        tets += [[a, b, c, c + n], [a, b, b + n, c + n], [a, a + n, b + n, c + n]]
    tets = np.array(tets)
    p = V[tets]
    left = np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0]) < 0
    tets[left] = tets[left][:, [1, 0, 2, 3]]
    faces = np.concatenate([tets[:, f] for f in ([0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2])])
    _, where, count = np.unique(np.sort(faces, axis=1), axis=0, return_inverse=True, return_counts=True)
    return V, faces[count[where.ravel()] == 1], tets


V, F, T = button()
app.asset.add.tet("solid", V, F, T)
app.asset.add.tri("skin", V, F)
X = np.linspace(0.0, 0.1, 9)
app.asset.add.rod("rope", np.column_stack([X, 0 * X, 0 * X]), np.column_stack([np.arange(8), np.arange(1, 9)]))


def run(name, young, rope=False, lock=False, spin=SPIN, **params):
    """The error the run ended with, how far the button fell and how far it turned."""
    scene = app.scene.create()
    body = scene.add("solid" if young else "skin", "button")
    body.param.set("density", 6500.0)
    if young:
        body.param.set("young-mod", young)
    else:
        body.as_pdrd()
    body.angular_velocity(0.0, 0.0, spin)
    if lock:
        scene.add("rope", "locked").at(-0.5, 0.0, 0.0).lock_translation(0.0, 1.0, 0.0)
    if rope:
        strand = scene.add("rope", "rope").at(0.5, 0.0, 0.0).as_cosserat()
        strand.pin([0])
    fixed = scene.build(quiet=True)
    session = app.session.create(fixed, name)
    session.param.set("dt", DT).set("fps", FPS).set("frames", FRAMES).set("air-density", 0.0)
    for key, value in params.items():
        session.param.set(key, value)
    session, error = session.build(), ""
    try:
        session.start(blocking=True)
    except Exception as e:
        error = str(e)
    poses = []
    for f in range(FRAMES + 1):
        path = os.path.join(session.info.path, "output", f"vert_{f}.bin")
        if os.path.isfile(path):
            poses.append(np.fromfile(path, dtype=np.float32).reshape(-1, 3)[fixed._map_by_name["button"]].astype(float))
    a, b = (p - p.mean(axis=0) for p in (poses[0], poses[-1]))
    turn = np.degrees(np.arctan2((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum(), (a[:, :2] * b[:, :2]).sum()))
    return error, len(poses) - 1, float((poses[0] - poses[-1]).mean(axis=0)[1]), float(turn)


ASKED = ("Linear solver failed", "'button' is too stiff for its size", "Lower young-mod of 'button'",
         "lower the time step (dt)", "make 'button' a rigid (PDRD) body")
for name, setting in {
    "block_jacobi": {"precond": "block-jacobi"},
    "multigrid": {"precond": "multigrid"},
    "schwarz": {"precond": "schwarz"},
    "locked": {"lock": True},
    "cosserat": {"rope": True},
}.items():
    error, frames, fell, _ = run(f"stops_{name}", 1e6, **setting)
    cases[f"stops_{name}"] = {"ok": frames == 0 and all(part in error for part in ASKED),
                              "details": {"frames": frames, "fell_mm": fell * 1e3, "error": error[:600]}}

# The implicit step's own fall after n steps, dt^2 g n (n + 1) / 2.
steps = FRAMES / FPS / DT
asked = 9.8 * DT ** 2 * steps * (steps + 1) / 2
for name, young in (("solid", 1e4), ("rigid", 0.0)):
    error, frames, fell, turn = run(f"falls_{name}", young, **({"min-newton-steps": 2} if young else {}))
    cases[f"falls_{name}"] = {"ok": not error and frames == FRAMES and abs(fell / asked - 1) < 1e-3 and abs(turn - 90.0) < 1.5,
                              "details": {"frames": frames, "fell_mm": fell * 1e3, "asked_mm": asked * 1e3,
                                          "turned_deg": turn, "error": error[:600]}}
error, frames, fell, turn = run("rests", 1e6, spin=0.0, gravity=[0.0, 0.0, 0.0])
cases["rests"] = {"ok": not error and frames == FRAMES and abs(fell) < 1e-6 and abs(turn) < 0.1,
                  "details": {"frames": frames, "fell_mm": fell * 1e3, "turned_deg": turn, "error": error[:600]}}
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
    return r.report_named_checks(cases, label="stiff solid stop cases")
