# File: scenarios/rig_restitution_rebound.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A rigid body with a restitution comes back at that share of its speed from
# every kind of collider and at every step size.
#
# WHY. Only an analytic floor and self-contact gave a bouncing body the push
# that returns the energy it took (the barrier's secant over the step). A held
# mesh and an analytic sphere pushed with the barrier at the step's end, and
# the rebound of a drop then followed where in a step it landed: 15 of 96 mm on
# a mesh, 3 of 96 on a sphere. And a body with no restitution landing in the
# same step could end the convergence loop for all the others.
#
# THE SCENE holds, side by side, three bodies at restitution 0.8 dropped 0.15 m
# without air drag, on a floor, on a held mesh and on a sphere, and a cube at
# 0 on the floor, whose landing coincides with theirs. It runs at two step
# sizes. A drop of h comes back 0.64 h, 95 mm here; a step of 5 ms leaves half
# a step of gravity on it, 102 mm. The bodies may not turn: on a mesh the
# contacts sit unevenly under a body and part of the rebound goes into spin.
#
# Checks, per step size:
#   <dt>_finishes                  the run finishes.
#   <dt>_<surface>_rebounds        the centre rises 90 to 107 mm.
#   <dt>_surfaces_agree            the three rises lie within 4 mm.
#   <dt>_no_restitution_stays      the cube at 0 rises less than 5 mm.
# And at 5 ms, for two cubes at 0.8 set sliding at 1 m/s with friction 0.2:
#   slide_<surface>                it stops after v^2 / (2 mu g) = 255 mm, within
#                                  10 %. The floor used to give such a body no
#                                  friction, and the mesh a wrong load.
#
# NO BLENDER, and a SUBPROCESS, as `_existing_intersection.py` runs its probe.

from __future__ import annotations

import json
import os
import subprocess
import sys

from . import REPO_ROOT_POSIX
from . import _runner as r


BACKENDS = ("real",)


PROBE = r'''
import json
import sys

import numpy as np

REPO_ROOT = sys.argv[1]
sys.path.insert(0, REPO_ROOT)

from frontend._debug_runtime_ import install_debug_patches
install_debug_patches()

from frontend import App

FRAMES = 36
DROP = 0.15
HIGH = 1.0
cases = {}


def check(name, ok, details):
    cases[name] = {"ok": bool(ok), "details": details}


for label, dt in (("5ms", 5e-3), ("1.25ms", 1.25e-3)):
    app = App.create("rig_restitution_rebound_" + label.replace(".", "_"))
    V, F = app.mesh.box(0.2, 0.2, 0.2)
    app.asset.add.tri("cube", V, F)
    V, F = app.mesh.icosphere(0.1, 2)
    app.asset.add.tri("ball", V, F)
    V, F = app.mesh.square(res=6, size=0.5, ex=[1, 0, 0], ey=[0, 0, -1])
    app.asset.add.tri("held", V, F)
    scene = app.scene.create()
    scene.add.invisible.wall([0, 0, 0], [0, 1, 0]).param.set("contact-gap", 1e-3)
    scene.add("held").at(1.0, HIGH, 0.0).pin()
    scene.add.invisible.sphere([2.5, HIGH - 0.6, 0], 0.6).param.set("contact-gap", 1e-3)
    names = []
    for name, asset, x, ground, back in (
            ("floor", "cube", 0.0, 0.0, 0.8), ("mesh", "cube", 1.0, HIGH, 0.8),
            ("sphere", "ball", 2.5, HIGH, 0.8), ("none", "cube", -0.6, 0.0, 0.0)):
        body = scene.add(asset, name).at(x, ground + 0.1 + DROP, 0.0).as_pdrd()
        body.param.set("restitution", back).set("contact-gap", 1e-3).set("friction", 0.0)
        body.lock_all_rotations()
        names.append((name, x, ground))
    try:
        session = app.session.create(scene.build(quiet=True))
        (session.param.set("frames", FRAMES).set("fps", 100.0).set("dt", dt)
            .set("air-density", 0.0))
        session = session.build()
        session.start(blocking=True)
        finished = bool(session.finished())
        poses = [np.asarray(session.get.vertex(n)[0], dtype=np.float64)[:, :3]
                 for n in range(FRAMES + 1)]
        error = None
    except Exception as exc:
        finished, error, poses = False, repr(exc)[:400], []
    check(label + "_finishes", finished and error is None, {"error": error})
    rise = {}
    for name, x, ground in names:
        if not poses:
            break
        # The body's vertices at the start: over its own spot, off the ground.
        first = poses[0]
        mine = (np.abs(first[:, 0] - x) < 0.11) & (first[:, 1] > ground + 0.1)
        height = np.array([p[mine, 1].mean() for p in poses]) - ground - 0.1
        landed = int(np.argmax(height < 0.03))
        while landed < FRAMES and height[landed + 1] <= height[landed]:
            landed += 1
        rise[name] = 1000.0 * float(height[landed:].max())
    for name in ("floor", "mesh", "sphere"):
        check(label + "_" + name + "_rebounds",
              name in rise and 90.0 < rise[name] < 107.0, {"rise_mm": rise.get(name)})
    three = [rise[n] for n in ("floor", "mesh", "sphere") if n in rise]
    check(label + "_surfaces_agree", len(three) == 3 and max(three) - min(three) < 4.0,
          {"rise_mm": rise})
    check(label + "_no_restitution_stays", rise.get("none", 1e9) < 5.0,
          {"rise_mm": rise.get("none")})

app = App.create("rig_restitution_rebound_slide")
V, F = app.mesh.box(0.2, 0.2, 0.2)
app.asset.add.tri("cube", V, F)
V, F = app.mesh.square(res=6, size=2.0, ex=[1, 0, 0], ey=[0, 0, -1])
app.asset.add.tri("held", V, F)
scene = app.scene.create()
wall = scene.add.invisible.wall([0, 0, 0], [0, 1, 0]).param
wall.set("contact-gap", 1e-3).set("friction", 0.2)
held = scene.add("held").at(0.0, HIGH, 0.0)
held.pin()
held.param.set("contact-gap", 1e-3).set("friction", 0.2)
for name, ground in (("floor", 0.0), ("mesh", HIGH)):
    body = scene.add("cube", name).at(0.0, ground + 0.1011, 0.0).as_pdrd()
    body.velocity(1.0, 0.0, 0.0)
    body.lock_all_rotations()
    body.param.set("restitution", 0.8).set("contact-gap", 1e-3).set("friction", 0.2)
try:
    session = app.session.create(scene.build(quiet=True))
    (session.param.set("frames", FRAMES).set("fps", 50.0).set("dt", 5e-3)
        .set("air-density", 0.0))
    session = session.build()
    session.start(blocking=True)
    ends = [np.asarray(session.get.vertex(n)[0], dtype=np.float64)[:, :3]
            for n in (0, FRAMES)]
    error = None
except Exception as exc:
    ends, error = None, repr(exc)[:400]
for name, ground in (("floor", 0.0), ("mesh", HIGH)):
    slid = None
    if ends:
        top = np.abs(ends[0][:, 1] - ground - 0.2011) < 1e-3
        slid = 1000.0 * float((ends[1] - ends[0])[top, 0].mean())
    check("slide_" + name, slid is not None and 230.0 < slid < 280.0,
          {"slid_mm": slid, "error": error})

print("PPFRESULT" + json.dumps(cases))
'''


def run(ctx: r.ScenarioContext) -> dict:
    env = dict(os.environ)
    env["PPF_CTS_DATA_ROOT"] = ctx.workspace
    env["PYTHONPATH"] = REPO_ROOT_POSIX
    try:
        proc = subprocess.run(
            [sys.executable, "-c", PROBE, REPO_ROOT_POSIX],
            capture_output=True, text=True, env=env,
            timeout=max(ctx.timeout, 900.0),
        )
    except subprocess.TimeoutExpired as expired:
        return r.failed([f"probe timed out after {expired.timeout:.0f}s"])
    marker = [l for l in proc.stdout.splitlines() if l.startswith("PPFRESULT")]
    if not marker:
        return r.failed([
            "probe produced no result marker; "
            f"rc={proc.returncode} stderr={proc.stderr[-800:]!r}"
        ])
    cases = json.loads(marker[-1][len("PPFRESULT"):])
    return r.report_named_checks(cases, label="rebound cases")
