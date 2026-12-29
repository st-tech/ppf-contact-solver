# File: scenarios/rig_fluid_sim.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The Fluid Simulator's air, held to what is known of it, in ONE short solve
# through the frontend. Two simulators share the run and each has a mesh whose
# every vertex is pinned, so the air alone is judged.
#
#   A. a_pressed_balloon_holds_its_pressure: a closed ball of 162 vertices is
#      squeezed to 9/10 of its volume, held, and let go. Its pressure rises to
#      the gas law's, stays within 1 % of it while held, and goes back to none.
#   B. nothing_crosses_a_sheet: a closed box of flat sheets, tilted against the
#      cells, stands in a wind. The air behind its walls stays still.
#   C. a_collider_at_rest_turns_the_wind: the same box as a static object, which
#      asks for its own, larger cells, changes the wind's speed around it.
#   D. the_two_do_not_see_each_other: the balloon's own simulator has no wind,
#      so the air far from it is still while the other's blows, and both
#      are in every frame.
#
# The volume of the balloon is the mesh's, scaled, so the law's pressure is
# exact and needs no fine grid.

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

sys.path.insert(0, sys.argv[1])

from frontend._debug_runtime_ import install_debug_patches
install_debug_patches()

from frontend import App

FPS, FRAMES, STEP = 50, 8, 0.005
SQUEEZED, LET_GO, BACK = 0.04, 0.10, 0.14
CELL, WIND = 0.03, 3.0
SIDES = np.array([0.36, 0.18, 0.36])

app = App.create("rig_fluid_sim")
V, F = app.mesh.icosphere(r=0.12, subdiv_count=2)
app.asset.add.tri("ball", V, F)

corners = (np.array([[k & 1, k >> 1 & 1, k >> 2] for k in range(8)]) - 0.5) * SIDES
faces = np.array([[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4],
                  [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5]])
c, s = np.cos(0.4), np.sin(0.4)
turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
app.asset.add.tri("box", corners @ turn.T, faces)

scene = app.scene.create()
ball = scene.add("ball").at(2.0, 0.0, 0.0)
small = 0.9 ** (1.0 / 3.0)
pin = ball.pin()
pin.scale(small, 0.0, SQUEEZED, center=[2.0, 0.0, 0.0])
pin.scale(1.0 / small, LET_GO, BACK, center=[2.0, 0.0, 0.0])
# A motion of 0 keeps its vertices among the solved ones, where cloth is.
scene.add("box").pin().move_by([0.0, 0.0, 0.0], 0.0, 1.0)
scene.add("box", "rest").at(0.0, -1.2, 0.0).pin()
coarse = {"cell_size": CELL, "max_cells": 200_000, "detail": 0.25}
scene.fluid_sim.add("still", **coarse).influence("ball")
scene.fluid_sim.add("windy", **coarse, wind=(WIND, 0.0, 0.0)).influence("box", "rest")

session = app.session.create(scene.build(quiet=True))
session.param.set("frames", FRAMES).set("fps", FPS).set("dt", STEP).set("gravity", [0.0, 0.0, 0.0])
session = session.build()
session.start(blocking=True)
log = session.get.log
cases = {}


def check(name, ok, **details):
    cases[name] = {"ok": bool(ok), "details": details}


# Air of 1.2 kg/m^3 and a speed of sound of 347 m/s, pressed without losing heat.
law = 1.2 * 347.0 ** 2 / 1.4 * (0.9 ** -1.4 - 1.0)
pressure = np.array(log.numbers("fluid-pocket-pressure"), dtype=float)
time, value = pressure[:, 0], pressure[:, 1]
held = value[(time > SQUEEZED + STEP) & (time < LET_GO - STEP)]
last = value[time > BACK + 2 * STEP]
pockets = sorted({int(n) for _, n in log.numbers("fluid-pockets")})
check("A_a_pressed_balloon_holds_its_pressure",
      session.finished() and pockets == [3] and len(held) >= 8 and len(last) >= 2
      and np.abs(held / law - 1.0).max() < 0.01 and np.abs(last).max() < 0.01 * law,
      law=law, held=held.tolist(), last=last.tolist(), pockets=pockets)


def cells(air):
    """The centers and the edges of an air's cells, and their velocities."""
    at = np.arange(8) + 0.5
    z, y, x = np.meshgrid(at, at, at, indexing="ij")
    edge = air.cell * 2.0 ** air.blocks[:, 3]
    local = np.stack([x, y, z], axis=-1).reshape(-1, 3)
    place = air.origin + (air.blocks[:, None, :3] * 8 + local) * edge[:, None, None]
    speed = np.linalg.norm(air.velocity, axis=1).reshape(len(edge), -1)
    return place.reshape(-1, 3), np.repeat(edge, 512), speed.reshape(-1)


frames = [session.get.fluid_frame(n) for n in range(1, FRAMES + 1)]
inside, beside, still, around = [], [], [], []
for air in frames:
    place, edge, speed = cells(air["windy"])
    # Cells that lie whole on one side of the walls, at any tilt.
    deep = (SIDES / 2 - np.abs(place @ turn)).min(axis=1)
    whole = 0.5 * np.sqrt(3.0) * edge
    inside.append(speed[deep > whole])
    beside.append(speed[(deep < -whole) & (deep > -3.0 * whole)])
    near = np.linalg.norm(place - [0.0, -1.2, 0.0], axis=1) < 0.4
    around.append(np.ptp(speed[near]) if near.any() else 0.0)
    place, edge, speed = cells(air["still"])
    still.append(speed[np.linalg.norm(place - [2.0, 0.0, 0.0], axis=1) > 0.6])
check("B_nothing_crosses_a_sheet",
      min(map(len, inside)) > 50 and max(p.max() for p in inside) < 5e-3 * WIND
      and min(p.max() for p in beside) > 0.9 * WIND,
      cells=[len(p) for p in inside], inside=[float(p.max()) for p in inside],
      beside=[float(p.max()) for p in beside])
check("C_a_collider_at_rest_turns_the_wind", min(around) > 0.3 * WIND, spread=[float(v) for v in around])
check("D_the_two_do_not_see_each_other",
      all(set(air) == {"still", "windy"} for air in frames)
      and max(p.max(initial=0.0) for p in still) < 0.05 * WIND,
      still=[float(p.max(initial=0.0)) for p in still], count=log.numbers("fluid-cells")[-1])
print("PPFRESULT" + json.dumps(cases), flush=True)
'''


def run(ctx: r.ScenarioContext) -> dict:
    env = dict(os.environ, PPF_CTS_DATA_ROOT=ctx.workspace, PYTHONPATH=REPO_ROOT_POSIX)
    os.makedirs(ctx.workspace, exist_ok=True)
    script = os.path.join(ctx.workspace, "fluid_sim_probe.py")
    with open(script, "w", encoding="utf-8") as f:
        f.write(PROBE)
    try:
        proc = subprocess.run([sys.executable, script, REPO_ROOT_POSIX], capture_output=True,
                              text=True, env=env, timeout=max(ctx.timeout, 240.0))
    except subprocess.TimeoutExpired as expired:
        return r.failed([f"the probe timed out after {expired.timeout:.0f}s"])
    marker = [line for line in proc.stdout.splitlines() if line.startswith("PPFRESULT")]
    if not marker:
        return r.failed([f"the probe gave no result; rc={proc.returncode} "
                         f"stdout={proc.stdout[-800:]!r} stderr={proc.stderr[-1500:]!r}"])
    return r.report_named_checks(json.loads(marker[-1][len("PPFRESULT"):]))
