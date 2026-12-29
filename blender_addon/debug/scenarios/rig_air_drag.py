# File: scenarios/rig_air_drag.py
# Code: Claude Code
# License: GPL-3.0-or-later
#
# The drag of real air: `air-drag-coefficient` with `air-density` in kg/m3.
#
# NO BLENDER. The scene is authored through `frontend` directly, in a
# SUBPROCESS, for the reason `rig_rod_fixed_clamp` states.
#
# Flat sheets fall facing the air. One that falls steadily has its weight carried
# by the air, so its speed is sqrt(2 weight / (density coefficient)) per area.
#
# Subtests:
#   falls_at_<weight>_<step>
#         sheets of 0.2 and 0.8 kg/m2 come to that speed, at steps of 10 and 2.5
#         ms: four times the weight falls twice as fast.
#   carried_by_the_wind
#         without gravity a sheet takes up the wind's motion, by the same law.
#   calms_<n>, calms_scaled
#         without gravity a slow sheet loses its speed as `air-drag-low-speed` beside
#         the drag of real air says, whatever its mesh or its World Scaling.
#   scaled
#         a sheet drawn 100 times as large under a World Scaling of 0.01 falls as
#         the plain one does.
#   linear_without_it
#         with no coefficient the drag is 100 x density x speed, as it was.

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

app = App.create("rig_air_drag")
cases = {}
FPS, FRAMES, AIR, COEFFICIENT, G = 50, 100, 1.2, 1.2, 9.8
LOW = 0.65
REAL = {"air-density": AIR, "air-drag-coefficient": COEFFICIENT}


def record(name, ok, **details):
    cases[name] = {"ok": bool(ok), "details": details}


# How fast sheets of these weights move along Y at every frame, in m/s.
def speeds(name, weights, dt, scale=1.0, N=5, H=0.02, start=0.0, **params):
    V = np.array([[i * H, 0.0, j * H] for i in range(N) for j in range(N)]) * scale
    F = []
    for i in range(N - 1):
        for j in range(N - 1):
            a, b = i * N + j, (i + 1) * N + j
            F += [[a, b, b + 1], [a, b + 1, a + 1]]
    app.asset.add.tri(name, V, np.array(F, dtype=np.uint32))
    scene = app.scene.create()
    for k, weight in enumerate(weights):
        sheet = scene.add(name, f"sheet_{k}").at(k * 2 * N * H * scale, 0.0, 0.0)
        sheet.velocity(0.0, start * scale, 0.0)
        sheet.param.set("density", weight).set("young-mod", 5000.0).set("bend", 100.0)
    fixed = scene.build(quiet=True)
    session = app.session.create(fixed, name)
    for key, value in {"dt": dt, "fps": FPS, "frames": FRAMES, "disable-contact": True,
                       "world-scaling": 1.0 / scale, **{k.replace("_", "-"): v for k, v in params.items()}}.items():
        session.param.set(key, value)
    session = session.build()
    session.start(blocking=True)
    P = np.array([np.fromfile(os.path.join(session.info.path, "output", f"vert_{f}.bin"), dtype=np.float32)
                  .reshape(-1, 3) for f in range(FRAMES + 1)]).astype(float)
    Y = np.stack([P[:, np.array(fixed._map_by_name[f"sheet_{k}"], dtype=int), 1].mean(axis=1)
                  for k in range(len(weights))], axis=1)
    return np.diff(Y, axis=0) * FPS / scale


FALL = {"gravity": [0.0, -G, 0.0]}
WEIGHTS = (0.2, 0.8)
plain = {}
for label, dt in (("10ms", 0.01), ("2.5ms", 0.0025)):
    plain[label] = speeds(f"fall_{label}", WEIGHTS, dt, **FALL, **REAL)
    for weight, end in zip(WEIGHTS, -plain[label][-1]):
        want = np.sqrt(2.0 * weight * G / (AIR * COEFFICIENT))
        record(f"falls_at_{weight}_{label}", abs(end - want) < 0.01 * want, speed=float(end), asked=float(want))
large = speeds("large", WEIGHTS, 0.01, 100.0, **FALL, **REAL)
record("scaled", np.abs(large - plain["10ms"]).max() < 0.02, apart=float(np.abs(large - plain["10ms"]).max()))

# Behind the wind by u, a sheet follows du/dt = -k u^2, k = density coefficient / (2 weight).
WIND = 4.0
blown = speeds("wind", (0.2,), 0.0025, gravity=[0.0, 0.0, 0.0], wind=[0.0, WIND, 0.0], **REAL)[:, 0]
# The wind gusts between 3/4 and all of its strength.
k, t = AIR * COEFFICIENT / (2.0 * 0.2), (np.arange(FRAMES) + 0.5) / FPS
least, most = (w - w / (1.0 + k * w * t) for w in (0.75 * WIND, WIND))
record("carried_by_the_wind", (blown > 0.95 * least).all() and (blown < 1.05 * most).all() and blown[-1] > 0.7 * WIND,
       end=float(blown[-1]), wind=WIND, least=float(least[-1]), most=float(most[-1]))

# dv/dt = -(b v + c v^2) / weight, c = density coefficient / 2.
SLOW, WEIGHT = 0.1, 0.2
b, c = LOW / WEIGHT, 0.5 * AIR * COEFFICIENT / WEIGHT
left = np.exp(-b * t)
want = SLOW * left / (1.0 + c / b * SLOW * (1.0 - left))
for name, n, scale in (("calms_3", 3, 1.0), ("calms_12", 12, 1.0), ("calms_scaled", 5, 100.0)):
    got = speeds(name, (WEIGHT,), 0.0025, scale, n, 0.08 / (n - 1), SLOW, gravity=[0.0, 0.0, 0.0],
                 **{"air-drag-low-speed": LOW}, **REAL)[:, 0]
    record(name, np.abs(got - want).max() < 0.01 * SLOW, apart=float(np.abs(got - want).max()),
           end=float(got[-1]), asked=float(want[-1]))

LINEAR = 0.01
end = -speeds("linear", (0.2,), 0.01, **FALL, **{"air-density": LINEAR})[-1, 0]
want = 0.2 * G / (100.0 * LINEAR)
record("linear_without_it", abs(end - want) < 0.01 * want, speed=float(end), asked=want)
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
    return r.report_named_checks(cases, label="air drag")
