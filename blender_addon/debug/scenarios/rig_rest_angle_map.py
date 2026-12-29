# File: scenarios/rig_rest_angle_map.py
# Code: Claude Code
# License: GPL-3.0-or-later
#
# Offsets on the bending rest angle of chosen edges of a shell
# (`Object.set_rest_angle_map`), still or keyed over time.
#
# NO BLENDER. The scene is authored through `frontend` directly, in a
# SUBPROCESS, for the reason `rig_rod_fixed_clamp` states.
#
# A strip is held up to its middle row, no gravity, and the angle its free half
# stands at is measured.
#
# Subtests:
#   still, negative
#         a flat strip folds by the offset, toward the normals if positive.
#   on_a_fold_line, on_a_reference, on_an_animated_reference
#         the offset adds to the angle the edge has otherwise.
#   keyed, keyed_on_an_animated_reference
#         the fold follows the keys: before the first, between and past the last.
#   with_bend_plasticity
#         a still offset with a yield angle the fold never passes ends where it
#         does without plasticity.
#   untouched
#         a strip beside them with no map stays flat.
#   random_offsets_wrinkle
#         a free sheet with small random offsets leaves its plane, a little.
#   same_when_resumed
#         a run resumed between two keys goes on as the whole run did. The bound
#         is twice what a second whole run differs by.
#   shrink_*, track_*, released_*, rest_anim_*, ease_*, lines_*
#         the map beside what else acts in the plane of the same shell: a
#         keyframed shrink, a pin that tracks the rest shape, one that is released
#         on the way, an animated rest
#         shape, Ease In, and stitch lines shortened alike. A free strip has the
#         angle asked for AND the size the other feature asks for, at every frame
#         looked at: with a still map, a keyed one and none.
#   shrink_beside
#         a strip with a map and no shrink keeps its size next to those.
#   lines_stiff_across
#         a line that crosses the fold and resists bending holds it back.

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
FPS, FRAMES = 60, 300
xs = np.linspace(-LENGTH, LENGTH, 2 * round(LENGTH / STEP) + 1)
ys = np.linspace(0.0, WIDTH, round(WIDTH / STEP) + 1)
rows, middle = len(ys), len(xs) // 2
V = np.array([[x, y, 0.0] for x in xs for y in ys])
F = []
for i in range(len(xs) - 1):
    for j in range(rows - 1):
        a, b = i * rows + j, (i + 1) * rows + j
        F += [[a, b, b + 1], [a, b + 1, a + 1]]
line = np.array([[middle * rows + j, middle * rows + j + 1] for j in range(rows - 1)])
# Either order names an edge.
line[::2] = line[::2, ::-1]
HELD = [v for v in range(len(V)) if V[v, 0] < 0.5 * STEP]

app = App.create("rig_rest_angle_map")
app.asset.add.tri("strip", V, np.array(F, dtype=np.uint32))
cases = {}


def record(name, ok, **details):
    cases[name] = {"ok": bool(ok), "details": details}


def folded(flat, angle):
    """The strip with its free half turned toward the normals by `angle`."""
    out, t = flat.copy(), np.radians(angle)
    free = V[:, 0] > 0.0
    out[free, 0] = flat[free, 0] - V[free, 0] + V[free, 0] * np.cos(t)
    out[free, 2] = flat[free, 2] + V[free, 0] * np.sin(t)
    return out


def session_of(scene, name, **params):
    fixed = scene.build(quiet=True)
    session = app.session.create(fixed, name)
    session.param.set("dt", 5e-3).set("fps", FPS).set("frames", FRAMES).set("gravity", [0.0, 0.0, 0.0])
    for key, value in params.items():
        session.param.set(key.replace("_", "-"), value)
    return fixed, session.build()


def poses(session):
    return np.array([
        np.fromfile(
            os.path.join(session.info.path, "output", f"vert_{f}.bin"), dtype=np.float32
        ).reshape(-1, 3)
        for f in range(FRAMES + 1)
    ])


def folds(fixed, P, name):
    """The angle the free half of a strip stands at, per frame, in degrees."""
    X = P[:, np.array(fixed._map_by_name[name], dtype=int)]
    way = X[:, -rows:].mean(axis=1) - X[:, middle * rows:(middle + 1) * rows].mean(axis=1)
    return np.degrees(np.arctan2(way[:, 2], way[:, 0]))


KEYS, ANGLES = [1.0, 3.0], [10.0, 70.0]


def ramp(t):
    return float(np.interp(t, KEYS, ANGLES))


# What each strip is asked to stand at, over time.
CASES = {
    "still": lambda t: 40.0,
    "negative": lambda t: -40.0,
    "on_a_fold_line": lambda t: 60.0 + 40.0,
    "on_a_reference": lambda t: -30.0 + 40.0,
    "on_an_animated_reference": lambda t: 20.0 * min(t / 2.0, 1.0) + 40.0,
    "keyed": ramp,
    "keyed_on_an_animated_reference": lambda t: 20.0 * min(t / 2.0, 1.0) + ramp(t),
    "with_bend_plasticity": lambda t: 40.0,
    "untouched": lambda t: 0.0,
}


def strips(scene):
    for k, name in enumerate(CASES):
        strip = scene.add("strip", name).at(0.0, 2.0 * WIDTH * k, 0.0)
        strip.pin(HELD)
        strip.param.set("bend", 50.0).set("bending-damping", 0.05)
        if name.startswith("keyed"):
            strip.set_rest_angle_map(line, np.repeat(np.array(ANGLES)[:, None], len(line), axis=1), KEYS)
        elif name != "untouched":
            strip.set_rest_angle_map(line, -40.0 if name == "negative" else 40.0)
        flat = strip.vertex(True)
        if name == "on_a_fold_line":
            strip.set_fold_lines(line, 60.0)
        if name == "on_a_reference":
            strip.set_bend_rest_vert(folded(flat, -30.0))
        if name.endswith("on_an_animated_reference"):
            strip.set_bend_rest_vert_anim([0.0, 2.0], [flat, folded(flat, 20.0)])
        if name == "with_bend_plasticity":
            strip.param.set("bend-plasticity", 1.0).set("bend-plasticity-threshold", 3.0)
    return scene


AUTO_SAVE = 100
RESUME_AT = AUTO_SAVE - 1  # its first state, between the two keys
fixed, session = session_of(strips(app.scene.create()), "whole", auto_save=AUTO_SAVE, keep_states=100)
_, second = session_of(strips(app.scene.create()), "control", auto_save=AUTO_SAVE, keep_states=100)
session.start(blocking=True)
second.start(blocking=True)
whole, control = poses(session), poses(second)
for name, asked in CASES.items():
    fold = folds(fixed, whole, name)
    # A strip that starts 40 degrees off swings for a second or two; a keyed one
    # starts close to its first key.
    at = [120, 150, 240, 300]
    if name.startswith("keyed"):
        at = [60] + at
    found = {f: [round(asked(f / FPS), 1), round(float(fold[f]), 1)] for f in at}
    record(name, all(abs(a - b) < 6.0 for a, b in found.values()), asked_and_found=found)

second.resume(frame=RESUME_AT, blocking=True)
again = poses(second)
noise, apart = float(np.abs(control - whole).max()), float(np.abs(again - whole).max())
moved = float(np.abs(whole[-1] - whole[RESUME_AT]).max())
bound = max(2.0 * noise, float(np.spacing(np.float32(np.abs(whole).max())))) if noise else 0.0
record("same_when_resumed", apart <= bound and moved > max(0.01, 10.0 * bound),
       apart=apart, two_whole_runs_apart=noise, moved=moved)

# ----- random offsets on every inner edge
seen, inner = set(), []
for a, b, c in F:
    for e in ((a, b), (b, c), (c, a)):
        if e[::-1] in seen:
            inner.append(e)
        seen.add(e)
scene = app.scene.create()
for k, name in enumerate(("plain", "random")):
    sheet = scene.add("strip", name).at(0.0, 2.0 * WIDTH * k, 0.0)
    sheet.param.set("bend", 50.0).set("bending-damping", 0.05)
    if name == "random":
        sheet.set_rest_angle_map(inner, np.random.default_rng(1).normal(0.0, 5.0, len(inner)))
fixed, session = session_of(scene, "random")
session.start(blocking=True)
last = poses(session)[-1]
height = {name: float(np.ptp(last[np.array(fixed._map_by_name[name], dtype=int), 2])) for name in ("plain", "random")}
record("random_offsets_wrinkle", height["plain"] < 1e-5 and 1e-3 < height["random"] < 0.05, height=height)

# ----- beside what else acts in the plane of the shell. Free strips, so both
# sizes can change; the fold is read between the two halves.
DONE, SIZE = 1.5, np.array([0.7, 0.85])  # along the strip and along the fold
# Between its keys a streamed rest shape is linear in its inverse, not in its
# size, so it has a key at the frame looked at on the way.
WAY = [0.0, 1.0, DONE]
UV = np.column_stack([V, V[:, :2]])
app.asset.add.tri("mapped", UV, np.array(F, dtype=np.uint32))
app.asset.add.tri("large", V * (1.15, 1.15, 1.0), np.array(F, dtype=np.uint32))
across = np.array([[i * rows + j, (i + 1) * rows + j] for j in range(rows) for i in range(2 * middle)])
which = np.repeat(np.arange(rows), 2 * middle)


def shrunk(t):
    return 1.0 + (SIZE - 1.0) * min(t / DONE, 1.0)


def free_strips(scene, kind, asset, names, **param):
    out = {}
    for k, name in enumerate(names):
        strip = scene.add(asset, f"{kind}_{name}").at(0.0, 2.0 * WIDTH * k, 0.0)
        strip.param.set("bend", 50.0).set("bending-damping", 0.05)
        for key, value in param.items():
            strip.param.set(key.replace("_", "-"), value)
        if name == "keyed":
            strip.set_rest_angle_map(line, np.repeat(np.array(ANGLES)[:, None], len(line), axis=1), KEYS)
        elif name != "no_map":
            strip.set_rest_angle_map(line, 40.0)
        out[name] = strip
    return out


def resized(strip, t):
    """The strip at the size of time `t`, about the middle of its fold line."""
    X = strip.vertex(True).copy()
    about = X[middle * rows:(middle + 1) * rows].mean(axis=0)
    X[:, :2] = about[:2] + (X[:, :2] - about[:2]) * shrunk(t)
    return X


def check(fixed, P, kind, names, size, acted=True, **more):
    for name in names:
        X = P[:, np.array(fixed._map_by_name[f"{kind}_{name}"], dtype=int)].astype(float)
        first, mid, end = (X[:, i * rows:(i + 1) * rows] for i in (0, middle, 2 * middle))
        one, two = first.mean(axis=1) - mid.mean(axis=1), end.mean(axis=1) - mid.mean(axis=1)
        fold = np.degrees(np.arctan2(two[:, 2], two[:, 0]) + np.arctan2(one[:, 2], -one[:, 0]))
        sizes = np.column_stack([
            (np.linalg.norm(one, axis=1) + np.linalg.norm(two, axis=1)) / (2.0 * LENGTH),
            np.linalg.norm(mid[:, -1] - mid[:, 0], axis=1) / WIDTH,
        ])
        asked = {"keyed": ramp, "no_map": lambda t: 0.0}.get(name, lambda t: 40.0)
        at = [f for f in (60, 120, 150, 240, 300) if f >= 120 or name == "keyed"]
        angle = {f: [round(asked(f / FPS), 1), round(float(fold[f]), 1)] for f in at}
        wide = {f: [[round(float(v), 3) for v in size(f / FPS, name)], [round(float(v), 3) for v in sizes[f]]]
                for f in [60] + [f for f in at if f != 60]}
        ok = all(abs(a - b) < 6.0 for a, b in angle.values())
        ok = ok and all(np.abs(np.subtract(a, b)).max() < 0.015 for a, b in wide.values())
        record(f"{kind}_{name}", ok and acted, asked_and_found=angle,
               size_asked_and_found=wide, size_at_start=[round(float(v), 3) for v in sizes[0]], **more)


THREE = ("still", "keyed", "no_map")

names = (*THREE, "beside")
scene = app.scene.create()
scene.set_param_anim_times([0.0, DONE])
for name, strip in free_strips(scene, "shrink", "mapped", names).items():
    if name != "beside":
        strip.set_param_anim("shrink-x", [1.0, SIZE[0]]).set_param_anim("shrink-y", [1.0, SIZE[1]])
fixed, session = session_of(scene, "shrink")
session.start(blocking=True)
check(fixed, poses(session), "shrink", names, lambda t, name: np.ones(2) if name == "beside" else shrunk(t))

scene = app.scene.create()
for strip in free_strips(scene, "track", "strip", THREE).values():
    pin = strip.pin()
    for a, b in zip(WAY[:-1], WAY[1:]):
        pin.move_by(resized(strip, b) - resized(strip, a), a, b)
    pin.track_rest_shape()
    # The pin leads one half. It all but lets go of the other, which then has
    # only its rest shape to follow and is free to fold.
    pin.pull(1.0).pull_per_vertex(np.where(V[:, 0] < 0.5 * STEP, 1.0, 1e-6))
fixed, session = session_of(scene, "track")
session.start(blocking=True)
check(fixed, poses(session), "track", THREE, lambda t, name: shrunk(t))

# Released on the way: the rest shape stays at the size it had there.
scene = app.scene.create()
for strip in free_strips(scene, "released", "strip", ("still", "no_map")).values():
    pin = strip.pin()
    for a, b in zip(WAY[:-1], WAY[1:]):
        pin.move_by(resized(strip, b) - resized(strip, a), a, b)
    pin.track_rest_shape().unpin(WAY[1])
fixed, session = session_of(scene, "released")
session.start(blocking=True)
check(fixed, poses(session), "released", ("still", "no_map"), lambda t, name: shrunk(min(t, WAY[1])))

scene = app.scene.create()
for strip in free_strips(scene, "rest_anim", "strip", THREE).values():
    strip.set_rest_vert_anim(WAY, [resized(strip, t) for t in WAY])
fixed, session = session_of(scene, "rest_anim")
session.start(blocking=True)
check(fixed, poses(session), "rest_anim", THREE, lambda t, name: shrunk(t))

scene = app.scene.create()
for strip in free_strips(scene, "ease", "large", THREE, strain_limit=0.05, ease_rest_shape=1.0).values():
    strip.set_rest_vert(V)
fixed, session = session_of(scene, "ease")
session.start(blocking=True)
with open(os.path.join(session.info.path, "output", "rest_easing.json"), encoding="utf-8") as handle:
    report = json.load(handle)
check(fixed, poses(session), "ease", THREE, lambda t, name: np.ones(2),
      acted=report["started"] > 0 and report["waiting"] == 0,
      started=report["started"], waiting=report["waiting"])

scene = app.scene.create()
for name, strip in free_strips(scene, "lines", "strip", (*THREE, "stiff_across"), model="arap", poiss_rat=0.01).items():
    if name == "stiff_across":
        strip.set_stitch_lines(across, which, bend=10.0)
    else:
        strip.set_stitch_lines(across, which, stretch=2.0e4, shorten=0.05)
# With the default of as few Newton steps as pass, a strip under the tension of
# its lines turns late, whatever turns it.
fixed, session = session_of(scene, "lines", min_newton_steps=8)
session.start(blocking=True)
P = poses(session)
check(fixed, P, "lines", THREE, lambda t, name: np.array([0.95, 1.0]))
check(fixed, P, "lines", ("stiff_across",), lambda t, name: np.ones(2))
held = [found for _, found in cases["lines_stiff_across"]["details"]["asked_and_found"].values()]
cases["lines_stiff_across"]["ok"] = 10.0 < min(held) and max(held) < 30.0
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
    return r.report_named_checks(cases, label="rest angle map cases")
