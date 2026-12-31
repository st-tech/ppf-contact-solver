# File: scenarios/rig_bend_friction.py
# Code: Claude Code
# License: GPL-3.0-or-later
#
# The internal friction of a shell's bending (`bend-friction`,
# `bend-friction-range`).
#
# NO BLENDER. The scene is authored through `frontend` directly, in a
# SUBPROCESS, for the reason `rig_rod_fixed_clamp` states.
#
# THE MOMENT IS MEASURED, not read back: strips clamped at one end are bent by
# their own weight, whose moment at the clamp follows from the pose. In units of
# the bending stiffness it is a curvature, as `bend-friction` is.
#
# Subtests:
#   loop_<how>_<mesh>
#         gravity goes round a closed loop. The moment over the curvature is the
#         loop of a KES-B test: half its width is `bend-friction` and its slope
#         the bending stiffness, at two mesh sizes, half the speed and half the
#         step. Without friction the loop is closed. With the load gone the
#         strip keeps no more curvature than `bend-friction`.
#   same_everywhere
#         those widths agree with each other.
#   crease_<mesh>
#         a strip folded sharply along one line and let go keeps no more
#         curvature than that either.
#   hanging
#         a hanging strip comes to rest, and no lower than without friction.
#   holds_<beside>
#         a strip asked to fold by 40 degrees that the friction outweighs: the
#         two springs share the angle, so it stops at 40 / 11. Beside each of
#         what gives a hinge its rest angle or its stiffness, on a seam hinge,
#         and until a key takes the friction away.
#   slides_<beside>
#         the same strips with little friction stop within it of 40 degrees.
#   same_when_resumed
#         a resumed run goes on as the whole run did: exactly, where a second
#         whole run repeats the first. Where it does not (CUDA), they are
#         compared for the first two seconds, to 1% of what the strips still
#         move after the resume point: two runs differ by up to 0.2% of it.
#         Later the panel that hangs on the seam's soft stitches swings either
#         of two ways by rounding alone, 4% apart.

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

BEND = 4.3
# The bending stiffness over the areal density, m^4/s^2.
RIGIDITY = 1.28e-5 * BEND
app = App.create("rig_bend_friction")
cases = {}


def record(name, ok, **details):
    cases[name] = {"ok": bool(ok), "details": details}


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


# ----- the loop
KEPT, PULL, WIDTH = 40.0, 20.0, 0.02
MESHES = {"10mm": 0.01, "5mm": 0.005}
for label, h in MESHES.items():
    app.asset.add.tri(label, *grid(round(0.03 / h) + 2, round(WIDTH / h) + 1, h))
halves = {}
for how, period, dt in (("plain", 4.0, 5e-3), ("slow", 8.0, 5e-3), ("fine", 4.0, 2.5e-3)):
    scene, made = app.scene.create(), []
    for label, h in MESHES.items():
        for kept in (0.0, KEPT):
            name, rows = f"{label}_{kept:g}", round(WIDTH / h) + 1
            strip = scene.add(label, name).at(0.0, 0.05 * len(made), 0.0)
            strip.param.set("bend", BEND).set("bend-friction", kept)
            strip.pin(list(range(2 * rows)))
            made.append((name, label, kept, h, rows))
    fps, frames = 160.0 / period, 240 + round(160.0 / period)
    fixed, session = session_of(scene, f"loop_{how}", dt=dt, fps=fps, frames=frames,
                                gravity=[0.0, 0.0, 0.0], disable_contact=True)
    keys = [(0.0, 0.0)] + [(a * period, g) for a, g in ((0.25, -PULL), (0.75, PULL), (1.25, -PULL), (1.5, 0.0))]
    for t, g in keys[1:]:
        session.param.dyn("gravity").time(t).change([0.0, 0.0, g])
    session = session.build()
    session.start(blocking=True)
    P = poses(session, frames)
    pull = np.interp(np.arange(frames + 1) / fps, *zip(*keys))
    for name, label, kept, h, rows in made:
        C = columns(P, fixed, name, rows)
        bent = turns(C) / h
        # At the clamp, the weight of each column beyond it times its arm.
        weight = np.full(C.shape[1] - 2, h)
        weight[-1] = 0.5 * h
        moment = pull / RIGIDITY * (weight * (C[:, 2:, 0] - C[:, 1:2, 0])).sum(axis=1)
        k = bent[:, 0]
        up, down = slice(40, 121), slice(120, 201)
        half = 0.5 * abs(np.interp(0.0, k[up], moment[up]) - np.interp(0.0, k[down][::-1], moment[down][::-1]))
        # Where the friction has slid all the way: past the turn, on the way up.
        run = (np.arange(len(k)) > 40) & (np.arange(len(k)) <= 118) & (np.abs(k) < 60.0) & (k > -60.0)
        slope = float(np.polyfit(k[run], moment[run], 1)[0])
        left = float(np.abs(bent[-1]).max())
        details = dict(half_width=float(half), slope=slope, left=left,
                       reached=[float(k.min()), float(k.max())])
        if kept:
            halves[f"{how}_{label}"] = float(half)
            ok = abs(half - KEPT) < 0.1 * KEPT and abs(slope - 1.0) < 0.12
            record(f"loop_{how}_{label}", ok and 0.3 * KEPT < left < 1.05 * KEPT, **details)
        else:
            record(f"loop_{how}_{label}_without", half < 3.0 and abs(slope - 1.0) < 0.12, **details)
record("same_everywhere", max(halves.values()) - min(halves.values()) < 0.1 * KEPT, half_width=halves)

# ----- a sharp crease, and a strip that hangs
scene = app.scene.create()
FOLD, KEYS, LET_GO = np.radians(150.0), 40, 1.2
for k, (label, h) in enumerate(MESHES.items()):
    rows, middle = round(WIDTH / h) + 1, round(0.03 / h)
    V, F = grid(2 * middle + 1, rows, h)
    V[:, 0] -= middle * h
    app.asset.add.tri(f"long_{label}", V, F)
    strip = scene.add(f"long_{label}", label).at(0.0, 0.05 * k, 0.0)
    strip.param.set("bend", BEND).set("bending-damping", 0.01).set("bend-friction", KEPT)
    strip.pin(np.flatnonzero(V[:, 0] < 0.5 * h).tolist())
    free = np.flatnonzero(V[:, 0] > 0.5 * h)
    pin = strip.pin(free.tolist())
    for q in range(KEYS):
        a, X = FOLD * (q + 1) / KEYS, V[free].copy()
        X[:, 0], X[:, 2] = V[free, 0] * np.cos(a), V[free, 0] * np.sin(a)
        pin.move_to(X, q / KEYS, (q + 1) / KEYS)
    pin.unpin(LET_GO)
FPS, FRAMES = 20, 80
fixed, session = session_of(scene, "crease", dt=5e-3, fps=FPS, frames=FRAMES,
                            gravity=[0.0, 0.0, 0.0], disable_contact=True)
session = session.build()
session.start(blocking=True)
P = poses(session, FRAMES)
for label, h in MESHES.items():
    bent = turns(columns(P, fixed, label, round(WIDTH / h) + 1)) / h
    held, left = float(np.abs(bent[22]).max()), float(np.abs(bent[-1]).max())
    record(f"crease_{label}", held > 0.95 * FOLD / h and 0.05 * KEPT < left < 1.05 * KEPT, held=held, left=left)

scene = app.scene.create()
app.asset.add.tri("hanging", *grid(12, 4, 0.005))
for k, kept in enumerate((0.0, KEPT)):
    strip = scene.add("hanging", f"{kept:g}").at(0.0, 0.05 * k, 0.0)
    strip.param.set("bend", BEND).set("bend-friction", kept)
    strip.pin(list(range(8)))
FPS, FRAMES = 4, 48
fixed, session = session_of(scene, "hanging", dt=5e-3, fps=FPS, frames=FRAMES,
                            gravity=[0.0, 0.0, -9.8], disable_contact=True)
session = session.build()
session.start(blocking=True)
P = poses(session, FRAMES)
droop = {}
for kept in (0.0, KEPT):
    C = columns(P, fixed, f"{kept:g}", 4)
    d = C[:, -1] - C[:, 1]
    droop[kept] = np.degrees(np.arctan2(-d[:, 2], d[:, 0]))
drift = float(np.ptp(droop[KEPT][-16:]))
record("hanging", drift < 0.05 and 20.0 < droop[KEPT][-1] < droop[0.0][-1],
       drift_in_last_4_s=drift, droop={k: float(v[-1]) for k, v in droop.items()})

# ----- beside the rest of the bending: a strip held up to its middle row
STEP, ACROSS, FPS, FRAMES, ASKED = 0.02, 0.1, 30, 150, 40.0
middle, rows = 4, round(ACROSS / STEP) + 1
V, F = grid(2 * middle + 1, rows, STEP)
line = [[middle * rows + j, middle * rows + j + 1] for j in range(rows - 1)]
along = [[i * rows + j, (i + 1) * rows + j] for j in range(rows) for i in range(2 * middle)]
row_of = np.repeat(np.arange(rows), 2 * middle)
FREE = np.arange((middle + 1) * rows, len(V))
app.asset.add.tri("strip", V, F)
app.asset.add.tri("large", V * (1.1, 1.0, 1.0), F)
app.asset.add.tri("half", V[: (middle + 1) * rows], F[F.max(axis=1) < (middle + 1) * rows])
NAMES = ("fold_line", "angle_map", "keyed_angle_map", "reference", "animated_reference", "warp_and_weft",
         "bend_plasticity", "stitch_lines", "ease_in", "released_pin", "until_a_key", "seam")


def folded(flat):
    out, t = flat.copy(), np.radians(ASKED)
    arm = flat[FREE, 0] - flat[middle * rows, 0]
    out[FREE, 0] = flat[middle * rows, 0] + arm * np.cos(t)
    out[FREE, 2] = arm * np.sin(t)
    return out


def beside(kept, spread):
    scene = app.scene.create()
    scene.set_param_anim_times([0.0, 2.0, 2.1])

    def material(strip):
        strip.param.set("bend", 50.0).set("bending-damping", 0.05)
        strip.param.set("bend-friction", kept).set("bend-friction-range", spread)
        return strip

    for k, name in enumerate(NAMES):
        y = 2.0 * ACROSS * k
        if name == "seam":
            material(scene.add("half", "sewn_to").at(0.0, y, 0.0)).pin()
            material(scene.add("half", name).at(middle * STEP + 1e-3, y, 0.0))
            last = middle * rows
            scene.cross_stitch(
                "sewn_to", name, [[last + j] * 3 + [j] * 3 for j in range(rows)],
                [[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]] * rows, stiffness=1.0, bend=True, bend_angle=ASKED,
            )
            continue
        strip = material(scene.add("large" if name == "ease_in" else "strip", name).at(0.0, y, 0.0))
        strip.pin(list(range((middle + 1) * rows)))
        flat = strip.vertex(True)
        if name == "angle_map":
            strip.set_rest_angle_map(line, ASKED)
        elif name == "keyed_angle_map":
            strip.set_rest_angle_map(line, np.array([[0.0], [ASKED]]).repeat(len(line), axis=1), [0.0, 1.0])
        elif name == "reference":
            strip.set_bend_rest_vert(folded(flat))
        elif name == "animated_reference":
            strip.set_bend_rest_vert_anim([0.0, 1.0], [flat, folded(flat)])
        else:
            strip.set_fold_lines(line, ASKED)
        if name == "warp_and_weft":
            strip.set_uv([V[f][:, :2].astype(np.float32) for f in F])
            strip.param.set("bend-warp", 50.0).set("bend-weft", 20.0)
        elif name == "bend_plasticity":
            strip.param.set("bend-plasticity", 1.0).set("bend-plasticity-threshold", 3.0)
        elif name == "stitch_lines":
            strip.param.set("model", "arap")
            strip.set_stitch_lines(along, row_of, stretch=1.0e3)
        elif name == "ease_in":
            strip.set_rest_vert(V)
            strip.param.set("strain-limit", 0.05).set("ease-rest-shape", 1.0)
        elif name == "released_pin":
            strip.pin(FREE.tolist()).unpin(0.5)
        elif name == "until_a_key":
            strip.set_param_anim("bend-friction", [kept, kept, 0.0])
    return scene


def angles(P, fixed):
    # What each strip turns by at its fold.
    out = {}
    for name in NAMES:
        C = columns(P, fixed, name, rows)
        first = 0 if name == "seam" else middle
        way = C[:, first + 1] - C[:, first]
        out[name] = np.degrees(np.arctan2(way[:, 2], way[:, 0]))
    return out


RUN = dict(dt=5e-3, fps=FPS, frames=FRAMES, gravity=[0.0, 0.0, 0.0], disable_contact=True)
fixed, session = session_of(beside(100.0, 10.0), "holds", **RUN)
session = session.build()
session.start(blocking=True)
for name, angle in angles(poses(session, FRAMES), fixed).items():
    end, before = float(angle[-1]), float(angle[58])
    if name == "until_a_key":
        record(f"holds_{name}", abs(before - ASKED / 11.0) < 1.0 and abs(end - ASKED) < 3.0, held=before, end=end)
    else:
        record(f"holds_{name}", abs(end - ASKED / 11.0) < 1.0, asked=ASKED / 11.0, end=end)

SLIP = 10.0
AUTO_SAVE = 10
RESUME_AT = AUTO_SAVE - 1  # its first state, with the strips still on their way
saved = dict(RUN, auto_save=AUTO_SAVE, keep_states=100)
fixed, session = session_of(beside(SLIP, 2.0), "slides", **saved)
_, second = session_of(beside(SLIP, 2.0), "control", **saved)
session, second = session.build(), second.build()
session.start(blocking=True)
second.start(blocking=True)
whole, control = poses(session, FRAMES), poses(second, FRAMES)
allowed = float(np.degrees(SLIP * STEP)) + 1.0
for name, angle in angles(whole, fixed).items():
    end = float(angle[-1])
    record(f"slides_{name}", abs(end - ASKED) < (3.0 if name == "until_a_key" else allowed), end=end, allowed=allowed)
second.resume(frame=RESUME_AT, blocking=True)
again = poses(second, FRAMES)
noise = float(np.abs(control - whole).max())
compared = slice(0, 61) if noise else slice(None)
apart = float(np.abs(again - whole)[compared].max())
moved = float(np.abs(whole[-1] - whole[RESUME_AT]).max())
bound = 0.01 * moved if noise else 0.0
record("same_when_resumed", apart <= bound and moved > 1e-3,
       apart=apart, two_whole_runs_apart=noise, moved=moved)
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
    return r.report_named_checks(cases, label="bending friction cases")
