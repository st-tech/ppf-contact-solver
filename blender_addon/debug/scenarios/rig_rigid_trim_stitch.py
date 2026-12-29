# File: scenarios/rig_rigid_trim_stitch.py
# Code: Claude Code
# License: GPL-3.0-or-later
#
# A rigid (PDRD) trim, as a button, tacked to cloth with `Scene.cross_stitch`.
#
# NO BLENDER. The scene is authored through `frontend` directly, in a
# SUBPROCESS, for the reason `rig_rod_fixed_clamp` states.
#
# The trim is a disc 3 mm thick. A rigid body's mass per vertex is set so that
# its INERTIA is the solid's, so the weight a stitch carries is the mass the
# solver gives it, which is not density times volume; `mass` has both.
#
# Subtests:
#   hangs_*
#         four tacks to a held plate: they pull with the trim's weight and each
#         is longer by weight / 4 * length / stiffness.
#   statics_*
#         one tack at the rim, and three of unequal stiffness: the trim turns to
#         the pose of least energy, found here on its own.
#   free_flight, spin
#         no gravity, a loose shell. Tacks conserve linear momentum, and joint
#         spin loses what the step itself loses, dt * w^2 * t.
#   released
#         the plate's pins let go while it carries the trim: it is still until
#         then, and the two fall with their weight from the next step on.
#   shaken_*
#         a hanging shell shaken with a second layer pressed on the trim: every
#         frame is written, the tacks hold, the trim stays rigid to 1e-4 of its
#         size, and no edge of any surface is through a triangle of another,
#         tested here exactly. On Metal a turning body slowly shrinks, with or
#         without tacks (6e-5 to 8e-5 of its size in 70 to 80 frames).
#   held_by_the_body
#         a body moved by its pins carries a loose shell.
#   beside_a_large_moved_sheet
#         a trim swings on a cloth the same with and without a sheet of 202,500
#         given points far away: past 200,000 points the solve multiplies in
#         another way, and it leaves given points out.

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
from scipy import optimize, spatial

sys.path.insert(0, sys.argv[1])

from frontend._debug_runtime_ import install_debug_patches
install_debug_patches()

from frontend import App

G, THICK, RINGS, AROUND = 9.8, 3e-3, 3, 24
app = App.create("rig_rigid_trim_stitch")
cases = {}


def record(name, ok, **details):
    cases[name] = {"ok": bool(ok), "details": details}


def disc(diameter):
    """A closed disc about the origin with axis y, and its volume."""
    P = [[0.0, 0.0]]
    for ring in range(1, RINGS + 1):
        for k in range(AROUND):
            t = 2.0 * np.pi * k / AROUND
            P.append([0.5 * diameter * ring / RINGS * np.cos(t), 0.5 * diameter * ring / RINGS * np.sin(t)])
    P, n = np.array(P), 1 + RINGS * AROUND
    T, side, rim = [], [], n - AROUND
    for k in range(AROUND):
        j = (k + 1) % AROUND
        T.append([0, 1 + k, 1 + j])
        for ring in range(RINGS - 1):
            a, b = 1 + ring * AROUND + k, 1 + ring * AROUND + j
            T += [[a, a + AROUND, b + AROUND], [a, b + AROUND, b]]
        side += [[rim + k, rim + j, rim + j + n], [rim + k, rim + j + n, rim + k + n]]
    T = np.array(T)
    V = np.concatenate([np.column_stack([P[:, 0], np.full(n, y), P[:, 1]]) for y in (THICK / 2, -THICK / 2)])
    F = np.concatenate([T[:, ::-1], T + n, np.array(side)])
    p = V[F]
    volume = np.einsum("ij,ij->", p[:, 0], np.cross(p[:, 1], p[:, 2])) / 6.0
    return V, (F if volume > 0 else F[:, ::-1]), abs(volume)


def sheet(size, step):
    n = round(size / step)
    xs = np.linspace(-size / 2, size / 2, n + 1)
    V, F = np.array([[x, 0.0, z] for x in xs for z in xs]), []
    for i in range(n):
        for j in range(n):
            a, b = i * (n + 1) + j, (i + 1) * (n + 1) + j
            F += [[a, b + 1, b], [a, a + 1, b + 1]] if (i + j) % 2 else [[a, a + 1, b], [b, a + 1, b + 1]]
    return V, np.array(F)


def under(V, F, x, z):
    """The triangle of a sheet at (x, z) and the weights of that point."""
    T = V[F][:, :, [0, 2]]
    e, f, d = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0], np.array([x, z]) - T[:, 0]
    det = e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]
    u, v = (d[:, 0] * f[:, 1] - d[:, 1] * f[:, 0]) / det, (e[:, 0] * d[:, 1] - e[:, 1] * d[:, 0]) / det
    i = int(np.argmax(np.minimum(np.minimum(u, v), 1.0 - u - v)))
    w = np.clip([1.0 - u[i] - v[i], u[i], v[i]], 0.0, 1.0)
    return F[i], w / w.sum()


DISC = {d: disc(d) for d in (0.01, 0.015, 0.03)}
for d, (V, F, _) in DISC.items():
    app.asset.add.tri(f"disc{d}", V, F)
PLATE, CLOTH = sheet(0.06, 0.005), sheet(0.08, 0.005)
app.asset.add.tri("plate", *PLATE)
app.asset.add.tri("cloth", *CLOTH)


def trim(scene, name, diameter, mass, at):
    body = scene.add(f"disc{diameter}", name).at(*at).as_pdrd()
    body.param.set("density", mass / DISC[diameter][2]).set("contact-gap", 4e-4).set("friction", 0.35)
    return body


def cloth(scene, name, at, mesh="cloth"):
    shell = scene.add(mesh, name).at(*at)
    shell.param.set("density", 0.15).set("young-mod", 5500.0).set("bend", 4.3)
    shell.param.set("contact-gap", 4e-4).set("friction", 0.35)
    return shell


def tack(scene, body, shell, mesh, diameter, at, stiffness, length):
    """Tacks from vertices `at` of the trim to the shell beside them."""
    V = DISC[diameter][0]
    ends = [under(*mesh, V[v, 0], V[v, 2]) for v in at]
    for (tri, w), v, k in zip(ends, at, np.broadcast_to(stiffness, len(at))):
        scene.cross_stitch(body, shell, [[v, v, v, *tri]], [[1, 0, 0, *w]], stiffness=float(k), rest_length=length)
    return ends


def solve(scene, name, dt, frames, fps=60.0, **params):
    fixed = scene.build(quiet=True)
    session = app.session.create(fixed, name)
    session.param.set("dt", dt).set("fps", fps).set("frames", frames)
    for key, value in params.items():
        session.param.set(key.replace("_", "-"), value)
    session = session.build()
    session.start(blocking=True)
    X = []
    for f in range(frames + 1):
        path = os.path.join(session.info.path, "output", f"vert_{f}.bin")
        if not os.path.isfile(path):
            break
        X.append(np.fromfile(path, dtype=np.float32).reshape(-1, 3).astype(float))
    where = {n: np.asarray(m, dtype=int) for n, m in fixed._map_by_name.items()}
    rows = np.asarray(fixed._pdrd_body_rows, dtype=float).reshape(-1, 24)
    return np.array(X), where, [row[1] * row[15] for row in rows]


def turned(V, X):
    """The rotation that takes V to X, and how far X is from rigid."""
    a, b = V - V.mean(axis=0), X - X.mean(axis=0)
    U, _, Wt = np.linalg.svd(b.T @ a)
    R = U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Wt))]) @ Wt
    return R, float(np.abs(a @ R.T - b).max())


# ----- hanging from a held plate, with contact
RIM = 1 + (RINGS - 1) * AROUND
LENGTH = 2e-3
SIZES = ((0.01, 0.001), (0.01, 0.005), (0.03, 0.001), (0.03, 0.005))
scene = app.scene.create()
at = [RIM, RIM + 6, RIM + 12, RIM + 18]
for i, (d, m) in enumerate(SIZES):
    cloth(scene, f"plate{i}", (0.1 * i, 0.0, 0.0), "plate").pin()
    trim(scene, f"trim{i}", d, m, (0.1 * i, -LENGTH - THICK / 2, 0.0))
    tack(scene, f"trim{i}", f"plate{i}", PLATE, d, at, 0.2, LENGTH)
X, where, felt = solve(scene, "hang", 5e-3, 120)
for i, (d, m) in enumerate(SIZES):
    weight, long = felt[i] * G, -X[-1][where[f"trim{i}"]][at, 1]
    asked = weight / 4 * LENGTH / 0.2
    pull = float((0.2 * (long / LENGTH - 1.0)).sum())
    record(f"hangs_{d * 1e3:g}mm_{m * 1e3:g}g", abs(pull / weight - 1.0) < 1e-3 and np.abs(long - LENGTH - asked).max() < 1e-3 * asked + 1e-8,
           pull_over_weight=pull / weight, longer_mm=[(v - LENGTH) * 1e3 for v in long], asked_mm=asked * 1e3,
           mass={"given": m, "felt": felt[i]})

# ----- the pose statics predicts. No contact: the trim swings where it will.
SETS = {"one": ([RIM], [0.2]), "three": ([RIM, RIM + 8, 1 + 3], [0.2, 0.1, 0.4])}
D = 0.03
scene = app.scene.create()
for i, (at, k) in enumerate(SETS.values()):
    cloth(scene, f"plate{i}", (0.1 * i, 0.0, 0.0), "plate").pin()
    trim(scene, f"trim{i}", D, 0.005, (0.1 * i, -LENGTH - THICK / 2, 0.0))
    tack(scene, f"trim{i}", f"plate{i}", PLATE, D, at, k, LENGTH)
X, where, felt = solve(scene, "statics", 5e-3, 600, disable_contact=True)
V = DISC[D][0]
for i, (name, (at, k)) in enumerate(SETS.items()):
    P, k = X[-1][where[f"trim{i}"]], np.array(k)
    held = V[at] * (1.0, 0.0, 1.0) + (0.1 * i, 0.0, 0.0)
    weight = felt[i] * G

    def pose(q):
        return spatial.transform.Rotation.from_rotvec(q[3:]).apply(V) + (0.1 * i, 0.0, 0.0) + 1e-2 * q[:3]

    def energy(q):
        Y = pose(q)
        l = np.linalg.norm(held - Y[at], axis=1) / LENGTH
        return (0.5 * LENGTH * (k * (l - 1.0) ** 2).sum() + weight * Y[:, 1].mean()) / (weight * LENGTH)

    # From a pose tipped the way the tacks leave it, not from the solver's.
    away = held.mean(axis=0) - (0.1 * i, 0.0, 0.0)
    tip = np.cross([0.0, 1.0, 0.0], away) / np.linalg.norm(away)
    best = min((optimize.minimize(energy, np.r_[0.0, -0.5, 0.0, s * a * tip], method="BFGS", options={"gtol": 1e-8})
                for s in (-1, 1) for a in (0.3, 1.0)), key=lambda b: b.fun)
    Y = pose(best.x)
    R, _ = turned(V, P)
    off = float(np.abs(P - P.mean(axis=0) - (Y - Y.mean(axis=0))).max())
    # Spin about the line of a single tack is free, so the height is compared.
    drop = abs(float(P[:, 1].mean() - Y[:, 1].mean()))
    tilt = [float(np.degrees(np.arccos(turned(V, Q)[0][1, 1]))) for Q in (P, Y)]
    record(f"statics_{name}", abs(tilt[0] - tilt[1]) < 1.0 and drop < 2e-4 and (name == "one" or off < 3e-4) and tilt[1] > 5.0,
           tilt_found_and_asked=tilt, height_off_mm=drop * 1e3, shape_off_mm=off * 1e3,
           last_move_mm=float(np.abs(X[-1] - X[-2]).max() * 1e3))

# ----- momentum, one frame per step
D, DT, STEPS, SPIN = 0.015, 1e-3, 300, 10.0
V, _, _ = DISC[D]
at = [RIM, RIM + 6, RIM + 12, RIM + 18]
FREE = {"gravity": [0.0, 0.0, 0.0], "disable_contact": True, "air_density": 0.0, "isotropic_air_friction": 0.0}


def motion(X, where, felt):
    M = np.zeros(X.shape[1])
    M[where["trim"]] = felt[0] / len(where["trim"])
    corner = PLATE[0][PLATE[1]]
    area = 0.5 * np.linalg.norm(np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]), axis=1)
    np.add.at(M, where["shell"][PLATE[1].ravel()], np.repeat(area * 0.15 / 3.0, 3))
    U, H = np.diff(X, axis=0) / DT, X[1:]
    P = np.einsum("v,fvk->fk", M, U)
    c = np.einsum("v,fvk->fk", M, H) / M.sum()
    return P, np.einsum("v,fvk->fk", M, np.cross(H - c[:, None], U - (P / M.sum())[:, None]))


for name in ("free_flight", "spin"):
    scene = app.scene.create()
    body = trim(scene, "trim", D, 0.003, (0.0, -LENGTH - THICK / 2, 0.0))
    shell = cloth(scene, "shell", (0.0, 0.0, 0.0), "plate")
    tack(scene, "trim", "shell", PLATE, D, at, 0.2, LENGTH)
    if name == "free_flight":
        body.velocity(0.3, 0.0, 0.1)
    else:
        body.angular_velocity(0.0, SPIN, 0.0)
        shell.angular_velocity(0.0, SPIN, 0.0)
    X, where, felt = solve(scene, name, DT, STEPS, 1.0 / DT, **FREE)
    P, L = motion(X, where, felt)
    size, turn = np.linalg.norm(P, axis=1), np.linalg.norm(L, axis=1)
    if name == "free_flight":
        given = felt[0] * np.array([0.3, 0.0, 0.1])
        off = float(np.abs(P - given).max() / np.linalg.norm(given))
        record(name, off < 2e-3, momentum_off=off, turn_first_and_last=[turn[0], turn[-1]])
    else:
        lost, asked = 1.0 - turn[-1] / turn[0], DT * SPIN ** 2 * STEPS * DT
        aside = float(np.linalg.norm(np.cross(L[-1], L[0])) / turn[0] ** 2)
        record(name, abs(lost - asked) < 0.15 * asked and aside < 1e-3, lost=lost, lost_by_the_step=asked, off_axis=aside)


# ----- the pins let go in the middle of the run
scene, HELD = app.scene.create(), 100
trim(scene, "trim", D, 0.003, (0.0, -LENGTH - THICK / 2, 0.0))
cloth(scene, "shell", (0.0, 0.0, 0.0), "plate").pin().unpin(HELD * DT)
tack(scene, "trim", "shell", PLATE, D, at, 0.2, LENGTH)
X, where, felt = solve(scene, "released", DT, STEPS, 1.0 / DT, **{**FREE, "gravity": [0.0, -G, 0.0]})
P, _ = motion(X, where, felt)
still = float(np.abs(X[:HELD, where["shell"]] - X[0][where["shell"]]).max())
gain, weight = np.diff(P[HELD + 2:], axis=0) / DT, (felt[0] + 0.15 * 0.06 ** 2) * G
off = float(np.abs(gain.mean(axis=0) + (0.0, weight, 0.0)).max() / weight)
record("released", len(X) == STEPS + 1 and still == 0.0 and off < 2e-3, plate_moved_while_held=still, weight_off=off)


# ----- shaken, with a second layer
def edges(F):
    return np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)


def through(P, E, Q, F, own=False):
    """How many edges E of P pass through triangles F of Q."""
    a, b, t = P[E[:, 0]], P[E[:, 1]], Q[F]
    c = t.mean(axis=1)
    reach = np.linalg.norm(t - c[:, None], axis=2).max() + 0.5 * np.linalg.norm(b - a, axis=1).max()
    near = spatial.cKDTree(0.5 * (a + b)).query_ball_tree(spatial.cKDTree(c), reach)
    i = np.repeat(np.arange(len(E)), [len(n) for n in near])
    if not len(i):
        return 0
    j = np.concatenate([n for n in near if n]).astype(int)
    if own:
        apart = ~(E[i][:, :, None] == F[j][:, None, :]).any(axis=(1, 2))
        i, j = i[apart], j[apart]
    d, o, e, f = b[i] - a[i], a[i] - t[j, 0], t[j, 1] - t[j, 0], t[j, 2] - t[j, 0]
    h, q = np.cross(d, f), np.cross(o, e)
    det = np.einsum("ij,ij->i", e, h)
    ok = np.abs(det) > 1e-30
    s = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    u, v, w = s * np.einsum("ij,ij->i", o, h), s * np.einsum("ij,ij->i", d, q), s * np.einsum("ij,ij->i", f, q)
    return int((ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (w >= 0) & (w <= 1)).sum())


GAP = 1e-3
SHAKEN = [(0.01, 0.001, 2), (0.01, 0.005, 8), (0.03, 0.005, 4)]
top = np.flatnonzero(CLOTH[0][:, 2] > 0.04 - 1e-9).tolist()
scene, y, ends = app.scene.create(), -GAP - THICK / 2, []
for i, (d, m, count) in enumerate(SHAKEN):
    for name, height in ((f"front{i}", 0.0), (f"back{i}", 2 * y - 2e-3)):
        shell = cloth(scene, name, (0.2 * i, height, 0.0))
        shell.param.set("strain-limit", 0.05)
        pin = shell.pin(top)
        if name.startswith("back"):
            pin.move_by([0.0, 2.5e-3, 0.0], 0.0, 0.3, "smooth")
        for q, way in enumerate((1, -2, 2, -2, 2, -1)):
            pin.move_by([0.012 * way, 0.02 * way, 0.0], 0.4 + 0.12 * q, 0.52 + 0.12 * q, "smooth")
    trim(scene, f"trim{i}", d, m, (0.2 * i, y, 0.0))
    at = [1 + AROUND + AROUND * j // count for j in range(count)]
    ends.append((at, tack(scene, f"trim{i}", f"front{i}", CLOTH, d, at, 1.0, GAP)))
FRAMES = 72
X, where, _ = solve(scene, "shaken", 4e-3, FRAMES, gravity=[0.0, 0.0, -G])
S, SE = CLOTH[1], edges(CLOTH[1])
for i, (d, m, count) in enumerate(SHAKEN):
    V, F, _ = DISC[d]
    E, hits, longest, bent = edges(F), 0, 0.0, 0.0
    for x in X:
        front, back, body = (x[where[f"{n}{i}"]] for n in ("front", "back", "trim"))
        hits += through(front, SE, front, S, True) + through(front, SE, back, S) + through(back, SE, front, S)
        for shell in (front, back):
            hits += through(shell, SE, body, F) + through(body, E, shell, S)
        at, points = ends[i]
        longest = max(longest, *(float(np.linalg.norm(body[v] - w @ front[tri])) for v, (tri, w) in zip(at, points)))
        bent = max(bent, turned(V, body)[1])
    record(f"shaken_{d * 1e3:g}mm_{m * 1e3:g}g_{count}_tacks",
           len(X) == FRAMES + 1 and hits == 0 and longest < 1.5 * GAP and bent < 1e-4 * d,
           frames=len(X) - 1, through=hits, longest_tack_mm=longest * 1e3, not_rigid=bent)

# ----- a body moved by its pins
scene = app.scene.create()
body = trim(scene, "trim", 0.03, 0.005, (0.0, GAP + THICK / 2, 0.0))
body.pin().move_by([0.03, 0.0, 0.0], 0.1, 0.8, "smooth")
cloth(scene, "shell", (0.0, 0.0, 0.0), "plate")
low = 1 + RINGS * AROUND
V = DISC[0.03][0]
at = [low + RIM, low + RIM + 6, low + RIM + 12, low + RIM + 18]
points = tack(scene, "trim", "shell", PLATE, 0.03, at, 1.0, GAP)
X, where, _ = solve(scene, "held", 2e-3, 90)
moved = (X[-1][where["trim"]] - X[0][where["trim"]]).mean(axis=0)
long = [float(np.linalg.norm(X[-1][where["trim"]][v] - w @ X[-1][where["shell"]][tri])) for v, (tri, w) in zip(at, points)]
record("held_by_the_body", np.abs(moved - (0.03, 0.0, 0.0)).max() < 1e-5 and max(long) < 1.05 * GAP and min(long) > 0.9 * GAP,
       moved_mm=[float(v * 1e3) for v in moved], tacks_mm=[v * 1e3 for v in long])

# ----- the product of large scenes
LARGE = 449
app.asset.add.tri("large", *sheet(LARGE * 0.005, 0.005))
runs = {}
for name in ("alone", "beside"):
    scene = app.scene.create()
    shell = cloth(scene, "shell", (0.0, 0.0, 0.0))
    shell.pin(np.where(CLOTH[0][:, 0] < -0.039)[0].tolist())
    trim(scene, "trim", 0.015, 0.003, (0.0, -GAP - THICK / 2, 0.0))
    tack(scene, "trim", "shell", CLOTH, 0.015, at := [RIM, RIM + 6, RIM + 12, RIM + 18], 1.0, GAP)
    if name == "beside":
        cloth(scene, "large", (0.0, 3.0, 0.0), "large").pin().move_by([0.0, 0.1, 0.0], 0.0, 1.0)
    X, where, _ = solve(scene, name, 4e-3, 8)
    runs[name] = {n: X[:, where[n]] for n in ("shell", "trim")}
    if name == "beside":
        given = X[:, where["large"]]
        lifted = given[-1] - given[0]
off = max(float(np.abs(runs["alone"][n] - runs["beside"][n]).max()) for n in ("shell", "trim"))
fell = float(np.abs(runs["alone"]["trim"][-1] - runs["alone"]["trim"][0]).max())
record("beside_a_large_moved_sheet",
       given.shape[1] > 200_000 and fell > 0.01 and off < 1e-3 * fell
       and np.abs(lifted - lifted[0]).max() < 1e-5 and abs(lifted[0][1] - 0.1 * 8 / 60) < 5e-3,
       points=given.shape[1], fell_mm=fell * 1e3, off_mm=off * 1e3, lifted_mm=[float(v * 1e3) for v in lifted[0]])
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
    return r.report_named_checks(cases, label="rigid trim stitch cases")
