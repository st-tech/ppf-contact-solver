# File: scenarios/rig_woven_shell.py
# Code: Claude Code
# License: GPL-3.0-or-later
#
# The woven scales of a shell: `warp-scale`, `weft-scale` and `shear-scale`,
# factors on the stretch along UV X, along UV Y and on the shear between them,
# and its `shear-limit`, the most the angle between the two may close.
#
# NO BLENDER. The scene is authored through `frontend` directly, in a
# SUBPROCESS, for the reason `rig_rod_fixed_clamp` states.
#
# Strips hang by their top row under their own weight, cut along the warp, the
# weft or the bias by turning the UV map, and the length of the part away from
# the clamp is compared with the length the energy asks for. The membrane is,
# per unit mass, with `fu` and `fv` the stretched warp and weft,
#
#   mu/2 (warp (|fu| - 1)^2 + weft (|fv| - 1)^2) + lambda/2 shear (fu . fv)^2
#
# and a section carries the weight per unit width below it. The density is in
# both, so it cancels.
#
# Subtests:
#   warp, weft
#         stretch by weight / mu, the same along either.
#   warp_soft, weft_soft, warp_soft_across, weft_soft_across
#         a scale changes the stretch along its own direction by its inverse and
#         none across it.
#   both, both_swapped
#         two different scales trade places when the UV axes do.
#   shear_soft_along_warp
#         the shear scale is not felt along the warp.
#   bias, bias_soft
#         a bias strip stretches and narrows as the energy asks, and several
#         times more with a small shear scale.
#   map
#         a strip soft in its lower half stretches in each half as asked.
#   keyed_warp, keyed_shear
#         the length follows a keyed scale, between its keys and past the last.
#   drape
#         the rim of a disc that overhangs a round support stays out farthest
#         on the warp and the weft of the plain material, on the bias of one
#         soft in shear, and nowhere at the shear scale that makes it isotropic.
#   limits_not_felt
#         with a shear limit, warp and bias strips well inside their limits
#         stretch as strips without any.
#   strain_limit_alone
#         the strain limit without the shear limit holds a bias strip stiff.
#   limits_reached
#         a bias strip too weak for its weight stops inside both limits: no face
#         past 5 percent along warp or weft or past 30 degrees between them.
#   mirrored, mirrored_shrink
#         a strip with its UV map mirrored hangs as the one with the map as it is.
#   eased
#         a bias strip that starts past its strain or shear limit over a smaller
#         rest shape arrives on that shape and hangs as one that started there.
#   sphere
#         a sheet that falls over a ball reaches where both limits act, stays
#         inside them and stays outside the ball.
#   ones_change_nothing
#         scales of 1, set, mapped or keyed, give the output of a scene that has
#         none: bit for bit where two runs of that scene agree so.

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
from frontend._scene_ import _woven_strain

WIDTH, LENGTH, STEP = 0.06, 0.4, 0.01
ROWS, COLS = round(LENGTH / STEP) + 1, round(WIDTH / STEP) + 1
FPS, GRAVITY = 60, 9.8
# The default shell.
YOUNG, POISSON = 1000.0, 0.35
MU = YOUNG / (2.0 * (1.0 + POISSON))
LAMBDA = YOUNG * POISSON / ((1.0 + POISSON) * (1.0 - 2.0 * POISSON))

app = App.create("rig_woven_shell")
cases = {}


def grid(rows, cols, step):
    """A sheet that hangs down -y from its first row, and its triangles."""
    V = np.array([[j * step, -i * step, 0.0] for i in range(rows) for j in range(cols)])
    F = []
    for i in range(rows - 1):
        for j in range(cols - 1):
            a, b = i * cols + j, (i + 1) * cols + j
            F += [[a, b, b + 1], [a, b + 1, a + 1]]
    return V, np.array(F, dtype=np.uint32)


def uv_map(V, F, angle, side=1.0):
    """UV triangles whose X, the warp, runs `angle` degrees from the hang.
    `side` -1 mirrors the map, which turns the weft around."""
    t = np.radians(angle)
    warp, weft = np.array([np.sin(t), -np.cos(t)]), np.array([np.cos(t), np.sin(t)])
    uv = np.column_stack([V[:, :2] @ warp, side * V[:, :2] @ weft]).astype(np.float32)
    return [uv[f] for f in F]


def session_of(scene, name, frames, **params):
    fixed = scene.build(quiet=True)
    session = app.session.create(fixed, name)
    session.param.set("dt", 5e-3).set("fps", FPS).set("frames", frames)
    for key, value in params.items():
        session.param.set(key.replace("_", "-"), value)
    return fixed, session.build()


def poses(session, frames):
    return np.array([
        np.fromfile(
            os.path.join(session.info.path, "output", f"vert_{f}.bin"), dtype=np.float32
        ).reshape(-1, 3)
        for f in range(frames + 1)
    ]).astype(float)


def record(name, ok, **details):
    cases[name] = {"ok": bool(ok), "details": details}


def section(tension, bias, warp, weft, shear):
    """Stretch along the pull and across it of a free strip under `tension`,
    the force per unit width over the density."""
    if not bias:
        # The pulled threads alone carry it: mu warp (s - 1) = T.
        return 1.0 + tension / (MU * warp), 1.0
    # Both threads are |f| = sqrt((s^2 + c^2) / 2) long and make a shear of
    # w = (s^2 - c^2) / 2. No force across the strip makes the pull of a thread
    # over its length equal the shear stress, both q, and then T = 2 q s.
    s = 1.0
    for _ in range(100):
        q = tension / (2.0 * s)
        w, length = q / (LAMBDA * shear), 1.0 / (1.0 - q / (MU * warp))
        s = np.sqrt(length**2 + w)
    return s, np.sqrt(length**2 - w)


def asked(rows, bias, *scales):
    """Length gained between two rows, over the length at rest, and the mean
    width. The rows of triangles between carry the lumped weight below them."""
    first, last = rows
    found = [section(GRAVITY * STEP * (ROWS - 1 - k - 0.5), bias, *scales) for k in range(first, last)]
    s, c = np.mean(found, axis=0)
    return s - 1.0, c


def measured(X, rows):
    first, last = rows
    middle = X[:, COLS // 2::COLS]
    length = np.linalg.norm(middle[:, last] - middle[:, first], axis=1) / ((last - first) * STEP)
    width = np.linalg.norm(X[:, COLS - 1::COLS] - X[:, ::COLS], axis=2)[:, first:last + 1].mean(axis=1) / WIDTH
    return length - 1.0, width


V, F = grid(ROWS, COLS, STEP)
app.asset.add.tri("strip", V, F)
# Along the threads the clamp is not felt at all. A bias strip is held at its
# full width by it, which dies out over about two widths.
CLEAR = {False: 0, True: round(2.0 * WIDTH / STEP)}
SOFT = 0.05
#            degrees of the warp from the hang, warp, weft and shear scale
STRIPS = {
    "warp": (0, 1.0, 1.0, 1.0),
    "weft": (90, 1.0, 1.0, 1.0),
    "bias": (45, 1.0, 1.0, 1.0),
    "bias_soft": (45, 1.0, 1.0, SOFT),
    "warp_soft": (0, 0.25, 1.0, 1.0),
    "warp_soft_across": (90, 0.25, 1.0, 1.0),
    "weft_soft": (90, 1.0, 0.25, 1.0),
    "weft_soft_across": (0, 1.0, 0.25, 1.0),
    "both": (0, 0.25, 4.0, 1.0),
    "both_swapped": (90, 0.25, 4.0, 1.0),
    "shear_soft_along_warp": (0, 1.0, 1.0, SOFT),
    "map": (0, 1.0, 1.0, 1.0),
    "keyed_warp": (0, 1.0, 1.0, 1.0),
    "keyed_shear": (45, 1.0, 1.0, 1.0),
}
KEYS, FRAMES = [0.0, 0.5, 1.5], 150
KEYED = {"keyed_warp": ("warp-scale", [1.0, 1.0, 0.25]), "keyed_shear": ("shear-scale", [1.0, 1.0, SOFT])}
HALF = ROWS // 2

scene = app.scene.create()
scene.set_param_anim_times(KEYS)
for k, (name, (angle, warp, weft, shear)) in enumerate(STRIPS.items()):
    strip = scene.add("strip", name).at(2.5 * WIDTH * k, 0.0, 0.0).set_uv(uv_map(V, F, angle))
    strip.pin(list(range(COLS)))
    for key, value in (("warp-scale", warp), ("weft-scale", weft), ("shear-scale", shear)):
        if value != 1.0:
            strip.param.set(key, value)
    if name == "map":
        strip.set_param_spatial("warp-scale", (np.arange(len(V)) // COLS > HALF).astype(float), 0.25)
    if name in KEYED:
        strip.set_param_anim(*KEYED[name])
# The overhang of a disc, held at its first two rings. The mesh looks the same
# from every SECTORS-th of a turn, so four waves around it are not its doing, and
# the threads are turned off its spokes.
SECTORS, TURNED = 72, 17
turn = 2.0 * np.pi * np.arange(SECTORS) / SECTORS
radii = np.arange(0.08, 0.1501, 0.01)
flat = np.array([[ring * np.cos(t), ring * np.sin(t)] for ring in radii for t in turn])
rim_F = []
for i in range(len(radii) - 1):
    for j in range(SECTORS):
        a, b, k = i * SECTORS + j, i * SECTORS + (j + 1) % SECTORS, SECTORS
        rim_F += [[a, a + k, b + k], [a, b + k, b]]
app.asset.add.tri("rim", np.column_stack([flat[:, 0], np.zeros(len(flat)), -flat[:, 1]]), np.array(rim_F, dtype=np.uint32))
# For small strain the membrane is mu/2 (e_u^2 + e_v^2) + 2 lambda shear e_uv^2,
# which is the same in every direction where 2 lambda shear = mu. Above that the
# bias is stiffer than the threads, below it softer.
RIMS = {"plain": 1.0, "isotropic": MU / (2.0 * LAMBDA), "soft": SOFT}
for k, (name, shear) in enumerate(RIMS.items()):
    rim = scene.add("rim", f"rim_{name}").at(0.4 * k, 0.0, 0.5).set_uv(uv_map(flat, rim_F, 90 + TURNED))
    rim.pin(list(range(2 * SECTORS)))
    # Stiff enough to bend down without folds, whose number and place would be
    # the mesh's.
    rim.param.set("shear-scale", shear).set("bend", 150.0).set("bending-damping", 0.02)

fixed, session = session_of(scene, "strips", FRAMES)
session.start(blocking=True)
P = poses(session, FRAMES)
strips = {name: P[:, np.array(fixed._map_by_name[name], dtype=int)] for name in STRIPS}


def compare(X, rows, frame, bias, scales, within):
    length, width = measured(X, rows)
    want, wide = asked(rows, bias, *scales)
    # How far the length still moves, a share of what is asked.
    late = float(np.ptp(length[frame - 15:frame + 1]) / want)
    ok = abs(length[frame] / want - 1.0) < within
    # The width changes by less than the length does.
    ok = ok and abs(width[frame] - wide) < within * want
    return ok, {"asked": [float(want), float(wide)], "found": [float(length[frame]), float(width[frame])],
                "over_asked": float(length[frame] / want), "moves": late}


# Along the threads the mesh holds the answer exactly, and what is left is how
# far a strip still is from rest, up to 0.0006 of its stretch. On the bias the
# triangles also have to follow a strip that curves along its rows.
NEAR = {False: 0.002, True: 0.004}
for name, (angle, *scales) in STRIPS.items():
    if name == "map" or name in KEYED:
        continue
    # Along the weft, the weft carries the weight.
    along = scales if angle != 90 else [scales[1], scales[0], scales[2]]
    bias = angle == 45
    ok, details = compare(strips[name], (CLEAR[bias], ROWS - 1), FRAMES, bias, along, NEAR[bias])
    record(name, ok, **details)
gain = cases["bias_soft"]["details"]["found"][0] / cases["bias"]["details"]["found"][0]
cases["bias_soft"]["details"]["times_the_plain_bias"] = gain
cases["bias_soft"]["ok"] = cases["bias_soft"]["ok"] and gain > 3.0

# The row of triangles between the halves has a scale between the two.
halves = {"upper": ((0, HALF), (1.0, 1.0, 1.0)), "lower": ((HALF + 1, ROWS - 1), (0.25, 1.0, 1.0))}
found = {part: compare(strips["map"], rows, FRAMES, False, scales, NEAR[False]) for part, (rows, scales) in halves.items()}
record("map", all(ok for ok, _ in found.values()), **{part: details for part, (_, details) in found.items()})

for name, (key, values) in KEYED.items():
    bias = name == "keyed_shear"
    found = {}
    for frame in (30, 60, 75, FRAMES):
        value = float(np.interp(frame / FPS, KEYS, values))
        scales = (1.0, 1.0, value) if bias else (value, 1.0, 1.0)
        # On the way the strip trails its scale by a step or two.
        within = NEAR[bias] if frame in (30, FRAMES) else NEAR[bias] + 0.004
        found[frame] = compare(strips[name], (CLEAR[bias], ROWS - 1), frame, bias, scales, within)
    record(name, all(ok for ok, _ in found.values()), **{str(f): details for f, (_, details) in found.items()})

waves = {}
for name in RIMS:
    X = P[-1, np.array(fixed._map_by_name[f"rim_{name}"], dtype=int)]
    out = X[-SECTORS:] - X[:SECTORS].mean(axis=0)
    # The four waves around the rim, their phase counted from the warp.
    waves[name] = 2.0 * (np.hypot(out[:, 0], out[:, 2]) * np.exp(-4j * (turn - np.radians(TURNED)))).mean()
# The rim is out farthest at this angle from a thread, 45 being the bias.
farthest = {name: float(np.degrees(-np.angle(wave)) / 4.0) for name, wave in waves.items()}
height = {name: float(abs(wave)) for name, wave in waves.items()}
record("drape",
       abs(farthest["plain"]) < 2.0 and abs(abs(farthest["soft"]) - 45.0) < 2.0
       and height["isotropic"] < 0.02 * min(height["plain"], height["soft"]),
       farthest_from_a_thread=farthest, height=height)

# ----- limits and mirrored maps, in a scene of their own
LIMITS = {"strain-limit": 0.05, "shear-limit": 30.0}
# The length of the start over that of the rest shape, as wide as before. At s
# the threads of the bias are sqrt((s^2 + 1) / 2) long and the angle between them
# is off 90 degrees by that of sine (s^2 - 1) / (s^2 + 1): 1.16 and 15 degrees,
# past the strain limit alone, and 1.52 and 35 degrees, past both.
LONG = {"eased_stretch": 1.3, "eased_shear": 1.9}
for name, longer in LONG.items():
    app.asset.add.tri(name, V * (1.0, longer, 1.0), F)
MORE = {
    #                 angle, side, material
    "limits_warp": (0, 1.0, LIMITS),
    "limits_bias": (45, 1.0, {"shear-scale": SOFT, **LIMITS}),
    "strain_limit_bias": (45, 1.0, {"shear-scale": SOFT, "strain-limit": 0.05}),
    # Its threads would stretch by a tenth and more under the weight at the top.
    "weak_bias": (45, 1.0, {"young-mod": 50.0, "shear-scale": SOFT, **LIMITS}),
    **{name: (45, 1.0, {"shear-scale": SOFT, "ease-rest-shape": 1.0, **LIMITS}) for name in LONG},
    # Off the bias and the threads, where a warp on the wrong side shows most.
    "turned": (30, 1.0, {"warp-scale": 0.25, "shear-scale": SOFT}),
    "turned_mirrored": (30, -1.0, {"warp-scale": 0.25, "shear-scale": SOFT}),
    "shrunk": (0, 1.0, {"shrink-x": 0.9}),
    "shrunk_mirrored": (0, -1.0, {"shrink-x": 0.9}),
}
scene = app.scene.create()
for k, (name, (angle, side, material)) in enumerate(MORE.items()):
    strip = scene.add(name if name in LONG else "strip", name).at(2.5 * WIDTH * k, 0.0, 0.0)
    strip.set_uv(uv_map(V, F, angle, side)).pin(list(range(COLS)))
    if name in LONG:
        strip.set_rest_vert(V)
    for key, value in material.items():
        strip.param.set(key, value)
fixed, session = session_of(scene, "limits", FRAMES)
session.start(blocking=True)
P = poses(session, FRAMES)
more = {name: P[:, np.array(fixed._map_by_name[name], dtype=int)] for name in MORE}


def strain(X, V, F, uv):
    """The largest stretch along warp or weft and the largest angle between them
    from 90 degrees, over the faces, at every frame."""
    found = [_woven_strain(V, x, F, uv) for x in X]
    return np.array([[stretch.max() - 1.0, angle.max()] for stretch, angle in found])


BELOW = (CLEAR[True], ROWS - 1)
checks = {
    "warp": compare(more["limits_warp"], (0, ROWS - 1), FRAMES, False, (1.0, 1.0, 1.0), NEAR[False]),
    "bias": compare(more["limits_bias"], BELOW, FRAMES, True, (1.0, 1.0, SOFT), NEAR[True]),
}
record("limits_not_felt", all(ok for ok, _ in checks.values()), **{k: d for k, (_, d) in checks.items()})

_, held = compare(more["strain_limit_bias"], BELOW, FRAMES, True, (1.0, 1.0, SOFT), NEAR[True])
record("strain_limit_alone", 0.0 < held["over_asked"] < 0.5, **held)

# Positions are single precision, 1e-7 of a meter in faces of a centimeter.
ROUND = 1e-4
uv = uv_map(V, F, 45)
stretch, angle = strain(more["weak_bias"], V, F, uv).T
# Each limit acts from three quarters of itself, the shear's as a sine.
acts = 0.75 * 0.05, float(np.degrees(np.arcsin(0.75 * np.sin(np.radians(30.0)))))
record("limits_reached",
       stretch.max() < 0.05 + ROUND and angle.max() < 30.0 + np.degrees(ROUND)
       and stretch[-1] > acts[0] and angle[-1] > acts[1],
       largest=[float(stretch.max()), float(angle.max())], at_the_end=[float(stretch[-1]), float(angle[-1])],
       limits_act_from=acts)

for name, one in {"mirrored": "turned", "mirrored_shrink": "shrunk"}.items():
    # Each strip from its own corner, as they hang side by side.
    a, b = more[one], more[f"{one}_mirrored"]
    apart = float(np.abs((a - a[0, 0]) - (b - b[0, 0])).max())
    # A run on a GPU repeats a swinging strip to some 1e-5. Axes laid out for the
    # map that is not mirrored move these by millimeters.
    record(name, apart < 5e-5, apart=apart, moved=float(np.abs(a - a[0]).max()))

with open(os.path.join(session.info.path, "output", "rest_easing.json"), encoding="utf-8") as handle:
    report = json.load(handle)
found = {}
for name in LONG:
    ok, details = compare(more[name], BELOW, FRAMES, True, (1.0, 1.0, SOFT), NEAR[True])
    over = strain(more[name], V, F, uv)
    details["strain_at_start"], details["strain_at_end"] = over[0].tolist(), over[-1].tolist()
    past = over[0, 1] > 30.0 if name == "eased_shear" else over[0, 0] > 0.05 and over[0, 1] < 30.0
    found[name] = ok and past, details
record("eased", all(ok for ok, _ in found.values()) and report["started"] > 0 and report["waiting"] == 0,
       started=report["started"], waiting=report["waiting"], **{k: d for k, (_, d) in found.items()})

# ----- a sheet over a ball
RADIUS, SPREAD, FALL = 0.08, 25, 60
V, F = grid(SPREAD, SPREAD, 0.0125)
flat = V[:, :2] - V[:, :2].mean(axis=0)
app.asset.add.tri("cloth", np.column_stack([flat[:, 0], np.zeros(len(flat)), -flat[:, 1]]), F)
app.asset.add.tri("ball", *app.mesh.icosphere(r=RADIUS, subdiv_count=3))
scene = app.scene.create()
uv = uv_map(flat, F, 90)
# Weak enough for its weight to take it to both limits.
cloth = scene.add("cloth", "cloth").at(0.0, RADIUS + 0.005, 0.0).set_uv(uv)
for key, value in {"young-mod": 30.0, "shear-scale": SOFT, "bend": 1.0, "friction": 0.5, **LIMITS}.items():
    cloth.param.set(key, value)
scene.add("ball", "ball").param.set("friction", 0.5)
scene.select("ball").pin()
fixed, session = session_of(scene, "sphere", FALL)
session.start(blocking=True)
X = poses(session, FALL)[:, np.array(fixed._map_by_name["cloth"], dtype=int)]
stretch, angle = strain(X, np.column_stack([flat, np.zeros(len(flat))]), F, uv).T
# The ball holds the sphere its faces touch from outside. Points all over the
# cloth stay out of that at every frame, and move by less than its size between.
B, G = app.mesh.icosphere(r=RADIUS, subdiv_count=3)[:2]
normal = np.cross(B[G[:, 1]] - B[G[:, 0]], B[G[:, 2]] - B[G[:, 0]])
inside = float(np.abs((normal * B[G[:, 0]]).sum(axis=1) / np.linalg.norm(normal, axis=1)).min())
weights = np.array([[i, j, 6 - i - j] for i in range(7) for j in range(7 - i)]) / 6.0
nearest = min(float(np.linalg.norm(np.einsum("wk,fkd->fwd", weights, x[F]), axis=2).min()) for x in X)
step = float(np.linalg.norm(np.diff(X, axis=0), axis=2).max())
record("sphere",
       acts[0] < stretch.max() < 0.05 + ROUND and acts[1] < angle.max() < 30.0 + np.degrees(ROUND)
       and nearest > inside and step < inside,
       largest=[float(stretch.max()), float(angle.max())], nearest=nearest, ball=inside,
       largest_step=step, hangs_down=float(X[-1, :, 1].min()))

# ----- scales of 1: a sheet that falls from level by two corners, folding
SIDE, SHORT = 13, 60
V, F = grid(SIDE, SIDE, 0.02)
app.asset.add.tri("sheet", np.column_stack([V[:, 0], V[:, 2], -V[:, 1]]), F)


def fall(name, how):
    scene = app.scene.create()
    if how == "keyed":
        scene.set_param_anim_times([0.0, 0.5])
    for k, angle in enumerate((0, 30)):
        sheet = scene.add("sheet", f"sheet{k}").at(0.5 * k, 0.0, 0.0).set_uv(uv_map(V, F, angle))
        sheet.pin([0, SIDE - 1])
        for key in ("warp-scale", "weft-scale", "shear-scale"):
            if how == "set":
                sheet.param.set(key, 1.0)
            elif how == "mapped":
                sheet.set_param_spatial(key, np.linspace(0.0, 1.0, len(V)), 1.0)
            elif how == "keyed":
                sheet.set_param_anim(key, [1.0, 1.0])
    _, session = session_of(scene, name, SHORT)
    session.start(blocking=True)
    return poses(session, SHORT)


# One pair of runs only samples how far two runs come apart on a GPU, so a run
# with ones may be a few times that away. On the CPU it is zero, and so is ten
# times it.
none = fall("none", "none")
noise = float(np.abs(fall("none_again", "none") - none).max())
apart = {how: float(np.abs(fall(how, how) - none).max()) for how in ("set", "mapped", "keyed")}
record("ones_change_nothing", all(value <= 10.0 * noise for value in apart.values()),
       apart=apart, two_runs_apart=noise, moved=float(np.abs(none[-1] - none[0]).max()))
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
    return r.report_named_checks(cases, label="woven shell cases")
