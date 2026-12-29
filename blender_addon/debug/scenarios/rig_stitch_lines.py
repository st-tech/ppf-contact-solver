# File: scenarios/rig_stitch_lines.py
# Code: Claude Code
# License: GPL-3.0-or-later
#
# Chosen edges of a shell carry a thread (`Object.set_stitch_lines`): a stretch
# stiffness, a bending stiffness and a length shorter than drawn.
#
# NO BLENDER. The scene is authored through `frontend` directly, in a
# SUBPROCESS, for the reason `rig_rod_fixed_clamp` states.
#
# Each case is solved on a coarse and on a twice finer mesh.
#
# Subtests:
#   stretch_<mesh>
#         a strip hangs by its top edge and sags as far as its Young's modulus
#         says. Lines along it as stiff as the strip halve that.
#   bend_<mesh>
#         a strip held at one end droops less with a line along it.
#   bend_same_on_both_meshes
#         by the same amount on both.
#   shorten_<mesh>
#         a free sheet with one shortened line: the line pulls in and the sheet
#         leaves its plane, where the sheet without lines stays as it was.
#   on_both_sides_of_a_welded_seam
#         two strips sewn into one, each with a line along its side of the seam:
#         the lines share edges, and both pull.
#   with_ease_in
#         a sheet that starts past its strain limit eases onto its pattern, and
#         its line onto its own length, which draws the border in a little.
#   same_when_resumed
#         a run resumed while the strip swings goes on as it did before, exactly
#         where two whole runs are equal and within 0.2 mm where they are not.
#   curved_and_crossing_lines_rest_as_drawn
#         stiff lines, one curved and one crossing it, do not move a sheet that
#         nothing else moves.
#   beside_a_keyframed_shrink
#         a strip with lines droops and shortens as it does without another sheet
#         in the scene whose shrink is keyframed, which does shrink.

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

app = App.create("rig_stitch_lines")
cases = {}
sessions = {}


def sheet(length, width, step):
    """A sheet along x, its vertex numbers as a grid, and its triangles."""
    n, m = round(length / step) + 1, round(width / step) + 1
    grid = np.arange(n * m).reshape(n, m)
    V = np.array([[i * step, j * step - 0.5 * width, 0.0] for i in range(n) for j in range(m)])
    F = []
    for i in range(n - 1):
        for j in range(m - 1):
            a, b, c, d = grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]
            F += [[a, b, c], [a, c, d]] if (i + j) % 2 else [[a, b, d], [b, c, d]]
    return V, np.array(F, dtype=np.uint32), grid


def along(run):
    return np.column_stack([run[:-1], run[1:]])


def solve(name, scene, frames, gravity, **params):
    fixed = scene.build(quiet=True)
    session = app.session.create(fixed, name)
    session.param.set("dt", 5e-3).set("fps", 60.0).set("frames", frames).set("gravity", gravity)
    for key, value in params.items():
        session.param.set(key.replace("_", "-"), value)
    session = session.build()
    session.start(blocking=True)
    sessions[name] = session

    def at(which, frame):
        path = os.path.join(session.info.path, "output", f"vert_{frame}.bin")
        X = np.fromfile(path, dtype=np.float32).reshape(-1, 3).astype(float)
        return X[np.array(fixed._map_by_name[which], dtype=int)]

    return at


def record(name, ok, **details):
    cases[name] = {"ok": bool(ok), "details": details}


droop = {}
for mesh, step in (("coarse", 0.01), ("fine", 0.005)):
    # ----- stretch: the strip is 2 cm wide, so two lines of its own Young's
    # modulus are as stiff as it is. ARAP, whose stiffness along an axis is the
    # Young's modulus; the default model's is about half of it. A strip that
    # hangs by its end sags g L^2 / (2 E), E being divided by density.
    V, F, grid = sheet(0.2, 0.02, step)
    app.asset.add.tri(f"strip-{mesh}", V, F)
    scene = app.scene.create()
    for k, name in enumerate(("plain", "lined")):
        strip = scene.add(f"strip-{mesh}", name).at(0.0, 0.2 * k, 0.0)
        strip.pin(grid[0].tolist())
        strip.param.set("model", "arap").set("young-mod", 100.0).set("poiss-rat", 0.01).set("deformation-damping", 0.2)
        if name == "lined":
            edge = np.vstack([along(grid[:, 0]), along(grid[:, -1])])
            line = np.repeat([0, 1], len(edge) // 2)
            strip.set_stitch_lines(edge, line, stretch=100.0)
    at = solve(f"stretch-{mesh}", scene, 240, [9.8, 0.0, 0.0], disable_contact=True)
    sag = {name: float(at(name, 240)[grid[-1], 0].mean() - V[grid[-1], 0].mean())
           for name in ("plain", "lined")}
    theory = 9.8 * 0.2**2 / (2.0 * 100.0)
    record(f"stretch_{mesh}",
           abs(sag["plain"] / theory - 1.0) < 0.1 and abs(sag["lined"] / sag["plain"] - 0.5) < 0.05,
           sag=sag, theory=theory)

    # ----- bend
    scene = app.scene.create()
    for k, name in enumerate(("plain", "lined")):
        strip = scene.add(f"strip-{mesh}", name).at(0.0, 0.2 * k, 0.0)
        strip.pin(grid[V[grid[:, 0], 0] < 0.021].reshape(-1).tolist())
        strip.param.set("young-mod", 5000.0).set("bend", 20.0).set("deformation-damping", 0.2)
        strip.param.set("bending-damping", 0.2)
        if name == "lined":
            strip.set_stitch_lines(along(grid[:, grid.shape[1] // 2]), 0, bend=2.0e4)
    at = solve(f"bend-{mesh}", scene, 240, [0.0, 0.0, -9.8], disable_contact=True)
    droop[mesh] = {name: float(-at(name, 240)[grid[-1], 2].mean()) for name in ("plain", "lined")}
    record(f"bend_{mesh}", droop[mesh]["lined"] < 0.7 * droop[mesh]["plain"], droop=droop[mesh])

    # ----- shorten: a sheet with a slight bow, resting flat
    V, F, grid = sheet(0.2, 0.1, step)
    bowed = V + np.column_stack([0.0 * V[:, 0], 0.0 * V[:, 0], 1e-3 * np.sin(np.pi * V[:, 0] / 0.05)])
    app.asset.add.tri(f"sheet-{mesh}", bowed, F)
    scene = app.scene.create()
    for k, name in enumerate(("plain", "lined")):
        cloth = scene.add(f"sheet-{mesh}", name).at(0.0, 0.3 * k, 0.0)
        cloth.set_rest_vert(V)
        cloth.param.set("young-mod", 1000.0).set("bend", 5.0).set("deformation-damping", 0.5)
        cloth.param.set("bending-damping", 0.5).set("contact-gap", 1e-3)
        middle = along(grid[:, grid.shape[1] // 2])
        if name == "lined":
            cloth.set_stitch_lines(middle, 0, stretch=2.0e4, shorten=0.2)
    at = solve(f"shorten-{mesh}", scene, 180, [0.0, 0.0, 0.0])
    length, height = {}, {}
    for name in ("plain", "lined"):
        X = at(name, 180)
        length[name] = float(np.linalg.norm(X[middle[:, 1]] - X[middle[:, 0]], axis=1).sum() / 0.2)
        height[name] = float(np.ptp(X[:, 2]))
    record(f"shorten_{mesh}",
           length["lined"] < 0.9 and abs(length["plain"] - 1.0) < 0.01
           and height["lined"] > 5.0 * max(height["plain"], 1e-3),
           length=length, height=height)

record("bend_same_on_both_meshes",
       abs(droop["fine"]["lined"] / droop["coarse"]["lined"] - 1.0) < 0.1, droop=droop)

# ----- two strips of 2 cm welded side by side: a line is as stiff as 1 cm of them
V, F, grid = sheet(0.2, 0.02, 0.01)
app.asset.add.tri("piece", V, F)
scene = app.scene.create()
for k, count in enumerate((0, 1, 2)):
    for side in (0, 1):
        piece = scene.add("piece", f"{count}-{side}").at(0.0, 0.2 * k + 0.02 * side, 0.0)
        piece.pin(grid[0].tolist())
        piece.param.set("model", "arap").set("young-mod", 100.0).set("poiss-rat", 0.01)
        piece.param.set("deformation-damping", 0.2)
        if side < count:
            piece.set_stitch_lines(along(grid[:, 0 if side else -1]), 0, stretch=100.0)
    seam = [[[a] * 3 + [b] * 3 for a, b in zip(grid[:, -1].tolist(), grid[:, 0].tolist())],
            [[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]] * len(grid)]
    scene.cross_stitch(f"{count}-0", f"{count}-1", *seam, weld=True)
at = solve("welded", scene, 240, [9.8, 0.0, 0.0], disable_contact=True)
sag = [float(np.mean([at(f"{count}-{side}", 240)[grid[-1], 0].mean() for side in (0, 1)]) - 0.2)
       for count in (0, 1, 2)]
record("on_both_sides_of_a_welded_seam",
       abs(sag[1] / sag[0] - 4.0 / 5.0) < 0.05 and abs(sag[2] / sag[0] - 4.0 / 6.0) < 0.05, sag=sag)

# ----- Ease In: a sheet that starts past its strain limit
V, F, grid = sheet(0.2, 0.1, 0.01)
app.asset.add.tri("large", 1.15 * V, F)
scene = app.scene.create()
cloth = scene.add("large", "eased")
cloth.set_rest_vert(V)
cloth.param.set("young-mod", 1000.0).set("bend", 5.0).set("deformation-damping", 0.5)
cloth.param.set("bending-damping", 0.5).set("contact-gap", 1e-3)
cloth.param.set("strain-limit", 0.05).set("ease-rest-shape", 1.0)
middle = along(grid[:, grid.shape[1] // 2])
cloth.set_stitch_lines(middle, 0, stretch=2.0e4, shorten=0.1)
at = solve("eased", scene, 180, [0.0, 0.0, 0.0])
X = at("eased", 180)
length = float(np.linalg.norm(X[middle[:, 1]] - X[middle[:, 0]], axis=1).sum() / 0.2)
border = float(np.linalg.norm(np.diff(X[grid[:, 0]], axis=0), axis=1).sum() / 0.2)
record("with_ease_in", abs(length - 0.9) < 0.03 and 0.9 < border < 1.05, length=length, border=border)

# ----- resumed: a strip that swings, solved twice whole and once resumed
AUTO_SAVE, LAST = 10, 40
RESUME_AT = AUTO_SAVE - 1  # its first state
V, F, grid = sheet(0.2, 0.02, 0.01)
runs = []
for name in ("whole", "control"):
    scene = app.scene.create()
    strip = scene.add("strip-coarse", "strip")
    strip.pin(grid[0].tolist())
    strip.param.set("young-mod", 5000.0).set("bend", 20.0)
    strip.set_stitch_lines(along(grid[:, 1]), 0, stretch=5000.0, bend=2.0e4, shorten=0.05)
    at = solve(name, scene, LAST, [0.0, 0.0, -9.8], disable_contact=True,
               auto_save=AUTO_SAVE, keep_states=100)
    runs.append(np.array([at("strip", f) for f in range(LAST + 1)]))
whole, control = runs
sessions["control"].resume(frame=RESUME_AT, blocking=True)
again = np.array([at("strip", f) for f in range(LAST + 1)])
noise = float(np.abs(control - whole).max())
# Against the run it resumes, so what the two whole runs drew apart in before
# the state was saved does not count.
apart = float(np.abs(again - control).max())
moved = float(np.abs(whole[-1] - whole[RESUME_AT]).max())
bound = 2.0e-4 if noise else 0.0
record("same_when_resumed", apart <= bound and moved > 0.01,
       apart=apart, two_whole_runs_apart=noise, moved=moved)

# ----- at rest as drawn
V, F, grid = sheet(0.1, 0.1, 0.01)
curve = [grid[1, 1]]
edges = {tuple(sorted(e)) for f in F.tolist() for e in ((f[0], f[1]), (f[1], f[2]), (f[0], f[2]))}
for i in range(1, 9):
    for to in ((i + 1, 1 + (i * i) // 9), (i + 1, 1 + ((i + 1) * (i + 1)) // 9)):
        nxt = grid[to[0], min(to[1], 10)]
        if nxt != curve[-1] and tuple(sorted((curve[-1], nxt))) in edges:
            curve.append(nxt)
app.asset.add.tri("drawn", V, F)
scene = app.scene.create()
cloth = scene.add("drawn", "drawn")
cross = along(grid[4, :])
bent = along(np.array(curve))
own = {tuple(sorted(e)) for e in bent.tolist()}
cross = np.array([e for e in cross.tolist() if tuple(sorted(e)) not in own])
cloth.set_stitch_lines(np.vstack([bent, cross]), [0] * len(bent) + [1] * len(cross), stretch=2.0e4, bend=2.0e4)
at = solve("drawn", scene, 60, [0.0, 0.0, 0.0])
moved = float(np.abs(at("drawn", 60) - at("drawn", 0)).max())
turns = len(np.unique(np.round(np.diff(V[curve], axis=0), 6), axis=0))
record("curved_and_crossing_lines_rest_as_drawn", moved < 1e-5 and turns > 1 and len(bent) > 4,
       moved=moved, edges=[len(bent), len(cross)], directions=turns)
# ----- beside a sheet that shrinks
V, F, grid = sheet(0.2, 0.02, 0.01)
app.asset.add.tri("shrinking", np.column_stack([V, V[:, :2]]), F)
middle = along(grid[:, 1])
found, ends = {}, {}
for name in ("alone", "beside"):
    scene = app.scene.create()
    if name == "beside":
        # First, so that the lined strip's elements come after its own.
        scene.set_param_anim_times([0.0, 1.0])
        other = scene.add("shrinking", "other").at(0.0, -0.3, 0.0)
        other.pin(grid[0, 1:2].tolist())
        other.set_param_anim("shrink-x", [1.0, 0.7]).set_param_anim("shrink-y", [1.0, 0.7])
    for k, which in enumerate(("lined", "plain")):
        strip = scene.add("strip-coarse", which).at(0.0, 0.2 * k, 0.0)
        strip.pin(grid[V[grid[:, 0], 0] < 0.011].reshape(-1).tolist())
        strip.param.set("young-mod", 5000.0).set("bend", 20.0).set("deformation-damping", 0.2)
        strip.param.set("bending-damping", 0.2)
        if which == "lined":
            strip.set_stitch_lines(middle, 0, stretch=2.0e4, bend=2.0e4, shorten=0.05)
    at = solve(f"shrink-{name}", scene, 240, [0.0, 0.0, -9.8], disable_contact=True)
    for which in ("lined", "plain", "other")[:3 if name == "beside" else 2]:
        X = at(which, 240)
        free = middle[1:]
        found[f"{which}_{name}"] = {
            "droop": float(-X[grid[-1], 2].mean()),
            "length": float(np.linalg.norm(X[free[:, 1]] - X[free[:, 0]], axis=1).sum() / (0.01 * len(free))),
        }
        ends[which, name] = X
apart = float(np.abs(ends["lined", "beside"] - ends["lined", "alone"]).max())
lined, plain = found["lined_alone"], found["plain_alone"]
record("beside_a_keyframed_shrink",
       apart < 1e-3 and lined["droop"] < 0.7 * plain["droop"] and lined["length"] < plain["length"] - 0.02
       and abs(found["other_beside"]["length"] - 0.7) < 0.03,
       apart=apart, found=found)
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
    return r.report_named_checks(cases, label="stitch line cases")
