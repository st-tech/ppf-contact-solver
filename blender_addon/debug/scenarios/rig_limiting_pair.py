# File: scenarios/rig_limiting_pair.py
# Code: Claude Code
# License: GPL-3.0-or-later
#
# The solver's log names what limited a step ("step limited to ... by ...").
#
# NO BLENDER. The scene is authored through `frontend` directly, in a
# SUBPROCESS, for the reason `rig_rod_fixed_clamp` states.
#
# Subtests:
#   names_the_pair
#         two sheets thrown at each other: the lines name an element of each,
#         by its vertices and its object, and the lengths fit the scene.
#   names_the_collider
#         a sheet thrown at a fixed one: one side is on the collider.
#   names_the_strained_element
#         a sheet held at one side and thrown away from it, with nothing to touch.
#   one_line_for_a_cut_step
#         a step has at most one line, with the smallest `toi` of the iterations
#         that advance it, and an uncut step has none.
#   a_refused_start_names_its_pair
#         a sheet with an edge shorter than its contact offsets: the solver does
#         not start, and says which two vertices are too close, and how close.
#   a_refused_start_names_what_crosses
#         a sheet moved through another one after the scene was checked: the
#         solver does not start, and each line names an element of each sheet.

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
import re
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
from frontend import App, _debug_runtime_

_debug_runtime_.install_debug_patches()
_WORKSPACE = os.environ["PPF_CTS_DATA_ROOT"]
App.get_data_dirpath = staticmethod(lambda: _WORKSPACE)

GAP, OFFSET = 1e-3, 2e-3
LINE = re.compile(
    r"^step limited to (\S+) in newton step (\d+) by (.+?)"
    r"(?:, distance (\S+) -> (\S+), offset (\S+), contact gap (\S+), moving (\S+))?$"
)
SIDE = re.compile(r"(collider )?(vertex|edge|face) ([\d-]+)(?: of '([^']+)')?")
cases = {}


def record(name, ok, detail):
    cases[name] = {"ok": bool(ok), **detail}


def sheet(height, tilt):
    '''A 20 cm sheet, `tilt` making it meet the other corner first.'''
    n = 8
    at = np.linspace(-0.1, 0.1, n + 1)
    vert = np.array([[x, height + tilt * x, z] for x in at for z in at])
    quad = [(i * (n + 1) + j) for i in range(n) for j in range(n)]
    face = [t for a in quad for t in ([a, a + 1, a + n + 1], [a + 1, a + n + 2, a + n + 1])]
    return vert, np.array(face, dtype=np.uint32)


def solve(tag, build, frames=12):
    app = App.create(f"rig-limiting-{tag}")
    scene = app.scene.create(tag)
    build(app, scene)
    fixed = scene.build()
    session = app.session.create(fixed)
    session.param.set("dt", 0.01).set("fps", 60.0).set("frames", frames)
    session = session.build()
    session.start(blocking=True)
    text = list(session.get.log.stdout(n_lines=1000000))
    return fixed, text, [m for m in map(LINE.match, text) if m]


def cloth(app, scene, name, height, tilt, speed):
    app.asset.add.tri(name, *sheet(height, tilt))
    obj = scene.add(name)
    obj.param.set("contact-gap", GAP).set("contact-offset", OFFSET).set("bend", 10.0)
    if speed:
        obj.velocity(0.0, speed, 0.0)
    return obj


def sides_of(line):
    return [
        {"collider": bool(c), "kind": k, "vertices": [int(v) for v in vs.split("-")], "object": o}
        for c, k, vs, o in SIDE.findall(line.group(3))
    ]


def lengths_fit(line):
    before, after, offset, gap, moving = (float(line.group(k)) for k in range(4, 9))
    return (
        before > after > offset * 0.999
        and abs(offset - 2 * OFFSET) < 1e-6
        and abs(gap - GAP) < 1e-6
        and moving > 0.999 * (before - after)
    )


def thrown(app, scene):
    cloth(app, scene, "Upper", 0.02, 0.05, -1.0)
    cloth(app, scene, "Lower", 0.0, 0.0, 1.0)


fixed, text, lines = solve("thrown", thrown)
pairs = [(line, sides_of(line)) for line in lines if line.group(4)]
both = [(l, s) for l, s in pairs if {x["object"] for x in s} == {"Upper", "Lower"}]
owned = all(
    set(x["vertices"]) <= set(np.asarray(fixed._map_by_name[x["object"]]).tolist())
    for _, s in both for x in s
)
record(
    "names_the_pair",
    both and owned and all(lengths_fit(l) for l, _ in both),
    {"lines": [l.group(0) for l, _ in both[:3]], "count": len(both), "owned": owned},
)

# One line a step at the most, and the smallest `toi` of the iterations before
# the error reduction.
wrong, cut, uncut = [], 0, 0
for step in "\n".join(text).split("====== advance ======")[1:]:
    head = step.split("------ error reduction step ------")[0]
    toi = [float(v) for v in re.findall(r"^\* toi: (\S+)$", head, re.M)]
    said = [m for m in map(LINE.match, step.splitlines()) if m]
    least = min(toi)
    if least < 1.0:
        cut += 1
        ok = len(said) == 1 and abs(float(said[0].group(1)) - least) <= 0.01 * least
    else:
        uncut += 1
        ok = not said
    if not ok:
        wrong.append({"toi": toi, "lines": [m.group(0) for m in said]})
record("one_line_for_a_cut_step", cut and uncut and not wrong,
       {"cut": cut, "uncut": uncut, "wrong": wrong[:3]})


def on_a_table(app, scene):
    cloth(app, scene, "Cloth", 0.02, 0.05, -2.0)
    cloth(app, scene, "Table", 0.0, 0.0, 0.0).pin()


fixed, text, lines = solve("table", on_a_table)
pairs = [(line, sides_of(line)) for line in lines if line.group(4)]
still = [(l, s) for l, s in pairs if any(x["collider"] for x in s)]
record(
    "names_the_collider",
    still
    and all(sorted(x["object"] for x in s) == ["", "Cloth"] for _, s in still)
    and all(x["collider"] == (not x["object"]) for _, s in still for x in s)
    and all(lengths_fit(l) for l, _ in still),
    {"lines": [l.group(0) for l in lines[:3]], "count": len(still)},
)


def pulled(app, scene):
    vert, _ = sheet(0.0, 0.0)
    obj = cloth(app, scene, "Pulled", 0.0, 0.0, 0.0)
    obj.param.set("strain-limit", 0.03)
    obj.velocity(3.0, 0.0, 0.0)
    obj.pin(np.where(vert[:, 0] < -0.099)[0].tolist())


fixed, text, lines = solve("pulled", pulled)
strained = [l for l in lines if l.group(3).startswith("the strain limit at face ")]
record(
    "names_the_strained_element",
    strained and all(sides_of(l)[0]["object"] == "Pulled" for l in strained),
    {"lines": [l.group(0) for l in lines[:3]], "count": len(strained)},
)


def short_edge(app, scene):
    # Two triangles on the short edge 0-1, so that nothing else is close.
    vert = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.5e-3], [0.05, 0.0, 0.0], [-0.05, 0.0, 0.0]])
    app.asset.add.tri("Sliver", vert, np.array([[0, 1, 2], [1, 0, 3]], dtype=np.uint32))
    scene.add("Sliver").param.set("contact-gap", GAP).set("contact-offset", OFFSET)


def refused(tag, build, edit=None):
    '''Start a scene that the solver must refuse. The log's lines, the error and the scene.'''
    app = App.create(f"rig-limiting-{tag}")
    scene = app.scene.create(tag)
    build(app, scene)
    fixed = scene.build()
    session = app.session.create(fixed)
    session.param.set("frames", 2)
    session = session.build()
    if edit:
        edit(session.info.path, fixed)
    refusal = ""
    try:
        session.start(blocking=True)
    except Exception as error:
        refusal = str(error)
    ran = os.path.isfile(os.path.join(session.info.path, "output", "vert_1.bin"))
    text = open(os.path.join(session.info.path, "stdout.log")).read().splitlines()
    return text, refusal, ran, fixed


text, refusal, ran, _ = refused("short", short_edge)
said = [x for x in text if x.startswith("too close, ")]
record(
    "a_refused_start_names_its_pair",
    len(said) == 1
    and re.fullmatch(
        r"too close, 1\.50e-03 apart and their contact offsets add up to 4\.00e-03: "
        r"vertex 1 of 'Sliver' and vertex 0 of 'Sliver', near \(.*\)", said[0])
    and not ran,
    {"lines": said, "refusal": refusal[-300:]},
)


def apart(app, scene):
    cloth(app, scene, "Upper", 0.08, 0.5, 0.0)
    cloth(app, scene, "Lower", 0.0, 0.0, 0.0)


def lower_the_upper(path, fixed):
    '''Take the tilted sheet down through the flat one.'''
    name = os.path.join(path, "bin", "vert.bin")
    vert = np.fromfile(name, dtype=np.float64).reshape(-1, 3)
    vert[np.asarray(fixed._map_by_name["Upper"]), 1] -= 0.0813
    vert.tofile(name)


text, refusal, ran, fixed = refused("crossing", apart, lower_the_upper)
said = [x for x in text if x.startswith("intersecting: ")]
line = re.compile(r"intersecting: (.*) and (.*), near \((\S+), (\S+), (\S+)\)")
owns = {n: set(np.asarray(fixed._map_by_name[n]).tolist()) for n in ("Upper", "Lower")}
right = []
for m in map(line.fullmatch, said):
    sides = [SIDE.fullmatch(m.group(k)) for k in (1, 2)] if m else [None]
    right.append(
        all(sides)
        and {s.group(4) for s in sides} == {"Upper", "Lower"}
        and all(set(map(int, s.group(3).split("-"))) <= owns[s.group(4)] for s in sides)
        and abs(float(m.group(4))) < 0.02
        and max(abs(float(m.group(3))), abs(float(m.group(5)))) < 0.11
    )
record("a_refused_start_names_what_crosses", said and all(right) and not ran,
       {"lines": said[:4], "count": len(said), "refusal": refusal[-300:]})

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
    marker = [x for x in proc.stdout.splitlines() if x.startswith("PPFRESULT")]
    if not marker:
        return r.failed([
            "probe produced no result marker; "
            f"rc={proc.returncode} stderr={proc.stderr[-1500:]!r}"
        ])
    cases = json.loads(marker[-1][len("PPFRESULT"):])
    return r.report_named_checks(cases, label="limiting pair")
