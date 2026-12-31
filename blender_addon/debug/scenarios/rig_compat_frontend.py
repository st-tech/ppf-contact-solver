# File: scenarios/rig_compat_frontend.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Frontend scripts written for a released solver still build and run.
#
# NO BLENDER. The probe drives `frontend` in a subprocess, as the other
# frontend scenarios do.
#
# Subtests:
#   number_forms      a material value given as text or True runs, and warns
#   number_value      it is the number it spells, in a copy of the holder too
#   not_a_number      text no release read is still refused
#   narrow_clearance  a sheet 1e-7 m over a wall starts and runs
#   held_vertex       a loose vertex a stitch or a rigid body holds runs, and warns
#   loose_vertex      one nothing holds is refused by object
#   values_that_ran   cg-max-iter 0, cg-tol 0 and infinite gravity run a static
#                     scene, and warn
#   values_never_ran  values no run started with are refused by name
#   negative_index    an unused asset and a static object's tetrahedra run; a
#                     used face is refused
#   blocked_start     a blocking start beside a running solve raises

from __future__ import annotations

from . import _runner as r
from ._frontend_probe import run_probe

BACKENDS = ("real",)

_PROBE = r'''
import warnings

app = App.create("rig_compat_frontend")
V, F = grid(4, 0.2)
app.asset.add.tri("sheet", V, F)


def sheet_over(height, material=()):
    scene = app.scene.create()
    obj = scene.add("sheet").at(0.0, height, 0.0)
    for key, value in material:
        obj.param.set(key, value)
    if not material:
        scene.add.invisible.wall([0.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    return scene, obj


notes = {}
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    scene, obj = sheet_over(1.0, [("young-mod", "1000.0"), ("strain-limit", True),
                                  ("friction", "0.5")])
    solve(app, scene, 2, notes)
told = [str(w.message) for w in caught if issubclass(w.category, FutureWarning)]
record("number_forms", "start_raised" not in notes and len(told) == 3,
       {"told": told, "notes": notes})

copy = obj.param.copy()
copy.set("friction", False)
record("number_value",
       obj.param.get("young-mod") == 1000.0 and obj.param.get("strain-limit") == 1.0
       and obj.param.get("friction") == 0.5 and copy.get("friction") == 0.0,
       {"values": [obj.param.get(k) for k in ("young-mod", "strain-limit", "friction")]})

refused = ""
try:
    obj.param.set("friction", "rough")
except ValueError as error:
    refused = str(error)
record("not_a_number", "takes a number" in refused, {"refused": refused})

notes = {}
try:
    scene, _ = sheet_over(1e-7)
    solve(app, scene, 2, notes)
except Exception as error:
    notes["refused"] = str(error)[:300]
record("narrow_clearance", not notes, {"notes": notes})


def ran(scene, params=None):
    """(outcome kind or the error, the FutureWarnings) of a short run."""
    notes = {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            _, _, kind = solve(app, scene, 2, notes, params=params)
        except Exception as error:
            kind = "{}: {}".format(type(error).__name__, error)[:300]
    told = [str(w.message) for w in caught if issubclass(w.category, FutureWarning)]
    return notes.get("start_raised", kind), told


def holding(add):
    scene = app.scene.create()
    add(scene)
    return scene


LOOSE = np.vstack([V, [[0.5, 0.0, 0.5]]])
app.asset.add.tri("loose", LOOSE, F)
app.asset.add.stitch("hold", (np.array([[len(V), 0, 0, 0]]),
                              np.array([[1.0, 1.0, 0.0, 0.0]])))
CV = np.array([[x, y, z] for x in (0, .1) for y in (0, .1) for z in (0, .1)], float)
CF = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
               [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]],
              dtype=np.int32)
app.asset.add.tri("cube", np.vstack([CV, [[0.3, 0.3, 0.3]]]), CF)

stitched = ran(holding(lambda s: s.add("loose").stitch("hold")))
rigid = ran(holding(lambda s: s.add("cube").as_pdrd()))
record("held_vertex",
       all(kind == "finished" and told for kind, told in (stitched, rigid)),
       {"stitched": stitched, "rigid": rigid})

loose = ran(holding(lambda s: s.add("loose")))
record("loose_vertex", "'loose' has 1 isolated" in loose[0], {"loose": loose})


def still():
    return holding(lambda s: s.add("sheet").pin())


kept = {key: ran(still(), {key: value}) for key, value in
        (("cg-max-iter", 0), ("cg-tol", 0.0), ("gravity", [0.0, float("-inf"), 0.0]))}
record("values_that_ran",
       all(kind == "finished" and told for kind, told in kept.values()), kept)

refusals = {key: ran(still(), {key: value})[0] for key, value in
            (("fps", 0), ("min-newton-steps", -1), ("cg-max-iter", -1),
             ("gravity", [0.0, float("nan"), 0.0]))}
record("values_never_ran",
       all("'{}' is".format(key) in said for key, said in refusals.items()), refusals)

TV = np.array([[0.0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]])
TF = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.int32)
BAD = np.array([[0, 1, -1]], dtype=np.int32)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    app.asset.add.tri("bad", V, BAD)
    app.asset.add.tet("badtet", TV, TF, np.array([[0, 1, 2, -1]], dtype=np.int32))
unused = ran(holding(lambda s: s.add("sheet").pin()))
static_tet = ran(holding(lambda s: (s.add("badtet").at(0, 1.0, 0).pin(),
                                     s.add("sheet"))))
used = ran(holding(lambda s: s.add("bad")))
record("negative_index",
       unused[0] == "finished" and static_tet[0] == "finished"
       and "index -1" in used[0] and len(caught) == 2,
       {"unused": unused, "static_tet": static_tet, "used": used,
        "told": [str(w.message) for w in caught]})


def built(frames):
    session = app.session.create(sheet_over(1.0)[0].build(quiet=True))
    session.param.set("dt", 0.001).set("frames", frames)
    return session.build()


first = built(3000)
first.start(blocking=False)
running = first.is_running()
said = ""
try:
    first.start(blocking=True)
except RuntimeError as error:
    said = str(error)
first._end_own_run()
record("blocked_start", running and "already running" in said,
       {"running": running, "said": said})
'''


def run(ctx: r.ScenarioContext) -> dict:
    return run_probe(ctx, _PROBE, "rig_compat_frontend")
