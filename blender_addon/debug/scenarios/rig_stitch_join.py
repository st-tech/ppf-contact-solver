# File: scenarios/rig_stitch_join.py
# Code: Claude Code
# License: GPL-3.0-or-later
#
# Closed stitches that become shared vertices during a run (`stitch-join-time`).
#
# NO BLENDER. The scene is authored through `frontend` directly, in a
# SUBPROCESS, for the reason `rig_rod_fixed_clamp` states.
#
# A strip in two halves starts 2 cm open, is sewn shut by 0.3 s and joined at
# 0.4 s, frame 24.
#
# Subtests:
#   joins, joins_in_one_object
#         the frames up to the join are those of the run that only sews; after it
#         the seam's two vertices are one, and every frame keeps its vertices.
#   moves_on
#         the cloth moves on at the join as before it: no frame jumps.
#   open_stitch_stays
#         a stitch held open joins nothing, and the ones beside it do.
#   joins_as_it_closes, resumes_between_joins
#         asked before the seam has closed, each stitch joins once it has, and a
#         checkpoint of between two joins goes on as the run did.
#   rests_folded, rests_folded_the_other_way
#         a joined seam with a bend angle comes to rest where the same seam
#         welded before the run with that angle does.
#   last_stitch_bends, last_stitch_bends_resumes
#         a stitch held open whose neighbors have joined, in a seam that bends
#         as cloth, goes on as a stitch.
#   cloth_between_stays
#         stitches with a sheet between their ends stay stitches.
#   keeps_folds, keeps_bend_friction
#         a fold pressed in before the join, by plasticity or held by friction, is
#         the one of the run that only sews just after it. The stitches bend
#         as cloth there, as the joined seam does.
#   resumes_from_<frame>
#         a checkpoint of before and of after the join gives the same frames
#         (exactly on the CPU, to 0.2 mm on a GPU, whose runs differ by themselves).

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

app = App.create("rig_stitch_join")
cases = {}


def record(name, ok, **details):
    cases[name] = {"ok": bool(ok), "details": details}


N, M, H = 8, 5, 0.01
def grid(n, x0=0.0, hole=None):
    V = np.array([[x0+i*H, 0.0, (j-(M-1)/2)*H] for i in range(n+1) for j in range(M)]); F = []
    for i in range(n):
        for j in range(M-1):
            a, b = i*M+j, (i+1)*M+j; F += [[a,a+1,b],[b,a+1,b+1]] if (i+j)%2 else [[a,a+1,b+1],[a,b+1,b]]
    return V, np.array(F)
for n in ("left", "right"): app.asset.add.tri(n, *grid(N))
A, FA = grid(4)
app.asset.add.tri("across", A[:, [1, 0, 2]] * [1, 1, 2] - [0, 0.02, 0], FA)
A, FA = grid(N); B, FB = grid(N, N*H+0.02)
app.asset.add.tri("both", np.concatenate([A, B]), np.concatenate([FA, FB+len(A)]))
last, first = [N*M+j for j in range(M)], list(range(M))
app.asset.add.stitch("own", (np.array([[a]*3+[len(A)+b]*3 for a, b in zip(last, first)]), np.array([[1.,0,0,1,0,0]]*M)))
def cloth(o):
    o.param.set("density", 0.2).set("bend", 5.0).set("contact-gap", 1e-3).set("strain-limit", 0.05)
def build(name, how, one=False, fold=False, wide=None, rub=False, between=False, late=False, angle=None, bends=False):
    s = app.scene.create(name)
    if between:
        s.add("across", "across").at(N * H + 0.0015, 0, 0).pin()
        s.select("across").param.set("contact-gap", 1e-3)
    if one:
        o = s.add("both", "both").at(0, 0, 0); cloth(o); o.stitch("own"); o.pin(first + [M+j for j in first])
        if how == "join": o.param.set("stitch-join", 1.0)
    else:
        for n, x in (("left", 0.0), ("right", N*H+(0.0 if how == "weld" else 0.02))):
            o = s.add(n, n).at(x, 0, 0); cloth(o)
            if rub:
                o.param.set("bend-friction", 40.0)
            elif fold:
                o.param.set("bend-plasticity", 1e3).set("bend-plasticity-threshold", 0.0)
        s.select("left").pin(list(range(2*M)))
        if late:
            s.select("right").pin([first[-1]]).unpin(0.5)
        rows = np.array([[a]*3+[b]*3 for a, b in zip(last, first)])
        kw = {"rest_length": np.array([1e-3]*(M-1)+[wide])} if wide else {}
        if angle is not None: kw["bend_angle"] = angle
        s.cross_stitch("left", "right", rows, np.array([[1.,0,0,1,0,0]]*M), join=how == "join", weld=how == "weld", bend=fold or bends, **kw)
        if fold:
            tip = [N*M+j for j in range(M)]
            p = s.select("right").pin(tip)
            V = np.asarray(app.asset.fetch.get("right")["V"])[tip]
            p.move_to(V + np.array([-0.09, 0.03, 0.0]), t_start=0.0, t_end=0.35).unpin(0.38)
    return s.build()
def session(fixed, how, when=0.4):
    x = app.session.create(fixed)
    x.param.set("frames", 50).set("fps", 60).set("dt", 0.005).set("isotropic-air-friction", 2e-5).set("auto-save", 6).set("keep-states", 20)
    x.param.set("stitch-closing", 1.0); x.param.dyn("stitch-closing").time(0.3).change(0.0)
    if how == "join": x.param.set("stitch-join-time", when)
    return x.build()
def frames(x): return [x.get.vertex(f)[0].copy() for f in range(50)]
def ids(f): return {k: np.asarray(v) for k, v in f._map_by_name.items()}
def bend(P, m):  # angle between the first and last cell of the right piece, degrees
    c = [P[m["right"][k*M+2]] for k in range(N+1)]; d = np.diff(c, axis=0); d /= np.linalg.norm(d, axis=1)[:, None]
    return float(np.degrees(np.arccos(np.clip((d[:-1]*d[1:]).sum(1), -1, 1))).sum())

def solve(name, how, when=0.4, **kind):
    fixed = build(name, how, **kind)
    x = session(fixed, how, when)
    x.start(blocking=True)
    return x, frames(x), ids(fixed)


def report(x):
    with open(os.path.join(x.info.path, "output", "stitch_join.json")) as handle:
        got = json.load(handle)
    return got["stitches"], got["joined"], [
        (s["cross_stitch"], s["open"], s["unsound"], s["blocked"]) for s in got["left"]]


def gap(P, a, b):
    return [float(np.linalg.norm(p[a] - p[b], axis=1).max()) for p in P]


def step(P, k):
    return float(np.linalg.norm(P[k] - P[k - 1], axis=1).max())


_, sewn, m = solve("sewn", "sewn")
x, P, m = solve("join", "join")
g = gap(P, m["left"][last], m["right"][first])
same = max(np.abs(p - q).max() for p, q in zip(P[:24], sewn[:24]))
record("joins", same < 1e-5 and g[23] > 5e-4 and max(g[25:]) == 0.0 and {len(p) for p in P} == {len(P[0])}
       and report(x) == (M, M, []),
       before=g[23], after=max(g[25:]), apart=float(same))
# Half the seam's gap is what closing it moves a vertex by.
record("moves_on", step(P, 25) < step(sewn, 25) + 0.75 * g[23], moved=step(P, 25), sewn=step(sewn, 25))

x, P, m = solve("own", "join", one=True)
g = gap(P, m["both"][last], m["both"][len(A) + np.array(first)])
record("joins_in_one_object", g[23] > 5e-4 and max(g[25:]) == 0.0 and report(x) == (M, M, []), before=g[23], after=max(g[25:]))

x, P, m = solve("wide", "join", wide=0.008)
apart = np.linalg.norm(P[49][m["left"][last]] - P[49][m["right"][first]], axis=1)
record("open_stitch_stays", apart[:4].max() == 0.0 and abs(apart[4] - 0.008) < 2e-4
       and report(x) == (M, M - 1, [(0, [4], [], [])]), apart=apart.tolist(), report=report(x))

x, P, m = solve("last", "join", wide=0.008, bends=True)
apart = np.linalg.norm(P[49][m["left"][last]] - P[49][m["right"][first]], axis=1)
record("last_stitch_bends", apart[:4].max() == 0.0 and abs(apart[4] - 0.008) < 5e-4
       and report(x) == (M, M - 1, [(0, [4], [], [])]), apart=apart.tolist(), report=report(x))
x.resume(41, blocking=True)
off = float(np.abs(P[-1] - frames(x)[-1]).max())
record("last_stitch_bends_resumes", off < 1e-3, off=off)

# Asked long before the seam has closed, with its last corner held off until 0.5 s.
x, P, m = solve("early", "join", when=0.05, late=True)
left, right = m["left"][last], m["right"][first]
when = [next((k for k in range(50) if (P[k][left[j]] == P[k][right[j]]).all()), None) for j in range(M)]
together = None not in when and all((p[left[j]] == p[right[j]]).all() for j in range(M) for p in P[when[j]:])
record("joins_as_it_closes", together and max(when[:2]) < 30 < when[4] and report(x) == (M, M, []), frames=when)
at = 6 * ((max(when) + min(when)) // 12 + 1) - 1
x.resume(at, blocking=True)
# The corner snaps shut, so two runs of a GPU part for a moment there and meet
# again at rest.
off = float(np.abs(P[-1] - frames(x)[-1]).max())
record("resumes_between_joins", min(when) < at < max(when) and off < 1e-3, at=at, off=off)

def seam_bend(P, m):  # signed, degrees, positive toward the normals
    p, q, r = P[m["left"][(N-1)*M+2]], 0.5 * (P[m["left"][last[2]]] + P[m["right"][first[2]]]), P[m["right"][M+2]]
    u, v = q - p, r - q
    return float(np.degrees(np.arctan2(u[0]*v[1] - u[1]*v[0], u[0]*v[0] + u[1]*v[1])))


for label, angle in (("rests_folded", 70.0), ("rests_folded_the_other_way", -70.0)):
    _, W, own = solve(label + "_weld", "weld", angle=angle)
    welded = seam_bend(W[49], own)
    x, P, m = solve(label, "join", angle=angle)
    before, after = seam_bend(P[23], m), seam_bend(P[49], m)
    x.resume(41, blocking=True)
    off = float(np.abs(P[-1] - frames(x)[-1]).max())
    record(label, abs(after - welded) < 3 and abs(before) < 20 < abs(after) and off < 1e-3,
           before=before, after=after, welded=welded, off=off)

x, P, m = solve("between", "join", between=True)
apart = np.linalg.norm(P[49][m["left"][last]] - P[49][m["right"][first]], axis=1)
x0 = N * H + 0.0015
split = float(P[49][m["left"][last], 0].max()) < x0 < float(P[49][m["right"][first], 0].min())
record("cloth_between_stays", split and apart.max() < 0.25 * H and report(x) == (M, 0, [(0, [], [], list(range(M)))]),
       apart=apart.tolist(), report=report(x))

for name, kind in (("keeps_folds", {"fold": True}), ("keeps_bend_friction", {"fold": True, "rub": True})):
    _, sewn, m = solve(name + "_sewn", "sewn", **kind)
    x, P, m = solve(name + "_join", "join", **kind)
    want, got = [[bend(Q[k], m) for k in (23, 26)] for Q in (sewn, P)]
    record(name, want[1] > 30.0 and abs(want[1] - got[1]) < 3.0, sewn=want, joined=got)
    for at in (17, 41):
        x.resume(at, blocking=True)
        off = float(max(np.abs(p - q).max() for p, q in zip(P, frames(x))))
        record(f"{name}_resumes_from_{at}", off < 2e-4, off=off)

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
    return r.report_named_checks(cases, label="stitch join")
