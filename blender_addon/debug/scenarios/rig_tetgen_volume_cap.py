# File: scenarios/rig_tetgen_volume_cap.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# TetGen's two per-object settings, Min Radius-Edge Ratio and Max Tet Volume,
# take effect, and no value of either can make the build worker's TetGen call
# run without end.
#
# TetGen reads its volume cap only under its fixed-volume switch, so Max Tet
# Volume used to be passed and ignored: the panel field and the MCP argument
# did nothing. With the cap applied, a cap far below the mesh's size asks for
# points without end, inside the build worker where a cancel cannot reach the
# C++ call, so the frontend bounds the points TetGen may add
# (MAX_TETGEN_STEINER_POINTS) and refuses a run that reaches the bound.
#
# NO BLENDER. Authored through `frontend` directly, in a subprocess, like
# rig_coincident_contact_pair (importing `frontend` loads the per-tree cdylib).
#
# Subtests:
#   A. max_volume_is_applied
#         a sphere under max_volume 1e-3 has more than twice the tets it has
#         without one (before the fix the two counts were equal).
#   B. a_cap_past_the_point_limit_is_refused
#         max_volume 1e-7 on the same sphere is refused with a ValueError
#         naming the limit, within 60 s.
#   C. the_lowest_ratio_terminates
#         min_ratio 1.0, the field's minimum, builds a finer sphere in
#         bounded time.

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
import sys
import time

REPO_ROOT = sys.argv[1]
sys.path.insert(0, REPO_ROOT)

import numpy as np

from frontend import App
from frontend import _mesh_

cases = {}


def record(name, ok, details):
    cases[name] = {"ok": bool(ok), "details": details}


app = App.create("rig_tetgen_volume_cap")


def tets(sphere, **kwargs):
    start = time.time()
    try:
        _v, _f, tet = sphere.tetrahedralize(backend="tetgen", **kwargs)
        return len(tet), "", time.time() - start
    except Exception as error:
        return None, "{}: {}".format(type(error).__name__, error), time.time() - start


sphere = app.mesh.icosphere(r=1.0, subdiv_count=3)
plain, plain_error, _ = tets(sphere)
capped, capped_error, _ = tets(sphere, max_volume=1e-3)
record("A_max_volume_is_applied",
       plain is not None and capped is not None and capped > 2 * plain,
       {"plain": plain, "capped": capped,
        "errors": [plain_error, capped_error]})

refused, refused_error, took = tets(sphere, max_volume=1e-7)
# None on a tree without the bound, so the check reports instead of raising.
limit = getattr(_mesh_, "MAX_TETGEN_STEINER_POINTS", None)
record("B_a_cap_past_the_point_limit_is_refused",
       limit is not None and refused is None and refused_error.startswith("ValueError")
       and str(limit) in refused_error and took < 60.0,
       {"tets": refused, "error": refused_error, "seconds": round(took, 1),
        "limit": limit})

fine = app.mesh.icosphere(r=1.0, subdiv_count=4)
low, low_error, took = tets(fine, min_ratio=1.0)
default, default_error, _ = tets(fine)
record("C_the_lowest_ratio_terminates",
       low is not None and default is not None and low > default and took < 60.0,
       {"min_ratio_1": low, "default": default, "seconds": round(took, 1),
        "errors": [low_error, default_error]})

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
        timeout=max(ctx.timeout, 300.0),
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
    return r.report_named_checks(cases, label="TetGen volume-cap cases")
