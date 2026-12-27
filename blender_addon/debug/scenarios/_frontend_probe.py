# File: scenarios/_frontend_probe.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What the frontend-driven material scenarios share: the prelude their probe
# scripts start with, and the subprocess that runs one. A probe runs in a
# subprocess for the reason `rig_rod_fixed_clamp` states.

from __future__ import annotations

import json
import os
import subprocess
import sys

from . import REPO_ROOT_POSIX
from . import _runner as r


PRELUDE = r'''
import json
import os
import sys

import cbor2
import numpy as np

REPO_ROOT = sys.argv[1]
sys.path.insert(0, REPO_ROOT)

from frontend._debug_runtime_ import install_debug_patches
install_debug_patches()

from frontend import App

cases = {}


def record(name, ok, details):
    cases[name] = {"ok": bool(ok), "details": details}


def grid(n, size, height=None):
    """An n by n sheet in the xz plane: vertices (row by row along x) and faces."""
    x, z = np.meshgrid(np.linspace(0, size, n + 1), np.linspace(0, size, n + 1))
    x, z = x.ravel(), z.ravel()
    y = np.zeros_like(x) if height is None else height(x)
    k = (np.arange(n)[:, None] * (n + 1) + np.arange(n)).ravel()
    F = np.r_[np.c_[k, k + n + 1, k + 1], np.c_[k + 1, k + n + 1, k + n + 2]]
    return np.c_[x, y, z], F.astype(np.int32)


def set_or_note(holder, key, value, notes):
    """Set a parameter; a tree that has no such parameter runs without it and says so.

    The checks below are on what the solve did, so such a tree fails them on its
    physics and the note says why.
    """
    try:
        holder.set(key, value)
    except Exception as error:
        notes.setdefault("not_set", []).append(
            "{}: {}: {}".format(key, type(error).__name__, str(error))[:200])


def solve(app, scene, frames, notes, dt=0.01, params=None, optional=None):
    """Run a scene to its end. Returns (fixed scene, session, outcome kind)."""
    fixed = scene.build(quiet=True)
    session = app.session.create(fixed)
    session.param.set("dt", dt).set("frames", frames)
    for key, value in (params or {}).items():
        session.param.set(key, value)
    for key, value in (optional or {}).items():
        set_or_note(session.param, key, value, notes)
    session = session.build()
    try:
        session.start(blocking=True)
    except Exception as error:
        notes["start_raised"] = "{}: {}".format(type(error).__name__, str(error))[:600]
    kind = ""
    status_path = os.path.join(session.info.path, "output", "status.cbor")
    if os.path.isfile(status_path):
        with open(status_path, "rb") as handle:
            outcome = (cbor2.load(handle).get("payload") or {}).get("outcome") or {}
        kind = str(outcome.get("kind", ""))
    return fixed, session, kind


def raw_frame(session, frame):
    with open(os.path.join(session.info.path, "output", "vert_{}.bin".format(frame)), "rb") as handle:
        return handle.read()


def positions(fixed, session, name, frame):
    P = np.frombuffer(raw_frame(session, frame), dtype=np.float32).reshape(-1, 3)
    return P[np.asarray(fixed._map_by_name[name], dtype=int)].astype(np.float64)
'''


def run_probe(ctx: r.ScenarioContext, body: str, label: str) -> dict:
    env = dict(os.environ)
    env["PPF_CTS_DATA_ROOT"] = ctx.workspace
    env["PYTHONPATH"] = REPO_ROOT_POSIX
    # A start ends every other solver it finds. Under `--parallel` those are the
    # solvers of the scenarios beside this one, so it looks only at its own.
    env.setdefault("PPF_SOLVER_SCAN_DESCENDANTS", "1")
    source = PRELUDE + body + '\nprint("PPFRESULT" + json.dumps(cases))\n'
    proc = subprocess.run(
        [sys.executable, "-c", source, REPO_ROOT_POSIX],
        capture_output=True,
        text=True,
        env=env,
        # Several real solves, each paying a solver startup before its frames.
        timeout=max(ctx.timeout, 600.0),
    )
    marker = [line for line in proc.stdout.splitlines() if line.startswith("PPFRESULT")]
    if not marker:
        return r.failed([
            "probe produced no result marker; "
            f"rc={proc.returncode} stderr={proc.stderr[-1500:]!r}"
        ])
    return r.report_named_checks(
        json.loads(marker[-1][len("PPFRESULT"):]), label=label)
