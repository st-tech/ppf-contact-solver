# File: scenarios/rig_weld_corner.py
# Code: Claude Code
# License: GPL-3.0-or-later
#
# Three sheets meet in one corner: left and right welded, right and top welded,
# left and top stitched along an edge that ends in that corner. Once the welds
# are resolved, both ends of the corner's stitch are one point.
#
# NO BLENDER. The scene is authored through `frontend` directly, in a
# SUBPROCESS, for the reason `rig_rod_fixed_clamp` states.
#
# Subtests:
#   runs_<seam>
#         with a plain and with a bending stitch the scene runs to its last
#         frame, and only the corner's stitch is left out.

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

app = App.create("rig_weld_corner")
cases = {}
FRAMES, N = 4, 4


def sheet(x0, width, columns, y):
    V = np.array([[x0 + width * i / columns, y(x0 + width * i / columns) + j / N, 0.0]
                  for i in range(columns + 1) for j in range(N + 1)])
    F = []
    for i in range(columns):
        for j in range(N):
            a, b = i * (N + 1) + j, (i + 1) * (N + 1) + j
            F += [[a, b, b + 1], [a, b + 1, a + 1]]
    return V, np.array(F, dtype=np.uint32)


# Left and right lie side by side under y = 0; top lies over both. Its lower
# edge leaves 1 mm to the left sheet, which is stitched and not welded.
left = sheet(-1.0, 1.0, N, lambda x: -1.0)
right = sheet(0.0, 1.0, N, lambda x: -1.0)
top = sheet(-1.0, 2.0, 2 * N, lambda x: 0.001 * max(-x, 0.0) * N)
for name, (V, F) in (("left", left), ("right", right), ("top", top)):
    app.asset.add.tri(name, V, F)

up = [i * (N + 1) + N for i in range(N + 1)]          # the far row of left and right
low = [i * (N + 1) for i in range(2 * N + 1)]         # the near row of top
side = list(range(N + 1))                             # right's near column
far = [N * (N + 1) + j for j in range(N + 1)]         # left's far column
for label, bend in (("plain", False), ("bending", True)):
    scene = app.scene.create()
    for name in ("left", "right", "top"):
        part = scene.add(name)
        part.param.set("bend", 1.0)
        if name == "left":
            part.pin([0, N])

    def stitch(a, b, rows_a, rows_b, **kwargs):
        scene.cross_stitch(a, b, [[x, x, x, y, y, y] for x, y in zip(rows_a, rows_b)],
                           [[1, 0, 0, 1, 0, 0]] * len(rows_a), **kwargs)

    stitch("left", "right", far, side, weld=True)
    stitch("right", "top", up, low[N:], weld=True)
    stitch("left", "top", up, low[:N + 1], bend=bend)
    try:
        fixed = scene.build(quiet=True)
        session = app.session.create(fixed, label)
        session.param.set("frames", FRAMES).set("dt", 0.01).set("fps", 30)
        session = session.build()
        session.start(blocking=True)
        last = os.path.join(session.info.path, "output", f"vert_{FRAMES}.bin")
        ran = os.path.exists(last) and bool(np.isfinite(np.fromfile(last, dtype=np.float32)).all())
        kept = len(fixed._stitch_ind)
        cases[f"runs_{label}"] = {"ok": ran and kept == N, "details": {"ran": ran, "stitches": kept, "want": N}}
    except Exception as exc:
        cases[f"runs_{label}"] = {"ok": False, "details": {"error": str(exc)[-600:]}}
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
            "probe produced no result marker; "
            f"rc={proc.returncode} stderr={proc.stderr[-800:]!r}"
        ])
    cases = json.loads(marker[-1][len("PPFRESULT"):])
    return r.report_named_checks(cases, label="welded corner cases")
