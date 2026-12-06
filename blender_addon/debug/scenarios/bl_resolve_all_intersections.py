# File: scenarios/bl_resolve_all_intersections.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A, B and C of Resolve All Intersections: three tangled scenes go through
# Transfer, each refused by the solver build before the run and READY after.
#
# The sections, the scenes and the helpers are in
# `_resolve_all_intersections.py`.

from __future__ import annotations

from . import _resolve_all_intersections as rai
from . import _runner as r


NEEDS_BLENDER = True

# RUNS ON THE REAL BACKEND, established by RUNNING it against a CPU build.
BACKENDS = ("real",)


def build_driver(ctx: r.ScenarioContext) -> str:
    return rai.build_driver(ctx, "ABC")


run = rai.run
