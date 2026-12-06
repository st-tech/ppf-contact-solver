# File: scenarios/bl_resolve_all_intersections_writes.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# E to H of Resolve All Intersections: what a run writes, for objects with a
# transform, under Selected Only, through undo, and from the child process.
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
    return rai.build_driver(ctx, "EFGH")


run = rai.run
