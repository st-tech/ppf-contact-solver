# File: scenarios/bl_resolve_all_intersections_held.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# D of Resolve All Intersections: a pinned vertex keeps its value, and a mesh
# with shape keys, a shared mesh and a mesh a modifier deforms are held whole.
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
    return rai.build_driver(ctx, "D")


run = rai.run
