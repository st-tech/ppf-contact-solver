# File: scenarios/bl_intersection_allowance_matrix_solid_held_part6.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Share 6 of 7 of ``bl_intersection_allowance_matrix_solid_held``: the same cells and the same checks, on the
# cells that fall to this share (every 7-th one, counted from position 6). The
# matrix is split so that each scenario runs in seconds on the CI runners; see
# ``bl_intersection_allowance_matrix_solid_held`` for what it checks.

from __future__ import annotations

from . import _runner as r
from . import bl_intersection_allowance_matrix_solid_held as base

NEEDS_BLENDER = True
BACKENDS = ("real",)
NOT_PARALLELIZABLE = True
ON_DEMAND = True

SHARD = (5, 7)


def build_driver(ctx: r.ScenarioContext) -> str:
    return base.build_driver(ctx, SHARD)


def run(ctx: r.ScenarioContext) -> dict:
    return base.run(ctx, SHARD)
