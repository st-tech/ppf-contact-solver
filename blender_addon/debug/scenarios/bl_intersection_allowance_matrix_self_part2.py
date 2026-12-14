# File: scenarios/bl_intersection_allowance_matrix_self_part2.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Share 2 of 3 of ``bl_intersection_allowance_matrix_self``: the same cells and the same checks, on the
# cells that fall to this share (every 3-th one, counted from position 2). The
# matrix is split so that each scenario runs in seconds on the CI runners; see
# ``bl_intersection_allowance_matrix_self`` for what it checks.

from __future__ import annotations

from . import _runner as r
from . import bl_intersection_allowance_matrix_self as base

NEEDS_BLENDER = True
BACKENDS = ("real",)
NOT_PARALLELIZABLE = True
ON_DEMAND = True

SHARD = (1, 3)


def build_driver(ctx: r.ScenarioContext) -> str:
    return base.build_driver(ctx, SHARD)


def run(ctx: r.ScenarioContext) -> dict:
    return base.run(ctx, SHARD)
