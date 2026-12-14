# File: scenarios/bl_stepped_ops_yield_part2.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Share 2 of 4 of ``bl_stepped_ops_yield``: subtests A to E on the operators that fall to
# this share (every 4-th one, counted from position 2). See ``bl_stepped_ops_yield`` for
# what they check.

from __future__ import annotations

from . import _runner as r
from . import bl_stepped_ops_yield as base

NEEDS_BLENDER = True
NEEDS_EVENT_LOOP = True
BACKENDS = ("real",)

SHARD = (1, 4)


def build_driver(ctx: r.ScenarioContext) -> str:
    return base.build_driver(ctx, SHARD)


def run(ctx: r.ScenarioContext) -> dict:
    return base.run(ctx)
