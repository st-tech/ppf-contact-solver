# File: scenarios/bl_nodes_examples_part2.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Share 2 of 4 of ``bl_nodes_examples``: the same checks on the example scripts
# that fall to this share. See ``bl_nodes_examples`` for what it checks.

from __future__ import annotations

from . import _runner as r
from . import bl_nodes_examples as base

NEEDS_BLENDER = True
BACKENDS = ("real",)
ON_DEMAND = True

SHARD = (1, 4)


def build_driver(ctx: r.ScenarioContext) -> str:
    return base.build_driver(ctx, SHARD)


def run(ctx: r.ScenarioContext) -> dict:
    return base.run(ctx, SHARD)
