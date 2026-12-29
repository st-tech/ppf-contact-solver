# File: scenarios/bl_mcp_examples_bounded_part11.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Share 11 of 11 of ``bl_mcp_examples_bounded``: the entry at this position of its
# ``SHARDS``. See ``bl_mcp_examples_bounded`` for what it checks.

from __future__ import annotations

from . import _runner as r
from . import bl_mcp_examples_bounded as base

NEEDS_BLENDER = True
BACKENDS = ("real",)
ON_DEMAND = True

SHARD = (10, 11)


def build_driver(ctx: r.ScenarioContext) -> str:
    return base.build_driver(ctx, SHARD)


def run(ctx: r.ScenarioContext) -> dict:
    return base.run(ctx)
