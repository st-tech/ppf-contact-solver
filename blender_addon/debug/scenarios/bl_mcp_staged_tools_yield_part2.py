# File: scenarios/bl_mcp_staged_tools_yield_part2.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Share 2 of 3 of ``bl_mcp_staged_tools_yield``: subtests A, B, C and E on the tools and
# refusal cases that fall to this share (every 3rd one, counted from position
# 2). See ``bl_mcp_staged_tools_yield`` for what they check.

from __future__ import annotations

from . import _runner as r
from . import bl_mcp_staged_tools_yield as base

NEEDS_BLENDER = True
BACKENDS = ("real",)
NEEDS_EVENT_LOOP = True

SHARD = (1, 3)


def build_driver(ctx: r.ScenarioContext) -> str:
    return base.build_driver(ctx, SHARD)


def run(ctx: r.ScenarioContext) -> dict:
    return base.run(ctx)
