# File: scenarios/bl_mcp_staged_tools_interleave_part5.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Share 5 of 5 of ``bl_mcp_staged_tools_interleave``: the staged tool at position 4
# of its list. See ``bl_mcp_staged_tools_interleave`` for what it checks.

from __future__ import annotations

from . import _runner as r
from . import bl_mcp_staged_tools_interleave as base

NEEDS_BLENDER = True
BACKENDS = ("real",)
NEEDS_EVENT_LOOP = True

SHARD = (4, 5)


def build_driver(ctx: r.ScenarioContext) -> str:
    return base.build_driver(ctx, SHARD)


def run(ctx: r.ScenarioContext) -> dict:
    return base.run(ctx)
