# File: scenarios/bl_mcp_examples_bounded_part3.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Share 3 of 3 of ``bl_mcp_examples_bounded``: subtest B (every example at the lowest of
# each of its limits) on yarn (part 2) or on every other example (part 3). See
# ``bl_mcp_examples_bounded`` for what it checks.

from __future__ import annotations

from . import _runner as r
from . import bl_mcp_examples_bounded as base

NEEDS_BLENDER = True
BACKENDS = ("real",)

SHARD = 2


def build_driver(ctx: r.ScenarioContext) -> str:
    return base.build_driver(ctx, SHARD)


def run(ctx: r.ScenarioContext) -> dict:
    return base.run(ctx, SHARD)
