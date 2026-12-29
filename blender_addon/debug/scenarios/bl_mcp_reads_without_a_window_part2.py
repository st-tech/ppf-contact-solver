# File: scenarios/bl_mcp_reads_without_a_window_part2.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Share 2 of 5 of ``bl_mcp_reads_without_a_window``: the same sweep and the same
# checks, on the cases that fall to this share (every 5-th one, counted
# from position 2). The sweep is split so that each scenario runs in
# seconds on the CI runners; see ``bl_mcp_reads_without_a_window`` for what it checks.

from __future__ import annotations

from . import _runner as r
from . import bl_mcp_reads_without_a_window as base

NEEDS_BLENDER = True
BACKENDS = ("real",)
ON_DEMAND = True
PLATFORMS = ("linux", "win32")
# headless-ok: the driver runs synchronously when there is no event loop.

SHARD = (1, 5)


def build_driver(ctx: r.ScenarioContext) -> str:
    return base.build_driver(ctx, SHARD)


def run(ctx: r.ScenarioContext) -> dict:
    return base.run(ctx)
