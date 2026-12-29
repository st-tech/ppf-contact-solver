# File: scenarios/bl_mcp_undo_every_edit_part2.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Share 2 of 6 of ``bl_mcp_undo_every_edit``: the same sweep and the same
# checks, on the cases that fall to this share (every 6-th one, counted
# from position 2). The sweep is split so that each scenario runs in
# seconds on the CI runners; see ``bl_mcp_undo_every_edit`` for what it checks.

from __future__ import annotations

from . import _runner as r
from . import bl_mcp_undo_every_edit as base

NEEDS_BLENDER = True
BACKENDS = ("real",)
ON_DEMAND = True
PLATFORMS = ("linux", "win32")
NEEDS_EVENT_LOOP = True

SHARD = (1, 6)


def build_driver(ctx: r.ScenarioContext) -> str:
    return base.build_driver(ctx, SHARD)


def run(ctx: r.ScenarioContext) -> dict:
    return base.run(ctx)
