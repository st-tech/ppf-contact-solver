# File: scenarios/bl_mcp_refusal_under_jobs_part13.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Share 13 of 16 of ``bl_mcp_refusal_under_jobs``: the same sweep and the same
# checks, on the cases that fall to this share (every 16-th one, counted
# from position 13). The sweep is split so that each scenario runs in
# seconds on the CI runners; see ``bl_mcp_refusal_under_jobs`` for what it checks.

from __future__ import annotations

from . import _runner as r
from . import bl_mcp_refusal_under_jobs as base

NEEDS_BLENDER = True
BACKENDS = ("real",)
ON_DEMAND = True
# headless-ok: the driver runs synchronously when there is no event loop.

SHARD = (12, 16)


def build_driver(ctx: r.ScenarioContext) -> str:
    return base.build_driver(ctx, SHARD)


def run(ctx: r.ScenarioContext) -> dict:
    return base.run(ctx)
