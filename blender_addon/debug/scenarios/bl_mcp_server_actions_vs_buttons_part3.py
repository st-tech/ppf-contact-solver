# File: scenarios/bl_mcp_server_actions_vs_buttons_part3.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Share 3 of 3 of ``bl_mcp_server_actions_vs_buttons``: the same scene, build and run, then the
# sections the base scenario lists for position 3 (its ``SECTIONS``). See
# ``bl_mcp_server_actions_vs_buttons`` for what they check.

from __future__ import annotations

from . import _runner as r
from . import bl_mcp_server_actions_vs_buttons as base

NEEDS_BLENDER = True
BACKENDS = ("real",)
KNOBS = base.KNOBS
NEEDS_EVENT_LOOP = True

SHARD = 2


def build_driver(ctx: r.ScenarioContext) -> str:
    return base.build_driver(ctx, SHARD)


def run(ctx: r.ScenarioContext) -> dict:
    return base.run(ctx, SHARD)
