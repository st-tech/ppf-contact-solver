# File: scenarios/bl_tailor_any_frame_part7.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Share 7 of 8 of ``bl_tailor_any_frame``: the same check on the tailor examples
# that fall to this share. See ``bl_tailor_any_frame`` for what it checks.

from __future__ import annotations

from . import _runner as r
from . import bl_tailor_any_frame as base

NEEDS_BLENDER = True
BACKENDS = ("real",)
ON_DEMAND = True

SHARD = (6, 8)


def build_driver(ctx: r.ScenarioContext) -> str:
    return base.build_driver(ctx, SHARD)


def run(ctx: r.ScenarioContext) -> dict:
    return base.run(ctx)
