# File: scenarios/bl_tailor_buttons_yield_part2.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The second share of ``bl_tailor_buttons_yield``: subtests A to E on the
# buttons that sew, stitch and fasten, and K, the end of Draw Stitch Line. See there
# for what they check.

from __future__ import annotations

from . import _runner as r
from . import bl_tailor_buttons_yield as base

NEEDS_BLENDER = True
NEEDS_EVENT_LOOP = True
BACKENDS = ("real",)


def build_driver(ctx: r.ScenarioContext) -> str:
    return base.build_driver(ctx, 1)


def run(ctx: r.ScenarioContext) -> dict:
    return base.run(ctx)
