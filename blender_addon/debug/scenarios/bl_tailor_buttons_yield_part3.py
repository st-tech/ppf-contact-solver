# File: scenarios/bl_tailor_buttons_yield_part3.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The third share of ``bl_tailor_buttons_yield``: subtests F to J, what
# interrupts a finished view that is being made. See there for what they check.

from __future__ import annotations

from . import _runner as r
from . import bl_tailor_buttons_yield as base

NEEDS_BLENDER = True
NEEDS_EVENT_LOOP = True
BACKENDS = ("real",)


def build_driver(ctx: r.ScenarioContext) -> str:
    return base.build_driver(ctx, 2)


def run(ctx: r.ScenarioContext) -> dict:
    return base.run(ctx)
