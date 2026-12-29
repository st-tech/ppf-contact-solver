# File: scenarios/bl_examples_populate_part4.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Share 4 of 4 of ``bl_examples_populate``: it populates the examples that
# fall to this share. See ``bl_examples_populate`` for what it checks.

from __future__ import annotations

from . import _runner as r
from . import bl_examples_populate as base

NEEDS_BLENDER = True
BACKENDS = ("real",)
ON_DEMAND = True

SHARD = (3, 4)


def build_driver(ctx: r.ScenarioContext) -> str:
    return base.build_driver(ctx, SHARD)


def run(ctx: r.ScenarioContext) -> dict:
    return base.run(ctx)
