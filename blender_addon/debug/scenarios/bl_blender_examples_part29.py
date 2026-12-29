# File: scenarios/bl_blender_examples_part26.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Share 29 of 29 of ``bl_blender_examples``: the same build, run and fetch, for the
# example script at position 29 of the sorted list of ``examples/blender``.
# See ``bl_blender_examples`` for what it checks.

from __future__ import annotations

from . import _runner as r
from . import bl_blender_examples as base

NEEDS_BLENDER = True
BACKENDS = ("real",)
ON_DEMAND = True

SHARD = (28, 29)


def build_driver(ctx: r.ScenarioContext) -> str:
    return base.build_driver(ctx, SHARD)


def run(ctx: r.ScenarioContext) -> dict:
    return base.run(ctx)
