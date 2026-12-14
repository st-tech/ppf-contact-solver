# File: scenarios/bl_intersection_allowance_matrix_solid_held.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The intersection allowance matrix, HELD object a SOLID: a 1 m x 1 m x 0.1 m
# box whose top is at z = 0, tetrahedralized by the build, fully pinned with a
# 1 mm MOVE_BY so it stays a dynamic object, under a SHELL, SOLID, ROD, SAND
# or PDRD object dropped from 0.1 m above it, with an invisible floor at
# z = -0.3.
#
# For each falling type, seven cells (see `_allowance_matrix.pair_cells`):
#
#   a  no flag                              -> held
#   b  inter-object on the falling group    -> passes
#   c  inter-object on the held group       -> passes
#   d  inter-group on the falling group     -> passes
#   e  inter-group on the held group        -> passes
#   f  self on both groups                  -> held (the wrong flag)
#   g  "Allow Intersections Here" on the
#      held object's pin                    -> passes
#
# The scene, the verdict and the one-cell knob are described in
# `_allowance_matrix.py`.

from __future__ import annotations

from . import _allowance_matrix as am
from . import _runner as r


NEEDS_BLENDER = True

# RUNS ON THE REAL BACKEND, established by RUNNING it on the CPU backend. It
# drives real builds and real solves and reads the simulated positions.
BACKENDS = ("real",)

# Every cell starts a solver process, so it should not share a host with
# another scenario's solver: `frontend.Utils.busy()` scans every process.
NOT_PARALLELIZABLE = True
# Runs only when named (see `_on_demand` in `__init__.py`): the full matrix
# costs about 16 minutes on the CPU backend and about half an hour across the
# Windows shards, and the default set samples it through
# `bl_intersection_allowance_matrix_same_group` and the
# `rig_intersection_allowance_contact*` scenarios. Run the whole family before
# changing the allowance rule or the contact filter.
ON_DEMAND = True

ALL_CELLS = am.pair_cells("SOLID")


# This matrix is registered as 7 scenarios (this one and ``bl_intersection_allowance_matrix_solid_held_part2`` to
# ``_part7``). Each runs every 7-th cell from its own position
# (``_allowance_matrix.shard_cells``), so together they run every cell once.
SHARD = (0, 7)


def build_driver(ctx: r.ScenarioContext, shard: tuple[int, int] = SHARD) -> str:
    return am.build_driver(am.shard_cells(ALL_CELLS, shard), ctx)


def run(ctx: r.ScenarioContext, shard: tuple[int, int] = SHARD) -> dict:
    return am.run(ctx, am.shard_cells(ALL_CELLS, shard))
