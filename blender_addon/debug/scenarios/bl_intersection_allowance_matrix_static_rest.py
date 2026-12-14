# File: scenarios/bl_intersection_allowance_matrix_static_rest.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The intersection allowance matrix, HELD object a REST-POSE STATIC collider:
# a 1 m grid lying flat at z = 0 in a STATIC group with no animation, under a
# SHELL, SOLID, ROD, SAND or PDRD object dropped from 0.1 m above it, with an
# invisible floor at z = -0.3.
#
# A rest-pose STATIC decodes to a contact-only collision mesh that carries NO
# policy of its own, so its own checkboxes reach nothing, while a dynamic
# object flagged inter-object or inter-group passes through it. For each
# falling type (see `_allowance_matrix.pair_cells`):
#
#   a  no flag                              -> held
#   b  inter-object on the falling group    -> passes
#   c  inter-object on the STATIC group     -> held (reaches nothing)
#   d  inter-group on the falling group     -> passes
#   e  inter-group on the STATIC group      -> held (reaches nothing)
#   f  self on both groups                  -> held (the wrong flag)
#
# There is no g cell: a STATIC group carries Transform operations, not pins,
# so there is no pin item to flag.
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

ALL_CELLS = am.pair_cells("STATIC_REST")


# This matrix is registered as 6 scenarios (this one and ``bl_intersection_allowance_matrix_static_rest_part2`` to
# ``_part6``). Each runs every 6-th cell from its own position
# (``_allowance_matrix.shard_cells``), so together they run every cell once.
SHARD = (0, 6)


def build_driver(ctx: r.ScenarioContext, shard: tuple[int, int] = SHARD) -> str:
    return am.build_driver(am.shard_cells(ALL_CELLS, shard), ctx)


def run(ctx: r.ScenarioContext, shard: tuple[int, int] = SHARD) -> dict:
    return am.run(ctx, am.shard_cells(ALL_CELLS, shard))
