# File: scenarios/bl_resolve_all_intersections_interface.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# I to N of Resolve All Intersections: the panel, the MCP tool and the
# scripting API, a scene with nothing to do, the solve after a
# retriangulated write, and the modal with its Abort.
#
# The sections, the scenes and the helpers are in
# `_resolve_all_intersections.py`.

from __future__ import annotations

from . import _resolve_all_intersections as rai
from . import _runner as r


NEEDS_BLENDER = True

# RUNS ON THE REAL BACKEND, established by RUNNING it against a CPU build.
BACKENDS = ("real",)


def build_driver(ctx: r.ScenarioContext) -> str:
    return rai.build_driver(ctx, "IJKLMN")


run = rai.run
