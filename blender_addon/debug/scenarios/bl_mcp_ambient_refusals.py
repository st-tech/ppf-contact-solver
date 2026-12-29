# File: scenarios/bl_mcp_ambient_refusals.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A refused call and a read leave the artist's ambient state as it was,
# whatever it was set to.
#
# The contract fuzzer in its trimmed mode (every tool, the base call and the
# values its schema excludes; the snapshot before and after each, an error
# reply or a readOnlyHint tool changing nothing) runs on a fixture whose ambient state is rich and unlike its defaults
# (``ambient_prep``): three meshes in ONE Edit Mode session of which one is
# not selected, a vertex selected in the edit mesh, a 3D cursor off the
# origin, the active layer collection a child collection, a hidden object, an
# active vertex group, shape key, material slot and UV layer that are not the
# first, text on the clipboard, a timeline resting between two frames. The
# snapshot's ``ambient`` section reads all of it, so a tool that takes an
# object out of the session and puts back only the selected ones, or moves
# the cursor or the subframe, fails ``fuzz_no_refused_wrote`` or
# ``fuzz_no_read_changed``. (A refused create_vertex_group once took an
# unselected object out of such a session and left it in Object Mode.)
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _fuzz_lib as fl
from . import _runner as r

NEEDS_BLENDER = True

# headless-ok: the driver runs synchronously when there is no event loop.

BACKENDS = ("real",)
ON_DEMAND = True


def _build_driver(ctx: r.ScenarioContext) -> str:
    cfg = (
        "import tempfile\n"
        'FUZZ_CFG = {"tools": None, "out": None, "trim": True, "ambient": "edit",\n'
        '            "dir": tempfile.mkdtemp(prefix="ppf_ambient_ref_")}\n'
    )
    return cfg + fl.FUZZ_LIB


# This sweep is registered as 6 scenarios (this one and ``bl_mcp_ambient_refusals_part2`` to
# ``_part6``). Each runs every 6-th case of the sweep from its own position
# (``_fuzz_lib.shard``), so together they run every case once, each with the
# checks of the whole.
SHARD = (0, 6)


def build_driver(ctx: r.ScenarioContext, shard: tuple[int, int] = SHARD) -> str:
    return fl.with_shard(_build_driver(ctx), shard)


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 600.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
