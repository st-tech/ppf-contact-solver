# File: scenarios/bl_mcp_accepted_effects.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# An accepted write call does exactly what it says and nothing else.
#
# ``bl_mcp_refusal_snapshot`` holds the refusals: an error reply changes
# nothing. This is the other half. For about a hundred write tools, spread
# over every handler module and over the group types (shell, solid, rod mesh,
# rod curve, Hair Curves, sand, static, PDRD), the driver rebuilds the
# fuzzer's fixture, calls the tool with valid arguments, and then
#
#   accept_effect_<case>         -- reads the intended change back from bpy
#                                   data (the add-on's records, the vertex
#                                   groups, the object, the actions, the files),
#                                   never from the tool's reply or from its
#                                   read-back sibling tool;
#   accept_only_intended_<case>  -- diffs a full snapshot of the add-on state of
#                                   every scene, the object data, the
#                                   datablock names, the files, the selection
#                                   and the mode before and after, and finds
#                                   every changed path in the case's allowance
#                                   (the call's own records, the overlay
#                                   version, the object colors the groups paint).
#
# The cases are in ``_accept_cases.py``; the fixture and the snapshot are the
# fuzzer's (``_fuzz_lib.py``), so a new field of the add-on state is covered
# by the second check without a line here.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _accept_cases as ac
from . import _fuzz_lib as fl
from . import _runner as r

NEEDS_BLENDER = True

# The event-loop hand-back after every fixture reset only exists with a window;
# in --background the driver runs straight through.
# headless-ok: the driver runs synchronously when there is no event loop.

BACKENDS = ("real",)


def _build_driver(ctx: r.ScenarioContext) -> str:
    cfg = (
        "import tempfile\n"
        'FUZZ_CFG = {"tools": None, "out": None, "trim": True,\n'
        '            "dir": tempfile.mkdtemp(prefix="ppf_accept_")}\n'
    )
    return cfg + ac.ACCEPT_CASES_SRC + fl.FUZZ_LIB


# This sweep is registered as 2 scenarios (this one and ``bl_mcp_accepted_effects_part2`` to
# ``_part2``). Each runs every 2-th case of the sweep from its own position
# (``_fuzz_lib.shard``), so together they run every case once, each with the
# checks of the whole.
SHARD = (0, 2)


def build_driver(ctx: r.ScenarioContext, shard: tuple[int, int] = SHARD) -> str:
    return fl.with_shard(_build_driver(ctx), shard)


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 600.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
