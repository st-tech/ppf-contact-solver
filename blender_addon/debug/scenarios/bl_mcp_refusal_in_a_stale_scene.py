# File: scenarios/bl_mcp_refusal_in_a_stale_scene.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A refused call writes nothing in a scene gone stale, aimed at the wrong
# thing, or busy.
#
# Every accepted write case (``_accept_cases.py``) is called with its
# arguments valid and the SCENE made hostile to it:
# the object it names deleted, taken out of the scene or into another, its
# vertex groups dropped, its mesh replaced by an empty one, in edit mode,
# hidden, carrying a modifier, every padlock closed, the friction and bend
# keyed, a two-frame timeline, the frame far from the start; or the call aimed
# at the wrong thing: its group swapped for each other group (every type,
# another scene, an unknown uuid), its object for each other object (every
# kind, another scene, one with no identifier), its pin for each other pin.
# A reply with an error must leave the full snapshot as it was.
#
#   stale_no_refused_wrote, stale_no_raised, stale_ran
#
# The cases are the valid calls of ``_accept_cases.py`` (the ones
# ``bl_mcp_accepted_effects`` reads back, and ``POISON_ONLY``, valid calls
# with no effect check); the fixture and the snapshot are the fuzzer's
# (``_fuzz_lib.py``), whose snapshot also holds collections, view layers,
# material slots, selection flags, shape-key values, materials, texts and the
# window manager's clipboards, so a new field is covered without a line here.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

import os

from . import _accept_cases as ac
from . import _fuzz_lib as fl
from . import _runner as r

NEEDS_BLENDER = True

# The event-loop hand-back after every fixture reset only exists with a window;
# in --background the driver runs straight through.
# headless-ok: the driver runs synchronously when there is no event loop.

BACKENDS = ("real",)
ON_DEMAND = True


def _build_driver(ctx: r.ScenarioContext) -> str:
    cfg = (
        "import tempfile\n"
        'FUZZ_CFG = {"tools": None, "out": None, "trim": True,\n'
        '            "stale": ("objects", "retarget"),\n'
        '            "dir": tempfile.mkdtemp(prefix="ppf_refuse_")}\n'
    )
    # PPF_SWEEP_FULL=1 runs the whole table (a campaign); a gate step takes
    # the deterministic sample of ``fl.sweep_cases``.
    full = os.environ.get("PPF_SWEEP_FULL") == "1"
    cfg = cfg.replace("FUZZ_CFG = {", "FUZZ_CFG = {\"full\": %r, " % full, 1)
    return cfg + ac.ACCEPT_CASES_SRC + fl.FUZZ_LIB


# This sweep is registered as 36 scenarios (this one and ``bl_mcp_refusal_in_a_stale_scene_part2`` to
# ``_part36``). Each runs every 36-th case of the sweep from its own position
# (``_fuzz_lib.shard``), so together they run every case once, each with the
# checks of the whole.
SHARD = (0, 36)


def build_driver(ctx: r.ScenarioContext, shard: tuple[int, int] = SHARD) -> str:
    return fl.with_shard(_build_driver(ctx), shard)


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 900.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
