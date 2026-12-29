# File: scenarios/bl_mcp_refusal_after_valid_args.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A call refused for ONE bad part writes nothing, though the rest of it was
# valid and had an effect.
#
# ``bl_mcp_refusal_snapshot`` builds its calls from the schema's required
# arguments alone, so a tool that writes its first argument before it reads
# its last is never given a valid first one. Here every accepted write case
# (about a hundred, and ``POISON_ONLY``) is called again with one thing wrong
# (``poison_candidates``): each argument replaced by a value its schema
# excludes, a bad element before and after the valid ones of a list, a bad
# entry beside the valid ones of a dict, every argument the call leaves out
# given a bad value; then the hand-written ``BAD_CASES`` (a dict with one bad
# entry, a ragged nested list, an example whose parameters fail part way, a
# device uuid beside index -1, a frame range backwards, a curve named like a
# mesh). A reply with an error must leave the full snapshot as it was.
#
#   poison_no_refused_wrote   -- no refusal changed the snapshot. Run against
#                                the code before pass 41 it names
#                                populate_example, which cleared the scene's
#                                solver setup and built part of a scene
#                                before a friction mode or an object name it
#                                could not use stopped it.
#   poison_bad_cases_refused  -- every hand-written bad case is refused (a case
#                                in ``ACCEPTED_BY_DESIGN`` is the tool's
#                                documented way with that input). The code
#                                before pass 41 stored set_solver_gpu with a
#                                uuid beside index -1.
#   poison_no_raised, poison_ran -- no handler wrapper raised; the sweep ran.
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
        '            "poison": True,\n'
        '            "dir": tempfile.mkdtemp(prefix="ppf_refuse_")}\n'
    )
    # PPF_SWEEP_FULL=1 runs the whole table (a campaign); a gate step takes
    # the deterministic sample of ``fl.sweep_cases``.
    full = os.environ.get("PPF_SWEEP_FULL") == "1"
    cfg = cfg.replace("FUZZ_CFG = {", "FUZZ_CFG = {\"full\": %r, " % full, 1)
    return cfg + ac.ACCEPT_CASES_SRC + fl.FUZZ_LIB


# This sweep is registered as 6 scenarios (this one and ``bl_mcp_refusal_after_valid_args_part2`` to
# ``_part6``). Each runs every 6-th case of the sweep from its own position
# (``_fuzz_lib.shard``), so together they run every case once, each with the
# checks of the whole.
SHARD = (0, 6)


def build_driver(ctx: r.ScenarioContext, shard: tuple[int, int] = SHARD) -> str:
    return fl.with_shard(_build_driver(ctx), shard)


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 900.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
