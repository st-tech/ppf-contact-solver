# File: scenarios/bl_mcp_sequence_fuzz.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Stateful, seeded SEQUENCES of tool calls with undo, redo, scene switches,
# save and reload, add-on disable and enable, server stop and start, Edit Mode
# and edits made through bpy behind the tools' backs, each step judged by the
# invariants of ``_seq_fuzz_lib``. This scenario runs a few fixed seeds in
# about two minutes, then the fixed scripts (one of them every file-level
# step: Save As, Save Copy, Revert, File New, Recover, Append, Link, Scene >
# Copy and a chain of undos); the long runs (thousands of sequences) set
# PPF_SEQ_SEEDS="a-b" and PPF_SEQ_OUT=<file> and run outside the gate.
#
# A violation is shrunk to a minimal step list, which is in the failing
# check's details and in the PPF_SEQ_OUT file. To replay one, give its
# "steps" to ``run_steps(steps, True, ...)`` of the library (see its header).
#
# Pure UI scenario: no solver, no transfer; the MCP server runs on a free port.

from __future__ import annotations

import os

from . import _fuzz_lib as fl
from . import _mcp_lib as ml
from . import _runner as r
from . import _seq_fuzz_lib as sl

NEEDS_BLENDER = True

# Loading a file, disabling the add-on and the server's requests need the
# event loop (DEFERRED).
NEEDS_EVENT_LOOP = True

PLATFORMS = ("linux", "win32")

BACKENDS = ("real",)
ON_DEMAND = True

# The gate's seeds: fixed, so a failure is the same on every machine.
GATE_SEEDS = tuple(range(11, 23))


def _seeds() -> list[int]:
    text = os.environ.get("PPF_SEQ_SEEDS", "")
    if not text:
        return list(GATE_SEEDS)
    out: list[int] = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        out.extend(range(int(lo), int(hi or lo) + (1 if hi else 1)))
    return out


def _build_driver(ctx: r.ScenarioContext) -> str:
    seq = {
        "seeds": _seeds(),
        "min": int(os.environ.get("PPF_SEQ_MIN", "20")),
        "max": int(os.environ.get("PPF_SEQ_MAX", "60")),
        "out": os.environ.get("PPF_SEQ_OUT") or None,
        "http": True,
        "shrink": os.environ.get("PPF_SEQ_SHRINK", "1") == "1",
        "seconds": float(os.environ.get("PPF_SEQ_SECONDS", "0")) or None,
        "conc_rate": float(os.environ.get("PPF_SEQ_CONC", "1")),
        # File-level steps (Save As, Revert, File New, Append, Scene copy, an
        # undo chain) in the random walks: off for the gate's seeds, which
        # run the fixed "file_ops" script instead; the long runs turn it on.
        "file_rate": float(os.environ.get("PPF_SEQ_FILE", "0")),
        "scripts": os.environ.get("PPF_SEQ_SCRIPTS", "1") == "1",
    }
    if os.environ.get("PPF_SEQ_JOBLOG"):
        seq["joblog"] = os.environ["PPF_SEQ_JOBLOG"]
    if os.environ.get("PPF_SEQ_TRAIL"):
        # Every step, written before it runs: what a crashed Blender leaves.
        seq["trail"] = os.environ["PPF_SEQ_TRAIL"]
    if os.environ.get("PPF_SEQ_REPLAY"):
        # A findings file (JSON lines) whose "steps" are replayed as they are.
        seq["replay"] = os.environ["PPF_SEQ_REPLAY"]
    cfg = (
        "import tempfile\n"
        'FUZZ_CFG = {"tools": None, "out": None, "trim": True, "seq": %r,\n'
        '            "dir": tempfile.mkdtemp(prefix="ppf_seq_")}\n' % (seq,)
    )
    return cfg + ml.MCP_LIB + sl.SEQ_LIB + fl.FUZZ_LIB


# This sweep is registered as 4 scenarios (this one and ``bl_mcp_sequence_fuzz_part2`` to
# ``_part4``). Each runs every 4-th case of the sweep from its own position
# (``_fuzz_lib.shard``), so together they run every case once, each with the
# checks of the whole.
SHARD = (0, 4)


def build_driver(ctx: r.ScenarioContext, shard: tuple[int, int] = SHARD) -> str:
    return fl.with_shard(_build_driver(ctx), shard)


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 1800.0))
    if err is not None:
        return err
    checks = dict(result.get("checks", {}))
    for i, rec in enumerate(result.get("replay", [])):
        checks["seq_replay_%d_seed_%s_%s" % (i, rec.get("seed"), rec.get("kind"))] = (
            {"ok": rec.get("again") is None, "details": rec.get("again")})
    return r.report_named_checks(checks)
