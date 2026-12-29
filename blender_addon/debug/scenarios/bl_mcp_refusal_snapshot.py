# File: scenarios/bl_mcp_refusal_snapshot.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A refused MCP call changes nothing, and a read changes nothing, for EVERY
# tool of tools/list.
#
# The driver is the contract fuzzer in ``_fuzz_lib.py`` in its trimmed mode:
# for each tool it builds, from the tool's input schema alone, the base call
# and a few values the schema excludes (past a bound, outside the enum, the
# wrong type or length, an extra property, a missing or null required one),
# runs them on a fixture with several groups of every type, pins with
# operations, colliders, merge pairs, dynamic parameters, material maps and
# two scenes, and compares a full snapshot of the add-on state, the object
# data, the datablocks and the files before and after each call.
#
#   A. fuzz_no_refused_wrote -- no error reply changed the snapshot. This
#      caught add_pin_operation and add_static_op, which added the entry,
#      measured its fields and removed it again on a refusal, which left the
#      overlay version (every cached overlay's key) bumped by a call that
#      wrote nothing.
#   B. fuzz_no_read_changed -- a tool annotated readOnlyHint changed nothing.
#   C. fuzz_no_raised, fuzz_no_fuzz_error, fuzz_no_fixture_fail -- no handler
#      wrapper raised, and the fixture itself held together.
#   D. fuzz_ran -- the sweep made calls.
#   F. fuzz_no_zero_direction_stored -- no accepted call, the zero vector
#      tried on every three-number argument among them, left a zero-length
#      direction or axis paired with a magnitude, which Transfer refuses
#      (``core.direction_pairs.scene_refusals``, read before and after).
#   I. fuzz_no_reply_not_json -- every reply, accepted or refused, is one the
#      transport can write: json.dumps with allow_nan=False, as
#      http_handler._encode_result does.
#   E. refused_add_op_keeps_overlay_version -- the two cases of A, named.
#   G. fuzz_no_unreadable_name_stored -- every string argument whose name
#      ends in "name" is also given a line break and a bidirectional control
#      ("Bad\nName\u202e"); no accepted call stored a name core.display_names
#      refuses, which the panel's fields could not show or pick.
#   H. fuzz_no_not_english -- what a tool says is English whatever language
#      the artist runs Blender in: the sweep runs with the interface language
#      set to Japanese (and the add-on's Japanese catalog registered), and no
#      string of any reply holds Japanese, Chinese or Korean text. A refusal
#      the panel and a tool share is written by one function, and translated
#      there it answered the MCP client in the artist's language, an error it
#      cannot match against the tool's description. (This was a second
#      scenario running the same sweep, bl_mcp_tool_text_is_english, whose
#      findings digest was this one's: one sweep now reads both.)
#
# Pure UI scenario: no server, no solver, no transfer. The tools that would
# reach outside Blender (a connection, a transfer, a shell, an install, an
# export) are never called by the fuzzer.

from __future__ import annotations

from . import _fuzz_lib as fl
from . import _runner as r

NEEDS_BLENDER = True

# The event-loop hand-back the fuzzer needs after every fixture reset only
# exists with a window; in --background it runs straight through.
# headless-ok: the fuzzer runs synchronously when there is no event loop.

BACKENDS = ("real",)
ON_DEMAND = True

_NAMED = r"""
def NAMED():
    # A generator, like the fuzzer's own steps: it hands the event loop back
    # after the file reset, which is what gives the operators a context.
    reset_file()
    yield
    build_fixture()
    yield
    reg = __import__(pkg + ".mcp.decorators", fromlist=["x"]).get_handler_registry()
    grp = __import__(pkg + ".models.groups", fromlist=["x"])
    state = grp.get_addon_data(bpy.context.scene).state
    cases = []
    before = state.overlay_version
    for tool, args in (
        ("add_pin_operation", {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinA",
                               "op_type": "MOVE_BY", "transition": "NOT_A_MEMBER"}),
        ("add_static_op", {"group_uuid": CTX["static"], "object_name": "Floor",
                           "op_type": "MOVE_BY", "transition": "NOT_A_MEMBER"}),
        ("add_pin_operation", {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinA",
                               "op_type": "SPIN", "delta": [1.0, 2.0, 3.0]}),
        ("add_static_op", {"group_uuid": CTX["static"], "object_name": "Floor",
                           "op_type": "SCALE", "scale_factor": 0.0}),
    ):
        reply = reg[tool]["func"](args)
        cases.append((tool, reply.get("status"), state.overlay_version == before))
    result.setdefault("checks", {})["refused_add_op_keeps_overlay_version"] = {
        "ok": all(s == "error" and kept for _t, s, kept in cases),
        "details": cases,
    }
"""


def _build_driver(ctx: r.ScenarioContext) -> str:
    cfg = (
        "import tempfile\n"
        'FUZZ_CFG = {"tools": None, "out": None, "trim": True,\n'
        '            "english": True, "language": "ja_JP",\n'
        '            "dir": tempfile.mkdtemp(prefix="ppf_fuzz_")}\n'
    )
    # NAMED is defined before the library so its main() runs it first.
    return cfg + _NAMED + fl.FUZZ_LIB


# This sweep is registered as 6 scenarios (this one and ``bl_mcp_refusal_snapshot_part2`` to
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
    verdict = r.report_named_checks(result.get("checks", {}))
    verdict.setdefault("notes", []).append(
        "fuzz_profile: %r" % (result.get("fuzz_profile"),))
    return verdict
