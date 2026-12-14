# File: scenarios/bl_mcp_abort_cancels_scene_encode.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# abort_operation reaches the panel's Cancel beside the encode progress bar.
#
# A Transfer, Update Params, Run or Resume started from the panel prepares the
# scene in slices, with Cancel (solver.encode_cancel) beside the bar; an MCP
# client that sees every tool refused with "the scene is being encoded" had no
# way to stop it.
#
#   A. abort_cancels_a_running_encode: with an encode publishing progress the
#      tool is accepted and the encode's cancel flag is set, which the staged
#      operator reads at its next slice.
#   B. abort_with_nothing_in_flight_is_refused: with no encode and nothing in
#      flight it is refused as before and sets nothing.
#   C. a_cancelled_encode_is_not_cancelled_twice: after the encode ended a
#      second call is refused, and the next encode starts uncancelled.
#
# Pure scene scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _runner as r

NEEDS_BLENDER = True

# headless-ok: the encode state is a module global; no event loop is needed.

BACKENDS = ("real",)

_DRIVER = r"""
import bpy, traceback

result.setdefault("errors", [])
result.setdefault("checks", {})


def record(name, ok, details):
    result["checks"][name] = {"ok": bool(ok), "details": details}


try:
    decorators = __import__(pkg + ".mcp.decorators", fromlist=["get_handler_registry"])
    undo_steps = __import__(pkg + ".mcp.undo_steps", fromlist=["run_recorded"])
    encode = __import__(pkg + ".core.encode_progress", fromlist=["begin"])
    registry = decorators.get_handler_registry()

    def abort():
        return undo_steps.run_recorded(
            "abort_operation", registry["abort_operation"]["func"], {})

    encode.begin(3, "Encoding")
    reply = abort()
    flagged = encode.cancel_requested()
    encode.end()
    record("A_abort_cancels_a_running_encode",
           reply.get("status") == "success" and flagged,
           {"reply": reply, "cancel_requested": flagged})

    refused = abort()
    record("B_abort_with_nothing_in_flight_is_refused",
           refused.get("status") == "error"
           and "Nothing in progress" in refused.get("message", "")
           and not encode.cancel_requested(),
           {"reply": refused})

    encode.begin(1, "Encoding again")
    fresh = not encode.cancel_requested()
    encode.end()
    again = abort()
    record("C_a_cancelled_encode_is_not_cancelled_twice",
           fresh and again.get("status") == "error",
           {"fresh": fresh, "again": again})
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    checks = dict(result.get("checks", {}))
    for name in ("A_abort_cancels_a_running_encode",
                 "B_abort_with_nothing_in_flight_is_refused",
                 "C_a_cancelled_encode_is_not_cancelled_twice"):
        checks.setdefault(name, {"ok": False, "details": "not recorded"})
    verdict = r.report_named_checks(checks)
    if result.get("errors"):
        verdict["status"] = "fail"
        verdict.setdefault("violations", []).extend(result["errors"][:2])
    return verdict
