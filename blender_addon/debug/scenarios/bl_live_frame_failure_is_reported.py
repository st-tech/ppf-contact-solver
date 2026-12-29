# File: scenarios/bl_live_frame_failure_is_reported.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A frame that cannot be applied is reported, whatever else is under way.
#
# A Fetch All ends in FetchFailed, which the state machine takes only while it
# downloads or applies. A running solve's live frames have no such activity, so
# a failure to apply one reached the console alone, and a refusal that arrived
# while another activity was under way (Update Status, a shell command) was
# dropped.
#
#   A. live_failure_reported: with nothing under way, a frame that fails to
#      apply sets the error and hands the pump the message.
#   B. failure_beside_another_activity_reported: the same while the engine is
#      executing a command, which keeps running.
#   C. fetch_all_still_ends: while a Fetch All applies, the failure ends it and
#      nothing is handed to the pump.
#
# Pure UI scenario: no server, no solver, no transfer. headless-ok.

from __future__ import annotations

from . import _runner as r

BACKENDS = ("real",)

NEEDS_BLENDER = True


_DRIVER_TEMPLATE = r"""
import dataclasses
import traceback
result.setdefault("errors", [])
result.setdefault("checks", {})


def check(name, ok, details):
    result["checks"][name] = {"ok": bool(ok), "details": details}


try:
    client = __import__(pkg + ".core.client", fromlist=["x"])
    facade = __import__(pkg + ".core.facade", fromlist=["x"])
    states = __import__(pkg + ".core.state", fromlist=["x"])
    com = facade.communicator
    engine = facade.engine
    runner = com._runner

    def fail_one(activity):
        engine.tick(runner)
        engine._state = dataclasses.replace(
            engine._state, activity=activity, error="")
        with runner._anim_lock:
            runner._anim_frames[:] = [(7, None, [], None)]
            # A frame that names statistics and brings none raises.
            runner._anim_statistics_manifest = b"not a manifest"
            runner._ensure_fluid_scene = lambda *_: b""
            runner._anim_total = 1
        client.apply_animation()
        engine.tick(runner)
        return (engine.state.activity, engine.state.error,
                client.take_live_refusal())

    Activity = states.Activity
    for name, activity in (
        ("A_live_failure_reported", Activity.IDLE),
        ("B_failure_beside_another_activity_reported", Activity.EXECUTING),
    ):
        after, error, told = fail_one(activity)
        check(name,
              after == activity and "apply:" in error and "apply:" in told,
              {"activity": str(after), "error": error, "told": told})
        engine._state = dataclasses.replace(
            engine._state, activity=Activity.IDLE, error="")
        client._live_refused = ()

    after, error, told = fail_one(Activity.APPLYING)
    check("C_fetch_all_still_ends",
          after == Activity.IDLE and not told,
          {"activity": str(after), "error": error, "told": told})
    with runner._anim_lock:
        runner._anim_statistics_manifest = None
except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    checks = dict(result.get("checks", {}))
    for name in ("A_live_failure_reported",
                 "B_failure_beside_another_activity_reported",
                 "C_fetch_all_still_ends"):
        checks.setdefault(name, {"ok": False, "details": result.get("errors")})
    return r.report_named_checks(checks)
