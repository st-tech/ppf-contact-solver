# File: scenarios/bl_tick_failures_are_reported.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The add-on's persistent tick runs the frame pump start, the SSH panel refresh,
# the ping-interval sync and the engine step. One that raised was dropped (or
# logged to a logger nobody reads) and the tick went on, so a pump that could
# never start looked like a quiet session. Each failure now reaches the console
# text (get_console_lines) and the timer failure record.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

BACKENDS = ("real",)

NEEDS_BLENDER = True

PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    facade = __import__(pkg + ".core.facade", fromlist=["x"])
    pump = __import__(pkg + ".core.frame_pump", fromlist=["x"])
    tf = __import__(pkg + ".core.timer_failures", fromlist=["x"])
    console = __import__(pkg + ".models.console", fromlist=["console"]).console
    tf.forget_timer_failures()
    original = pump.ensure_modal_running

    def broken():
        raise RuntimeError("pump cannot start (scenario)")

    pump.ensure_modal_running = broken
    try:
        facade._persistent_tick()
    finally:
        pump.ensure_modal_running = original
    failures = tf.timer_failures()
    mcp_check(result, "A_a_pump_that_cannot_start_is_recorded",
              "frame pump start" in failures
              and "cannot start" in failures["frame pump start"]["last"],
              {"failures": failures})
    console.process_messages()
    text = bpy.data.texts.get(console.console_name)
    lines = [] if text is None else [ln.body for ln in text.lines]
    mcp_check(result, "B_and_written_to_the_console_text",
              any("frame pump start" in ln and "cannot start" in ln for ln in lines),
              {"tail": lines[-5:]})
    facade._persistent_tick()
    mcp_check(result, "C_a_tick_that_runs_well_clears_the_site_for_the_next_failure",
              tf.timer_failures()["frame pump start"]["count"] == 1, tf.timer_failures())
    tf.forget_timer_failures()
    # The frame pump's own failures: the same message is shown again after a
    # tick that ran well (a once-per-message set never showed it twice).
    pump._log_pump_error("pump apply failed (scenario)")
    tf.timer_step_ok("frame pump")
    pump._log_pump_error("pump apply failed (scenario)")
    tf.timer_step_ok("frame pump")
    console.process_messages()
    text = bpy.data.texts.get(console.console_name)
    shown = [ln.body for ln in text.lines if "pump apply failed (scenario)" in ln.body]
    mcp_check(result, "D_the_pump_failure_shows_again_after_a_good_tick",
              len(shown) == 2, {"shown": shown})
    tf.forget_timer_failures()
except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""

_DRIVER_TEMPLATE = ml.MCP_LIB + "\nimport traceback\n" + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
