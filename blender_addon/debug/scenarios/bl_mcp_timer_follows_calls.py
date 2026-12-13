# File: scenarios/bl_mcp_timer_follows_calls.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The timer that runs MCP calls comes back quickly while calls are coming.
#
# A call waits for that timer. At the idle 250 ms a client that calls one tool
# after another spent nearly all of its time waiting for it, four calls a
# second however cheap the tool.
#
# Subtests, on the value the timer returns, with the clock of the last call
# moved by hand:
#   A. idle_timer_is_slow: before any call, and long after the last one.
#   B. queued_call_brings_it_back: a call waiting in the queue.
#   C. served_call_keeps_it_quick: the tick that ran a call, and later ticks
#      inside the window.
#   D. a_burst_is_spread_over_ticks: slow calls queued together are not all
#      run in one tick; the rest follow in order.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

# Runs no solve.
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    dh = DriverHelpers(pkg, result)
    ts = __import__(pkg + ".mcp.task_system", fromlist=["post_mcp_task"])
    console = __import__(pkg + ".ui.console", fromlist=["timer_callback"])

    ts._last_served = None
    before = console.timer_callback()
    task_id = ts.post_mcp_task("no_such_tool", {})
    queued = ts.timer_wait_time(0.25)
    served = console.timer_callback()
    ran = ts.try_get_mcp_result(task_id)[0]
    ts._last_served -= ts._BUSY_FOR_S * 0.5
    inside = console.timer_callback()
    ts._last_served -= ts._BUSY_FOR_S
    after = console.timer_callback()
    waits = {"before": before, "queued": queued, "served": served,
             "inside": inside, "after": after}
    dh.record("A_idle_timer_is_slow", before == 0.25 and after == 0.25, waits)
    dh.record("B_queued_call_brings_it_back", queued <= 0.05, waits)
    dh.record("C_served_call_keeps_it_quick",
              ran and served <= 0.05 and inside <= 0.05, waits)

    import time

    order = []

    def slow(task_type, args):
        time.sleep(0.06)
        order.append(args["n"])
        return {"status": "success"}

    ts._execute_blender_task = slow
    ids = [ts.post_mcp_task("slow", {"n": n}) for n in range(4)]
    per_tick = []
    for _ in range(6):
        done = len(order)
        wait = console.timer_callback()
        per_tick.append([len(order) - done, wait <= 0.05])
    dh.record(
        "D_a_burst_is_spread_over_ticks",
        order == [0, 1, 2, 3] and [n for n, _ in per_tick] == [1, 1, 1, 1, 0, 0]
        and all(quick for _, quick in per_tick)
        and all(ts.try_get_mcp_result(i)[0] for i in ids),
        {"order": order, "per_tick": per_tick},
    )
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
