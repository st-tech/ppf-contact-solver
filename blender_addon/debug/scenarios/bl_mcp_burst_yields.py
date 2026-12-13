# File: scenarios/bl_mcp_burst_yields.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The interface keeps turning while MCP calls queued together run.
#
# The timer ran every queued call in one tick, so a client that posted several
# held the interface for the sum of them. It now returns once its share of the
# tick is spent. Each call is slowed here, and the event loop must tick between
# them. ``bl_mcp_timer_follows_calls`` checks the same split headless.
#
# Subtests:
#   A. ticks_between_calls: every call of a burst is followed by a turn of the
#      event loop, and all answer, in order.
#   B. ticks_while_one_is_canceled: a call withdrawn while it waits never runs
#      and the others still do, with the interface turning between them.
#   C. ticks_past_a_call_that_raises: the same when one of them fails.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

# Runs no solve.
BACKENDS = ("real",)

# The subject is Blender's event loop, which `--background` has none of.
NEEDS_EVENT_LOOP = True


_DRIVER_BODY = r"""
import time

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

dh = DriverHelpers(pkg, result)
ts = __import__(pkg + ".mcp.task_system", fromlist=["post_mcp_task"])
CALLS = 4
real_execute = ts._execute_blender_task
ran = []
# The calls done at each turn of the event loop.
seen = []


def slow(task_type, args):
    time.sleep(0.06)
    if args.get("raise"):
        raise ValueError("rig: this call fails")
    ran.append(args["n"])
    return {"status": "success"}


def burst(withdraw=None, fail=None):
    ran.clear()
    seen.clear()
    ids = [ts.post_mcp_task("slow", {"n": n, "raise": n == fail})
           for n in range(CALLS)]
    if withdraw is not None:
        ts.cancel_mcp_task(ids[withdraw])
    answers = {}
    start = time.monotonic()
    wanted = [n for n in range(CALLS) if n != withdraw]
    while len(answers) < len(wanted):
        yield
        seen.append(len(ran))
        for n in wanted:
            if n not in answers:
                ready, answer = ts.try_get_mcp_result(ids[n])
                if ready:
                    answers[n] = answer["status"]
        if time.monotonic() - start > 30.0:
            break
    return answers


def part_way():
    # Turns taken with some of the burst done and some still waiting.
    return len({c for c in seen if 0 < c < max(seen, default=0)})


def script():
    ts._execute_blender_task = slow
    try:
        answers = yield from burst()
        dh.record("A_ticks_between_calls",
                  ran == [0, 1, 2, 3] and part_way() == CALLS - 1
                  and set(answers.values()) == {"success"},
                  {"ran": ran[:], "seen": seen[:], "answers": answers})
        answers = yield from burst(withdraw=2)
        dh.record("B_ticks_while_one_is_canceled",
                  ran == [0, 1, 3] and part_way() == 2
                  and sorted(answers) == [0, 1, 3],
                  {"ran": ran[:], "seen": seen[:], "answers": answers})
        answers = yield from burst(fail=1)
        dh.record("C_ticks_past_a_call_that_raises",
                  ran == [0, 2, 3] and part_way() >= 2
                  and answers == {0: "success", 1: "error", 2: "success",
                                  3: "success"},
                  {"ran": ran[:], "seen": seen[:], "answers": answers})
    finally:
        ts._execute_blender_task = real_execute


_steps = script()


def DEFERRED():
    try:
        next(_steps)
        return 0.005
    except StopIteration:
        return None
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
