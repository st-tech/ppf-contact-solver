# File: scenarios/bl_timer_failures_are_loud.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A repeating timer that raises is reported and keeps running.
#
# Blender drops a timer function that raises and never calls it again. The
# console timer flushed the console outside its try, so one exception there
# ended the timer that runs every MCP tool call; the settle timer ended the
# panel's copy detection the same way. Each fault is injected into the real
# timers of the running Blender, once.
#
#   A. console_flush_failure_keeps_the_timer: after the flush raised, the
#      console timer is still registered, the failure names its step in the
#      console text, and an MCP call over HTTP is still served by the timer.
#   B. settle_failure_keeps_the_timer: after the settle pass raised, the
#      settle timer is still registered, the failure is recorded, and the
#      next tick runs the pass it could not.
#   C. modal_failure_is_cleaned_up: a modal operator of the add-on's async
#      base whose completion test raised is ended through the cleanup a
#      cancel runs (Blender calls no cancel() for a modal that raised), and
#      the failure is recorded under the operator's name, and it is the
#      connection's error (what get_latest_error returns) as well.
#   D. fetch_modal_failure_ends_last_fetch: the Fetch All operator's
#      failure hook records the ERROR outcome get_fetch_status reports as
#      last_fetch (null there reads as a fetch still running).
#   E. repeated_failures_are_bounded: a step failing on every tick is
#      counted, and with a message that changes each tick it is shown
#      at most once in the rate limit window; one that ran well in
#      between is shown again, and a held message is shown on recovery.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

BACKENDS = ("real",)

NEEDS_BLENDER = True

PLATFORMS = ("linux", "win32")

# The driver hands the main thread back to Blender's event loop (DEFERRED).
NEEDS_EVENT_LOOP = True


_DRIVER_BODY = r"""
import json
import threading
import time
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})


def failed(exc):
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())


try:
    port, mcp_mod = mcp_start_server(pkg, mcp_alloc_free_port())
    url = "http://127.0.0.1:%d/mcp" % port
    console_ui = __import__(pkg + ".ui.console", fromlist=["_"])
    console = __import__(pkg + ".models.console", fromlist=["console"]).console
    failures = __import__(pkg + ".core.timer_failures", fromlist=["_"])
    uuids = __import__(pkg + ".core.uuid_registry", fromlist=["_"])

    def ticks(seconds):
        end = time.time() + seconds
        while time.time() < end:
            yield 0.1

    def session():
        # A. the console flush raises once, on the real timer's next tick.
        fired = []
        original = console.process_messages

        def boom():
            fired.append(True)
            del console.process_messages
            raise RuntimeError("injected console flush failure")

        console.process_messages = boom
        waited = 0.0
        while not fired and waited < 5.0:
            waited += 0.1
            yield 0.1
        yield from ticks(1.0)
        registered = bpy.app.timers.is_registered(console_ui.timer_callback)

        body, headers = mcp_build(
            "tools/call", {"name": "get_console_lines", "arguments": {}}, 7)
        box = {}
        thread = threading.Thread(
            target=lambda: box.update(resp=mcp_post(url, body, headers, timeout=12.0)),
            daemon=True)
        thread.start()
        waited = 0.0
        while thread.is_alive() and waited < 15.0:
            waited += 0.1
            yield 0.1
        response = box.get("resp") or {}
        text = response.get("body") or ""
        lines = [line[6:] for line in text.splitlines() if line.startswith("data: ")]
        served = False
        reply = {}
        try:
            reply = mcp_tool_payload(json.loads(lines[-1] if lines else text))
            served = reply.get("status") == "success"
        except Exception as exc:
            reply = {"unreadable": str(exc), "http": response.get("status")}
        recorded = failures.timer_failures().get("console flush", {})
        in_console = any("console flush" in line and "injected" in line
                         for line in reply.get("console_lines", []))
        mcp_check(result, "A_console_flush_failure_keeps_the_timer",
                  bool(fired) and registered and served
                  and recorded.get("count") == 1
                  and "injected console flush failure" in recorded.get("last", "")
                  and in_console,
                  {"fired": bool(fired), "registered": registered,
                   "served": served, "recorded": recorded,
                   "in_console": in_console, "http": response.get("status")})
        if hasattr(console, "process_messages") and "process_messages" in vars(console):
            del console.process_messages

        # B. the settle pass raises once, on the real timer's next tick.
        fired = []
        real_split = uuids._split_shared_uuids

        def split_boom():
            fired.append(True)
            uuids._split_shared_uuids = real_split
            raise RuntimeError("injected settle failure")

        uuids._split_shared_uuids = split_boom
        uuids._settled_key[0] = None
        waited = 0.0
        while not fired and waited < 5.0:
            waited += 0.1
            yield 0.1
        yield from ticks(1.5)
        registered = bpy.app.timers.is_registered(uuids._settle_tick)
        recorded = failures.timer_failures().get("copy settle pass", {})
        settled = uuids._settled_key[0] == uuids._data_key()
        mcp_check(result, "B_settle_failure_keeps_the_timer",
                  bool(fired) and registered and settled
                  and "injected settle failure" in recorded.get("last", ""),
                  {"fired": bool(fired), "registered": registered,
                   "settled_again": settled, "recorded": recorded})

        # C. an async modal operator whose completion test raises.
        async_op = __import__(pkg + ".core.async_op", fromlist=["AsyncOperator"])
        cleaned = []

        class PPF_OT_test_raising_modal(async_op.AsyncOperator):
            bl_idname = "ppf.test_raising_modal"
            bl_label = "Raising modal"

            def is_complete(self):
                raise RuntimeError("injected is_complete failure")

            def cleanup_modal(self, context):
                cleaned.append(True)
                super().cleanup_modal(context)

            def invoke(self, context, event):
                self.setup_modal(context)
                return {"RUNNING_MODAL"}

        bpy.utils.register_class(PPF_OT_test_raising_modal)
        try:
            bpy.ops.ppf.test_raising_modal("INVOKE_DEFAULT")
            waited = 0.0
            while not cleaned and waited < 5.0:
                waited += 0.1
                yield 0.1
            yield from ticks(0.5)
        finally:
            bpy.utils.unregister_class(PPF_OT_test_raising_modal)
        recorded = failures.timer_failures().get(
            "PPF_OT_test_raising_modal modal", {})
        client = __import__(pkg + ".core.client", fromlist=["communicator"])
        local_error = client.communicator.error
        mcp_check(result, "C_modal_failure_is_cleaned_up",
                  bool(cleaned)
                  and "injected is_complete failure" in recorded.get("last", "")
                  and "injected is_complete failure" in (local_error or ""),
                  {"cleaned": bool(cleaned), "recorded": recorded,
                   "local_error": local_error})

        # D. the Fetch All operator's failure hook.
        import types
        jobs = __import__(pkg + ".ui.dynamics.job_outcomes", fromlist=["_"])
        solver_ui = __import__(pkg + ".ui.solver", fromlist=["_"])
        simulation = __import__(pkg + ".mcp.handlers.simulation", fromlist=["_"])
        reported = []
        stand_in = types.SimpleNamespace(
            report=lambda level, text: reported.append((tuple(level), text)))
        jobs.clear_outcome(jobs.FETCH)
        before = jobs.outcomes_on("").get(jobs.FETCH)
        solver_ui.SOLVER_OT_FetchData.on_failure(
            stand_in, bpy.context, "Fetch All Animation failed: injected")
        after = jobs.outcomes_on("").get(jobs.FETCH)
        mcp_check(result, "D_fetch_modal_failure_ends_last_fetch",
                  before is None and (after or {}).get("level") == "ERROR"
                  and "injected" in (after or {}).get("message", "")
                  and bool(reported),
                  {"before": before, "after": after, "reported": reported})
        jobs.clear_outcome(jobs.FETCH)

        # E. repeated failures.
        import io
        import sys as _sys
        site = "repeat-site"
        failures.forget_timer_failures()
        taken = []
        keep = console.messages
        console.messages = taken
        saved_err, _sys.stderr = _sys.stderr, io.StringIO()
        try:
            for i in range(2000):
                failures.report_timer_failure(site, RuntimeError("same"))
            same = sum(1 for m in taken if site in m)
            for i in range(2000):
                failures.report_timer_failure(site, RuntimeError("n=%d" % i))
            changing = sum(1 for m in taken if site in m)
            failures.timer_step_ok(site)
            flushed = sum(1 for m in taken if site in m)
            for i in range(50):
                failures.report_timer_failure(site, RuntimeError("n=%d" % i))
            failures.report_timer_failure(site, RuntimeError("x" * 100000))
            failures.timer_step_ok(site)
            longest = max(len(m) for m in taken)
        finally:
            _sys.stderr = saved_err
            console.messages = keep
        counted = failures.timer_failures().get(site, {})
        mcp_check(result, "E_repeated_failures_are_bounded",
                  same == 1 and changing <= 2 and flushed <= 3
                  and counted.get("count") == 4051 and longest < 600,
                  {"same": same, "changing": changing, "flushed": flushed,
                   "counted": counted.get("count"), "longest": longest})
        failures.forget_timer_failures()

    steps = session()

    def advance():
        try:
            return next(steps)
        except StopIteration:
            pass
        except Exception as exc:
            failed(exc)
        mcp_mod.stop_mcp_server()
        return None

    DEFERRED = advance
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return ml.MCP_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 120.0))
    if err is not None:
        return err
    checks = dict(result.get("checks", {}))
    for name in ("A_console_flush_failure_keeps_the_timer",
                 "B_settle_failure_keeps_the_timer",
                 "C_modal_failure_is_cleaned_up",
                 "D_fetch_modal_failure_ends_last_fetch",
                 "E_repeated_failures_are_bounded"):
        checks.setdefault(name, {"ok": False, "details": "not recorded"})
    verdict = r.report_named_checks(checks)
    if result.get("errors"):
        verdict["status"] = "fail"
        verdict.setdefault("violations", []).extend(result["errors"][:2])
    return verdict
