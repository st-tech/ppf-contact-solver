# File: scenarios/bl_mcp_resolve_outcomes.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# How a panel press of either Resolve button that fails or is canceled ends,
# as get_modal_job_status tells it over MCP. The buttons run from their modals
# here, with the rigid pass they start on replaced by steps that fail or never
# end, so nothing is solved.
#
#   A. failed_in_the_modal: a step that raises after the button returned is
#      the job's ERROR outcome, naming the error.
#   B. canceled_by_a_file_load: a run Blender cancels is an ERROR saying so.
#   C. refused_values_are_the_outcome: a press whose pass raises ValueError is
#      an ERROR with its words.
#   D. aborted_over_mcp: each button's run is reported running, and
#      abort_resolve_intersections ends it (Resolve All's in its setup) with
#      a WARNING saying it was canceled.

from __future__ import annotations

from . import _driver_lib as dl
from . import _mcp_lib as ml
from . import _runner as r


NEEDS_BLENDER = True
BACKENDS = ("real",)
# The subject is the buttons' modals, which `--background` never ticks.
NEEDS_EVENT_LOOP = True


_BODY = r"""
import os
import tempfile
import time
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})


def imp(m):
    return __import__(pkg + m, fromlist=["x"])


dh = DriverHelpers(pkg, result)
rigid = imp(".mesh_ops.intersection_ops")
shells = imp(".mesh_ops.shell_intersection_ops")
BUTTONS = ("resolve_intersections", "resolve_all_intersections")


def endless(*args, **kwargs):
    while True:
        time.sleep(0.02)
        yield


def fails_later(*args, **kwargs):
    for _ in range(20):
        time.sleep(0.02)
        yield
    raise RuntimeError("rig: the pass broke")


def refuses(*args, **kwargs):
    raise ValueError("rig: the pass refuses")
    yield


def patch(steps):
    rigid.run_rigid_steps = shells.run_rigid_steps = steps


def press(button):
    window = bpy.context.window_manager.windows[0]
    with bpy.context.temp_override(window=window):
        return getattr(bpy.ops.object, button)("INVOKE_DEFAULT")


def script():
    blend = os.path.join(tempfile.mkdtemp(prefix="resolve_outcomes_"), "r.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend)
    port, mcp_mod = mcp_start_server(pkg, mcp_alloc_free_port())
    url = "http://127.0.0.1:%d/mcp" % port

    def call(tool):
        payload, raw = mcp_tool(pkg, url, tool, {})
        return payload, bool(raw.get("isError"))

    def status():
        payload, _failed = call("get_modal_job_status")
        return {"running": payload.get("any_running"),
                "outcome": (payload.get("last_outcomes") or {}).get(
                    "resolve_intersections")}

    def ended():
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            yield
            now = status()
            if not now["running"] and now["outcome"]:
                return now
        return status()

    real = (rigid.run_rigid_steps, shells.run_rigid_steps)

    def outcome(row, level, words):
        got = row["ended"]["outcome"] or {}
        return (not row["ended"]["running"] and got.get("level") == level
                and words in got.get("message", ""))

    rows = {}
    for button in BUTTONS:
        patch(fails_later)
        pressed = sorted(press(button))
        rows[button] = {"pressed": pressed, "ended": (yield from ended())}
    dh.record("A_failed_in_the_modal",
              all(row["pressed"] == ["RUNNING_MODAL"]
                  and outcome(row, "ERROR", "failed: rig: the pass broke")
                  for row in rows.values()), rows)

    rows = {}
    for button in BUTTONS:
        patch(endless)
        pressed = sorted(press(button))
        for _ in range(5):
            yield
        going = status()
        with bpy.context.temp_override(
                window=bpy.context.window_manager.windows[0]):
            bpy.ops.wm.open_mainfile(filepath=blend)
        for _ in range(5):
            yield
        rows[button] = {"pressed": pressed, "going": going,
                        "ended": (yield from ended())}
    dh.record("B_canceled_by_a_file_load",
              all(row["going"]["running"]
                  and outcome(row, "ERROR", "Canceled by Blender")
                  for row in rows.values()), rows)

    rows = {}
    for button in BUTTONS:
        patch(refuses)
        try:
            pressed = sorted(press(button))
        except RuntimeError as exc:
            pressed = str(exc)
        rows[button] = {"pressed": pressed, "ended": (yield from ended())}
    dh.record("C_refused_values_are_the_outcome",
              all(outcome(row, "ERROR", "rig: the pass refuses")
                  for row in rows.values()), rows)

    rows = {}
    for button in BUTTONS:
        patch(endless)
        pressed = sorted(press(button))
        for _ in range(5):
            yield
        going = status()
        reply, failed = call("abort_resolve_intersections")
        rows[button] = {"pressed": pressed, "going": going, "reply": reply,
                        "failed": failed, "ended": (yield from ended())}
    dh.record("D_aborted_over_mcp",
              all(row["going"]["running"] and not row["failed"]
                  and outcome(row, "WARNING", "canceled")
                  for row in rows.values()), rows)
    rigid.run_rigid_steps, shells.run_rigid_steps = real
    mcp_mod.stop_mcp_server()


_steps = script()


def DEFERRED():
    try:
        next(_steps)
        return 0.02
    except StopIteration:
        return None
    except Exception:
        result["errors"].append(traceback.format_exc())
        return None
"""

_CHECKS = (
    "A_failed_in_the_modal",
    "B_canceled_by_a_file_load",
    "C_refused_values_are_the_outcome",
    "D_aborted_over_mcp",
)


def build_driver(ctx: r.ScenarioContext) -> str:
    return dl.DRIVER_LIB + ml.MCP_LIB + _BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    checks = dict(result.get("checks", {}))
    for name in _CHECKS:
        checks.setdefault(name, {"ok": False, "details": "not recorded"})
    verdict = r.report_named_checks(checks)
    if result.get("errors"):
        verdict["status"] = "fail"
        verdict.setdefault("violations", []).extend(result["errors"][:2])
    return verdict
