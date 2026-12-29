# File: scenarios/bl_mcp_console_reads_current.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# get_console_lines and set_console_max_lines against the console's timer.
#
# The console queues what the add-on writes and a timer flushes the queue into
# the text block, before it runs the MCP tool calls of that tick. A call after
# another that wrote to the console, in the same tick, read the text without
# those lines; and lowering Max Console Lines left the text as long as it was
# until some later message arrived, though the tool says it bounds what
# get_console_lines returns.
#
#   A. a_line_written_this_tick_is_read: get_console_lines holds a line queued
#      just before it, with no timer tick between.
#   B. a_lowered_maximum_bounds_the_lines_at_once: after set_console_max_lines
#      lowers the maximum below the line count, get_console_lines returns no
#      exactly that many lines, the last one written last.
#   C. a_maximum_that_holds_everything_keeps_it: a raised maximum drops none.
#   D. a_huge_line_is_cut_and_says_so: Blender's Text.write is quadratic in the
#      length of a line (5 MB took four minutes of the main thread), so a line
#      past MAX_CONSOLE_LINE_CHARS is cut with a note of what was left out and
#      is flushed in well under a second.
#   E. an_empty_console_has_no_lines: a console text nothing was written to
#      reports no line, not the empty one its cursor is on.

from __future__ import annotations

from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)

_DRIVER_BODY = r"""
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    decorators = __import__(pkg + ".mcp.decorators", fromlist=["get_handler_registry"])
    registry = decorators.get_handler_registry()
    models_console = __import__(pkg + ".models.console", fromlist=["console"])
    console = models_console.console

    def tool(name, arguments=None):
        return registry[name]["func"](arguments or {})

    def check(name, ok, details):
        result["checks"][name] = {"ok": bool(ok), "details": details}

    tool("set_console_max_lines", {"max_console_lines": 500})
    for number in range(40):
        console.write("filler %d" % number, timestamp=False)
    console.process_messages()

    console.write("probe-line", timestamp=False)
    lines = tool("get_console_lines")["console_lines"]
    check("A_a_line_written_this_tick_is_read", "probe-line" in lines,
          {"tail": lines[-3:]})

    before = tool("get_console_lines")["line_count"]
    tool("set_console_max_lines", {"max_console_lines": 8})
    after = tool("get_console_lines")
    check("B_a_lowered_maximum_bounds_the_lines_at_once",
          before > 20 and after["line_count"] == 8
          and after["console_lines"][-1] == "probe-line",
          {"before": before, "after": after["line_count"]})

    tool("set_console_max_lines", {"max_console_lines": 500})
    console.write("one more", timestamp=False)
    again = tool("get_console_lines")
    check("C_a_maximum_that_holds_everything_keeps_it",
          again["line_count"] >= 9 and "one more" in again["console_lines"][-2:],
          {"count": again["line_count"]})

    import bpy
    console.process_messages()
    bpy.data.texts[console.console_name].clear()
    empty = tool("get_console_lines")
    check("E_an_empty_console_has_no_lines",
          empty["line_count"] == 0 and empty["console_lines"] == [], empty)

    import time as _time
    limit = models_console.MAX_CONSOLE_LINE_CHARS
    console.write("z" * 500000, timestamp=False)
    started = _time.perf_counter()
    huge = tool("get_console_lines")["console_lines"]
    spent = _time.perf_counter() - started
    cut = [line for line in huge if line.startswith("zzzz")]
    check("D_a_huge_line_is_cut_and_says_so",
          len(cut) == 1 and len(cut[0]) < limit + 100
          and cut[0].endswith("[%d more characters not shown]" % (500000 - limit))
          and spent < 2.0,
          {"lengths": [len(line) for line in cut], "seconds": spent})
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    verdict = r.report_named_checks(result.get("checks", {}))
    if result.get("errors"):
        verdict["status"] = "fail"
        verdict.setdefault("violations", []).extend(result["errors"][:2])
    return verdict
