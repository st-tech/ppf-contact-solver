# File: scenarios/bl_status_notes_wrap.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The notes of the Dynamics panel at the sidebar's width. A label renders one
# line and Blender cuts what does not fit with dots, so "No deforming modifier
# on this pin's object" read as "No deforming m...this pin's object".
#
#   A. whole -- a long note is drawn over several labels that together say all
#      of it, the icon on the first.
#   B. short -- a short note stays one label.
#   C. crash_detail -- the connection panel's solver-crash detail is drawn
#      whole over several labels. It was cut to 96 characters and drawn in one
#      label, which Blender clipped again in the middle.
#   D. row -- a note handed a row (the "Clear local animation before running"
#      line) still stacks its lines, not sets them side by side.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_DRIVER_BODY = r"""
import traceback
import bpy

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    dh = DriverHelpers(pkg, result)
    notes = __import__(pkg + ".ui.dynamics.status_notes", fromlist=["x"])

    class Layout:
        def __init__(self, drawn, kind="column", stacked=None):
            self.drawn = drawn
            self.kind = kind
            self.stacked = [] if stacked is None else stacked

        def column(self, **_):
            return Layout(self.drawn, "column", self.stacked)

        def row(self, **_):
            return Layout(self.drawn, "row", self.stacked)

        def label(self, text="", icon="NONE", **_):
            self.drawn.append((text, icon))
            self.stacked.append(self.kind == "column")

    def draw(message):
        drawn = []
        notes.draw_note(Layout(drawn), ("INFO", message, {}))
        return drawn

    long = ("No deforming modifier on this pin's object, and a second clause "
            "long enough to need another line at any sidebar width")
    drawn = draw(long)
    dh.record("A_whole",
              len(drawn) > 1 and " ".join(t for t, _ in drawn) == long
              and drawn[0][1] == "INFO" and drawn[1][1] == "BLANK1",
              {"drawn": drawn})
    drawn = draw("Short note")
    dh.record("B_short", drawn == [("Short note", "INFO")], {"drawn": drawn})

    panel = __import__(pkg + ".ui.main_panel", fromlist=["x"])
    status = __import__(pkg + ".core.status", fromlist=["x"])
    detail = ("advance failed at frame 21 (ccd=false, pcg=true, "
              "intersection_free=true, newton_progress=true, "
              "pin_feasible=true, contact_separated=true)")
    report = "%s: %s\n--- Solver Log ---\nline" % (
        status.crash_cause_summary("ccd"), detail)
    line = panel._crash_detail_line(report, "ccd")
    dh.record("C_crash_detail_not_cut", line == detail, {"line": line})
    drawn = []
    panel._draw_crash(Layout(drawn), bpy.context, report, "ccd")
    # The localized cause comes first, then the detail over several labels.
    said = " ".join(t for t, _ in drawn)
    dh.record("C_crash_detail",
              len(drawn) > 2 and said.endswith(detail),
              {"drawn": drawn})
    wrap = __import__(pkg + ".ui.dynamics.force_field_status", fromlist=["x"])
    row = Layout([], "row")
    wrap.draw_hint(row, bpy.context, long, icon="INFO", depth=2)
    dh.record("D_row", len(row.drawn) > 1 and all(row.stacked),
              {"drawn": row.drawn, "stacked": row.stacked})
except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return dl.DRIVER_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 120.0))
    if err is not None:
        return err
    verdict = r.report_named_checks(result.get("checks", {}))
    if result.get("errors"):
        verdict["status"] = "fail"
        verdict.setdefault("violations", []).extend(result["errors"][:2])
    return verdict
