# File: scenarios/bl_panel_run_readouts.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What a run's readouts say, as a user reads them.
#
#   A. progress_counts_blender_frames: the server's "frame 0/199" of a
#      200-frame solve reads "frame 1/200", from the starting frame, like
#      every other frame number in the sidebar.
#   B. unfetched_warning_fits: at the sidebar's default width the warning
#      naming "Fetch All Animation" is drawn whole, over several rows, where
#      one row was cut to "22 frames unfetc...h All Animation".

from __future__ import annotations

from . import _runner as r

NEEDS_BLENDER = True

# headless-ok: no window and no popups; no server or solver is used.
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import sys
import traceback
from types import SimpleNamespace

import blf

result.setdefault("errors", [])
result.setdefault("checks", {})


def record(name, ok, details):
    result["checks"][name] = {"ok": bool(ok), "details": details}


class Layout:
    # Stands for every UILayout and operator-properties object a draw makes,
    # keeping the label texts.
    def __init__(self, labels):
        self.__dict__["labels"] = labels

    def label(self, text="", **kwargs):
        self.labels.append(text)

    def __getattr__(self, name):
        return lambda *args, **kwargs: Layout(self.labels)

    def __setattr__(self, name, value):
        pass


class Context:
    def __init__(self, width):
        self.region = SimpleNamespace(width=width)

    def __getattr__(self, name):
        return getattr(bpy.context, name)


try:
    groups = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])
    main_panel = __import__(pkg + ".ui.main_panel", fromlist=["displayed_progress"])
    solver = __import__(pkg + ".ui.solver", fromlist=["SOLVER_PT_SolverPanel"])
    state = groups.get_addon_data(bpy.context.scene).state

    state.use_scene_frame_start = False
    state.frame_start = 1
    said = main_panel.displayed_progress("Simulation Running, frame 0/199", state)
    state.frame_start = 101
    saving = main_panel.displayed_progress("Saving, frame 3/10", state)
    other = main_panel.displayed_progress("Server Ready", state)
    state.frame_start = 1
    record("A_progress_counts_blender_frames",
           said == "Simulation Running, frame 1/200"
           and saving == "Saving, frame 104/111" and other == "Server Ready",
           {"said": said, "saving": saving, "other": other})

    width = 292
    labels = []
    held = solver.unfetched_frame_count
    solver.unfetched_frame_count = lambda scene: 22
    try:
        solver.SOLVER_PT_SolverPanel.draw(
            SimpleNamespace(layout=Layout(labels)), Context(width))
    finally:
        solver.unfetched_frame_count = held
    whole = '22 frames unfetched. Press "Fetch All Animation".'
    rows = []
    for text in labels:
        if rows or text.startswith("22 frames"):
            rows.append(text)
            if " ".join(rows) == whole or len(rows) > 4:
                break
    blf.size(0, bpy.context.preferences.ui_styles[0].widget.points
             * (bpy.context.preferences.system.ui_scale or 1.0))
    widths = [blf.dimensions(0, text)[0] for text in rows]
    record("B_unfetched_warning_fits",
           " ".join(rows) == whole and len(rows) > 1 and max(widths) < width - 60,
           {"rows": rows, "widths": widths})


    labels = []
    solver.unfetched_frame_count = lambda scene: 1
    try:
        solver.SOLVER_PT_SolverPanel.draw(
            SimpleNamespace(layout=Layout(labels)), Context(2000))
    finally:
        solver.unfetched_frame_count = held
    record("C_one_frame_is_singular",
           '1 frame unfetched. Press "Fetch All Animation".' in labels,
           {"labels": [t for t in labels if "unfetched" in t]})

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
