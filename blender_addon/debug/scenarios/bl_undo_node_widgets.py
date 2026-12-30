# File: scenarios/bl_undo_node_widgets.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Undo and redo with the mouse over every row of every node (see _node_widget_sweep).

from __future__ import annotations

from . import _node_widget_sweep as sweep
from . import _runner as r


NEEDS_BLENDER = True

# The second Blender needs a window, which a headless run has none of.
NEEDS_EVENT_LOOP = True

# Events and undo; the solver steps nothing.
BACKENDS = ("real",)


def build_driver(ctx: r.ScenarioContext) -> str:
    return sweep.driver("undo")


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 660.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
