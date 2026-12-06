# File: scenarios/bl_violation_overlay_rebuilds_on_change.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The viewport's violation highlights are built once per set of violations
# the state carries, and follow the state when it changes.
#
# Background: the overlay keyed its violation batches on the id of
# ``communicator.info.violations``, a copy made on every call. The id
# changed on every redraw, so the highlights were rebuilt every frame while
# any violation was shown, and an id reused by a later copy would have kept
# batches built for violations that had since changed.
#
#   A. unchanged_violations_build_once: one violation set, drawn four times
#      and then replaced by an equal list (what the next poll brings), builds
#      its batches once.
#   B. changed_violations_follow: a different set moves the highlight label
#      to its vertex, and an empty set clears it.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True

# Left out where Blender runs --background (the Windows CI leg): it redraws a window area (wm.redraw_timer), which has no context headless.
NEEDS_EVENT_LOOP = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    from dataclasses import replace

    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    facade = imp(".core.facade")
    stm = imp(".core.state")
    overlay = imp(".ui.dynamics.overlay")
    engine = facade.engine

    builds = []
    real_build = overlay._build_violation_batches

    def counting_build(scene, depsgraph, violations):
        builds.append(len(violations))
        return real_build(scene, depsgraph, violations)

    def wall(x):
        return {"type": "wall", "count": 1, "vertices": [{"pos": [x, 1.0, 0.0]}]}

    def show(violations):
        with engine._lock:
            engine._state = replace(stm.AppState(), violations=violations)

    def redraw(times):
        areas = 0
        for area in bpy.context.window.screen.areas:
            if area.type == "VIEW_3D":
                areas += 1
            area.tag_redraw()
        if not areas:
            raise RuntimeError("no 3D view in this screen; the overlay never draws")
        bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=times)

    def label_x():
        return [round(label["pos_3d"][0], 3)
                for label in overlay._overlay_cache["violation_labels"]]

    overlay._build_violation_batches = counting_build
    try:
        show([wall(0.0)])
        redraw(4)
        shown_a = label_x()
        show([wall(0.0)])
        redraw(2)
        result["checks"]["A_unchanged_violations_build_once"] = {
            "ok": len(builds) == 1 and shown_a == [0.0] and label_x() == [0.0],
            "details": {"builds": list(builds), "labels": shown_a,
                        "labels_after_equal_list": label_x()},
        }

        before = len(builds)
        show([wall(5.0)])
        redraw(1)
        moved = label_x()
        show([])
        redraw(1)
        result["checks"]["B_changed_violations_follow"] = {
            "ok": moved == [5.0] and len(builds) == before + 1
            and label_x() == [],
            "details": {"labels_after_change": moved,
                        "builds": list(builds), "labels_after_clear": label_x()},
        }
    finally:
        overlay._build_violation_batches = real_build
        with engine._lock:
            engine._state = stm.AppState()
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
