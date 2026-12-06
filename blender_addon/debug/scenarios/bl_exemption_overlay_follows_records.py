# File: scenarios/bl_exemption_overlay_follows_records.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The viewport's Allow Existing Intersections highlight follows the records
# the state carries.
#
# Background: the overlay keyed its exemption batches on the id of the first
# record and the number of records, and held neither. Once a set of records
# was dropped (a new build clears them) and the next build brought the same
# number of records, a first record allocated where the old one had been
# read as unchanged, and the highlight stayed where the old records put it.
#
#   A. unchanged_exemptions_build_once: one set of records, drawn four
#      times, builds its batches once.
#   B. new_records_at_old_address_follow: the records are dropped with no
#      redraw in between (the viewport was not on screen during the build),
#      and new records of the same count, the first one at the old first
#      record's address, move the highlight label to their position.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True

# Left out where Blender runs --background (the Windows CI leg): it redraws a window area (wm.redraw_timer), which has no context headless.
NEEDS_EVENT_LOOP = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, gc, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    from dataclasses import replace

    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    facade = imp(".core.facade")
    stm = imp(".core.state")
    overlay = imp(".ui.dynamics.overlay")
    encoder = imp(".core.encoder")
    engine = facade.engine
    scene = bpy.context.scene
    scene.frame_set(encoder.resolve_start_frame_or_default(scene))

    builds = []
    real_build = overlay._build_violation_batches

    def counting_build(scene, depsgraph, records):
        builds.append(len(records))
        return real_build(scene, depsgraph, records)

    def pairs_at(x):
        # One exempted rod edge pair whose first edge is centred at x.
        return [{"a": [[x, 0.0, 0.0], [x, 0.0, 0.2]],
                 "b": [[x, 0.1, 0.0], [x, 0.1, 0.2]]}]

    def show(exemptions):
        with engine._lock:
            engine._state = replace(stm.AppState(), exemptions=exemptions)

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
                for label in overlay._overlay_cache["exemption_labels"]]

    overlay._build_violation_batches = counting_build
    try:
        show([{"type": "existing_intersection", "count": 1, "pairs": pairs_at(0.0)}])
        old_id = id(engine.state.exemptions[0])
        redraw(4)
        shown_a = label_x()
        result["checks"]["A_unchanged_exemptions_build_once"] = {
            "ok": builds == [1] and shown_a == [0.0],
            "details": {"builds": list(builds), "labels": shown_a},
        }

        # The new record's contents are made first, so the one allocation
        # after the old records are freed is the record itself.
        new_pairs = pairs_at(5.0)
        before = len(builds)
        show([])
        gc.collect()
        # The address is taken when it is free; a key that holds the old
        # records keeps it from being freed, and the last candidate is used.
        misses = []
        for _ in range(20000):
            record = {"type": "existing_intersection", "count": 1, "pairs": new_pairs}
            if id(record) == old_id:
                break
            misses.append(record)
        reused = id(record) == old_id
        del misses
        show([record])
        del record
        redraw(1)
        moved = label_x()
        result["checks"]["B_new_records_at_old_address_follow"] = {
            "ok": moved == [5.0] and len(builds) == before + 1,
            "details": {"labels_after_change": moved, "builds": list(builds),
                        "old_address_reused": reused},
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
