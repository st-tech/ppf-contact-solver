# File: scenarios/bl_capture_reads_each_frame_once.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Capturing the deformation of many objects goes through the timeline once.
#
# Each object, and each pin, walked it alone, and every frame of every walk
# evaluated the whole scene: 40 colliders over 30 frames took 0.72 s, seven
# times what 10 took. Every object is now read at a frame before the next one is
# set. A capture taken again is also written over its file, which emptied first
# went to the disk before the button came back (0.9 s for 240 MB on ext4).
# No solver runs.
#
# Subtests:
#   A. colliders_read_each_frame_once, B. pins_read_each_frame_once: the frames
#      set for objects of different ranges are about those of the longest.
#   C. rows_as_read_alone: every row is the object read alone at its frame.
#   D. progress_counts_every_row: it never goes back and ends at the total.
#   E. refusal_writes_nothing: an object that cannot be read at one frame stops
#      the capture with that reason, and every earlier capture stays.
#   F. written_over_in_place: a second capture never empties its file, and the
#      file is the one a first capture writes, shorter captures included.
#   G. half_a_write_counts_no_frame.
#   H. changed_capture_is_refused: a Transfer names the first frame where a
#      collider is no longer as recorded, and leaves the scene as it was.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

# Captures and encodes only.
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import os
import traceback

import numpy as np

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

mod = lambda name: __import__(pkg + "." + name, fromlist=["_"])
static_ops = mod("ui.dynamics.static_deform_ops")
pin_ops = mod("ui.dynamics.pin_capture_ops")
mesh = mod("core.encoder.mesh")
params = mod("core.encoder.params")
pc2 = mod("core.pc2")
utils = mod("core.utils")


def body(name, x, last, wave=False):
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4, location=(x, 0.0, 0.0))
    obj = bpy.context.object
    obj.name = name
    obj.shape_key_add(name="Basis")
    key = obj.shape_key_add(name="Up")
    for i, point in enumerate(key.data):
        point.co.z += 0.1 * (i % 5)
    key.value = 0.0
    key.keyframe_insert("value", frame=1)
    key.value = 1.0
    key.keyframe_insert("value", frame=last)
    if wave:
        obj.modifiers.new("Wave", "WAVE").height = 0.2
    return obj


def read_alone(obj, frame, kind):
    bpy.context.scene.frame_set(frame)
    local = utils.eval_deform_local_positions(
        obj, bpy.context, exclude_modifier_names=pc2.display_only_modifier_names(obj, kind))
    return static_ops._frame_to_world_solver(
        obj.evaluated_get(bpy.context.evaluated_depsgraph_get()), local)


sets = []


# The object to switch off when frame 6 is set.
switched_off = []


def count_set(scene, *_):
    sets.append(1)
    for obj in switched_off:
        obj.hide_viewport = scene.frame_current == 6


def capture(kind):
    sets.clear()
    if kind == "STATIC":
        ops, progress = static_ops, static_ops.capture_progress_snapshot
        ok, why = ops.start_capture_for_objects(
            bpy.context, ops.collect_capturable_static_objects(bpy.context, allow_eval=True))
        advance, finalize, cleanup = ops.advance_capture, ops.finalize_capture, ops.cleanup_capture
    else:
        ops, progress = pin_ops, pin_ops.pin_capture_progress_snapshot
        ok, why = ops.start_capture_for_pins(bpy.context, ops.collect_capturable_pins(bpy.context))
        advance, finalize, cleanup = (
            ops.advance_pin_capture, ops.finalize_pin_capture, ops.cleanup_pin_capture)
    if not ok:
        raise RuntimeError(why)
    seen, ticks, more, aborted = [], 0, True, False
    walked = 0
    try:
        while more:
            more, aborted, why = advance(bpy.context)
            seen.append(progress()[0])
            ticks += 1
        total = progress()[1]
        walked = len(sets)
        if not aborted:
            finalize(bpy.context)
    finally:
        cleanup(bpy.context)
    return {"sets": walked, "ticks": ticks, "seen": seen, "total": total, "why": why if aborted else ""}


try:
    dh = DriverHelpers(pkg, result)
    dh.reset_scene_to_pinned_plane(name="Sheet")
    dh.save_blend(PROBE_DIR, "capture_once.blend")
    scene = bpy.context.scene
    dh.configure_state(project_name="capture_once", frame_count=9)
    lasts = (9, 5, 9, 7)
    walls = [body(f"Wall{i}", 3.0 * i, last) for i, last in enumerate(lasts)]
    sheets = [body(f"Cloth{i}", 3.0 * i, last, wave=True) for i, last in enumerate(lasts)]
    still = dh.api.solver.create_group("Walls", "STATIC")
    for obj in walls:
        still.add(obj.name)
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    for obj in sheets:
        obj.vertex_groups.new(name="Held").add([0, 3, 4, 11], 1.0, "REPLACE")
        cloth.add(obj.name)
        cloth.create_pin(obj.name, "Held")
    scene.frame_set(4)
    bpy.app.handlers.frame_change_pre.append(count_set)

    # ----- A, B, C, D -----
    runs = {}
    for name, kind in (("A_colliders_read_each_frame_once", "STATIC"),
                       ("B_pins_read_each_frame_once", "PIN")):
        runs[kind] = got = capture(kind)
        dh.record(name, 9 <= got["sets"] <= 9 + got["ticks"] and got["total"] == sum(lasts)
                  and scene.frame_current == 4, got)
    unlike = []
    for obj, last in zip(walls, lasts):
        rows = pc2.get_static_deform_cache(obj)
        want = np.stack([read_alone(obj, f, "STATIC") for f in range(1, last + 1)])
        if rows.tobytes() != want.tobytes():
            unlike.append(obj.name)
    for obj, last in zip(sheets, lasts):
        rows = pc2.get_pin_anim_cache(obj, "Held")
        want = np.stack([read_alone(obj, f, "SHELL")[[0, 3, 4, 11]] for f in range(1, last + 1)])
        if rows.tobytes() != want.tobytes():
            unlike.append(obj.name)
    dh.record("C_rows_as_read_alone", not unlike, {"unlike": unlike})
    dh.record("D_progress_counts_every_row", all(
        g["seen"] == sorted(g["seen"]) and g["seen"][-1] == g["total"] for g in runs.values()), {})
    scene.frame_set(4)

    # ----- F: the same capture again, over its file -----
    path = pc2.get_pc2_path(pc2.static_deform_pc2_key(walls[0]))
    first = open(path, "rb").read()
    emptied = []

    def watching_open(name, mode="r", *args, **kwargs):
        if "w" in mode and os.path.exists(name):
            emptied.append(os.path.basename(str(name)))
        return open(name, mode, *args, **kwargs)

    pc2.open = watching_open
    try:
        capture("STATIC")
        again = open(path, "rb").read()
        frames = np.array(pc2.get_static_deform_cache(walls[0]))
        side = os.path.join(os.path.dirname(path), "side.pc2")
        pc2.write_pc2(side, list(frames), start=1.0)
        pc2.write_pc2(side, list(frames[:3]), start=1.0)
        shorter = open(side, "rb").read()
        os.remove(side)
        pc2.write_pc2(side, list(frames[:3]), start=1.0)
        fresh = open(side, "rb").read()
        dh.record("F_written_over_in_place", again == first and shorter == fresh and not emptied,
                  {"same": again == first, "shorter": shorter == fresh, "emptied": emptied})

        # ----- G -----
        class Broken:
            shape = frames[0].shape

            def __array__(self, *_, **__):
                raise RuntimeError("rig: stopped")

        try:
            pc2.write_pc2(side, [frames[0], Broken()], start=1.0)
            stopped = False
        except RuntimeError:
            stopped = True
        try:
            held = pc2._load_pc2_array(side)
        except ValueError as exc:
            held = str(exc)
        dh.record("G_half_a_write_counts_no_frame",
                  stopped and held is None, {"stopped": stopped, "read": str(held)[:80]})
        pc2.cache_files.release(side)
        os.remove(side)
    finally:
        del pc2.open

    # ----- H: the check of a Transfer -----
    scenes, before = len(bpy.data.scenes), scene.frame_current
    plain = params.encode_param(bpy.context)
    same = params.encode_param(bpy.context)
    fcurve = utils.get_id_fcurves(walls[2].data.shape_keys)[0]
    fcurve.keyframe_points[1].co[1] = 0.5
    fcurve.update()
    said = {}
    for name, encode in (("data", mesh.encode_obj), ("params", params.encode_param)):
        try:
            encode(bpy.context)
            said[name] = ""
        except ValueError as exc:
            said[name] = str(exc)
    dh.record("H_changed_capture_is_refused",
              plain == same and said["data"] == said["params"]
              and "Wall2" in said["data"] and "at frame 2" in said["data"]
              and len(bpy.data.scenes) == scenes and scene.frame_current == before,
              {"said": said, "scenes": len(bpy.data.scenes), "frame": scene.frame_current})

    # ----- E -----
    kept = [pc2.get_static_deform_cache(o).tobytes() for o in walls]
    switched_off.append(walls[2])
    got = capture("STATIC")
    dh.record("E_refusal_writes_nothing",
              "'Wall2' is disabled in viewports at frame 6" in got["why"]
              and kept == [pc2.get_static_deform_cache(o).tobytes() for o in walls]
              and scene.frame_current == 4 and not static_ops.is_capture_running(),
              {"why": got["why"]})
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
finally:
    if count_set in bpy.app.handlers.frame_change_pre:
        bpy.app.handlers.frame_change_pre.remove(count_set)
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
