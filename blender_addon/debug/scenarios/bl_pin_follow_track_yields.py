# File: scenarios/bl_pin_follow_track_yields.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Working out the motion of a pin that follows a surface gives the staged
# Transfer its turns: the search against the collider a chunk of points at a
# time, and the frames on a worker thread. A frame of a large pin takes
# hundreds of ms, and 16 of them in one step held the window for seconds.
#
#   A. the_search_is_in_chunks -- a step for every chunk of points.
#   B. the_frames_are_off_the_main_thread -- slices end while they are worked
#      out, and the positions are those of one call.
#   C. a_cancel_does_not_wait_for_them -- and they stop being worked out.
#   D. a_failing_frame_raises

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_BODY = r"""
import importlib
import threading
import time
import traceback

import numpy as np

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
FRAMES = 6
SIDE = 4


def mod(name):
    return importlib.import_module(pkg + "." + name)


try:
    dh = DriverHelpers(pkg, result)
    api = mod("ops.api").solver
    follow = mod("core.pin_follow")
    stepped = mod("core.stepped")
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=SIDE - 1, y_subdivisions=SIDE - 1)
    collider = bpy.context.object
    collider.name = "Coll"
    for frame in (1, FRAMES):
        collider.location = (0, 0, frame * 0.01)
        collider.keyframe_insert("location", frame=frame)
    bpy.ops.mesh.primitive_grid_add(
        x_subdivisions=SIDE - 1, y_subdivisions=SIDE - 1, location=(0, 0, 0.1))
    cloth = bpy.context.object
    cloth.name = "Cloth"
    cloth.vertex_groups.new(name="All").add(list(range(SIDE * SIDE)), 1.0, "REPLACE")
    api.create_group("S", "STATIC").add("Coll")
    shell = api.create_group("C", "SHELL")
    shell.add("Cloth")
    shell.create_pin("Cloth", "All")
    dh.configure_state(project_name="pin_follow_yields", frame_count=FRAMES)
    root = dh.groups.get_addon_data(bpy.context.scene)
    groups = [root.object_group_0, root.object_group_1]
    pin = root.object_group_1.pin_vertex_groups[0]
    pin.follow_surface = "Coll"
    bpy.context.scene.frame_set(1)

    def runner():
        return stepped.Runner(
            follow.track_steps(bpy.context, groups, root.state, 1), stepped.Job(""))

    def positions(tracks):
        (_indices, found), = tracks.values()
        return found

    plain = positions(stepped.drain(follow.track_steps(bpy.context, groups, root.state, 1)))

    real_at = follow.Binding.at
    frames = len(plain)
    saved = getattr(follow, "_POINTS_PER_STEP", None), stepped.INLINE_SIZE
    follow._POINTS_PER_STEP, stepped.INLINE_SIZE = 4, 1
    threads = []
    delay = [0.02]
    fail = [False]

    def slow_at(self, pose):
        threads.append(threading.current_thread() is threading.main_thread())
        time.sleep(delay[0])
        if fail[0]:
            raise ValueError("injected")
        return real_at(self, pose)

    follow.Binding.at = slow_at
    try:
        run = runner()
        before_binding = 0
        during_frames = 0
        while True:
            done, tracks = run.advance(0.0)
            if done:
                break
            if not threads:
                before_binding += 1
            elif len(threads) < frames:
                during_frames += 1
        dh.record("A_the_search_is_in_chunks",
                  before_binding >= SIDE * SIDE // 4,
                  {"steps": before_binding})
        dh.record("B_the_frames_are_off_the_main_thread",
                  frames > 1 and threads == [False] * frames and during_frames >= frames
                  and np.array_equal(positions(tracks), plain),
                  {"main_thread": threads, "steps": during_frames})

        threads.clear()
        delay[0] = 0.2
        run = runner()
        while not threads:
            run.advance(0.0)
        started = time.monotonic()
        run.cancel()
        waited = time.monotonic() - started
        time.sleep(delay[0] * frames + 0.3)  # what the canceled thread still does
        dh.record("C_a_cancel_does_not_wait_for_them",
                  not run.running and len(threads) < frames and waited < 0.15,
                  {"waited": waited, "frames": len(threads)})

        delay[0] = 0.0
        fail[0] = True
        raised = ""
        try:
            stepped.drain(follow.track_steps(bpy.context, groups, root.state, 1))
        except ValueError as exc:
            raised = str(exc)
        dh.record("D_a_failing_frame_raises", raised == "injected", {"raised": raised})
    finally:
        follow.Binding.at = real_at
        follow._POINTS_PER_STEP, stepped.INLINE_SIZE = saved
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
