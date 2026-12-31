# File: scenarios/bl_many_caches_read_once.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What the pin overlay and a save ask of the disk does not multiply with the
# objects. At each frame of a playback the overlay opened every cache file
# three times (130 ms a frame for 800 pinned objects), and every save asked
# for each cache whether its folder lies under the temporary one, a walk up
# to the root (90 ms for 400 objects). The calls are counted, not timed.
#
# Subtests:
#   A. overlay_opens_each_cache_once: with the rows of the frame shown, and
#      none for a frame outside the cache, another vertex count or no file.
#   B. save_asks_once_per_folder: a later save asks about one folder.
#   C. first_save_still_moves_them: the caches of an unsaved file are moved
#      beside it, and the modifiers follow.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

# Files and the overlay's arrays only.
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import os
import traceback

import numpy as np

result.setdefault("errors", [])
result.setdefault("checks", {})

OBJECTS, FRAMES = 6, 3


def imp(name):
    return __import__(pkg + name, fromlist=["_"])


try:
    dh = DriverHelpers(pkg, result)
    pc2 = imp(".core.pc2")
    pins = imp(".ui.dynamics.overlay_geometry.pins")
    scene = bpy.context.scene
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    dh.configure_state(project_name="many_caches", frame_count=FRAMES)
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    objs = []
    for i in range(OBJECTS):
        bpy.ops.mesh.primitive_plane_add(size=1.0, location=(1.5 * i, 0.0, 0.0))
        obj = bpy.context.active_object
        obj.name = f"Sheet{i}"
        obj.vertex_groups.new(name="Hold").add([0, 1], 1.0, "REPLACE")
        cloth.add(obj.name)
        cloth.create_pin(obj.name, "Hold")
        objs.append(obj)

    def rows(i, frame):
        return np.full((4, 3), 10.0 * i + frame, dtype=np.float32)

    # The caches of a file never saved, as a fetch leaves them.
    os.makedirs(pc2.get_pc2_dir(), exist_ok=True)
    for i, obj in enumerate(objs):
        path = pc2.get_pc2_path(pc2.object_pc2_key(obj))
        pc2.write_pc2(path, [rows(i, f) for f in range(FRAMES)])
        mod = obj.modifiers.new(pc2.MODIFIER_NAME, "MESH_CACHE")
        mod.cache_format = "PC2"
        mod.filepath = path

    asked = []
    real_within = pc2.is_within

    def within(path, folder):
        asked.append(path)
        return real_within(path, folder)

    pc2.is_within = within
    before = {bpy.path.abspath(o.modifiers[pc2.MODIFIER_NAME].filepath) for o in objs}
    dh.save_blend(PROBE_DIR, "many_caches.blend")
    after = [bpy.path.abspath(o.modifiers[pc2.MODIFIER_NAME].filepath) for o in objs]
    dh.record(
        "C_first_save_still_moves_them",
        not any(map(os.path.exists, before)) and all(map(os.path.isfile, after))
        and all(os.path.samefile(p, pc2.get_pc2_path(pc2.object_pc2_key(o)))
                for p, o in zip(after, objs)),
        {"before": sorted(before), "after": after})
    del asked[:]
    bpy.ops.wm.save_mainfile()
    pc2.is_within = real_within
    # Once for the folder at most: not at all where the temporary folder holds
    # no file of that name any more.
    dh.record("B_save_asks_once_per_folder", len(asked) <= 1, {"asked": asked})

    opened = []
    real_reading = pc2._reading

    def reading(path):
        opened.append(path)
        return real_reading(path)

    pc2._reading = reading
    scene.frame_set(2)
    found = [pins._pc2_frame_positions(o, scene) for o in objs]
    opens = len(opened)
    pc2._reading = real_reading
    right = all(np.array_equal(f, rows(i, 1)) for i, f in enumerate(found))
    scene.frame_set(FRAMES + 1)
    past = pins._pc2_frame_positions(objs[0], scene)
    scene.frame_set(2)
    objs[1].data.vertices.add(1)
    misfit = pins._pc2_frame_positions(objs[1], scene)
    os.remove(pc2.get_pc2_path(pc2.object_pc2_key(objs[2])))
    gone = pins._pc2_frame_positions(objs[2], scene)
    dh.record(
        "A_overlay_opens_each_cache_once",
        opens == OBJECTS and right and past is None and misfit is None and gone is None,
        {"opens": opens, "objects": OBJECTS, "right": right,
         "none": [past is None, misfit is None, gone is None]})
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return dl.DRIVER_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 120.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
