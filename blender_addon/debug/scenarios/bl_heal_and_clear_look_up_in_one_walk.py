# File: scenarios/bl_heal_and_clear_look_up_in_one_walk.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The cache heal, Clear Local Animation and the frame-1 capture of a Run find
# the objects of a group in one walk of the file, not one walk per object.
#
# Blender's lookup by name walks the object list, so each of these loops made
# a pass over N objects cost N squared: the heal the frame pump runs every
# second tick of a run took 50 ms for 1500 objects (11 ms for 600), a capture
# of the shapes 160 ms for 3000 (now 12 ms).
#
# Counted, not timed: the lookups made outside the one walk are counted at
# ``uuid_registry.get_object_by_uuid``.
#
#   A. heal_looks_up_in_one_walk: a heal of 6 and of 12 cached objects makes no
#      lookup outside the walk, and still rebinds a modifier taken off an
#      object and skips an assigned object the file no longer holds.
#   B. animation_steps_look_up_in_one_walk: capture, prepare, apply and clear
#      make none either, at 6 and at 12 objects.
#   C. the_results_are_the_same: a capture holds each object's vertices keyed
#      by its UUID (a renamed object included), prepare marks every mesh, and
#      clear removes every cache modifier and file.
#
# No event loop, server or solver, so it runs headless as well.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)

# headless-ok: stored data and the cache files; no window, GL or popup.

_DRIVER_BODY = r"""
import os
import traceback

import numpy as np

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    dh = DriverHelpers(pkg, result)

    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    pc2 = imp(".core.pc2")
    uuids = imp(".core.uuid_registry")
    client = imp(".core.client")
    animation = imp(".core.animation")
    groups_mod = imp(".models.groups")
    api = imp(".ops.api").solver

    outside = []
    real = uuids.get_object_by_uuid

    def counting(uid):
        if not uuids._index.depth:
            outside.append(uid)
        return real(uid)

    def counted(fn):
        # Every module that took the function by name sees the counter too.
        users = [m for m in list(__import__("sys").modules.values())
                 if getattr(m, "get_object_by_uuid", None) is real]
        uuids.get_object_by_uuid = counting
        for m in users:
            m.get_object_by_uuid = counting
        outside.clear()
        try:
            fn()
        finally:
            uuids.get_object_by_uuid = real
            for m in users:
                m.get_object_by_uuid = real
        return len(outside)

    def build(count, cached=True):
        if any(True for _ in groups_mod.iterate_active_object_groups(bpy.context.scene)):
            bpy.ops.object.delete_all_groups()
        for ob in list(bpy.data.objects):
            bpy.data.objects.remove(ob)
        mesh = bpy.data.meshes.new("hm")
        mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
        obs = []
        for i in range(count):
            ob = bpy.data.objects.new("h%03d" % i, mesh.copy())
            ob.location = (i, 0.5 * i, 0)
            bpy.context.scene.collection.objects.link(ob)
            obs.append(ob)
        bpy.context.view_layer.update()
        group = api.create_group("HG", "SHELL")
        group.add(*[o.name for o in obs])
        files = []
        for ob in obs if cached else ():
            key = pc2.object_pc2_key(ob)
            path = pc2.get_pc2_path(key)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            pc2.write_pc2(path, [np.zeros((4, 3), np.float32)] * 3)
            pc2.setup_mesh_cache_modifier(ob, path, 1.0)
            files.append(path)
        return obs, files

    def has_cache(ob):
        return ob.modifiers.get(pc2.MODIFIER_NAME) is not None

    ctx = bpy.context
    heal_counts = {}
    rebound = True
    for n in (6, 12):
        obs, files = build(n)
        # An assigned object the file no longer holds, and one taken off.
        gone = obs[-1]
        obs[0].modifiers.remove(obs[0].modifiers.get(pc2.MODIFIER_NAME))
        bpy.data.objects.remove(gone)
        heal_counts[n] = counted(client.heal_mesh_caches_if_stale)
        rebound = rebound and has_cache(obs[0]) and all(has_cache(o) for o in obs[:-1])
    dh.record("A_heal_looks_up_in_one_walk",
              heal_counts[6] == 0 and heal_counts[12] == 0 and rebound,
              {"lookups_6": heal_counts[6], "lookups_12": heal_counts[12],
               "rebound": rebound})

    steps = {}
    for n in (6, 12):
        obs, files = build(n)
        steps[n] = {
            "capture": counted(lambda: animation.capture_animation_targets(ctx)),
            "prepare": counted(lambda: animation.prepare_animation_targets(ctx)),
            "clear": counted(lambda: animation.clear_animation_data(ctx, move_to_frame=False)),
        }
        snaps = animation.capture_animation_targets(ctx)
        steps[n]["apply"] = counted(
            lambda: animation.apply_animation_targets(ctx, snaps, clear_existing=False))
    dh.record("B_animation_steps_look_up_in_one_walk",
              all(v == 0 for n in steps for v in steps[n].values()), steps)

    obs, files = build(6)
    obs[2].name = "renamed_two"
    expected = {}
    for ob in obs:
        co = np.empty(len(ob.data.vertices) * 3, dtype=np.float32)
        ob.data.vertices.foreach_get("co", co)
        expected[uuids.get_object_uuid(ob)] = co
    snaps = animation.capture_animation_targets(ctx)
    same = (set(snaps) == set(expected)
            and all(snaps[u][0] == "MESH" and np.array_equal(np.asarray(snaps[u][1], np.float32), expected[u])
                    for u in snaps))
    animation.clear_animation_data(ctx, move_to_frame=False)
    cleared = (not any(has_cache(ob) for ob in obs)
               and not any(os.path.exists(f) for f in files))
    # An object with no cache is marked as holding its frame-1 shape.
    bare, _ = build(4, cached=False)
    animation.prepare_animation_targets(ctx)
    marked = all(ob.data.get("_pcs_frame_one_preserved") for ob in bare)
    dh.record("C_the_results_are_the_same", same and marked and cleared,
              {"captured_same": same, "marked": marked, "cleared": cleared})
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
