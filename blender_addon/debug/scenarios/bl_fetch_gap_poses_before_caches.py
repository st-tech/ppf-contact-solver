# File: scenarios/bl_fetch_gap_poses_before_caches.py
# Code: Claude Code
# Review: Ryoichi Ando
# License: GPL-3.0-or-later
#
# The first frame fetched for meshes with modifiers, counted. A cache
# modifier added to one object makes Blender rebuild its dependency graph at
# the next evaluation, so a gap pose evaluated after it costs a rebuild: read
# object by object, the first frame grew with the square of the object count.
#
#   A. every_pose_is_read_before_the_first_cache: no evaluation happens while
#      any of the frame's cache modifiers exists, and the interface gets a
#      turn between two evaluations.
#   B. the_caches_hold_the_poses: each file holds the object's evaluated pose
#      in front of the fetched frame, also with the scene parked elsewhere.
#   C. a_stop_between_two_poses_leaves_nothing: no file and no modifier.
#   D. an_object_deleted_between_two_poses_is_skipped.
#
# The frame writer is driven directly: no server, no solver, no transfer.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, os, tempfile, traceback
import numpy as np
result.setdefault("errors", [])
result.setdefault("checks", {})

COUNT = 6


def check(name, ok, details=None):
    result["checks"][name] = {"ok": bool(ok), "details": details or {}}


def module(name):
    return __import__(pkg + "." + name, fromlist=["x"])


def flow():
    api = module("ops.api").solver
    groups_mod = module("models.groups")
    uuids = module("core.uuid_registry")
    client = module("core.client")
    pc2 = module("core.pc2")
    utils = module("core.utils")

    folder = tempfile.mkdtemp(prefix="gap_poses_", dir=PROBE_DIR)
    real_eval = utils.eval_deform_local_positions
    turns = [0]
    seen = []

    def cached():
        return sum(1 for o in bpy.data.objects
                   if o.modifiers.get(pc2.MODIFIER_NAME) is not None)

    def counted(obj, *args, **kwargs):
        seen.append((obj.name, cached(), turns[0]))
        return real_eval(obj, *args, **kwargs)

    def build_case(tag):
        bpy.ops.wm.read_homefile(use_empty=True)
        bpy.ops.wm.save_as_mainfile(
            filepath=os.path.join(folder, tag + ".blend"))
        group = api.create_group("Cloth", "SHELL")
        names = []
        for i in range(COUNT):
            mesh = bpy.data.meshes.new("Sheet%d" % i)
            mesh.from_pydata(
                [(x, y, 0.0) for y in range(3) for x in range(3)], [],
                [(a, a + 1, a + 4, a + 3) for a in (0, 1, 3, 4)])
            ob = bpy.data.objects.new("Sheet%d" % i, mesh)
            ob.location = (3.0 * i, 0, 0)
            bpy.context.scene.collection.objects.link(ob)
            wave = ob.modifiers.new("Wave", "WAVE")
            wave.height = 0.3 + 0.1 * i
            group.add(ob.name)
            names.append(ob.name)
        bpy.context.view_layer.update()
        return names

    def steps_for(names, start):
        objs = [bpy.data.objects[n] for n in names]
        size = len(objs[0].data.vertices)
        targets = [client._ApplyTarget(
            uuid=uuids.get_object_uuid(o), obj=o,
            map=np.arange(i * size, (i + 1) * size), object_type="SHELL",
            needs_per_frame=False, constant_inv=np.eye(4), carry=None)
            for i, o in enumerate(objs)]
        vert = np.random.default_rng(2).random((len(objs) * size, 3))
        return client._apply_single_frame_steps(
            bpy.context, 1, vert, {}, {}, targets, {}, start,
            display_pins_by_uuid={})

    def expected_pose(name, frame):
        ob = bpy.data.objects[name]
        scene = bpy.context.scene
        saved = scene.frame_current
        mod = ob.modifiers.get(pc2.MODIFIER_NAME)
        shown = None if mod is None else mod.show_viewport
        if mod is not None:
            mod.show_viewport = False
        scene.frame_set(frame)
        co = np.array(real_eval(ob), dtype=np.float32)
        scene.frame_set(saved)
        if mod is not None:
            mod.show_viewport = shown
        return co

    def has_file(name):
        key = pc2.object_pc2_key_readonly(bpy.data.objects[name])
        return bool(key) and os.path.exists(pc2.get_pc2_path(key))

    def drain(steps, at_evaluation=None, act=None):
        done = False
        for _ in steps:
            turns[0] += 1
            if act is not None and not done and len(seen) >= at_evaluation:
                done = True
                if act() is False:
                    steps.close()
                    break

    utils.eval_deform_local_positions = counted
    try:
        # ----- A, B -----
        for parked in (False, True):
            names = build_case("parked" if parked else "there")
            start = bpy.context.scene.frame_start
            bpy.context.scene.frame_set(start + (9 if parked else 0))
            expected = {n: expected_pose(n, start) for n in names}
            del seen[:]
            drain(steps_for(names, start))
            early = [s for s in seen if s[1]]
            turns_seen = {s[2] for s in seen}
            label = "parked" if parked else "there"
            check("A_every_pose_is_read_before_the_first_cache_" + label,
                  len(seen) >= COUNT and not early
                  and len(turns_seen) >= COUNT and cached() == COUNT,
                  {"evaluations": len(seen), "with_a_cache": early,
                   "turns": len(turns_seen), "cached": cached()})
            pc2.cache_files.release_all()
            worst = {}
            for name in names:
                key = pc2.object_pc2_key_readonly(bpy.data.objects[name])
                path = pc2.get_pc2_path(key)
                size = len(expected[name])
                frames = pc2.read_pc2_frame_count(path)
                gap = np.array(pc2.read_pc2_frame(path, 0, size))
                worst[name] = [frames, float(np.abs(gap - expected[name]).max())]
            check("B_the_caches_hold_the_poses_" + label,
                  all(f == 2 and d == 0.0 for f, d in worst.values())
                  and bpy.context.scene.frame_current
                  == start + (9 if parked else 0),
                  worst)

        # ----- C -----
        names = build_case("stopped")
        start = bpy.context.scene.frame_start
        del seen[:]
        drain(steps_for(names, start), at_evaluation=2, act=lambda: False)
        written = [n for n in names if has_file(n)]
        check("C_a_stop_between_two_poses_leaves_nothing",
              not written and cached() == 0 and 2 <= len(seen) < COUNT * 2,
              {"files": written, "cached": cached(),
               "evaluations": len(seen)})

        # ----- D -----
        names = build_case("deleted")
        start = bpy.context.scene.frame_start
        del seen[:]
        gone = names[-1]
        key = pc2.object_pc2_key(bpy.data.objects[gone])

        def delete():
            bpy.data.objects.remove(bpy.data.objects[gone])
            client._apply_resumes += 1

        drain(steps_for(names, start), at_evaluation=1, act=delete)
        check("D_an_object_deleted_between_two_poses_is_skipped",
              cached() == COUNT - 1
              and not os.path.exists(pc2.get_pc2_path(key))
              and all(has_file(n) for n in names if n != gone)
              and gone not in {s[0] for s in seen},
              {"cached": cached(), "evaluated": sorted({s[0] for s in seen})})
        pc2.cache_files.release_all()
    finally:
        utils.eval_deform_local_positions = real_eval


try:
    flow()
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
