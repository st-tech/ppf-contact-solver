# File: scenarios/bl_rod_start_pose_no_toggle.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Reading the pose a rod starts from does not toggle its Wireframe modifier
# when nothing else would run. Each toggle makes Blender re-evaluate the whole
# scene and run every depsgraph handler, so an upload of 250 rods in 1000
# objects spent 1.7 s there, growing with the square of the object count.
#
# Counted, not timed: the depsgraph updates an upload makes.
#
#   A. updates_do_not_grow_with_rods: the updates of an upload of 8 rods are
#      the updates of an upload of 4.
#   B. same_pose_as_the_toggled_read: the pose read for a rod with only its
#      Wireframe, a hidden Wireframe, no vertex, a shape key at full value,
#      and one more visible modifier is the pose the toggled read gives (the
#      read forced through the toggles), bit for bit; a shape key and a
#      visible modifier still take the toggled read and move the pose.
#   C. edit_mode_is_not_read_as_rest: an object in Edit Mode takes the
#      toggled read.
#   D. an_upload_finds_its_objects_in_one_walk: an encode finds the objects
#      of its groups by UUID from one walk of the file per slice, not one walk
#      per lookup (about six per object, each walking the object list), at 4
#      and 8 rods, drained and in slices, and the index is closed between
#      slices.
#   E. a_new_identifier_is_found_inside_the_walk: an object stamped with a
#      UUID while the index is open is found by it.
#
# No event loop, server or solver, so it runs headless as well.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_BODY = r"""
import sys
import traceback

import numpy

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    dh = DriverHelpers(pkg, result)

    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    utils = imp(".core.utils")
    encoder = imp(".core.encoder")
    pc2 = imp(".core.pc2")
    uuidreg = imp(".core.uuid_registry")

    updates = [0]

    def on_update(*_):
        updates[0] += 1

    def rods(count):
        dh.api.solver.clear()
        for stale in list(bpy.data.objects):
            bpy.data.objects.remove(stale)
        dh.reset_scene_to_pinned_plane(name="Sheet")
        dh.save_blend(PROBE_DIR, "rod_start_pose.blend")
        dh.configure_state(project_name="rod_pose", frame_count=4)
        group = dh.api.solver.create_group("Rods", "ROD")
        out = []
        for i in range(count):
            mesh = bpy.data.meshes.new("rm%d" % i)
            mesh.from_pydata([(i * 0.3, 0, 1 + j * 0.1) for j in range(6)],
                             [(j, j + 1) for j in range(5)], [])
            obj = bpy.data.objects.new("rod%d" % i, mesh)
            bpy.context.collection.objects.link(obj)
            uuidreg.get_or_create_object_uuid(obj)
            group.add(obj.name)
            out.append(obj)
        bpy.context.view_layer.update()
        return out

    def upload_updates(count):
        rods(count)
        bpy.app.handlers.depsgraph_update_post.append(on_update)
        updates[0] = 0
        try:
            data = encoder.prepare_upload(bpy.context)
        finally:
            bpy.app.handlers.depsgraph_update_post.remove(on_update)
        return updates[0], len(data[0])

    small, big = upload_updates(4), upload_updates(8)
    dh.record("A_updates_do_not_grow_with_rods", small[0] == big[0],
              {"updates_4_rods": small, "updates_8_rods": big})

    # ----- B, C -----
    objs = rods(6)

    def wire(obj, shown=True):
        m = obj.modifiers.new("Wireframe", "WIREFRAME")
        m.show_viewport = shown
        return m

    wire(objs[0])
    wire(objs[1], shown=False)
    empty = bpy.data.objects.new("empty", bpy.data.meshes.new("em"))
    bpy.context.collection.objects.link(empty)
    wire(empty)
    objs.append(empty)
    wire(objs[2])
    objs[2].shape_key_add(name="Basis")
    key = objs[2].shape_key_add(name="Key")
    for v in key.data:
        v.co.z += 1.0
    key.value = 1.0
    wire(objs[3])
    d = objs[3].modifiers.new("Displace", "DISPLACE")
    d.strength = 0.5
    bpy.context.view_layer.update()

    def read(obj):
        names = pc2.display_only_modifier_names(obj, "ROD")
        return utils.eval_deform_local_positions(
            obj, bpy.context, exclude_modifier_names=names)

    def forced(obj):
        real = utils._evaluates_to_base_mesh
        utils._evaluates_to_base_mesh = lambda *a: False
        try:
            return read(obj)
        finally:
            utils._evaluates_to_base_mesh = real

    rows, bad = {}, []
    for obj in objs:
        fast, slow = read(obj), forced(obj)
        same = (fast is None) == (slow is None) and (
            fast is None or (fast.dtype == slow.dtype and fast.shape == slow.shape
                             and fast.tobytes() == slow.tobytes()))
        base = numpy.empty(len(obj.data.vertices) * 3, dtype=numpy.float32)
        obj.data.vertices.foreach_get("co", base)
        rows[obj.name] = {"same": same,
                          "moved": fast is not None and fast.size == base.size
                          and not numpy.array_equal(fast.reshape(-1), base)}
        if not same:
            bad.append(obj.name)
    dh.record("B_same_pose_as_the_toggled_read",
              not bad and rows["rod2"]["moved"] and rows["rod3"]["moved"]
              and not rows["rod0"]["moved"] and not rows["rod1"]["moved"],
              {"rows": rows, "bad": bad})

    edit = objs[4]
    bpy.context.view_layer.objects.active = edit
    edit.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        in_edit = utils._evaluates_to_base_mesh(edit, set())
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")
    dh.record("C_edit_mode_is_not_read_as_rest", in_edit is False,
              {"in_edit": in_edit})

    # ----- D, E -----
    uuids = imp(".core.uuid_registry")
    sliced = imp(".core.sliced_run")
    mesh_mod = imp(".core.encoder.mesh")
    outside = []
    real_get = uuids.get_object_by_uuid

    def counting(uid):
        if not uuids._index.depth:
            outside.append(uid)
        return real_get(uid)

    def count_lookups(count, sliced_run):
        rods(count)
        for module in list(sys.modules.values()):
            if getattr(module, "get_object_by_uuid", None) is real_get:
                module.get_object_by_uuid = counting
        del outside[:]
        depths = []
        try:
            if sliced_run:
                watch = sliced.SceneWatch(bpy.context)
                run = sliced.SlicedRun(watch, mesh_mod.encode_obj_steps(bpy.context))
                try:
                    while not run.advance(0.0):
                        depths.append(uuids._index.depth)
                finally:
                    run.end()
                    watch.close()
            else:
                encoder.prepare_upload(bpy.context)
        finally:
            for module in list(sys.modules.values()):
                if getattr(module, "get_object_by_uuid", None) is counting:
                    module.get_object_by_uuid = real_get
        return len(outside), depths

    drained = [count_lookups(4, False), count_lookups(8, False)]
    stepped_ = [count_lookups(4, True), count_lookups(8, True)]
    dh.record(
        "D_an_upload_finds_its_objects_in_one_walk",
        all(n == 0 for n, _ in drained + stepped_)
        and all(d == 0 for _, depths in stepped_ for d in depths)
        and len(stepped_[0][1]) > 1,
        {"drained": [n for n, _ in drained], "sliced": [n for n, _ in stepped_],
         "slices": [len(d) for _, d in stepped_]},
    )

    rods(2)
    probe = bpy.data.objects["rod0"]
    with uuids.object_index():
        found_before = uuids.get_object_by_uuid(uuids.get_object_uuid(probe)) is probe
        extra = bpy.data.objects.new("extra", bpy.data.meshes.new("em2"))
        bpy.context.collection.objects.link(extra)
        uid = uuids.get_or_create_object_uuid(extra)
        found_new = uuids.get_object_by_uuid(uid) is extra
    dh.record("E_a_new_identifier_is_found_inside_the_walk",
              found_before and bool(uid) and found_new,
              {"before": found_before, "new": found_new})
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 120.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
