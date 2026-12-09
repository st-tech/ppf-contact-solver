# File: scenarios/bl_capture_refuses_disabled_object.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A deformation capture refuses an object disabled in viewports.
#
# Background: Blender does not evaluate such an object, so every frame read as
# its unmodified mesh. Both captures recorded no motion, reported success and
# replaced the capture that was there.
#
# No server, no solver. The job is stepped through the same functions the
# modal operator ticks.
#
#   A. static_capture_refuses_disabled: the job fails naming the object, and
#      the earlier capture keeps its motion.
#   B. pin_capture_refuses_disabled: the same for a pin.
#   C. eye_hidden_object_is_captured: an object only hidden in the view is
#      still evaluated, and both captures record its motion.

from __future__ import annotations

from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import traceback
result.setdefault("errors", [])
result.setdefault("checks", {})


def check(name, ok, details):
    result["checks"][name] = {"ok": bool(ok), "details": details}


try:
    import bpy
    import numpy as np

    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    api = imp(".ops.api")
    groups = imp(".models.groups")
    pc2 = imp(".core.pc2")
    static = imp(".ui.dynamics.static_deform_ops")
    pins = imp(".ui.dynamics.pin_capture_ops")
    scene = bpy.context.scene
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    scene.frame_start = 1
    scene.frame_end = 5

    def moving_cube(name):
        bpy.ops.mesh.primitive_cube_add()
        obj = bpy.context.object
        obj.name = name
        obj.shape_key_add(name="Basis")
        key = obj.shape_key_add(name="Rise", from_mix=False)
        for point in key.data:
            point.co.z += 2.0
        key.value = 0.0
        key.keyframe_insert("value", frame=1)
        key.value = 1.0
        key.keyframe_insert("value", frame=5)
        scene.frame_set(1)
        return obj

    def run_static(obj):
        errors = []
        entries = static._build_entries(scene, [obj], errors)
        started = static._start_job(bpy.context, entries)
        while static._tick_job(bpy.context, budget_ms=1000):
            pass
        failure = static._capture_job["error"]
        if not static._capture_job["aborted"]:
            static._finalize_job(bpy.context)
        static._cleanup_after_job(bpy.context)
        return started, errors, failure

    def motion(path):
        count = pc2.read_pc2_frame_count(path)
        verts = pc2.read_pc2_n_verts(path)
        frames = np.stack([pc2.read_pc2_frame(path, i, verts) for i in range(count)])
        return round(float(np.ptp(frames, axis=0).max()), 3)

    collider = moving_cube("Collider")
    solid = api.solver.create_group("Colliders", "STATIC")
    solid.add(collider.name)
    first = run_static(collider)
    path = pc2.get_pc2_path(pc2.static_deform_pc2_key(collider))
    before = motion(path)
    collider.hide_viewport = True
    disabled = run_static(collider)
    check("A_static_capture_refuses_disabled",
          not first[2] and before == 2.0 and "disabled in viewports" in disabled[2]
          and "Collider" in disabled[2] and motion(path) == 2.0,
          {"first": first, "before": before, "disabled": disabled,
           "after": motion(path)})
    collider.hide_viewport = False

    cloth = moving_cube("Cloth")
    vertex_group = cloth.vertex_groups.new(name="Held")
    vertex_group.add([0, 1], 1.0, "REPLACE")
    shell = api.solver.create_group("Cloths", "SHELL")
    shell.add(cloth.name)
    shell.create_pin(cloth.name, "Held")
    group = groups.get_active_group_by_uuid(scene, shell.uuid)
    slot = groups.get_group_slot_index(scene, shell.uuid)

    def run_pin():
        errors = []
        entry = pins._build_entry(scene, slot, 0, errors)
        started = pins._start_job(bpy.context, [entry])
        while pins._tick_job(bpy.context, budget_ms=1000):
            pass
        failure = pins._capture_job["error"]
        if not pins._capture_job["aborted"]:
            pins._finalize_job(bpy.context)
        pins._cleanup_after_job(bpy.context)
        return started, errors, failure

    first = run_pin()
    count = pins.pin_captured_frame_count(group.pin_vertex_groups[0])
    cloth.hide_viewport = True
    disabled = run_pin()
    check("B_pin_capture_refuses_disabled",
          not first[2] and count == 5 and "disabled in viewports" in disabled[2]
          and "Cloth" in disabled[2]
          and pins.pin_captured_frame_count(group.pin_vertex_groups[0]) == count,
          {"first": first, "count": count, "disabled": disabled})
    cloth.hide_viewport = False

    collider.hide_set(True)
    cloth.hide_set(True)
    eye_static = run_static(collider)
    eye_pin = run_pin()
    check("C_eye_hidden_object_is_captured",
          not eye_static[2] and motion(path) == 2.0 and not eye_pin[2],
          {"static": eye_static, "motion": motion(path), "pin": eye_pin})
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
