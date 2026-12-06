# File: scenarios/bl_capture_save_keeps_cache_shown.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A .blend saved while a deformation capture runs keeps its solver cache
# shown in the viewport.
#
# Background: a capture hides each captured object's ContactSolverCache
# modifier for the length of the job, so the samples read the deformers
# rather than the previous solve, and shows it again when the job ends. The
# panel stays live while the job runs, so the file can be saved in between,
# and the save wrote the hidden flag. Opening that file later showed the
# object without its solve until the modifier was switched back on by hand.
#
#   A. pin_capture_save_shows_cache: a file saved during a pin capture has
#      the cloth's cache modifier shown.
#   B. pin_capture_stays_suspended: the running pin capture still has the
#      modifier hidden after the save, so it keeps sampling the deformers.
#   C. static_capture_save_shows_cache: the same for a STATIC collider
#      saved during a static deformation capture.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, os, tempfile, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})


def record(name, ok, details=None):
    result["checks"][name] = {"ok": bool(ok), "details": details or {}}


try:
    pc = __import__(pkg + ".ui.dynamics.pin_capture_ops",
                    fromlist=["start_capture_for_pins"])
    sd = __import__(pkg + ".ui.dynamics.static_deform_ops",
                    fromlist=["start_capture_for_objects"])
    pc2 = __import__(pkg + ".core.pc2", fromlist=["MODIFIER_NAME"])
    solver_api = __import__(pkg + ".ops.api", fromlist=["solver"]).solver
    groups_mod = __import__(pkg + ".models.groups",
                            fromlist=["get_group_slot_index"])
    ctx = bpy.context
    scene = ctx.scene
    work = tempfile.mkdtemp()

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene.frame_start = 1
    scene.frame_end = 3
    scene.frame_set(1)

    ng = bpy.data.node_groups.new("_save_capture_sp", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT",
                            socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT",
                            socket_type="NodeSocketGeometry")
    gin = ng.nodes.new("NodeGroupInput")
    gout = ng.nodes.new("NodeGroupOutput")
    sp = ng.nodes.new("GeometryNodeSetPosition")
    ng.links.new(gin.outputs[0], sp.inputs["Geometry"])
    ng.links.new(sp.outputs["Geometry"], gout.inputs[0])
    sock = sp.inputs["Offset"]
    sock.default_value = (0.0, 0.0, 0.0)
    sock.keyframe_insert("default_value", frame=1)
    sock.default_value = (0.0, 0.0, 0.3)
    sock.keyframe_insert("default_value", frame=3)

    def deforming_plane(name, x):
        bpy.ops.mesh.primitive_plane_add(size=1.0, location=(x, 0.0, 0.0))
        obj = ctx.active_object
        obj.name = name
        obj.modifiers.new("Deform", "NODES").node_group = ng
        obj.modifiers.new(pc2.MODIFIER_NAME, "MESH_CACHE")
        return obj

    cloth = deforming_plane("SaveCaptureCloth", 0.0)
    cloth.vertex_groups.new(name="Pin").add([0], 1.0, "REPLACE")
    collider = deforming_plane("SaveCaptureCollider", 3.0)
    ctx.view_layer.update()

    shell = solver_api.create_group("SaveCaptureShell", "SHELL")
    shell.add(cloth.name)
    shell.create_pin(cloth.name, "Pin")
    static = solver_api.create_group("SaveCaptureStatic", "STATIC")
    static.add(collider.name)
    gi = groups_mod.get_group_slot_index(scene, shell.uuid)

    def shown_in_saved(path, name):
        with bpy.data.libraries.load(path) as (src, dst):
            dst.objects = [name]
        obj = dst.objects[0]
        mod = obj.modifiers.get(pc2.MODIFIER_NAME)
        shown = None if mod is None else bool(mod.show_viewport)
        bpy.data.objects.remove(obj)
        return shown

    def live_shown(obj):
        return bool(obj.modifiers[pc2.MODIFIER_NAME].show_viewport)

    pin_path = os.path.join(work, "pin.blend")
    ok, err = pc.start_capture_for_pins(ctx, [(gi, 0)])
    try:
        during = live_shown(cloth)
        bpy.ops.wm.save_as_mainfile(filepath=pin_path, copy=True)
        after_save = live_shown(cloth)
        more, aborted, error = pc.advance_pin_capture(ctx)
        while more:
            more, aborted, error = pc.advance_pin_capture(ctx)
        written = pc.finalize_pin_capture(ctx)
    finally:
        pc.cleanup_pin_capture(ctx)
    saved = shown_in_saved(pin_path, cloth.name)
    details = {"start": [ok, err], "during": during, "after_save": after_save,
               "saved": saved, "after_job": live_shown(cloth),
               "aborted": aborted, "error": error, "written": list(written)}
    record("A_pin_capture_save_shows_cache",
           ok and not during and saved is True, details)
    record("B_pin_capture_stays_suspended",
           ok and not after_save and not aborted and written[0] == 1
           and live_shown(cloth), details)

    static_path = os.path.join(work, "static.blend")
    ok, err = sd.start_capture_for_objects(ctx, [collider])
    try:
        during = live_shown(collider)
        bpy.ops.wm.save_as_mainfile(filepath=static_path, copy=True)
        after_save = live_shown(collider)
        more, aborted, error = sd.advance_capture(ctx)
        while more:
            more, aborted, error = sd.advance_capture(ctx)
        written = sd.finalize_capture(ctx)
    finally:
        sd.cleanup_capture(ctx)
    saved = shown_in_saved(static_path, collider.name)
    record("C_static_capture_save_shows_cache",
           ok and not during and not after_save and saved is True
           and not aborted and written[0] == 1 and live_shown(collider),
           {"start": [ok, err], "during": during, "after_save": after_save,
            "saved": saved, "after_job": live_shown(collider),
            "aborted": aborted, "error": error, "written": list(written)})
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
