# File: scenarios/bl_capture_undo_keeps_cache_shown.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Going back to an undo step recorded while a deformation capture ran keeps
# the solver cache shown in the viewport.
#
# Background: a capture hides each captured object's ContactSolverCache
# modifier for the length of the job. The interface stays free meanwhile, so
# the user can edit, which records an undo step holding the hidden flag.
# Undoing back to it after the job ended showed the object without its solve,
# until the modifier was switched back on by hand.
#
#   A. undo_to_mid_pin_capture_shows_cache: pin capture, an edit during it,
#      then an undo back to that edit.
#   B. redo_to_mid_pin_capture_shows_cache: the same step reached by redo.
#   C. running_capture_keeps_cache_hidden: an undo while the capture still
#      runs, back to a step recorded during it, leaves it hidden.
#   D. static_capture_undo_shows_cache: A for a STATIC collider.
#   E. cache_hidden_by_user_stays_hidden: a cache the user had hidden before
#      the capture is hidden after the same undo.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, traceback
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

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    ctx.scene.frame_start = 1
    ctx.scene.frame_end = 3
    ctx.scene.frame_set(1)

    ng = bpy.data.node_groups.new("_undo_capture_sp", "GeometryNodeTree")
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

    cloth = deforming_plane("UndoCaptureCloth", 0.0)
    cloth.vertex_groups.new(name="Pin").add([0], 1.0, "REPLACE")
    collider = deforming_plane("UndoCaptureCollider", 3.0)
    ctx.view_layer.update()

    shell = solver_api.create_group("UndoCaptureShell", "SHELL")
    shell.add("UndoCaptureCloth")
    shell.create_pin("UndoCaptureCloth", "Pin")
    static = solver_api.create_group("UndoCaptureStatic", "STATIC")
    static.add("UndoCaptureCollider")
    shell_uuid = shell.uuid

    # An undo replaces the data, so everything is looked up again each time.
    def shown(name):
        return bool(bpy.data.objects[name].modifiers[pc2.MODIFIER_NAME].show_viewport)

    def push(message):
        bpy.ops.ed.undo_push(message=message)

    def edit(name):
        bpy.data.objects.new(name, None)
        push(name)

    def finish(module, advance, finalize, cleanup):
        more, aborted, error = getattr(module, advance)(bpy.context)
        while more:
            more, aborted, error = getattr(module, advance)(bpy.context)
        written = getattr(module, finalize)(bpy.context)
        getattr(module, cleanup)(bpy.context)
        push("capture")
        return [aborted, error, list(written)]

    def pin_start():
        gi = groups_mod.get_group_slot_index(bpy.context.scene, shell_uuid)
        return pc.start_capture_for_pins(bpy.context, [(gi, 0)])

    def pin_finish():
        return finish(pc, "advance_pin_capture", "finalize_pin_capture",
                      "cleanup_pin_capture")

    push("before")
    ok, err = pin_start()
    edit("mid_a")
    edit("mid_b")
    # An undo while the capture runs, to a step recorded during it.
    bpy.ops.ed.undo()
    running = shown("UndoCaptureCloth")
    record("C_running_capture_keeps_cache_hidden",
           ok and running is False, {"start": [ok, err], "shown": running})
    bpy.ops.ed.redo()
    job = pin_finish()
    after_job = shown("UndoCaptureCloth")
    bpy.ops.ed.undo()
    undone = shown("UndoCaptureCloth")
    record("A_undo_to_mid_pin_capture_shows_cache",
           ok and after_job and "mid_b" in bpy.data.objects and undone is True,
           {"job": job, "after_job": after_job, "after_undo": undone})
    bpy.ops.ed.undo()
    bpy.ops.ed.undo()
    bpy.ops.ed.redo()
    redone = shown("UndoCaptureCloth")
    record("B_redo_to_mid_pin_capture_shows_cache",
           "mid_a" in bpy.data.objects and redone is True,
           {"after_redo": redone})

    push("before static")
    ok, err = sd.start_capture_for_objects(
        bpy.context, [bpy.data.objects["UndoCaptureCollider"]])
    during = shown("UndoCaptureCollider")
    edit("mid_static")
    job = finish(sd, "advance_capture", "finalize_capture", "cleanup_capture")
    bpy.ops.ed.undo()
    undone = shown("UndoCaptureCollider")
    record("D_static_capture_undo_shows_cache",
           ok and not during and "mid_static" in bpy.data.objects and undone is True,
           {"start": [ok, err], "during": during, "job": job, "after_undo": undone})

    bpy.data.objects["UndoCaptureCloth"].modifiers[pc2.MODIFIER_NAME].show_viewport = False
    push("hidden by the user")
    ok, err = pin_start()
    edit("mid_hidden")
    job = pin_finish()
    after_job = shown("UndoCaptureCloth")
    bpy.ops.ed.undo()
    undone = shown("UndoCaptureCloth")
    record("E_cache_hidden_by_user_stays_hidden",
           ok and after_job is False and "mid_hidden" in bpy.data.objects
           and undone is False,
           {"start": [ok, err], "job": job, "after_job": after_job,
            "after_undo": undone})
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
