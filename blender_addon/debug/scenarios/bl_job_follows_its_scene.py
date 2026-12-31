# File: scenarios/bl_job_follows_its_scene.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A bake or a deformation capture belongs to the scene it started on, even
# when the window is given another scene while it runs.
#
# Background: these jobs last many timer ticks and read the active scene each
# tick. A capture then stepped the other scene's timeline and put the first
# scene's frame on it afterwards, leaving the first scene at the frame it had
# stopped on and the other scene on a frame it never had; a bake took the
# finished objects out of the groups of the other scene, so the objects stayed
# in their own group with their solver cache gone. A bake that undo had
# stopped also left a flag behind that named the next stopped bake an undo's.
#
#   A. static_capture_stops_on_scene_change: the capture stops with a message
#      naming the scene change; the scene it ran on is back on its frame and
#      the other scene's frame was never touched.
#   B. pin_capture_stops_on_scene_change: the same for a pin capture.
#   C. bake_finishes_on_its_own_scene: finishing the bake with the other scene
#      active takes the object out of the group of the scene it started on.
#   D. undo_stop_is_not_kept: after a bake stopped by undo has ended, the
#      next one is not told it was.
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


def deformer(name):
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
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
    sock.keyframe_insert("default_value", frame=400)
    return ng


try:
    sd = __import__(pkg + ".ui.dynamics.static_deform_ops",
                    fromlist=["start_capture_for_objects"])
    pc = __import__(pkg + ".ui.dynamics.pin_capture_ops",
                    fromlist=["start_capture_for_pins"])
    bake = __import__(pkg + ".ui.dynamics.bake_ops", fromlist=["_bake_job"])
    solver_api = __import__(pkg + ".ops.api", fromlist=["solver"]).solver
    groups_mod = __import__(pkg + ".models.groups",
                            fromlist=["get_group_slot_index"])
    ctx = bpy.context
    scene = ctx.scene
    window = ctx.window_manager.windows[0]

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene.frame_start = 1
    scene.frame_end = 400
    scene.frame_set(7)

    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 0.0, 0.0))
    wall = ctx.active_object
    wall.name = "SceneWall"
    wall.modifiers.new("Deform", "NODES").node_group = deformer("_scene_wall")
    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(5.0, 0.0, 0.0))
    cloth = ctx.active_object
    cloth.name = "SceneCloth"
    cloth.vertex_groups.new(name="PinOne").add([0], 1.0, "REPLACE")
    cloth.modifiers.new("Deform", "NODES").node_group = deformer("_scene_cloth")

    other = bpy.data.scenes.new("RigOtherScene")
    other.frame_start, other.frame_end = 1, 10
    other.frame_current = 5
    other.collection.objects.link(wall)
    other.collection.objects.link(cloth)

    wall_group = solver_api.create_group("SceneWallG", "STATIC")
    wall_group.add(wall.name)
    cloth_group = solver_api.create_group("SceneClothG", "SHELL")
    cloth_group.add(cloth.name)
    cloth_group.create_pin(cloth.name, "PinOne")
    gi = groups_mod.get_group_slot_index(scene, cloth_group.uuid)
    wall_gi = groups_mod.get_group_slot_index(scene, wall_group.uuid)
    scene.frame_set(7)

    def other_active():
        window.scene = other
        return ctx.temp_override(window=window, screen=window.screen,
                                 scene=other)

    def back():
        window.scene = scene

    # A. a static capture
    ok, err = sd.start_capture_for_objects(ctx, [wall])
    try:
        more = sd._tick_job(ctx, budget_ms=1)
        stepped = scene.frame_current
        with other_active():
            more_later, aborted, error = sd.advance_capture(ctx)
            sd.cleanup_capture(ctx)
        back()
    finally:
        if sd._capture_job["active"]:
            sd.cleanup_capture(ctx)
    record("A_static_capture_stops_on_scene_change",
           ok and more and stepped != 7 and aborted and not more_later
           and "scene" in error and scene.frame_current == 7
           and other.frame_current == 5 and not sd.is_capture_running(),
           {"start": [ok, err], "stepped_to": stepped, "aborted": aborted,
            "error": error, "scene_frame": scene.frame_current,
            "other_frame": other.frame_current})

    # B. a pin capture
    ok, err = pc.start_capture_for_pins(ctx, [(gi, 0)])
    try:
        # The vertices of the pin are read first, then the frames.
        more = pc._tick_job(ctx, budget_ms=1) and pc._tick_job(ctx, budget_ms=1)
        stepped = scene.frame_current
        with other_active():
            more_later, aborted, error = pc.advance_pin_capture(ctx)
            pc.cleanup_pin_capture(ctx)
        back()
    finally:
        if pc._capture_job["active"]:
            pc.cleanup_pin_capture(ctx)
    record("B_pin_capture_stops_on_scene_change",
           ok and more and stepped != 7 and aborted and not more_later
           and "scene" in error and scene.frame_current == 7
           and other.frame_current == 5 and not pc.is_pin_capture_running(),
           {"start": [ok, err], "stepped_to": stepped, "aborted": aborted,
            "error": error, "scene_frame": scene.frame_current,
            "other_frame": other.frame_current})

    # C. a bake finishing with the other scene active
    group = getattr(groups_mod.get_addon_data(scene), f"object_group_{wall_gi}")
    before = [item.name for item in group.assigned_objects]
    queue = bake._build_queue(ctx)
    ok, err = bake._start_job(queue, kind="all")
    try:
        while bake._tick_job():
            pass
        with other_active():
            baked = bake._finalize_job(ctx)
        back()
    finally:
        bake._reset_job()
    after = [item.name for item in group.assigned_objects]
    record("C_bake_finishes_on_its_own_scene",
           ok and bool(before) and wall.name not in after
           and cloth.name not in [i.name for i in getattr(
               groups_mod.get_addon_data(scene), f"object_group_{gi}"
           ).assigned_objects],
           {"start": [ok, err], "queued": len(queue), "before": before,
            "after": after, "baked": list(baked)})

    # D. the stop an undo asked for is not kept
    bake._bake_job["active"] = True
    bake.interrupt_bake_for_undo()
    asked = bool(bake._bake_job["undone"])
    bake._reset_job()
    record("D_undo_stop_is_not_kept",
           asked and not bake._bake_job["undone"],
           {"asked": asked, "kept": bool(bake._bake_job["undone"])})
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
