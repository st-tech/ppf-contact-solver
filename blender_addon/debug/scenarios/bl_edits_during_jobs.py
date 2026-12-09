# File: scenarios/bl_edits_during_jobs.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The interface and the MCP tools stay live while a bake or a capture steps
# the timeline, so an edit can land in the middle of a job. None of them may
# make the job write to something the edit took away, or key a frame the job
# chose.
#
# Background: a static capture wrote its recording onto an object that had
# left its STATIC group (or whose group was deleted) meanwhile, and the pin
# capture and the bake finished as if nothing had changed. A bake the user
# aborted after an undo had interrupted an earlier one still said "stopped by
# undo". Add Keyframe, Add checkpoint and Add Map Sample read the timeline's
# current frame while a job was walking it, and Render Animation started
# beside a bake or a capture.
#
#   A. static_capture_stops_when_object_leaves: the object is removed from its
#      group mid-capture; the job aborts with the reason and no cache exists.
#   B. static_capture_writes_when_unedited: the same capture left alone writes.
#   C. pin_capture_stops_when_pin_removed: the pin is deleted mid-capture; the
#      job aborts with the reason and no pin cache exists.
#   D. pin_capture_writes_when_unedited.
#   E. undo_stops_both_captures: an undo or redo ends a running capture.
#   F. bake_refusal_tracks_the_group: left_group_refusal is empty while the
#      object stays in its slot and names it once it is gone; reset clears
#      the undone and error fields.
#   G. frame_buttons_grey_while_a_job_runs: the five current-frame buttons and
#      Render Animation are refused while a capture runs, accepted idle, and a
#      capture is refused while Render Animation runs.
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


def _set_position_group(name, offset):
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT",
                            socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT",
                            socket_type="NodeSocketGeometry")
    gin = ng.nodes.new("NodeGroupInput")
    gout = ng.nodes.new("NodeGroupOutput")
    sp = ng.nodes.new("GeometryNodeSetPosition")
    sp.inputs["Offset"].default_value = offset
    ng.links.new(gin.outputs[0], sp.inputs["Geometry"])
    ng.links.new(sp.outputs["Geometry"], gout.inputs[0])
    return ng


try:
    sd = __import__(pkg + ".ui.dynamics.static_deform_ops", fromlist=["x"])
    pc = __import__(pkg + ".ui.dynamics.pin_capture_ops", fromlist=["x"])
    bake = __import__(pkg + ".ui.dynamics.bake_ops", fromlist=["x"])
    dbg = __import__(pkg + ".ui.debug_ops", fromlist=["x"])
    pc2 = __import__(pkg + ".core.pc2", fromlist=["x"])
    groups_mod = __import__(pkg + ".models.groups", fromlist=["x"])
    state_mod = __import__(pkg + ".ui.state", fromlist=["x"])
    solver_api = __import__(pkg + ".ops.api", fromlist=["solver"]).solver
    ctx = bpy.context
    scene = ctx.scene

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene.frame_start = 1
    scene.frame_end = 4

    def plane(name, x, z):
        bpy.ops.mesh.primitive_plane_add(size=2.0, location=(x, 0.0, 0.0))
        o = ctx.active_object
        o.name = name
        o.modifiers.new("Deform", "NODES").node_group = _set_position_group(
            "_edit_" + name, (0.0, 0.0, z))
        return o

    s_obj = plane("EditStatic", 0.0, 0.3)
    c_obj = plane("EditCloth", 3.0, 0.5)
    c_obj.vertex_groups.new(name="PinVG").add(
        list(range(len(c_obj.data.vertices))), 1.0, "REPLACE")
    ctx.view_layer.update()
    static = solver_api.create_group("EditStaticG", "STATIC")
    static.add(s_obj.name)
    cloth = solver_api.create_group("EditClothG", "SHELL")
    cloth.add(c_obj.name)
    pin = cloth.create_pin(c_obj.name, "PinVG")
    cloth_uuid = cloth.uuid
    static_uuid = static.uuid

    def drain(advance):
        more, aborted, error = advance(ctx)
        n = 0
        while more and n < 500:
            more, aborted, error = advance(ctx)
            n += 1
        return aborted, error

    def static_run(edit):
        ok, err = sd.start_capture_for_objects(ctx, [s_obj])
        if not ok:
            return {"start": err}
        advanced = sd.advance_capture(ctx)
        if edit:
            edit()
        aborted, error = drain(sd.advance_capture)
        written = sd.finalize_capture(ctx) if not aborted else (0, 0)
        sd.cleanup_capture(ctx)
        return {"aborted": aborted, "error": error, "written": list(written),
                "cache": bool(pc2.has_static_deform_animation(s_obj))}

    def pin_run(edit):
        specs = pc.collect_capturable_pins(ctx)
        ok, err = pc.start_capture_for_pins(ctx, specs)
        if not ok:
            return {"start": err}
        pc.advance_pin_capture(ctx)
        if edit:
            edit()
        aborted, error = drain(pc.advance_pin_capture)
        written = pc.finalize_pin_capture(ctx) if not aborted else (0, 0)
        pc.cleanup_pin_capture(ctx)
        return {"aborted": aborted, "error": error, "written": list(written),
                "cache": bool(pc2.has_pin_anim_pc2(c_obj, "PinVG"))}

    # A: the object leaves its group mid-capture.
    a = static_run(lambda: static.remove(s_obj.name))
    record("A_static_capture_stops_when_object_leaves",
           a.get("aborted") is True and "no longer in an active STATIC" in a.get("error", "")
           and a.get("cache") is False, a)
    static = solver_api.create_group("EditStaticG2", "STATIC")
    static.add(s_obj.name)
    # B: left alone, it writes.
    b = static_run(None)
    record("B_static_capture_writes_when_unedited",
           b.get("aborted") is False and b.get("written", [0])[0] == 1
           and b.get("cache") is True, b)

    # C: the pin goes mid-capture.
    c = pin_run(lambda: pin.delete())
    record("C_pin_capture_stops_when_pin_removed",
           c.get("aborted") is True and "is gone" in c.get("error", "")
           and c.get("cache") is False, c)
    pin = cloth.create_pin(c_obj.name, "PinVG")
    d = pin_run(None)
    record("D_pin_capture_writes_when_unedited",
           d.get("aborted") is False and d.get("written", [0])[0] == 1
           and d.get("cache") is True, d)

    # E: an undo or redo ends both captures.
    ok_s, _ = sd.start_capture_for_objects(ctx, [s_obj])
    state_mod._carry_records()
    s_ab = sd.advance_capture(ctx)
    sd.cleanup_capture(ctx)
    specs = pc.collect_capturable_pins(ctx)
    ok_p, _ = pc.start_capture_for_pins(ctx, specs)
    state_mod._carry_records()
    p_ab = pc.advance_pin_capture(ctx)
    pc.cleanup_pin_capture(ctx)
    record("E_undo_stops_both_captures",
           ok_s and ok_p and s_ab[1] is True and "undo" in s_ab[2]
           and p_ab[1] is True and "undo" in p_ab[2], {"s": list(s_ab), "p": list(p_ab)})

    # F: the bake's group check, and its reset.
    gi = groups_mod.get_group_slot_index(scene, static.uuid)
    assigned = groups_mod.get_active_group_by_uuid(scene, static.uuid).assigned_objects[0].uuid
    entry = {"group_index": gi, "assigned_uuid": assigned, "obj_name": "EditStatic"}
    bake._bake_job["scene_uid"] = scene.session_uid  # the scene the bake started on
    here = bake.left_group_refusal([entry])
    static.remove(s_obj.name)
    gone = bake.left_group_refusal([entry])
    bake._bake_job["undone"] = True
    bake._bake_job["error"] = "x"
    bake._reset_job()
    record("F_bake_refusal_tracks_the_group",
           here == "" and "EditStatic" in gone
           and bake._bake_job["undone"] is False and bake._bake_job["error"] == "",
           {"here": here, "gone": gone})

    # G: buttons that read the current frame, and Render Animation.
    names = [
        ("dyn", pkg + ".ui.dynamics.dyn_param_ops", "SCENE_OT_AddDynParamKeyframe"),
        ("collider", pkg + ".ui.dynamics.invisible_collider_ops", "SCENE_OT_AddColliderKeyframe"),
        ("map", pkg + ".ui.dynamics.material_map_ops", "OBJECT_OT_AddMaterialMapSample"),
        ("checkpoint", pkg + ".ui.dynamics.save_checkpoint_ops", "SCENE_OT_AddSaveCheckpoint"),
        ("velocity", pkg + ".ui.dynamics.velocity_keyframe_ops", "OBJECT_OT_AddVelocityKeyframe"),
        ("render", pkg + ".ui.debug_ops", "DEBUG_OT_RenderAnimation"),
    ]
    classes = {k: getattr(__import__(m, fromlist=["x"]), c) for k, m, c in names}

    def polls():
        return {k: bool(c.poll(ctx)) for k, c in classes.items()}

    idle = polls()
    static = solver_api.create_group("EditStaticG3", "STATIC")
    static.add(s_obj.name)
    ok_s, err_s = sd.start_capture_for_objects(ctx, [s_obj])
    busy = polls()
    sd.cleanup_capture(ctx)
    dbg._render_anim_state["running"] = True
    try:
        render_busy = {"static": sd.capture_refusal("STATIC"), "bake": sd.capture_refusal("BAKE"),
                       "frame_walk": sd.frame_walk_refusal()}
    finally:
        dbg._render_anim_state["running"] = False
    record("G_frame_buttons_grey_while_a_job_runs",
           ok_s and all(idle.values()) and not any(busy.values())
           and all(render_busy.values()),
           {"idle": idle, "busy": busy, "render_busy": render_busy, "start": [ok_s, err_s]})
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
