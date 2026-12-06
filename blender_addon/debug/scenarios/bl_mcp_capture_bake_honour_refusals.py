# File: scenarios/bl_mcp_capture_bake_honour_refusals.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The MCP capture and bake tools refuse what their operators refuse.
#
# Background: an operator that refuses with a WARNING returns CANCELLED in
# silence through bpy.ops, and four tools ignored the result.
# capture_static_deformation and recapture_all_deformations answered "Started"
# for a STATIC mesh with no vertices that a keyframed parent moves, which the
# capture cannot record; bake_group_animation answered "Baked" for a Hair
# Curves object, which takes no keyframes; bake_all_animation answered
# "initiated" when the only cached object was a Hair Curves object.
#
#   A. mcp_static_capture_refuses_empty_mesh: the tool answers an error, no
#      capture job runs and no cache exists; the operator the panel runs
#      still answers CANCELLED.
#   B. mcp_recapture_all_refuses_empty_mesh: the same for Re-capture All.
#   C. mcp_bake_group_refuses_hair: the tool answers an error and the hair
#      stays in its group; the operator still answers CANCELLED.
#   D. mcp_bake_all_refuses_hair_only: with a solve held only by the hair,
#      the tool answers an error, no bake runs and the hair keeps its group
#      and its cache; the operator still answers CANCELLED.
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

try:
    groups_mod = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])
    group_tools = __import__(pkg + ".mcp.handlers.group",
                             fromlist=["create_group"])
    object_tools = __import__(pkg + ".mcp.handlers.object_ops",
                              fromlist=["capture_static_deformation"])
    scene_tools = __import__(pkg + ".mcp.handlers.scene",
                             fromlist=["bake_all_animation"])
    static_ops = __import__(pkg + ".ui.dynamics.static_deform_ops",
                            fromlist=["_capture_job"])
    bake_ops = __import__(pkg + ".ui.dynamics.bake_ops",
                          fromlist=["_bake_job"])
    pc2 = __import__(pkg + ".core.pc2", fromlist=["_curve_cache"])
    import numpy as np
    scene = bpy.context.scene

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    parent = bpy.data.objects.new("Mover", None)
    scene.collection.objects.link(parent)
    parent.location = (0.0, 0.0, 0.0)
    parent.keyframe_insert("location", frame=1)
    parent.location = (1.0, 0.0, 0.0)
    parent.keyframe_insert("location", frame=5)

    mesh = bpy.data.meshes.new("NoVerts")
    obj = bpy.data.objects.new("NoVerts", mesh)
    scene.collection.objects.link(obj)
    obj.parent = parent

    made = group_tools.create_group({"name": "Wall", "type": "STATIC"})
    group_uuid = made["group_uuid"]
    added = group_tools.add_objects_to_group(
        {"group_uuid": group_uuid, "object_names": [obj.name]})
    slot = groups_mod.get_group_slot_index(scene, group_uuid)

    reply = object_tools.capture_static_deformation(
        {"group_uuid": group_uuid, "object_name": obj.name})
    job_after_tool = bool(static_ops._capture_job["active"])
    panel = bpy.ops.object.capture_static_deformation(
        "EXEC_DEFAULT", group_index=slot)
    result["checks"]["A_mcp_static_capture_refuses_empty_mesh"] = {
        "ok": made.get("status") == "success"
        and added.get("status") == "success"
        and reply.get("status") == "error"
        and not job_after_tool
        and not static_ops.object_has_deformation_cache(obj)
        and panel == {"CANCELLED"},
        "details": {"added": added, "reply": reply,
                    "job_after_tool": job_after_tool,
                    "panel": sorted(panel)},
    }

    all_reply = object_tools.recapture_all_deformations({})
    all_job = bool(static_ops._capture_job["active"])
    all_panel = bpy.ops.solver.recapture_all_deformations()
    result["checks"]["B_mcp_recapture_all_refuses_empty_mesh"] = {
        "ok": all_reply.get("status") == "error"
        and not all_job
        and not static_ops.object_has_deformation_cache(obj)
        and all_panel == {"CANCELLED"},
        "details": {"reply": all_reply, "job_after_tool": all_job,
                    "panel": sorted(all_panel)},
    }

    group_tools.delete_all_groups({})
    curves = bpy.data.hair_curves.new("Strands")
    curves.add_curves([3])
    hair = bpy.data.objects.new("Strands", curves)
    scene.collection.objects.link(hair)
    rod = group_tools.create_group({"name": "Hair", "type": "ROD"})
    rod_uuid = rod["group_uuid"]
    hair_added = group_tools.add_objects_to_group(
        {"group_uuid": rod_uuid, "object_names": [hair.name]})
    rod_slot = groups_mod.get_group_slot_index(scene, rod_uuid)
    rod_group = getattr(groups_mod.get_addon_data(scene),
                        "object_group_%d" % rod_slot)

    def hair_assigned():
        return [a.name for a in rod_group.assigned_objects]

    one_reply = group_tools.bake_group_animation(
        {"group_uuid": rod_uuid, "object_name": hair.name})
    one_job = bool(bake_ops._bake_job["active"])
    one_panel = bpy.ops.object.bake_animation(
        "EXEC_DEFAULT", group_index=rod_slot)
    result["checks"]["C_mcp_bake_group_refuses_hair"] = {
        "ok": hair_added.get("status") == "success"
        and one_reply.get("status") == "error"
        and not one_job
        and hair_assigned() == [hair.name]
        and one_panel == {"CANCELLED"},
        "details": {"added": hair_added, "reply": one_reply,
                    "job_after_tool": one_job, "panel": sorted(one_panel),
                    "assigned": hair_assigned()},
    }

    key = pc2.object_pc2_key_readonly(hair)
    pc2._curve_cache[key] = np.zeros((2, 3, 3), dtype=np.float32)
    every_reply = scene_tools.bake_all_animation({})
    every_job = bool(bake_ops._bake_job["active"])
    every_panel = bpy.ops.solver.bake_all_animation("EXEC_DEFAULT")
    result["checks"]["D_mcp_bake_all_refuses_hair_only"] = {
        "ok": bool(key)
        and every_reply.get("status") == "error"
        and not every_job
        and hair_assigned() == [hair.name]
        and key in pc2._curve_cache
        and every_panel == {"CANCELLED"},
        "details": {"reply": every_reply, "job_after_tool": every_job,
                    "panel": sorted(every_panel),
                    "assigned": hair_assigned()},
    }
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
