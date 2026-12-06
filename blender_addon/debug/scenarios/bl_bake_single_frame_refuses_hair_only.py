# File: scenarios/bl_bake_single_frame_refuses_hair_only.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Bake Single Frame of everything refuses a scene where only Hair Curves
# carry a solve, as Bake Animation does.
#
# Background: a Hair Curves object takes no keyframes, so a bake leaves it on
# its solver cache. With nothing else cached, Bake Animation refuses ("No
# bakeable objects"), but Bake Single Frame finished with "Baked single frame
# for 0 object(s)" after moving the timeline to the bake's start frame, and
# the MCP tool answered "initiated".
#
#   A. bake_single_frame_refuses_hair_only: the operator answers CANCELLED,
#      the current frame stays where it was, and the hair keeps its group
#      and its cache.
#   B. mcp_bake_single_frame_refuses_hair_only: the MCP tool answers an error
#      and changes nothing either.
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
    scene_tools = __import__(pkg + ".mcp.handlers.scene",
                             fromlist=["bake_all_single_frame"])
    pc2 = __import__(pkg + ".core.pc2", fromlist=["_curve_cache"])
    import numpy as np
    scene = bpy.context.scene
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)

    curves = bpy.data.hair_curves.new("Strands")
    curves.add_curves([3])
    hair = bpy.data.objects.new("Strands", curves)
    scene.collection.objects.link(hair)
    rod = group_tools.create_group({"name": "Hair", "type": "ROD"})
    added = group_tools.add_objects_to_group(
        {"group_uuid": rod["group_uuid"], "object_names": [hair.name]})
    slot = groups_mod.get_group_slot_index(scene, rod["group_uuid"])
    group = getattr(groups_mod.get_addon_data(scene), "object_group_%d" % slot)
    key = pc2.object_pc2_key_readonly(hair)
    pc2._curve_cache[key] = np.zeros((2, 3, 3), dtype=np.float32)

    def assigned():
        return [a.name for a in group.assigned_objects]

    scene.frame_start = 1
    scene.frame_set(7)
    panel = bpy.ops.solver.bake_all_single_frame("EXEC_DEFAULT")
    frame_after_panel = scene.frame_current
    result["checks"]["A_bake_single_frame_refuses_hair_only"] = {
        "ok": added.get("status") == "success"
        and bool(key)
        and panel == {"CANCELLED"}
        and frame_after_panel == 7
        and assigned() == [hair.name]
        and key in pc2._curve_cache,
        "details": {"added": added.get("status"), "panel": sorted(panel),
                    "frame": frame_after_panel, "assigned": assigned()},
    }

    reply = scene_tools.bake_all_single_frame({})
    result["checks"]["B_mcp_bake_single_frame_refuses_hair_only"] = {
        "ok": reply.get("status") == "error"
        and scene.frame_current == 7
        and assigned() == [hair.name]
        and key in pc2._curve_cache,
        "details": {"reply": reply, "frame": scene.frame_current,
                    "assigned": assigned()},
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
