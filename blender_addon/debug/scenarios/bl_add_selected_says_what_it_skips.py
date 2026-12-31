# File: scenarios/bl_add_selected_says_what_it_skips.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Add Selected says why it left a selected object out.
#
# Background: the button skipped every object whose type the group does not
# take without a word, so a rope (a curve) added to a Shell group, or a
# camera or text selected alone, looked like a button that did nothing.
#
#   A. curve_names_the_rod_group: a curve with a mesh into a Shell group:
#      the mesh is added and the curve is reported.
#   B. nothing_added_says_why: a camera alone: reported, nothing added.
#   C. camera_beside_a_mesh_is_silent: a mesh and a camera: the mesh is
#      added and nothing is reported (a box select sweeps cameras up).
#   D. rod_group_takes_the_curve: the same curve into a Rod group.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

BACKENDS = ("real",)

NEEDS_BLENDER = True

# The operator is a stepped one, which needs the window's event loop.
NEEDS_EVENT_LOOP = True

PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
import traceback
result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    reports = __import__(pkg + ".core.op_reports", fromlist=["x"])
    groups_mod = __import__(pkg + ".models.groups", fromlist=["x"])

    def mesh(name, z):
        data = bpy.data.meshes.new(name)
        data.from_pydata([(0, 0, z), (1, 0, z), (1, 1, z), (0, 1, z)], [], [(0, 1, 2, 3)])
        obj = bpy.data.objects.new(name, data)
        bpy.context.scene.collection.objects.link(obj)
        return obj

    for old in list(bpy.data.objects):
        bpy.data.objects.remove(old)
    sheet_a, sheet_b = mesh("SheetA", 0.0), mesh("SheetB", 1.0)
    curve = bpy.data.curves.new("Rope", "CURVE")
    spline = curve.splines.new("POLY")
    spline.points.add(1)
    spline.points[1].co = (1.0, 0.0, 0.0, 1.0)
    rope = bpy.data.objects.new("Rope", curve)
    camera = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam"))
    for obj in (rope, camera):
        bpy.context.scene.collection.objects.link(obj)

    def add_group(object_type):
        bpy.ops.object.create_group()
        uid = bpy.context.scene.zozo_contact_solver.state.current_group_uuid
        group = groups_mod.get_active_group_by_uuid(bpy.context.scene, uid)
        group.object_type = object_type
        return groups_mod.get_group_slot_index(bpy.context.scene, uid), group

    def add(slot, group, objects):
        before = [a.name for a in group.assigned_objects]
        with bpy.context.temp_override(selected_objects=objects), reports.hearing() as said:
            bpy.ops.object.add_objects_to_group(group_index=slot)
        added = [a.name for a in group.assigned_objects if a.name not in before]
        return {"added": added, "warnings": said.of("WARNING")}

    slot, shell = add_group("SHELL")
    s = add(slot, shell, [sheet_a, rope])
    mcp_check(result, "A_curve_names_the_rod_group",
              s["added"] == ["SheetA"] and len(s["warnings"]) == 1
              and "Rope" in s["warnings"][0] and "Rod group" in s["warnings"][0], s)

    s = add(slot, shell, [camera])
    mcp_check(result, "B_nothing_added_says_why",
              s["added"] == [] and len(s["warnings"]) == 1 and "Cam" in s["warnings"][0], s)

    s = add(slot, shell, [sheet_b, camera])
    mcp_check(result, "C_camera_beside_a_mesh_is_silent",
              s["added"] == ["SheetB"] and s["warnings"] == [], s)

    slot, rod = add_group("ROD")
    s = add(slot, rod, [rope])
    mcp_check(result, "D_rod_group_takes_the_curve",
              s["added"] == ["Rope"] and s["warnings"] == [], s)

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = ml.MCP_LIB + "\nimport traceback\n" + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
