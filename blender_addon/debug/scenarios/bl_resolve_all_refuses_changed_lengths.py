# File: scenarios/bl_resolve_all_refuses_changed_lengths.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A Resolve All Intersections run solves for the contact offsets, the SHELL
# contact gaps and the poses it read. The panel's run leaves the interface
# free, and a result must not be written when one of those changed under it.
#
#   A. a changed contact offset of the cloth, or of a collider, refuses.
#   B. so does a changed contact gap of the cloth.
#   C. so does a modifier added to a collider, which leaves its coordinates
#      and its matrix as they were.
#   D. a collider's gap, which the run does not read, and nothing changed: the
#      result is written.
#
# Pure UI scenario: no server, no solver.

from __future__ import annotations

from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import types, bpy, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    group_tools = __import__(pkg + ".mcp.handlers.group",
                             fromlist=["create_group"])
    ops = __import__(pkg + ".mesh_ops.shell_intersection_ops",
                     fromlist=["collect_scene"])
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)

    def sheet(name, verts):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(verts, [], [(0, 1, 2, 3)])
        mesh.update()
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.scene.collection.objects.link(obj)
        return obj

    flat = sheet("Flat", [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)])
    floor = sheet("Floor", [(0, 0, -1), (1, 0, -1), (1, 1, -1), (0, 1, -1)])
    made = {}
    for name, kind, member in (("Cloth", "SHELL", "Flat"),
                               ("Ground", "STATIC", "Floor")):
        made[name] = group_tools.create_group({"name": name, "type": kind})
        group_tools.add_objects_to_group(
            {"group_uuid": made[name]["group_uuid"], "object_names": [member]})
    bpy.context.view_layer.update()
    flat.select_set(True)
    models = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])

    def group_of(kind):
        return next(g for g in models.iterate_active_object_groups(bpy.context.scene)
                    if g.object_type == kind)

    def coords():
        return [tuple(v.co) for v in flat.data.vertices]

    def write_after(edit):
        scene = ops.collect_scene(bpy.context, selected_only=True, clearance=1.0)
        assert list(scene.targets) == ["Flat"], scene.targets
        plan = ops.Plan(None, scene, ops.Settings(clearance=scene.clearance))
        # A result that moves every written vertex, as a solve would.
        positions = [s.vert + 0.25 for s in scene.surfaces]
        rep = types.SimpleNamespace(converged=False, remaining=1)
        plan.accept = lambda *a: None
        edit()
        bpy.context.view_layer.update()
        before = coords()
        ops.OBJECT_OT_ResolveAllIntersections._write(
            None, bpy.context, plan, (positions, rep), False)
        return getattr(plan, "refused", None), before != coords()

    def grow(kind, name):
        def edit():
            group = group_of(kind)
            field = name
            if group.use_group_bounding_box_diagonal:
                field = name + "_rat"
            setattr(group, field, getattr(group, field) * 2.0 + 0.001)
        return edit

    def check(label, edit, refuses):
        refused, wrote = write_after(edit)
        result["checks"][label] = {
            "ok": bool(refused) == refuses and wrote != refuses,
            "details": [refused, wrote]}

    check("A_cloth_offset_refuses", grow("SHELL", "contact_offset"), True)
    check("A_collider_offset_refuses", grow("STATIC", "contact_offset"), True)
    check("B_cloth_gap_refuses", grow("SHELL", "contact_gap"), True)

    def displace():
        floor.modifiers.new("Lift", "DISPLACE").strength = 0.3

    check("C_collider_modifier_refuses", displace, True)
    floor.modifiers.clear()
    check("D_collider_gap_is_written", grow("STATIC", "contact_gap"), False)
    check("D_untouched_is_written", lambda: None, False)
except Exception:
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
