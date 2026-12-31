# File: scenarios/bl_resolve_all_refuses_moved_held_shell.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Resolve All Intersections keeps the cloth clear of the SHELL meshes it holds
# (here the unselected ones, with Selected Only). The panel's run leaves the
# interface free, and a result solved around a held sheet that was since moved
# or edited must not be written.
#
#   A. a moved held sheet refuses the result and nothing is written.
#   B. so does a held sheet whose vertices were edited.
#   C. untouched, the result is written.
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
    wall = sheet("Wall", [(0.5, 0, -0.5), (0.5, 1, -0.5),
                          (0.5, 1, 0.5), (0.5, 0, 0.5)])
    made = group_tools.create_group({"name": "Cloth", "type": "SHELL"})
    group_tools.add_objects_to_group(
        {"group_uuid": made["group_uuid"], "object_names": ["Flat", "Wall"]})

    bpy.context.view_layer.update()
    flat.select_set(True)
    wall.select_set(False)

    def coords():
        return [tuple(v.co) for v in flat.data.vertices]

    def write_after(edit):
        scene = ops.collect_scene(bpy.context, selected_only=True, clearance=1.0)
        assert list(scene.held) == ["Wall"], scene.held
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

    def move():
        wall.location.x += 0.3

    refused, wrote = write_after(move)
    result["checks"]["A_moved_held_sheet_refuses"] = {
        "ok": bool(refused) and "Wall" in refused and not wrote,
        "details": [refused, wrote]}

    def reshape():
        wall.data.vertices[0].co.z -= 0.2
        wall.data.update()

    refused, wrote = write_after(reshape)
    result["checks"]["B_edited_held_sheet_refuses"] = {
        "ok": bool(refused) and "Wall" in refused and not wrote,
        "details": [refused, wrote]}

    refused, wrote = write_after(lambda: None)
    result["checks"]["C_untouched_is_written"] = {
        "ok": not refused and wrote, "details": [refused, wrote]}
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
