# File: scenarios/bl_clear_keeps_mesh_animation.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# solver.clear() removes what the solver made and nothing else.
#
# It used to clear the mesh-data animation of every mesh object in the file,
# so the vertex keyframes of an ungrouped mesh, and any key of a grouped one
# that no pin wrote, went with the solver's own.
#
#   A. ungrouped_mesh_keeps_keys: a mesh no group holds keeps its vertex key.
#   B. unpinned_key_of_grouped_mesh_stays: a key on a vertex no keyframed pin
#      holds stays on a grouped mesh.
#   C. pin_keys_go: the vertex keys of a keyframed pin are removed, and the
#      pin goes with the group.
#   D. nothing_to_clear: clear() on a file with no animation and no group
#      raises nothing and leaves the mesh as it was.
#
# Pure Blender scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, os, tempfile, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    api = __import__(pkg + ".ops.api", fromlist=["solver"])
    object_ops = __import__(pkg + ".mcp.handlers.object_ops",
                            fromlist=["add_pin_keyframe"])
    api_solver = __import__(pkg + ".ops.api.solver", fromlist=["_handler_result"])
    utils = __import__(pkg + ".core.utils", fromlist=["get_id_fcurves"])
    solver = api.solver
    bpy.ops.wm.save_as_mainfile(
        filepath=os.path.join(tempfile.mkdtemp(), "clear_keys.blend"))

    def cube(name):
        mesh = bpy.data.meshes.new(name)
        verts = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
        faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1),
                 (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        mesh.from_pydata(verts, [], faces)
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.scene.collection.objects.link(obj)
        return obj

    def key_paths(name):
        mesh = bpy.data.objects[name].data
        return sorted({fc.data_path for fc in utils.get_id_fcurves(mesh)})

    def key_vertex(name, index, frame):
        mesh = bpy.data.objects[name].data
        return mesh.vertices[index].keyframe_insert("co", frame=frame)

    # D first: nothing to clear.
    solver.clear()
    d_before = len(bpy.data.objects)
    solver.clear()
    result["checks"]["D_nothing_to_clear"] = {
        "ok": len(bpy.data.objects) == d_before, "details": {}}

    free = cube("Free")
    key_vertex("Free", 0, 1)
    shell = cube("Shell")
    vg = shell.vertex_groups.new(name="Top")
    vg.add([0, 1], 1.0, "REPLACE")
    group = solver.create_group("Cloth", "SHELL")
    group.add("Shell")
    group.create_pin("Shell", "Top")
    bpy.context.scene.frame_set(5)
    bpy.data.objects["Shell"].data.vertices[0].co.z += 0.5
    bpy.data.objects["Shell"].data.update()
    api_solver._handler_result(
        object_ops.add_pin_keyframe, group_uuid=group._uuid,
        vertex_group_identifier="Shell::Top")
    key_vertex("Shell", 5, 3)
    before = key_paths("Shell")

    solver.clear()
    after = key_paths("Shell")
    result["checks"]["A_ungrouped_mesh_keeps_keys"] = {
        "ok": key_paths("Free") == ["vertices[0].co"],
        "details": {"free": key_paths("Free")}}
    result["checks"]["B_unpinned_key_of_grouped_mesh_stays"] = {
        "ok": after == ["vertices[5].co"], "details": {"after": after}}
    result["checks"]["C_pin_keys_go"] = {
        "ok": before == ["vertices[0].co", "vertices[1].co", "vertices[5].co"]
        and all(p not in after for p in ("vertices[0].co", "vertices[1].co")),
        "details": {"before": before, "after": after}}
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
