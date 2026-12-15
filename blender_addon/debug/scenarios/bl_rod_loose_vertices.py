# File: scenarios/bl_rod_loose_vertices.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Mesh Cleaning treats a rod as the edge mesh it is.
#
# A Rod group holds meshes of edges and no faces, so every vertex is in no
# face. The scan used the face test and reported each vertex of a valid rod
# twice (isolated and hanging), and Remove Loose Vertices deleted the whole
# rod (11 vertices to 0). On a rod only a vertex on no edge is loose.
#
#   A. rod_scans_clean: a Rod group's edge mesh reports no error.
#   B. rod_survives_remove: Remove Loose Vertices keeps its vertices and edges.
#   C. siblings_keep_rod: the other repairs leave the rod's counts as they were.
#   D. free_vertex_is_loose: a vertex on no edge is reported and removed alone.
#   E. empty_and_none_cases: a mesh with no vertex and a call naming nothing.
#   F. face_test_kept_elsewhere: the same edge mesh in a Shell group, and in
#      no group, still reports every vertex, as Transfer refuses them.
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
    cleaning = __import__(pkg + ".mesh_ops.cleaning_ops",
                          fromlist=["scan_object"])
    solver = api.solver
    bpy.ops.wm.save_as_mainfile(
        filepath=os.path.join(tempfile.mkdtemp(), "rod_loose.blend"))
    solver.clear()

    def make(name, n_verts, n_edges=None, free=0):
        mesh = bpy.data.meshes.new(name)
        n_edges = n_verts - 1 if n_edges is None else n_edges
        mesh.from_pydata(
            [(0.1 * i, 0.0, 0.0) for i in range(n_verts + free)],
            [(i, i + 1) for i in range(n_edges)], [])
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.scene.collection.objects.link(obj)
        return obj

    def counts(obj):
        return (len(obj.data.vertices), len(obj.data.edges))

    def scan(obj):
        report = cleaning.scan_object(obj, merge_threshold=1e-4, area_eps=1e-9)
        return report["n_errors"], report["defects"]["isolated_verts"]["count"], \
            report["defects"]["hanging_verts"]["count"]

    rod = make("Rod", 11)
    solver.create_group("Rods", "ROD").add("Rod")
    a = scan(rod)
    result["checks"]["A_rod_scans_clean"] = {
        "ok": a == (0, 0, 0), "details": {"errors_isolated_hanging": a}}

    solver.remove_loose_vertices("Rod")
    result["checks"]["B_rod_survives_remove"] = {
        "ok": counts(rod) == (11, 10), "details": {"counts": counts(rod)}}

    solver.merge_by_distance("Rod")
    solver.dissolve_degenerate_faces("Rod")
    solver.delete_duplicate_faces("Rod")
    solver.triangulate_for_solver("Rod")
    solver.recalculate_normals_outside("Rod")
    solver.symmetric_triangulate("Rod")
    result["checks"]["C_siblings_keep_rod"] = {
        "ok": counts(rod) == (11, 10), "details": {"counts": counts(rod)}}

    spare = make("Spare", 11, free=1)
    solver.create_group("Rods2", "ROD").add("Spare")
    d_scan = scan(spare)
    solver.remove_loose_vertices("Spare")
    result["checks"]["D_free_vertex_is_loose"] = {
        "ok": d_scan == (1, 1, 0) and counts(spare) == (11, 10),
        "details": {"scan": d_scan, "counts": counts(spare)}}

    hollow = make("Hollow", 0, n_edges=0)
    solver.create_group("Rods3", "ROD").add("Hollow")
    hollow_scan = scan(hollow)
    solver.remove_loose_vertices("Hollow")
    try:
        solver.remove_loose_vertices()
        refused = ""
    except Exception as exc:
        refused = type(exc).__name__ + ": " + str(exc)
    result["checks"]["E_empty_and_none_cases"] = {
        "ok": hollow_scan[0] == 0 and counts(hollow) == (0, 0) and bool(refused),
        "details": {"hollow_scan": hollow_scan, "refused": refused}}

    shell = make("ShellEdges", 11)
    solver.create_group("Cloth", "SHELL").add("ShellEdges")
    loner = make("Loner", 11)
    f_shell, f_free = scan(shell), scan(loner)
    result["checks"]["F_face_test_kept_elsewhere"] = {
        "ok": f_shell[1] == 11 and f_free[1] == 11,
        "details": {"shell": f_shell, "no_group": f_free}}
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
