# File: scenarios/bl_rod_edge_mesh_visible.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A mesh put in a Rod group stays visible.
#
# Assigning a mesh to a Rod group gives it a Wireframe modifier so that faces
# are drawn as wires. On a mesh of edges and no faces, the usual way to model
# a rope, that modifier evaluates to no vertex and the rope disappears from
# the viewport, before and after a solve.
#
#   A. edge_rope_stays_drawn: an edge mesh gets no Wireframe and evaluates to
#      every vertex and edge it has.
#   B. faced_mesh_is_wired: a mesh of faces still gets the Wireframe.
#   C. mixed_keeps_loose_edges: faces plus a loose edge get no Wireframe, so
#      the loose edge stays drawn.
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
    solver = api.solver
    bpy.ops.wm.save_as_mainfile(
        filepath=os.path.join(tempfile.mkdtemp(), "rod_visible.blend"))
    solver.clear()

    def make(name, verts, edges, faces):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(verts, edges, faces)
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.scene.collection.objects.link(obj)
        return obj

    def drawn(obj):
        evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        mesh = evaluated.to_mesh()
        counts = (len(mesh.vertices), len(mesh.edges))
        evaluated.to_mesh_clear()
        return counts, [m.type for m in obj.modifiers]

    line = [(0.1 * i, 0.0, 0.0) for i in range(5)]
    chain = [(i, i + 1) for i in range(4)]
    square = [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]

    rope = make("Rope", line, chain, [])
    faced = make("Faced", square, [], [(0, 1, 2, 3)])
    mixed = make("Mixed", square + [(2, 0, 1)], [(1, 4)], [(0, 1, 2, 3)])
    solver.create_group("Rods", "ROD").add("Rope", "Faced", "Mixed")

    a = drawn(rope)
    result["checks"]["A_edge_rope_stays_drawn"] = {
        "ok": a == ((5, 4), []), "details": {"drawn_modifiers": a}}
    b = drawn(faced)
    result["checks"]["B_faced_mesh_is_wired"] = {
        "ok": b[1] == ["WIREFRAME"] and b[0][0] > 4,
        "details": {"drawn_modifiers": b}}
    c = drawn(mixed)
    result["checks"]["C_mixed_keeps_loose_edges"] = {
        "ok": c == ((5, 5), []), "details": {"drawn_modifiers": c}}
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
