# File: scenarios/bl_symmetric_triangulate_by_datablock.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Symmetric Triangulate pokes every selected mesh datablock exactly once.
#
# Background: the operator skipped a mesh whose NAME it had already seen. A
# local mesh and one linked from a library can share a name, so with the
# linked one first in the selection the local mesh was left untouched while
# the report counted its object.
#
#   A. linked_mesh_refuses_the_selection: a local quad and a linked quad, both
#      named alike, are selected; Symmetric Triangulate and Triangulate refuse
#      naming the linked one and touch neither, in either selection order, and
#      the local quad alone comes back as four triangles.
#   B. shared_mesh_is_poked_once: two objects sharing one local quad come back
#      with four triangles, not sixteen.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, os, tempfile, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    def quad(name):
        me = bpy.data.meshes.new(name)
        me.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [],
                       [(0, 1, 2, 3)])
        me.update()
        return me

    def select_only(objs):
        for o in bpy.context.view_layer.objects:
            o.select_set(False)
        for o in objs:
            o.select_set(True)
        bpy.context.view_layer.objects.active = objs[-1]

    if bpy.context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")

    # ----- A --------------------------------------------------------------
    lib_path = os.path.join(tempfile.mkdtemp(), "symtri_lib.blend")
    local_me = quad("SymTriQuad")
    bpy.data.libraries.write(lib_path, {local_me})
    with bpy.data.libraries.load(lib_path, link=True) as (src, dst):
        dst.meshes = ["SymTriQuad"]
    linked_me = dst.meshes[0]
    def refusal(op):
        try:
            op()
        except RuntimeError as exc:
            return str(exc)
        return ""

    replies = {}
    # Either way round, so neither mesh of the shared name hides the other.
    for index, names in enumerate((("SymTriA", "SymTriB"), ("SymTriC", "SymTriD"))):
        meshes = (linked_me, local_me) if index == 0 else (local_me, linked_me)
        pair = [bpy.data.objects.new(n, m) for n, m in zip(names, meshes)]
        for ob in pair:
            bpy.context.collection.objects.link(ob)
        select_only(pair)
        replies["symmetric_%d" % index] = refusal(
            bpy.ops.object.symmetric_triangulate)
        replies["triangulate_%d" % index] = refusal(
            bpy.ops.object.triangulate_for_solver)
        for ob in pair:
            bpy.data.objects.remove(ob)
    untouched = (len(local_me.polygons), len(linked_me.polygons))
    local_ob = bpy.data.objects.new("SymTriLocal", local_me)
    bpy.context.collection.objects.link(local_ob)
    select_only([local_ob])
    op_a = bpy.ops.object.symmetric_triangulate()
    result["checks"]["A_linked_mesh_refuses_the_selection"] = {
        "ok": linked_me.library is not None and local_me.library is None
        and linked_me.name == local_me.name
        and all("linked from another .blend" in t for t in replies.values())
        and untouched == (1, 1)
        and op_a == {"FINISHED"} and len(local_me.polygons) == 4,
        "details": {"replies": replies, "untouched": list(untouched),
                    "local_faces": len(local_me.polygons)},
    }

    # ----- B --------------------------------------------------------------
    shared = quad("SymTriShared")
    obs = []
    for name in ("SymTriShareA", "SymTriShareB"):
        ob = bpy.data.objects.new(name, shared)
        bpy.context.collection.objects.link(ob)
        obs.append(ob)
    select_only(obs)
    op_b = bpy.ops.object.symmetric_triangulate()
    result["checks"]["B_shared_mesh_is_poked_once"] = {
        "ok": op_b == {"FINISHED"} and len(shared.polygons) == 4,
        "details": {"op": list(op_b), "faces": len(shared.polygons)},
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
