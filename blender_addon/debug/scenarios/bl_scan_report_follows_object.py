# File: scenarios/bl_scan_report_follows_object.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A Mesh Repair scan report belongs to the object that was scanned, not to
# whichever object later carries its name.
#
# Background: the panel's reports were kept by object name and checked only
# against the vertex and face counts. Deleting the scanned object (or
# renaming it) and giving its name to another mesh of the same size, which
# also happens across File > Open since two files easily hold a "Cube",
# showed the old object's defects on the new one.
#
#   A. reused_name_has_no_report: a mesh with two coincident vertices is
#      scanned (one error), deleted, and a clean mesh with the same counts
#      takes its name. The new mesh has no report.
#   B. scanned_object_keeps_report: the report of an object that is still
#      the scanned one is kept, renamed back to the scanned name included.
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


try:
    co = __import__(pkg + ".mesh_ops.cleaning_ops",
                    fromlist=["get_scan_report"])
    ctx = bpy.context
    view_layer = ctx.view_layer

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    def make(name, gap):
        # Two triangles; vertex 3 sits *gap* away from vertex 1.
        me = bpy.data.meshes.new(name + "Mesh")
        me.from_pydata(
            [(0, 0, 0), (1, 0, 0), (0, 1, 0),
             (1 + gap, 0, 0), (2 + gap, 0, 0), (1 + gap, 1, 0)],
            [], [(0, 1, 2), (3, 4, 5)])
        me.update()
        ob = bpy.data.objects.new(name, me)
        ctx.collection.objects.link(ob)
        view_layer.update()
        return ob

    def scan(ob):
        for o in view_layer.objects:
            o.select_set(False)
        ob.select_set(True)
        view_layer.objects.active = ob
        bpy.ops.object.scan_mesh_defects()

    def errors(name):
        report = co.get_scan_report(name)
        return None if report is None else report["n_errors"]

    first = make("ScanTwin", 0.0)
    scan(first)
    scanned = errors("ScanTwin")
    bpy.data.objects.remove(first)
    make("ScanTwin", 0.5)
    reused = errors("ScanTwin")
    record("A_reused_name_has_no_report",
           scanned == 1 and reused is None,
           {"scanned_errors": scanned, "reused_name_errors": reused})

    kept = make("ScanKept", 0.0)
    scan(kept)
    kept.name = "ScanKeptRenamed"
    kept.name = "ScanKept"
    record("B_scanned_object_keeps_report",
           errors("ScanKept") == 1, {"errors": errors("ScanKept")})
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
