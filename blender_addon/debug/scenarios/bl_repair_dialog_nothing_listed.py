# File: scenarios/bl_repair_dialog_nothing_listed.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# OK applies a count-changing repair whose dialog lists nothing to lose.
#
# The dialog of Remove Loose Vertices asks for an acknowledgement. Where no
# capture cache, display cache or pin depends on the vertex count it said so,
# and OK still failed with "Confirm the acknowledgement to apply it".
#
#   A. ok_applies: the dialog's run (`opened_for` naming the selection) with
#      nothing listed removes the loose vertex without a tick.
#   B. script_still_acknowledges: a call that showed no dialog and passes no
#      `acknowledge` is refused and leaves the mesh.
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
    bpy.ops.wm.save_as_mainfile(
        filepath=os.path.join(tempfile.mkdtemp(), "repair_dialog.blend"))
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)

    def make(name):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(
            [(0, 0, 0), (1, 0, 0), (0, 1, 0), (2, 2, 2)], [], [(0, 1, 2)])
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.scene.collection.objects.link(obj)
        for other in bpy.context.selected_objects:
            other.select_set(False)
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        return obj

    def run(**kwargs):
        try:
            answer = bpy.ops.object.remove_loose_vertices("EXEC_DEFAULT", **kwargs)
            return sorted(answer)
        except RuntimeError as exc:
            return str(exc).strip()

    asked = make("Asked")
    a = run(opened_for=str(asked.session_uid))
    result["checks"]["A_ok_applies"] = {
        "ok": len(asked.data.vertices) == 3,
        "details": {"answer": a, "vertices": len(asked.data.vertices)}}

    scripted = make("Scripted")
    b = run()
    result["checks"]["B_script_still_acknowledges"] = {
        "ok": len(scripted.data.vertices) == 4 and "acknowledgement" in str(b),
        "details": {"answer": b, "vertices": len(scripted.data.vertices)}}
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
