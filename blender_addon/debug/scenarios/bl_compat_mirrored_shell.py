# File: scenarios/bl_compat_mirrored_shell.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# A mirrored shell's winding is flipped on the way to the solver, so an older
# file with one can give a different result. Opening such a file says so.
#
#   A_old_file_told: an object mirrored by its own scale and one mirrored by
#      its parent are named, a plain one is not.
#   B_told_once: the scene is stamped, and a second pass says nothing.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_DRIVER_BODY = r"""
import os
result.setdefault("phases", [])
result.setdefault("errors", [])
try:
    dh = DriverHelpers(pkg, result)
    compat = __import__(pkg + ".core.compat", fromlist=["x"])
    console_mod = __import__(pkg + ".models.console", fromlist=["x"])
    console = console_mod.console

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    group = dh.api.solver.create_group("Cloth", "SHELL")
    for name, x, sx in (("Flipped", 0.0, -1.0), ("Plain", 3.0, 1.0)):
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=3, y_subdivisions=3,
                                        size=1.0, location=(x, 0, 0))
        obj = bpy.context.object
        obj.name = name
        obj.scale.x = sx
        group.add(name)
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=3, y_subdivisions=3,
                                    size=1.0, location=(6, 0, 0))
    child = bpy.context.object
    child.name = "Carried"
    parent = bpy.data.objects.new("Mirror", None)
    bpy.context.scene.collection.objects.link(parent)
    parent.scale.y = -1.0
    child.parent = parent
    group.add("Carried")
    bpy.context.view_layer.update()
    # The stamp the add-on before this change wrote.
    bpy.context.scene[compat.VERSION_KEY] = 1
    path = os.path.join(os.environ.get("TMPDIR", "/tmp"), "mirrored_shell.blend")
    bpy.ops.wm.save_as_mainfile(filepath=path)

    said = []
    real_write = console.write
    console.write = lambda text, *a, **k: said.append(str(text))
    try:
        bpy.ops.wm.open_mainfile(filepath=path)
    finally:
        console.write = real_write
    text = " ".join(said)
    dh.record("A_old_file_told",
              "Flipped: a mirrored" in text and "Carried: a mirrored" in text
              and "Plain" not in text,
              {"said": said})

    again = []
    console.write = lambda text, *a, **k: again.append(str(text))
    try:
        compat.migrate_scene(bpy.context.scene, console)
    finally:
        console.write = real_write
    dh.record("B_told_once",
              compat.scene_version(bpy.context.scene) == compat.DATA_VERSION
              and not any("mirrored" in t for t in again),
              {"said": again})
except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return dl.DRIVER_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 120.0))
    if err is not None:
        return err
    verdict = r.report_named_checks(result.get("checks", {}))
    if result.get("errors"):
        verdict["violations"] = verdict.get("violations", []) + result["errors"]
        verdict["status"] = "fail"
    return verdict
