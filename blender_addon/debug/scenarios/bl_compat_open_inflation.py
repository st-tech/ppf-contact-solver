# File: scenarios/bl_compat_open_inflation.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# Inflation pressure on a surface with an open edge changed, so an older file
# that has one can give a different result. Opening such a file says so.
#
#   A_old_file_told: an inflated sheet, and one whose pressure is only
#      keyframed, are named; an inflated closed cube and a sheet that is not
#      inflated are not.
#   B_told_once: the scene is stamped, and a second pass says nothing.
#   C_transfers_and_runs: the opened scene builds, runs and fetches.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True
BACKENDS = ("real",)

_DRIVER_BODY = r"""
import os
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>

try:
    dh = DriverHelpers(pkg, result)
    compat = __import__(pkg + ".core.compat", fromlist=["x"])
    console = __import__(pkg + ".models.console", fromlist=["x"]).console

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    dh.save_blend(PROBE_DIR, "open_inflation.blend")
    root = dh.configure_state(project_name="open_inflation", frame_count=5)

    def grid(name, x):
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4,
                                        size=0.5, location=(x, 0, 0))
        bpy.context.object.name = name

    grid("Sheet", 0.0)
    bpy.ops.mesh.primitive_cube_add(size=0.5, location=(2, 0, 0))
    bpy.context.object.name = "Closed"
    grid("Flat", 4.0)
    grid("Keyed", 6.0)
    for label, names, inflate, pressure in (
            ("Puffed", ("Sheet", "Closed"), True, 3.0),
            ("Still", ("Flat",), False, 3.0),
            ("Later", ("Keyed",), True, 0.0)):
        group = dh.api.solver.create_group(label, "SHELL")
        group.add(*names)
        made = [g for g in dh.groups.iterate_object_groups(bpy.context.scene)
                if names[0] in [a.name for a in g.assigned_objects]][0]
        made.enable_inflate = inflate
        made.inflate_pressure = pressure
        if label == "Later":
            made.keyframe_insert("inflate_pressure", frame=1)
    bpy.context.view_layer.update()
    # The stamp the add-on before this change wrote.
    bpy.context.scene[compat.VERSION_KEY] = 2
    path = os.path.join(os.path.dirname(PROBE_DIR), "open_inflation.blend")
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
              "Sheet: an inflated" in text and "Keyed: an inflated" in text
              and "Closed:" not in text and "Flat:" not in text,
              {"said": said})

    again = []
    console.write = lambda text, *a, **k: again.append(str(text))
    try:
        compat.migrate_scene(bpy.context.scene, console)
    finally:
        console.write = real_write
    dh.record("B_told_once",
              compat.scene_version(bpy.context.scene) == compat.DATA_VERSION
              and not any("inflated" in t for t in again),
              {"said": again})

    root = dh.groups.get_addon_data(bpy.context.scene)
    data_bytes, param_bytes = dh.encode_payload()
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT,
               project_name=root.state.project_name)
    dh.build_and_wait(data_bytes, param_bytes, "open_inflation:build",
                      data_hash=dh.encoder_mesh.compute_data_hash(bpy.context))
    dh.run_and_wait()
    dh.force_frame_query(expected_frames=5)
    dh.fetch_and_drain()
    solved = dh.read_pc2(dh.find_pc2_for(bpy.data.objects["Sheet"]))
    moved = max(abs(float(a[2]) - float(b[2])) for a, b in zip(solved[-1], solved[0]))
    dh.record("C_transfers_and_runs", len(solved) >= 4 and moved > 1e-5,
              {"frames": len(solved), "moved": moved})
except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return dl.DRIVER_LIB + (
        _DRIVER_BODY
        .replace("<<LOCAL_PATH>>", REPO_ROOT_POSIX)
        .replace("<<SERVER_PORT>>", str(ctx.server_port))
    )


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    verdict = r.report_named_checks(result.get("checks", {}))
    if result.get("errors"):
        verdict["status"] = "fail"
        verdict.setdefault("violations", []).extend(result["errors"][:2])
    return verdict
