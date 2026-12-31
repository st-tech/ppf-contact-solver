# File: scenarios/bl_mirrored_shell_outward.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A mirrored object (a negative scale, as Object > Mirror or S X -1 leaves it)
# draws its faces the right way out, so a shell's pressure and fold lines have
# to act as on the unmirrored one. The encoder shipped the local triangles with
# the mirrored matrix, which turns every triangle over in world space: a
# pressurized mirrored balloon was sucked in, and its folds went the other way.
#
#   A_shared_mesh_not_reused: a mirrored copy of a mesh ships its own faces,
#      since the two need opposite winding.
#   B_balloons_inflate: after the solve both balloons are larger than at rest.
#   C_folds_go_the_same_way: a fold line bends the mirrored sheet toward the
#      same side as the unmirrored one.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX


NEEDS_BLENDER = True
BACKENDS = ("real",)

_FRAME_COUNT = 20


_DRIVER_BODY = r"""
import importlib
import traceback

import numpy as np

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
FRAME_COUNT = <<FRAME_COUNT>>


def world(obj, frame):
    bpy.context.scene.frame_set(frame)
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    points = np.array([v.co[:] for v in mesh.vertices])
    evaluated.to_mesh_clear()
    matrix = np.array(evaluated.matrix_world)
    return points @ matrix[:3, :3].T + matrix[:3, 3]


try:
    dh = DriverHelpers(pkg, result)
    fold_ops = importlib.import_module(pkg + ".mesh_ops.fold_ops")
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene

    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, location=(0, 0, 0))
    ball = bpy.context.object
    ball.name = "Ball"
    # An identical copy, mirrored: the encoder shares alike meshes.
    other = ball.copy()
    other.data = ball.data.copy()
    other.name = "MirroredBall"
    other.location = (3, 0, 0)
    other.scale = (-1, 1, 1)
    scene.collection.objects.link(other)

    sheets = []
    for name, x, sx in (("Sheet", 0.0, 1.0), ("MirroredSheet", 3.0, -1.0)):
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=10, y_subdivisions=10,
                                        size=2.0, location=(x, 4, 0))
        sheet = bpy.context.object
        sheet.name = name
        sheet.scale = (sx, 1, 1)
        sheets.append(sheet)
    bpy.context.view_layer.update()

    root = dh.configure_state(project_name="mirrored_shell_outward",
                              frame_count=FRAME_COUNT, frame_rate=60)
    balloons = dh.api.solver.create_group("Balloons", "SHELL")
    balloons.add(ball.name, other.name)
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add(*[s.name for s in sheets])
    group = next(g for g in dh.groups.iterate_object_groups(scene)
                 if ball.name in [a.name for a in g.assigned_objects])
    group.enable_inflate = True
    group.inflate_pressure = 3.0
    for sheet in sheets:
        middle = sorted(
            (v.index for v in sheet.data.vertices if abs(v.co.x) < 1e-6),
            key=lambda i: sheet.data.vertices[i].co.y)
        fold_ops.set_fold_lines(scene, sheet, [middle], 90.0)

    mesh_enc = importlib.import_module(pkg + ".core.encoder.mesh")
    encoded = {o["name"]: o
               for entry in mesh_enc._build_obj_data(bpy.context,
                                                     persist_topology_hash=False)
               for o in entry["object"]}
    shared = [n for n in ("Ball", "MirroredBall") if "mesh_ref" in encoded[n]]
    dh.record("A_shared_mesh_not_reused", not shared, {"mesh_ref": shared})

    data_bytes, param_bytes = dh.encode_payload()
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT,
               project_name=root.state.project_name)
    dh.build_and_wait(data_bytes, param_bytes, message="mirrored:build")
    dh.run_and_wait(timeout=120.0)
    dh.force_frame_query(expected_frames=FRAME_COUNT - 1, timeout=20.0)
    dh.settle_idle(timeout=15.0)
    dh.fetch_and_drain()

    radii = {}
    for obj in (ball, other):
        points = world(obj, FRAME_COUNT)
        centre = np.array(obj.location)
        radii[obj.name] = float(np.linalg.norm(points - centre, axis=1).mean())
    dh.record("B_balloons_inflate", min(radii.values()) > 1.001, radii)

    lifts = {}
    for sheet in sheets:
        points = world(sheet, FRAME_COUNT)
        across = np.abs(points[:, 0] - sheet.location.x)
        lifts[sheet.name] = float(points[across > 0.9, 2].mean()
                                  - points[across < 0.05, 2].mean())
    dh.record("C_folds_go_the_same_way",
              lifts["Sheet"] > 1e-4 and lifts["MirroredSheet"] > 1e-4, lifts)
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return (
        _DRIVER_TEMPLATE
        .replace("<<LOCAL_PATH>>", REPO_ROOT_POSIX)
        .replace("<<SERVER_PORT>>", str(ctx.server_port))
        .replace("<<FRAME_COUNT>>", str(_FRAME_COUNT))
    )


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
