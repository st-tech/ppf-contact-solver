# File: scenarios/bl_collider_carried_motion.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A collider can move in the viewport with no animation of its own or of its
# parent objects: parented to a vertex of a mesh that a shape key deforms, to a
# curve whose path time is keyed, or falling in Blender's rigid body world. The
# encoder took all three for still colliders and sent them frozen.
#
#   A_vertex_parent, B_path_parent, C_rigid_body: the shipped motion is the
#      viewport's.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import importlib
import traceback

import numpy as np

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    dh = DriverHelpers(pkg, result)
    mesh_enc = importlib.import_module(pkg + ".core.encoder.mesh")
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene
    dh.configure_state(project_name="collider_carried_motion", frame_count=10)

    def cube(name, x):
        bpy.ops.mesh.primitive_cube_add(size=0.5, location=(x, 0, 0))
        bpy.context.object.name = name
        return bpy.context.object

    base = cube("Base", 0)
    base.shape_key_add(name="Basis")
    up = base.shape_key_add(name="Up")
    for point in up.data:
        point.co.z += 3
    for frame, value in ((1, 0.0), (10, 1.0)):
        up.value = value
        up.keyframe_insert("value", frame=frame)
    scene.frame_set(1)
    bead = cube("Bead", 2)
    bead.parent = base
    bead.parent_type = "VERTEX"
    bead.parent_vertices = (0, 0, 0)

    bpy.ops.curve.primitive_bezier_curve_add(location=(0, 4, 0))
    path = bpy.context.object
    path.data.use_path = True
    path.data.path_duration = 10
    for frame, time in ((1, 0.0), (10, 10.0)):
        path.data.eval_time = time
        path.data.keyframe_insert("eval_time", frame=frame)
    scene.frame_set(1)
    rider = cube("Rider", 0)
    rider.parent = path
    rider.location = (0, 0, 0)

    stone = cube("Stone", -4)
    bpy.ops.rigidbody.object_add()

    names = ("Bead", "Rider", "Stone")
    dh.api.solver.create_group("Colliders", "STATIC").add(*names)

    seen = {n: [] for n in names}
    for frame in range(1, 11):
        scene.frame_set(frame)
        for n in names:
            seen[n].append(np.array(bpy.data.objects[n].matrix_world.translation))
    scene.frame_set(1)

    shipped = {o["name"]: o.get("transform_animation")
               for entry in mesh_enc._build_obj_data(bpy.context,
                                                     persist_topology_hash=False)
               for o in entry["object"]}
    for check, n in zip(("A_vertex_parent", "B_path_parent", "C_rigid_body"), names):
        travel = seen[n][-1] - seen[n][0]
        motion = shipped[n]
        sent = None
        if motion is not None:
            d = np.subtract(motion["translation"][-1], motion["translation"][0])
            sent = np.array([d[0], -d[2], d[1]])  # solver Y up to Blender Z up
        dh.record(check,
                  float(np.linalg.norm(travel)) > 0.1 and sent is not None
                  and bool(np.allclose(sent, travel, atol=1e-4)),
                  {"viewport": travel.tolist(),
                   "shipped": None if sent is None else sent.tolist()})
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
