"""Seed the scene behind the Check Start Pose screenshot.

Passed to ``blender_addon/capture.sh --pre-python`` (see
``docs/tools/shots/sim.toml``). Two sheets cross each other, and the check has
run, so the viewport carries its marks.
"""

import math
import random
import uuid

import bpy

from bl_ext.user_default.ppf_contact_solver.ops.api import solver

_ids = random.Random(0)
uuid.uuid4 = lambda: uuid.UUID(int=_ids.getrandbits(128), version=4)


def _sheet(name: str, location, tilt: float):
    bpy.ops.mesh.primitive_grid_add(
        size=2.0, x_subdivisions=16, y_subdivisions=16, location=location
    )
    obj = bpy.context.active_object
    obj.name = name
    obj.rotation_euler = (math.radians(tilt), 0.0, 0.0)
    solver.create_group(name, type="SHELL").add(name)


for _obj in list(bpy.data.objects):
    bpy.data.objects.remove(_obj, do_unlink=True)
_sheet("Front", (0.0, 0.0, 0.0), 0.0)
_sheet("Back", (0.35, 0.23, 0.0), 25.0)
bpy.context.scene.frame_set(1)
bpy.context.view_layer.update()
bpy.ops.object.select_all(action="DESELECT")
report = solver.check_start_pose()
assert report["crossing"], report
print(f"capture_start_pose: {report['crossing'][0]['count']} crossing")
