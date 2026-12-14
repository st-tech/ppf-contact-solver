"""Frame the viewport on the scene, for a viewport screenshot.

``PPF_CAPTURE_ANGLE`` is the view's ``yaw,pitch,distance`` (degrees from the
front, degrees looking down, Blender units) and ``PPF_CAPTURE_TARGET`` the
point looked at. ``PPF_CAPTURE_SIDEBAR=1`` keeps the sidebar in view.
"""

import math
import os

import bpy
from mathutils import Euler, Vector

yaw, pitch, distance = map(
    float, os.environ.get("PPF_CAPTURE_ANGLE", "30,30,12").split(","))
target = Vector(map(float, os.environ.get("PPF_CAPTURE_TARGET", "0,0,0").split(",")))
area = bpy.context.area
space = area.spaces.active
space.show_region_ui = os.environ.get("PPF_CAPTURE_SIDEBAR") == "1"
view = space.region_3d
view.view_perspective = "PERSP"
view.view_rotation = Euler(
    (math.radians(90.0 - pitch), 0.0, math.radians(yaw)), "XYZ").to_quaternion()
view.view_location = target
view.view_distance = distance
