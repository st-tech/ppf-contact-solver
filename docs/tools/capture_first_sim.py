"""Build the scene of getting_started/first_simulation.md and frame it.

An ``--action`` script, cropped to the viewport. ``PPF_CAPTURE_STEP`` says how
far the page's steps have got: ``sphere``, ``plane``, ``subdivided`` or
``groups``.
"""

import os

import bpy
from mathutils import Euler

from bl_ext.user_default.ppf_contact_solver.models.groups import get_addon_data

step = os.environ["PPF_CAPTURE_STEP"]

for obj in list(bpy.data.objects):
    bpy.data.objects.remove(obj, do_unlink=True)

bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=4, radius=1.0)
sphere = bpy.context.object
sphere.name = "Sphere"

plane = None
if step != "sphere":
    bpy.ops.mesh.primitive_plane_add(size=2.4, location=(0.0, 0.0, 1.05))
    plane = bpy.context.object
    plane.name = "Plane"
if step in ("subdivided", "groups"):
    modifier = plane.modifiers.new("Subdivision", "SUBSURF")
    modifier.subdivision_type = "SIMPLE"
    modifier.levels = modifier.render_levels = 5
    bpy.ops.object.modifier_apply(modifier=modifier.name)

if step == "groups":
    state = get_addon_data(bpy.context.scene)
    for number, (name, kind, obj) in enumerate(
        (("Cloth", "SHELL", plane), ("Sphere", "STATIC", sphere))
    ):
        bpy.ops.object.create_group()
        group = getattr(state, f"object_group_{number}")
        group.name = name
        group.object_type = kind
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.add_objects_to_group(group_index=number)

bpy.ops.object.select_all(action="DESELECT")

# A viewport wider than it is tall: split the 3D View and give the new half to
# the Info editor, outside the crop.
screen = bpy.context.window.screen
first = next(a for a in screen.areas if a.type == "VIEW_3D")
with bpy.context.temp_override(window=bpy.context.window, area=first):
    bpy.ops.screen.area_split(direction="HORIZONTAL", factor=0.4)
for extra in [a for a in screen.areas if a.type == "VIEW_3D" and a != first]:
    extra.type = "INFO"

for area in bpy.context.window.screen.areas:
    if area.type != "VIEW_3D":
        continue
    space = area.spaces.active
    space.show_region_ui = False
    space.show_region_toolbar = False
    space.show_region_header = False
    space.show_gizmo = False
    space.overlay.show_text = False
    space.overlay.show_stats = False
    space.overlay.show_cursor = False
    space.overlay.show_axis_x = False
    space.overlay.show_axis_y = False
    space.overlay.show_wireframes = True
    # Studio lighting draws a dark patch on the sphere in software rendering.
    space.shading.light = "FLAT"
    view = space.region_3d
    view.view_perspective = "PERSP"
    view.view_rotation = Euler((1.11, 0.0, 0.8)).to_quaternion()
    view.view_location = (0.0, 0.0, 0.4)
    view.view_distance = 4.6
