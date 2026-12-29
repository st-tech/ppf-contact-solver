"""Seed the scene behind the Show Grid screenshots.

Passed to ``blender_addon/capture.sh --pre-python`` (see
``docs/tools/shots/fluid_grid.toml``): a hanging cloth, a ball and an air
emitter in one Fluid Simulator, with no simulation. ``PPF_CAPTURE_CELL_FROM``
is **Cell Size From**.
"""

import math
import os

import bpy

from bl_ext.user_default.ppf_contact_solver.models.groups import get_addon_data
from bl_ext.user_default.ppf_contact_solver.ops.api import solver

for obj in list(bpy.data.objects):
    bpy.data.objects.remove(obj, do_unlink=True)
bpy.ops.mesh.primitive_grid_add(x_subdivisions=60, y_subdivisions=60, size=1.0,
                                location=(0.35, 0, 0.1), rotation=(0, math.radians(80), 0))
cloth = bpy.context.active_object
cloth.name = "Cloth"
for v in cloth.data.vertices:
    v.co.z += 0.05 * math.sin(9 * v.co.y) * (v.co.x + 0.5)
cloth.data.shade_smooth()
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.16, location=(-0.45, 0, 0.05), segments=48, ring_count=24)
ball = bpy.context.active_object
ball.name = "Ball"
ball.data.shade_smooth()
bpy.ops.mesh.primitive_cube_add(size=0.12, location=(-0.45, 0, -0.38))
bpy.context.active_object.name = "Vent"
bpy.ops.object.select_all(action="DESELECT")

cell_from = os.environ.get("PPF_CAPTURE_CELL_FROM", "VALUE")
# Cell Size is offered only while the size is given as a value.
size = {"cell_size": 0.015} if cell_from == "VALUE" else {}
solver.add_fluid_sim("Air", wind=(3.0, 0.0, 0.0), cell_from=cell_from, **size)
solver.set_fluid_emitter("Air", "Vent", velocity=(0.0, 0.0, 2.0))
for name, kind in (("Cloth", "SHELL"), ("Ball", "SOLID")):
    group = solver.create_group(name, kind)
    group.add(name)
    group.param.fluid_sim = "Air"
state = get_addon_data(bpy.context.scene).state
state.flow_view_axis = "Y"
state.fluid_grid_show = True
state.show_fluid_grid_expert = bool(os.environ.get("PPF_CAPTURE_EXPERT"))
if os.environ.get("PPF_CAPTURE_ONLY"):
    import runpy

    runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "capture_only.py"),
                   init_globals={"KEEP": os.environ["PPF_CAPTURE_ONLY"]})
    # Open the panel the picture is about.
    kept = getattr(bpy.types, os.environ["PPF_CAPTURE_ONLY"])
    bpy.utils.unregister_class(kept)
    kept.bl_options = set()
    bpy.utils.register_class(kept)
