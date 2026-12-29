"""Seed the scene behind the Air Nozzle screenshot.

Passed to ``blender_addon/capture.sh --pre-python`` (see
``docs/tools/shots/fluid_grid.toml``): a hanging cloth and one round nozzle
aimed at it, selected so that its handles are drawn. No simulation.
"""

import math
import os
import runpy

import bpy

from bl_ext.user_default.ppf_contact_solver.ops.api import solver

for obj in list(bpy.data.objects):
    bpy.data.objects.remove(obj, do_unlink=True)
bpy.ops.mesh.primitive_grid_add(x_subdivisions=60, y_subdivisions=60, size=1.0,
                                location=(0.45, 0, 0), rotation=(0, math.radians(90), 0))
cloth = bpy.context.active_object
cloth.name = "Cloth"
cloth.data.shade_smooth()
solver.add_fluid_sim("Air", cell_size=0.015)
solver.add_air_nozzle("Air", radius=0.09, speed=12.0, location=(-0.45, 0, 0))
group = solver.create_group("Cloth", "SHELL")
group.add("Cloth")
group.param.fluid_sim = "Air"
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "capture_only.py"),
               init_globals={"KEEP": "FLUIDSIM_PT_FluidSimulator"})
kept = bpy.types.FLUIDSIM_PT_FluidSimulator
bpy.utils.unregister_class(kept)
kept.bl_options = set()
bpy.utils.register_class(kept)
