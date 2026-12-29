"""Seed the scene behind the Flow View screenshots.

Passed to ``blender_addon/capture.sh --pre-python`` (see
``docs/tools/shots/flow.toml``). The air is a rising ring made without a
solver. ``PPF_CAPTURE_FLOW`` is the drawing (**Draw**) and
``PPF_CAPTURE_COLOR`` what **Colors** shows.
"""

import os

import bpy
import numpy as np

from bl_ext.user_default.ppf_contact_solver.core import fluid_cache, fluid_frame, fluid_surface
from bl_ext.user_default.ppf_contact_solver.core.encoder import resolve_start_frame
from bl_ext.user_default.ppf_contact_solver.debug import synthetic_fluid
from bl_ext.user_default.ppf_contact_solver.models import fluid_sims
from bl_ext.user_default.ppf_contact_solver.models.groups import (
    get_addon_data,
    iterate_active_object_groups,
)
from bl_ext.user_default.ppf_contact_solver.ops.api import solver

CELL = 0.024
FRAMES = 14

for obj in list(bpy.data.objects):
    bpy.data.objects.remove(obj, do_unlink=True)
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.16, location=(0, 0, -0.25), segments=48, ring_count=24)
bpy.context.active_object.data.shade_smooth()
bpy.context.active_object.name = "Ball"
bpy.ops.mesh.primitive_plane_add(size=2.4, location=(0, 0, -0.6))
bpy.ops.object.select_all(action="DESELECT")

scene = bpy.context.scene
state = get_addon_data(scene).state
start = resolve_start_frame(state)
# The slice is drawn with the outline of the objects the simulator influences.
fluid_sims.add_sim(state, "Air")
solver.create_group("Ball", type="STATIC").add("Ball")
fluid_sims.set_influence(next(iter(iterate_active_object_groups(scene))), "Air")
# The ball, as the solver would have it: at rest, in its axes.
ball = bpy.data.objects["Ball"]
ball.data.calc_loop_triangles()
bpy.context.view_layer.update()
points = fluid_frame.blender_to_solver_axes(
    np.array([ball.matrix_world @ v.co for v in ball.data.vertices]))
triangles = np.array([t.vertices for t in ball.data.loop_triangles], dtype=np.int64)
surfaces = fluid_surface.Surfaces(
    vertices=np.zeros(0, np.int64), triangles=np.zeros((0, 3), np.int64), sim=np.zeros(0, np.int64),
    still_points=points, still_triangles=triangles, still_sim=np.zeros(len(triangles), np.int64))
for n in range(1, FRAMES + 1):
    ring = synthetic_fluid.vortex_ring(
        fluid_frame, 0.04 * n, cell=CELL, half_blocks=4, refine=0.3)
    fluid_cache.commit(
        fluid_cache.stage(fluid_cache.directory(), n, 0, synthetic_fluid.session_toml(["Air"], CELL),
                          fluid_frame.encode([ring]), surfaces, np.zeros((0, 3))))
state.flow_view_kind = os.environ.get("PPF_CAPTURE_FLOW", "STREAMLINES")
state.flow_tracer_release, state.flow_tracer_count = "SLICE", 2500
state.flow_view_quantity = os.environ.get("PPF_CAPTURE_COLOR", "SPEED")
scene.frame_set(start + FRAMES)
if os.environ.get("PPF_CAPTURE_ONLY"):
    import runpy

    runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "capture_only.py"),
                   init_globals={"KEEP": os.environ["PPF_CAPTURE_ONLY"]})
