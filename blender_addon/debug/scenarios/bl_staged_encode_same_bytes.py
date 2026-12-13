# File: scenarios/bl_staged_encode_same_bytes.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# An encode run a slice at a time uploads what one run in a single call does.
#
# The panel's buttons advance the encode's steps over many timer ticks
# (``core.sliced_run``), with the per-encode reads held and the timeline
# stepped inside a slice. This runs every step as its own slice, which needs
# no event loop, so the Windows leg covers it too.
# ``bl_staged_encode_yields`` covers what the event loop sees.
#
# Subtests:
#   A. geometry_is_byte_identical: the scene upload and its hash, on a scene
#      with pins, an animated collider and a shape-keyed pin.
#   B. parameters_are_byte_identical: the parameter upload and its hash.
#   C. the_playhead_is_put_back: both runs, finished or closed part way,
#      leave the frame the artist was on.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

# Encodes only: nothing talks to a solver.
BACKENDS = ("real",)


_DRIVER_BODY = r"""
result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})


def imp(name):
    return __import__(pkg + name, fromlist=["_"])


dh = DriverHelpers(pkg, result)
mesh_mod = imp(".core.encoder.mesh")
params_mod = imp(".core.encoder.params")
sliced = imp(".core.sliced_run")
CURRENT_FRAME = 3

dh.reset_scene_to_pinned_plane(name="Sheet")
dh.save_blend(PROBE_DIR, "staged_bytes.blend")
dh.configure_state(project_name="staged_bytes", frame_count=6)
cloth = dh.api.solver.create_group("Cloth", "SHELL")
cloth.add("Sheet")
cloth.create_pin("Sheet", "AllPin")
for i in range(2):
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4,
                                    location=(3.0 * (i + 1), 0.0, 0.0))
    obj = bpy.context.active_object
    obj.name = "Grid%d" % i
    cloth.add(obj.name)
bpy.ops.mesh.primitive_cube_add(location=(0.0, 0.0, -4.0))
floor = bpy.context.active_object
floor.name = "Floor"
for frame, z in ((1, -4.0), (6, -3.0)):
    floor.location.z = z
    floor.keyframe_insert("location", frame=frame)
dh.api.solver.create_group("Ground", "STATIC").add("Floor")
scene = bpy.context.scene
scene.frame_set(CURRENT_FRAME)


def stepped(steps):
    watch = sliced.SceneWatch(bpy.context)
    run = sliced.SlicedRun(watch, steps)
    slices = 1
    try:
        while not run.advance(0.0):
            slices += 1
    finally:
        run.end()
        watch.close()
    return run.result, slices


rows = {}
for name, label, one_call, steps in (
    ("A_geometry_is_byte_identical", "geometry",
     mesh_mod.encode_obj_with_hash, mesh_mod.encode_obj_steps),
    ("B_parameters_are_byte_identical", "parameters", params_mod.encode_param_with_hash,
     params_mod.encode_param_steps),
):
    whole = one_call(bpy.context)
    by_step, slices = stepped(steps(bpy.context))
    rows[label] = {"same": whole == by_step, "bytes": len(whole[0]),
                   "slices": slices, "frame": scene.frame_current}
    dh.record(
        name,
        whole == by_step and len(whole[0]) > 0 and slices >= 4,
        rows[label],
    )

# C. A run closed after each possible number of slices.
left = []
for label, steps in (("geometry", mesh_mod.encode_obj_steps),
                     ("parameters", params_mod.encode_param_steps)):
    for count in range(1, rows[label]["slices"]):
        watch = sliced.SceneWatch(bpy.context)
        run = sliced.SlicedRun(watch, steps(bpy.context))
        for _ in range(count):
            run.advance(0.0)
        run.end()
        watch.close()
        if scene.frame_current != CURRENT_FRAME:
            left.append([label, count, scene.frame_current])
            scene.frame_set(CURRENT_FRAME)
dh.record(
    "C_the_playhead_is_put_back",
    not left and all(v["frame"] == CURRENT_FRAME for v in rows.values()),
    {"left": left[:10], "rows": rows},
)
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
