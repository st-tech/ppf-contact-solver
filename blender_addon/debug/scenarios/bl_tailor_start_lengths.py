# File: scenarios/bl_tailor_start_lengths.py
# Code: Claude Code
# License: GPL-3.0-or-later
#
# Check Start Pose applies the two length rules a start is refused by: a contact
# gap too small for the step to solve, and an edge shorter than the contact
# offsets of its two ends.
#
# Subtests:
#   A. still_sliver: a still collider with a sliver triangle is clean.
#   B. moving_sliver: the same collider moving is refused, its triangle
#      selected by the panel's button.
#   C. build_agrees: the build refuses that scene with the same words.
#   D. short_edge: a sheet with one edge shorter than its two offsets is
#      refused for it, and not once the offset is lowered.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX


NEEDS_BLENDER = True
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import traceback

import numpy as np

result.setdefault("errors", [])

def try_build():
    try:
        data_bytes, param_bytes = dh.encode_payload()
        dh.build_and_wait(data_bytes, param_bytes, message="start-lengths", timeout=240.0)
    except (RuntimeError, ValueError) as error:
        return str(error)
    return ""


try:
    dh = DriverHelpers(pkg, result)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene
    NX, NY = 8, 8

    def strip(name, x0, place=lambda x, y: (x, y, 0.0)):
        # Cells of 10 mm; *place* is where a pattern point starts.
        flat = [(0.01 * i, 0.01 * j) for j in range(NY + 1) for i in range(NX + 1)]
        faces = [(j * (NX + 1) + i, j * (NX + 1) + i + 1, (j + 1) * (NX + 1) + i + 1, (j + 1) * (NX + 1) + i)
                 for j in range(NY) for i in range(NX)]
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata([(x0 + p[0], p[1], p[2]) for p in (place(x, y) for x, y in flat)], [], faces)
        of = [loop.vertex_index for loop in mesh.loops]
        mesh.uv_layers.new(name="Pattern").uv.foreach_set("vector", np.array(flat)[of].astype("f4").ravel())
        obj = bpy.data.objects.new(name, mesh)
        scene.collection.objects.link(obj)
        return obj

    def mesh_object(name, points, faces):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(points, [], faces)
        obj = bpy.data.objects.new(name, mesh)
        scene.collection.objects.link(obj)
        return obj

    # A closed box 0.1 m wide whose top has one point 1 um off an edge, so the
    # top holds a sliver triangle.
    P = [(0, 0, 0), (0.1, 0, 0), (0.1, 0.1, 0), (0, 0.1, 0),
         (0, 0, 0.1), (0.1, 0, 0.1), (0.1, 0.1, 0.1), (0, 0.1, 0.1), (0.05, 0.000001, 0.1)]
    F = [(0, 2, 1), (0, 3, 2), (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6),
         (3, 0, 4), (3, 4, 7), (4, 5, 8), (5, 6, 8), (6, 7, 8), (7, 4, 8)]
    hull = mesh_object("Hull", P, F)
    sheet = mesh_object("Sheet", [(0.02 * i, 0.02 * j, 0.15) for i in range(5) for j in range(5)],
                        [(a, a + 5, a + 6, a + 1) for i in range(4) for j in range(4) for a in [i * 5 + j]])
    bpy.context.view_layer.update()

    solver = dh.api.solver
    dh.save_blend(PROBE_DIR, "start_lengths.blend")
    root = dh.configure_state(project_name="start_lengths", frame_count=5, frame_rate=30)
    scene.zozo_contact_solver.state.disable_contact = False
    still = solver.create_group("Still", "STATIC")
    still.add("Hull")
    cloth = solver.create_group("Cloth", "SHELL")
    cloth.add("Sheet")
    for group in (still, cloth):
        group.param.use_group_bounding_box_diagonal = False
        group.param.contact_gap = 0.0014
        group.param.contact_offset = 0.0

    marks = __import__(pkg + ".core.start_marks", fromlist=["x"])
    checked = solver.check_start_pose()
    dh.record("A_still_sliver", checked["clean"] and not checked["refused"], {"checked": checked})

    for frame, z in ((1, 0.0), (5, 0.002)):
        hull.location.z = z
        hull.keyframe_insert("location", index=2, frame=frame)
    scene.frame_set(1)
    moving = solver.check_start_pose()
    rows = moving["refused"]
    one = rows[0] if rows else {}
    index = [k for k, (kind, _n, _w) in enumerate(marks.picks()) if kind == "fine"]
    chosen = []
    if index:
        bpy.ops.solver.select_start_finding(index=index[0])
        bpy.ops.object.mode_set(mode="OBJECT")
        chosen = sorted(v.index for v in hull.data.vertices if v.select)
    dh.record("B_moving_sliver", len(rows) == 1 and one.get("object") == "Hull" and "a step of" in one.get("why", "")
              and not moving["clean"] and chosen == [4, 5, 8], {"rows": rows, "chosen": chosen})

    dh.connect(local_path=r"<<LOCAL_PATH>>", server_port=<<SERVER_PORT>>, project_name=root.state.project_name)
    said = try_build()
    dh.record("C_build_agrees", "The contact gap" in said and "'Hull'" in said, {"said": said[-600:]})

    solver.delete_all_groups()
    bpy.data.objects.remove(hull)
    fine = mesh_object("Fine", [(0, 0, 0), (0.01, 0, 0), (0.01, 0.0006, 0), (0, 0.01, 0)], [(0, 1, 2), (0, 2, 3)])
    scene.frame_set(1)
    bpy.context.view_layer.update()
    thin = solver.create_group("Thin", "SHELL")
    thin.add("Fine")
    thin.param.use_group_bounding_box_diagonal = False
    thin.param.contact_gap = 0.001
    thin.param.contact_offset = 0.0006
    short = solver.check_start_pose()
    rows = short["refused"]
    thin.param.contact_offset = 0.0002
    lowered = solver.check_start_pose()
    dh.record("D_short_edge", len(rows) == 1 and rows[0]["object"] == "Fine"
              and rows[0]["vertices"] == {"Fine": [1, 2]} and not short["clean"] and lowered["refused"] == [],
              {"rows": rows, "lowered": lowered["refused"]})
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
    )


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 300.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
