# File: scenarios/bl_tailor_start_squeeze.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# check_start_pose on cloth that starts narrower than its flat pattern, and on
# a welded piece with a moving rest shape.
#
#   A. squeezed: a band of a strip at 80 % of its pattern height is reported, as
#      a note that leaves the report clean
#      with its piece, place and percentage, and marked.
#   B. small_folds_pass: a strip bent without squeezing, one at 97 %, a single
#      squeezed cell, and one squeezed as far as its group's Shrink asks are
#      clean.
#   C. selects: the panel's button selects the squeezed patch.
#   D. welded_moving_rest: a welded piece whose rest shape follows shape keys is
#      named; with the weld off it is not.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import traceback

import numpy as np

result.setdefault("errors", [])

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

    # Rows 3 to 6 stand closer together: 80 % of their 10 mm.
    heights = np.concatenate([[0.0], np.cumsum([0.01 if j not in (3, 4, 5, 6) else 0.008 for j in range(NY)])])
    squeezed = strip("Squeezed", 0.0, lambda x, y: (x, float(heights[int(round(y / 0.01))]), 0.0))
    # Folded to a right angle along row 4, which keeps every length.
    bent = strip("Bent", 0.2, lambda x, y: (x, min(y, 0.04), max(y - 0.04, 0.0)))
    slight = strip("Slight", 0.4, lambda x, y: (x, 0.97 * y, 0.0))

    def dent(x, y):
        # One vertex pushed into its neighbor: a few triangles only.
        return (x - 0.001, y, 0.0) if abs(x - 0.04) < 1e-6 and abs(y - 0.04) < 1e-6 else (x, y, 0.0)

    single = strip("Single", 0.6, dent)
    shrunk = strip("Shrunk", 0.8, lambda x, y: (x, 0.8 * y, 0.0))
    bpy.context.view_layer.update()

    solver = dh.api.solver
    dh.save_blend(PROBE_DIR, "start_squeeze.blend")
    dh.configure_state(project_name="start_squeeze", frame_count=5, frame_rate=30)
    cloth = solver.create_group("Cloth", "SHELL")
    less = solver.create_group("Less", "SHELL")
    for obj in (squeezed, bent, slight, single):
        cloth.add(obj.name)
    less.add(shrunk.name)
    less.param.shrink_y = 0.8
    for group, obj in ((cloth, squeezed), (cloth, bent), (cloth, slight), (cloth, single), (less, shrunk)):
        solver.set_rest_shape_source(group_uuid=group.uuid, object_name=obj.name, source="UV_PATTERN")

    checked = solver.check_start_pose()
    rows = checked["squeezed"]
    one = rows[0] if rows else {}
    marks = __import__(pkg + ".core.start_marks", fromlist=["x"])
    dh.record("A_squeezed",
              len(rows) == 1 and one.get("object") == "Squeezed" and abs(one.get("to_percent", 0) - 80.0) < 0.5
              and one.get("count") == 64 and 0.03 - 1e-6 <= one["place"][1] <= 0.062 and checked["clean"]
              and marks.squeezed()[0][0] == "Squeezed",
              {"rows": rows, "checked": checked})
    dh.record("B_small_folds_pass", {r["object"] for r in rows} == {"Squeezed"} and not checked["off_pattern"],
              {"rows": rows})

    bpy.ops.solver.select_squeezed(index=0)
    picked = bpy.context.view_layer.objects.active
    mode = bpy.context.mode
    bpy.ops.object.mode_set(mode="OBJECT")
    chosen = [v.index for v in picked.data.vertices if v.select]
    dh.record("C_selects", picked.name == "Squeezed" and mode == "EDIT_MESH"
              and chosen == list(range(3 * (NX + 1), 8 * (NX + 1))),
              {"picked": picked.name, "mode": mode, "chosen": chosen[:5], "count": len(chosen)})

    # A welded pair; one half's rest shape follows its shape keys.
    top, low = strip("Top", 1.0), strip("Low", 1.0, lambda x, y: (x, y - 0.08, 0.0))
    cloth.add("Top")
    cloth.add("Low")
    for obj in (top, low):
        solver.set_rest_shape_source(group_uuid=cloth.uuid, object_name=obj.name, source="UV_PATTERN")
    solver.sew_seam("Top", list(range(NX + 1)), "Low", [NY * (NX + 1) + i for i in range(NX + 1)],
                    welded=True, weld=False)
    low.shape_key_add(name="Basis", from_mix=False)
    low.shape_key_add(name="Smaller", from_mix=False)
    solver.set_rest_shape_source(group_uuid=cloth.uuid, object_name="Low", source="SHAPE_KEY_MIX")
    bpy.context.view_layer.update()
    held = solver.check_start_pose()
    solver.remove_merge_pair("Top", "Low")
    free = solver.check_start_pose()
    dh.record("D_welded_moving_rest",
              [r["object"] for r in held["refused"]] == ["Low"] and not held["clean"] and free["refused"] == [],
              {"held": held["refused"], "free": free["refused"]})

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
