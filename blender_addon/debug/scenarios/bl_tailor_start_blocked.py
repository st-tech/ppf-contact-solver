# File: scenarios/bl_tailor_start_blocked.py
# Code: Claude Code
# License: GPL-3.0-or-later
#
# Check Start Pose names stitches a third layer lies across, which can never
# close.
#
# Subtests:
#   A. in_the_way: a free flap lies between two stitched strips. The ways that
#      pierce it, and the one that passes its edge within the two Contact
#      Offsets, are named, and the report stays clean.
#   B. held: with the flap pinned the same stitches are blocked: not clean.
#   C. own_layer: a strip folded back between its own stitched edge and the
#      other strip blocks them: not clean.
#   D. selects: the panel's button selects those stitches and the layer's part.
#   E. clear_way: with the flap drawn away nothing is named.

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
        dh.build_and_wait(data_bytes, param_bytes, message="start-weld-gap", timeout=240.0)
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

    # Strip A lies at z = 0 and strip B over it at 10 mm, sewn edge to edge.
    def lay(name, z, x0=0.0, x1=0.08, y0=0.0):
        obj = strip(name, 0.0, lambda x, y: (x0 + (x1 - x0) * x / 0.08, y0 + y, z))
        return obj

    lay("Low", 0.0)
    lay("High", 0.01, y0=0.0803)
    # A flap between them: it ends under the middle of the seam, 0.5 mm short of
    # one stitch's way, pierced by the ways before it and clear of those after.
    lay("Flap", 0.005, x0=-0.02, x1=0.0395, y0=0.04)
    bpy.context.view_layer.update()

    solver = dh.api.solver
    dh.save_blend(PROBE_DIR, "start_blocked.blend")
    dh.configure_state(project_name="start_blocked", frame_count=5, frame_rate=30)
    cloth = solver.create_group("Cloth", "SHELL")
    for name in ("Low", "High", "Flap"):
        cloth.add(name)
    cloth.param.use_group_bounding_box_diagonal = False
    cloth.param.contact_offset = 0.0006
    cloth.param.contact_gap = 0.0005
    far, near = [NY * (NX + 1) + i for i in range(NX + 1)], list(range(NX + 1))
    solver.sew_seam("Low", far, "High", near)

    marks = __import__(pkg + ".core.start_marks", fromlist=["x"])

    def named(rows):
        return [(r["source"], r["target"], r["by"], r["stitches"]) for r in rows]

    # Columns 0 to 3 pierce the flap; column 4, 0.5 mm past its edge, is within
    # the two offsets; columns 5 to 8 are clear.
    free = solver.check_start_pose()
    dh.record("A_in_the_way", named(free["in_the_way"]) == [("Low", "High", "Flap", 5)] and free["blocked"] == []
              and free["clean"], {"checked": free})

    flap = bpy.data.objects["Flap"]
    flap.vertex_groups.new(name="all").add(range(len(flap.data.vertices)), 1.0, "REPLACE")
    pin = cloth.create_pin("Flap", "all")
    held = solver.check_start_pose()
    dh.record("B_held", named(held["blocked"]) == [("Low", "High", "Flap", 5)] and not held["clean"]
              and not held["crossing"] and not held["too_close"], {"checked": held})
    pin.delete()

    index = [k for k, (kind, _n, _w) in enumerate(marks.picks()) if kind == "blocked"]
    bpy.ops.solver.select_start_finding(index=index[0])
    bpy.ops.object.mode_set(mode="OBJECT")
    chosen = {n: sorted(v.index for v in bpy.data.objects[n].data.vertices if v.select) for n in ("Low", "High", "Flap")}
    dh.record("D_selects", chosen["Low"] == far[:5] and chosen["High"] == near[:5] and len(chosen["Flap"]) > 0,
              {"chosen": chosen})

    flap.location.x -= 0.05
    bpy.context.view_layer.update()
    away = solver.check_start_pose()
    dh.record("E_clear_way", away["blocked"] == [] and away["in_the_way"] == [] and away["clean"],
              {"blocked": away["blocked"], "in_the_way": away["in_the_way"]})

    # Low's last row is folded back over its stitched edge, under High.
    low = bpy.data.objects["Low"]
    for i in range(NX + 1):
        low.data.vertices[i].co = (low.data.vertices[i].co.x, 0.0803, 0.005)
    low.data.update()
    bpy.context.view_layer.update()
    folded = solver.check_start_pose()
    dh.record("C_own_layer", any(r["by"] == "Low" for r in folded["blocked"]) and not folded["clean"],
              {"checked": folded})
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
