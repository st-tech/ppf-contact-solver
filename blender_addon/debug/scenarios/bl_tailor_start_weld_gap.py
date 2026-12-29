# File: scenarios/bl_tailor_start_weld_gap.py
# Code: Claude Code
# License: GPL-3.0-or-later
#
# Check Start Pose says before the build which welded seams it refuses, and
# names a piece that is sewn to nothing.
#
# Subtests:
#   A. refused: a welded seam whose sides start 1.5 mm apart beside 10 mm edges
#      is fine; one 3 mm apart is named with its count, and the report is not
#      clean.
#   B. build_agrees: the build refuses the same scene for the same stitches.
#   C. selects: the panel's button selects the stitches' vertices on both pieces.
#   D. loose: a shell with no seam is named, a pinned one is not, and once the
#      far seam is closed the report is clean with that note.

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

    # Strips 80 mm square of 10 mm cells; a quarter of an edge is 2.5 mm.
    strip("NearA", 0.0)
    strip("NearB", 0.0, lambda x, y: (x, y - 0.0815, 0.0))
    far_a = strip("FarA", 0.3)
    far_b = strip("FarB", 0.3, lambda x, y: (x, y - 0.083, 0.0))
    strip("Alone", 0.6)
    pinned = strip("Pinned", 0.9)
    pinned.vertex_groups.new(name="all").add(list(range(NX + 1)), 1.0, "REPLACE")
    bpy.context.view_layer.update()

    solver = dh.api.solver
    dh.save_blend(PROBE_DIR, "start_weld_gap.blend")
    root = dh.configure_state(project_name="start_weld_gap", frame_count=5, frame_rate=30)
    cloth = solver.create_group("Cloth", "SHELL")
    for name in ("NearA", "NearB", "FarA", "FarB", "Alone", "Pinned"):
        cloth.add(name)
    cloth.create_pin("Pinned", "all")
    low, high = list(range(NX + 1)), [NY * (NX + 1) + i for i in range(NX + 1)]
    for side in ("Near", "Far"):
        solver.sew_seam(side + "A", low, side + "B", high, welded=True, weld=False)

    marks = __import__(pkg + ".core.start_marks", fromlist=["x"])
    checked = solver.check_start_pose()
    rows = checked["refused"]
    one = rows[0] if rows else {}
    dh.record("A_refused", len(rows) == 1 and one.get("object") in ("FarA", "FarB") and one.get("stitches") == NX + 1
              and "3.0 mm" in one.get("why", "") and "10.0 mm" in one.get("why", "") and not checked["clean"],
              {"rows": rows})

    index = [k for k, (kind, _n, _w) in enumerate(marks.picks()) if kind == "stitches"]
    bpy.ops.solver.select_start_finding(index=index[0])
    mode = bpy.context.mode
    bpy.ops.object.mode_set(mode="OBJECT")
    chosen = {o.name: sorted(v.index for v in o.data.vertices if v.select) for o in (far_a, far_b)}
    dh.record("C_selects", mode == "EDIT_MESH" and chosen == {"FarA": low, "FarB": high},
              {"mode": mode, "chosen": chosen})

    dh.connect(local_path=r"<<LOCAL_PATH>>", server_port=<<SERVER_PORT>>, project_name=root.state.project_name)
    said = try_build()
    dh.record("B_build_agrees", "do not start together" in said and str(NX + 1) + " of its" in said, {"said": said[-600:]})

    far_b.location.y += 0.0015
    bpy.context.view_layer.update()
    again = solver.check_start_pose()
    built = try_build()
    dh.record("D_loose", again["loose"] == ["Alone"] and again["clean"] and not again["refused"] and built == "",
              {"loose": again["loose"], "refused": again["refused"], "built": built[-400:]})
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
