# File: scenarios/bl_tailor_trim_thread.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The length of a simulated trimming's stitches: three buckles 2.5 mm over
# straps that hang upright, under gravity.
#
#   A. kept: the length is stored, shown, sent and refused out of range.
#   B. as_placed_drops: left out, the threads are slack and the buckle drops.
#   C. set_length_holds: a buckle sags by no more than about its thread's
#      length, so 0.25 mm and 0 hold it within 0.3 and 0.7 mm where the threads
#      as placed let it drop 2.5 mm.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX


NEEDS_BLENDER = True
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import traceback

import bmesh
import numpy as np

result.setdefault("errors", [])
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
FRAME_COUNT = 12

try:
    dh = DriverHelpers(pkg, result)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene
    solver = dh.api.solver

    # Upright strips 4 cm wide and 10 cm long in the XZ plane, held at the top.
    NX, NZ = 8, 20

    def strap(name, x0):
        flat = [(0.005 * i, -0.005 * j) for j in range(NZ + 1) for i in range(NX + 1)]
        faces = [(j * (NX + 1) + i, (j + 1) * (NX + 1) + i, (j + 1) * (NX + 1) + i + 1, j * (NX + 1) + i + 1)
                 for j in range(NZ) for i in range(NX)]
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata([(x0 + x, 0.0, z) for x, z in flat], [], faces)
        of = [loop.vertex_index for loop in mesh.loops]
        mesh.uv_layers.new(name="Pattern").uv.foreach_set("vector", np.array(flat)[of].astype("f4").ravel())
        obj = bpy.data.objects.new(name, mesh)
        scene.collection.objects.link(obj)
        obj.vertex_groups.new(name="top").add(list(range(NX + 1)), 1.0, "REPLACE")
        return obj

    def buckle(name, x0):
        # A plate 20 mm square and 2 mm thick, its near face 2.5 mm off the strap.
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        bmesh.ops.scale(bm, vec=(0.02, 0.002, 0.02), verts=bm.verts)
        bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=2, use_grid_fill=True)
        bmesh.ops.triangulate(bm, faces=list(bm.faces))
        mesh = bpy.data.meshes.new(name)
        bm.to_mesh(mesh)
        bm.free()
        obj = bpy.data.objects.new(name, mesh)
        scene.collection.objects.link(obj)
        obj.location = (x0 + 0.02, -0.0035, -0.06)
        return obj

    cases = (("Placed", 0.0, None), ("Set", 0.1, 0.00025), ("Tight", 0.2, 0.0))
    straps = {name: strap(name + "Strap", x) for name, x, _t in cases}
    buckles = {name: buckle(name + "Buckle", x) for name, x, _t in cases}
    bpy.context.view_layer.update()
    dh.save_blend(PROBE_DIR, "trim_thread.blend")
    root = dh.configure_state(project_name="trim_thread", frame_count=FRAME_COUNT, frame_rate=30)
    root.state.gravity_3d = (0.0, 0.0, -9.8)
    cloth = solver.create_group("Cloth", "SHELL")
    for name, _x, _t in cases:
        cloth.add(name + "Strap")
        cloth.create_pin(name + "Strap", "top")

    done = {name: solver.fasten(name + "Buckle", name + "Strap", simulate=True, keep_place=True, grams=4.0,
                                thread=length) for name, _x, length in cases}
    trims = __import__(pkg + ".mesh_ops.trim_ops", fromlist=["x"])
    sent = {e["source_uuid"]: e.get("rest_length", "seam") for e in trims.encoded(scene)}
    ids = __import__(pkg + ".core.uuid_registry", fromlist=["x"])
    said = [sent[ids.get_object_uuid(buckles[name])] for name, _x, _t in cases]
    stitches = len(sent)
    try:
        solver.fasten("SetBuckle", "SetStrap", simulate=True, thread=0.5)
        refused = ""
    except ValueError as exc:
        refused = str(exc)
    # A refused call leaves the trimming simulated.
    kept = trims.held(buckles["Set"]) is not None and len(trims.encoded(scene)) == stitches
    # The panel's button changes it in place.
    bpy.context.view_layer.objects.active = buckles["Tight"]
    bpy.ops.object.tailor_trim_thread(as_placed=True)
    changed = trims.held(buckles["Tight"]).get("thread")
    bpy.ops.object.tailor_trim_thread(as_placed=False, length=0.0)
    dh.record("A_kept", [done[n]["thread"] for n in ("Placed", "Set", "Tight")] == [None, 0.00025, 0.0]
              and said == ["initial", 0.00025, "seam"] and "0.1" in refused and kept and changed is None
              and trims.held(buckles["Tight"])["thread"] == 0.0,
              {"sent": said, "refused": refused, "changed": changed})

    data, param = dh.encode_payload()
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=root.state.project_name)
    dh.build_and_wait(data, param, "trim_thread:build")
    dh.run_and_wait(timeout=150.0)
    dh.force_frame_query(expected_frames=FRAME_COUNT - 1, timeout=15.0)
    dh.settle_idle(timeout=15.0)
    dh.fetch_and_drain()

    # How far each buckle slid down its strap, and how far off it ends.
    def points(obj):
        shown = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        return np.array([(shown.matrix_world @ v.co)[:] for v in shown.data.vertices])

    under = 12 * (NX + 1) + NX // 2       # the strap's middle, under the buckle
    seen = {}
    for frame in (1, FRAME_COUNT):
        scene.frame_set(frame)
        seen[frame] = {name: (points(buckles[name]).mean(axis=0), points(straps[name])[under]) for name, _x, _t in cases}
    drop, off = {}, {}
    for name, _x, _t in cases:
        (first, first_on), (last, last_on) = seen[1][name], seen[FRAME_COUNT][name]
        drop[name] = float((first[2] - first_on[2]) - (last[2] - last_on[2]))
        off[name] = float(last_on[1] - last[1])
    dh.record("B_as_placed_drops", drop["Placed"] > 2e-3, {"drop": drop, "off": off})
    dh.record("C_set_length_holds", abs(drop["Set"]) < 3.5e-4 and abs(drop["Tight"]) < 7e-4,
              {"drop": drop, "off": off})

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
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
