# File: scenarios/bl_capture_cache_after_open.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A .blend opened later in the session sees its own captured deformations
# and gap-fills its own solve, not those of the file open before it.
#
# Background: the captured-deformation caches (STATIC colliders and pins)
# and the record of which solve frames arrived for real are held in memory,
# keyed by object UUID. Two files share UUIDs whenever one is a copy of the
# other (Save As, a duplicated .blend), but each keeps its caches in its own
# directory. Nothing let go of the in-memory state on a file load, so the
# file opened second was handed the first file's captures, and its next
# fetch gap-filled from a frame the first file's run had marked.
#
#   A. first_file_captures: the file open first reports both captures it
#      made (the control: the captures work at all).
#   B. opened_file_static_capture: after File > Open of a copy saved before
#      the capture, its collider has no captured deformation.
#   C. opened_file_pin_capture: the same copy's pin has no captured
#      deformation.
#   D. opened_file_gap_fill: a fetched frame past the end of the opened
#      file's solve fills the gap with that solve's last frame.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, os, tempfile, traceback
import numpy as np
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    pc2 = __import__(pkg + ".core.pc2", fromlist=["write_pc2"])
    client = __import__(pkg + ".core.client",
                        fromlist=["_write_mesh_frame_to_pc2"])
    work = tempfile.mkdtemp()
    base = np.array([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
                     (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)])

    def lifted(dz):
        return base + np.array([0.0, 0.0, dz])

    # The file opened second: saved first, with a 10-frame solve beside it
    # whose frame i is lifted by i.
    bpy.ops.wm.read_homefile(use_empty=True)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(work, "second.blend"))
    mesh = bpy.data.meshes.new("Sheet")
    mesh.from_pydata([tuple(v) for v in base], [], [(0, 1, 2, 3)])
    sheet = bpy.data.objects.new("Sheet", mesh)
    bpy.context.scene.collection.objects.link(sheet)
    key = pc2.object_pc2_key(sheet)
    path = pc2.get_pc2_path(key)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pc2.write_pc2(path, [lifted(float(i)) for i in range(10)])
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(work, "second.blend"))

    # The same scene saved as the file open first, which captures both
    # deformations and fetches four frames of a run of its own.
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(work, "first.blend"))
    sheet = bpy.data.objects["Sheet"]
    pc2.write_static_deform_pc2(
        sheet, np.stack([lifted(5.0)] * 3).astype("<f"), pc2.written_capture_record(sheet))
    pc2.write_pin_anim_pc2(
        sheet, "Pin", np.stack([lifted(5.0)[:1]] * 3).astype("<f"), pc2.written_capture_record(sheet))
    for frame in range(1, 5):
        client._write_mesh_frame_to_pc2(
            sheet, lifted(50.0), frame, 1, n_verts_override=4)
    a_static = bool(pc2.has_static_deform_animation(sheet))
    a_pin = bool(pc2.has_pin_anim_pc2(sheet, "Pin"))
    result["checks"]["A_first_file_captures"] = {
        "ok": a_static and a_pin,
        "details": {"static": a_static, "pin": a_pin},
    }

    bpy.ops.wm.open_mainfile(filepath=os.path.join(work, "second.blend"))
    sheet = bpy.data.objects["Sheet"]
    b_static = bool(pc2.has_static_deform_animation(sheet))
    b_array = pc2.get_static_deform_cache(sheet) is not None
    result["checks"]["B_opened_file_static_capture"] = {
        "ok": not b_static and not b_array,
        "details": {"has_capture": b_static, "array_served": b_array},
    }
    c_pin = bool(pc2.has_pin_anim_pc2(sheet, "Pin"))
    c_array = pc2.get_pin_anim_cache(sheet, "Pin") is not None
    result["checks"]["C_opened_file_pin_capture"] = {
        "ok": not c_pin and not c_array,
        "details": {"has_capture": c_pin, "array_served": c_array},
    }

    # Solver frame 12 arrives: frames 10 and 11 are the gap.
    client._write_mesh_frame_to_pc2(
        sheet, lifted(100.0), 13, 1, n_verts_override=4)
    lifts = [round(float(pc2.read_pc2_frame(path, i, 4)[0][2]), 4)
             for i in (10, 11, 12)]
    result["checks"]["D_opened_file_gap_fill"] = {
        "ok": lifts == [9.0, 9.0, 100.0],
        "details": {"lifts": lifts, "expected": [9.0, 9.0, 100.0]},
    }
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
