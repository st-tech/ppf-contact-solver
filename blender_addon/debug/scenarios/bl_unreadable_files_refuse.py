# File: scenarios/bl_unreadable_files_refuse.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A file that exists and cannot be read is reported with its name and cause,
# never read as empty or absent (owner rule 2026-12-05).
#
#   A. profile_file_unreadable_named: a profile file that is not valid TOML
#      raises from load_profiles, and the dropdown shows an entry whose
#      tooltip carries the file and the cause instead of "(No Profile)".
#   B. pc2_header_unreadable_refused: writing a frame onto a PC2 file whose
#      header is cut short raises and leaves the file as it was, instead of
#      discarding it and starting over.
#   C. export_names_unreadable_cache: the export preflight answers with the
#      unreadable cache's path instead of skipping the mesh.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, os, tempfile, traceback
import numpy
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    work = tempfile.mkdtemp()

    # A
    profile_mod = __import__(pkg + ".core.profile", fromlist=["load_profiles"])
    profile_ops = __import__(pkg + ".ui.dynamics.profile_ops",
                             fromlist=["profile_enum_items"])
    bad = os.path.join(work, "bad_profile.toml")
    with open(bad, "w") as f:
        f.write("[a\nx = ")
    raised = ""
    try:
        profile_mod.load_profiles(bad)
    except Exception as exc:
        raised = str(exc)
    items = profile_ops.profile_enum_items(bad, "{name}")
    result["checks"]["A_profile_file_unreadable_named"] = {
        "ok": "bad_profile.toml" in raised
        and len(items) == 1 and "bad_profile.toml" in items[0][2],
        "details": {"raised": raised, "items": [list(i) for i in items]},
    }

    # B and C share one saved scene with a plane and a truncated cache
    bpy.ops.mesh.primitive_plane_add()
    plane = bpy.context.view_layer.objects.active
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(work, "s.blend"))
    pc2_mod = __import__(pkg + ".core.pc2",
                         fromlist=["object_pc2_key", "get_pc2_path"])
    client_mod = __import__(pkg + ".core.client",
                            fromlist=["_write_mesh_frame_to_pc2"])
    key = pc2_mod.object_pc2_key(plane)
    path = pc2_mod.get_pc2_path(key)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"POINTCACHE2")
    raised = ""
    try:
        client_mod._write_mesh_frame_to_pc2(
            plane, numpy.zeros((4, 3), dtype="<f"), 1, 1, n_verts_override=4)
    except Exception as exc:
        raised = str(exc)
    with open(path, "rb") as f:
        left = f.read()
    result["checks"]["B_pc2_header_unreadable_refused"] = {
        "ok": os.path.basename(path) in raised and left == b"POINTCACHE2",
        "details": {"raised": raised, "left": left.decode("latin1")},
    }

    export_ops = __import__(pkg + ".ui.dynamics.export_ops",
                            fromlist=["preflight_error"])
    mod = plane.modifiers.new("ContactSolverCache", "MESH_CACHE")
    mod.filepath = path
    answer = export_ops.preflight_error(bpy.context)
    result["checks"]["C_export_names_unreadable_cache"] = {
        "ok": isinstance(answer, str) and os.path.basename(path) in answer,
        "details": {"answer": answer},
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
