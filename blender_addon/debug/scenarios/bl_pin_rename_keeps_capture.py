# File: scenarios/bl_pin_rename_keeps_capture.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A pin's captured deformation is filed under the vertex group's name. A rename
# left the file behind, so the pin was transferred still, and a name already
# taken moved the pin onto other vertices.
#
#   A. panel_rename_keeps_motion: the Rename operator carries the capture.
#   B. rename_onto_existing_group_refused: the pin and both groups unchanged.
#   C. blender_rename_keeps_motion: a group renamed outside the add-on.
#   D. new_pin_takes_no_leftover: a removed pin's file is not the next one's.
#   E. names_sharing_a_file_refused: "a b" and "a_b".
#   F. case_variants_share_a_file_where_the_file_system_folds_case: "c" and
#      "C" on Windows and macOS (a Windows leg run).
#
# Encode only: no server, no solver.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = dl.DRIVER_LIB + r"""
import time, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})


def check(name, ok, details):
    result["checks"][name] = {"ok": bool(ok), "details": details}


try:
    import bpy
    from dataclasses import replace

    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    import numpy as np

    pc2 = imp(".core.pc2")
    pins = imp(".core.encoder.pin")
    pin_ops = imp(".ui.dynamics.pin_ops")
    rename = imp(".core.pin_rename")
    uuids = imp(".core.uuid_registry")
    dh = DriverHelpers(pkg, result)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    dh.save_blend(PROBE_DIR, "pin_rename.blend")
    state = dh.configure_state(project_name="pin_rename", frame_count=4).state
    bpy.ops.mesh.primitive_plane_add(size=1.0)
    plane = bpy.context.active_object
    plane.name = "Sheet"
    plane.vertex_groups.new(name="A").add([0, 1], 1.0, "REPLACE")
    plane.vertex_groups.new(name="B").add([2, 3], 1.0, "REPLACE")
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add(plane.name)
    cloth.create_pin(plane.name, "A")
    group = dh.groups.get_active_group_by_uuid(bpy.context.scene, cloth.uuid)

    def capture(item, name):
        frames = np.zeros((3, 2, 3), dtype=np.float32)
        frames[:, :, 1] = np.arange(3, dtype=np.float32)[:, None]
        pc2.write_pin_anim_pc2(plane, name, frames, pc2.written_capture_record(plane))
        item.has_captured_anim = True
        pin_ops._ensure_embedded_move_op(item)

    def moving():
        cfg = pins._encode_pin_config(bpy.context, [group], state)
        return any("pin_anim" in c for obj in cfg.values() for c in obj.values())

    def name_of(item):
        return dh.groups.decode_vertex_group_identifier(item.name)[1]

    def rename_to(new):
        group.pin_vertex_groups_index = 0
        try:
            bpy.ops.object.rename_pin_vertex_group(
                "EXEC_DEFAULT", group_index=0, new_name=new)
        except RuntimeError as exc:
            return str(exc)
        return ""

    capture(group.pin_vertex_groups[0], "A")
    before = moving()
    err = rename_to("Hem")
    check("A_panel_rename_keeps_motion",
          before and not err and moving() and name_of(group.pin_vertex_groups[0]) == "Hem",
          {"before": before, "error": err})

    err = rename_to("B")
    check("B_rename_onto_existing_group_refused",
          "already has a vertex group" in err
          and name_of(group.pin_vertex_groups[0]) == "Hem"
          and sorted(g.name for g in plane.vertex_groups) == ["B", "Hem"],
          {"error": err[:200], "groups": [g.name for g in plane.vertex_groups]})

    plane.vertex_groups["Hem"].name = "Edge"
    uuids.resolve_pin(group.pin_vertex_groups[0])
    check("C_blender_rename_keeps_motion",
          name_of(group.pin_vertex_groups[0]) == "Edge" and moving(),
          {"pin": name_of(group.pin_vertex_groups[0])})

    group.pin_vertex_groups.remove(0)
    cloth.create_pin(plane.name, "Edge")
    check("D_new_pin_takes_no_leftover", not moving(), {})

    plane.vertex_groups["Edge"].name = "a_b"
    uuids.resolve_pin(group.pin_vertex_groups[0])
    plane.vertex_groups["B"].name = "a b"
    cloth.create_pin(plane.name, "a b")
    refusal = rename.rename_target_refusal(plane, "a_b", "a.b")
    plane.vertex_groups["a_b"].name = "c"
    uuids.resolve_pin(group.pin_vertex_groups[0])
    clash = rename.rename_target_refusal(plane, "c", "a_b")
    check("E_names_sharing_a_file_refused",
          refusal == "" and "same file" in clash, {"clean": refusal, "clash": clash[:200]})
    # Windows and macOS hold one file under names that differ only in case.
    import sys
    case_clash = rename.rename_target_refusal(plane, "a b", "C")
    folds = sys.platform in ("win32", "darwin")
    check("F_case_variants_share_a_file_where_the_file_system_folds_case",
          ("same file" in case_clash) == folds,
          {"platform": sys.platform, "answer": case_clash[:200]})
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
