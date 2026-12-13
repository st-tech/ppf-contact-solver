# File: scenarios/bl_encoder_unresolved_assigned_object.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A group member the scene cannot find (its UUID property removed, or the
# object gone) makes the encode refuse with an error, not fail an assertion.
#
# Found by the sequence fuzzer (bl_mcp_sequence_fuzz): Transfer's pre-checks
# skip a member that resolves to no object, and the encoder then stopped on
# ``assert obj is not None`` with "Object X not found.", an AssertionError the
# Transfer stage does not turn into a refusal.
#
#   A. unresolved_member_is_a_refusal: the encode raises ValueError naming
#      the object.
#   B. retyped_group_with_a_curve_is_a_refusal: a curve in a group retyped to
#      STATIC (found: AttributeError 'Curve' has no 'vertices') is a ValueError.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)

_DRIVER_TEMPLATE = r"""
import bpy, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    steps = __import__(pkg + ".mcp.undo_steps", fromlist=["run_recorded"])
    reg = __import__(pkg + ".mcp.decorators", fromlist=["get_handler_registry"]).get_handler_registry()
    enc = __import__(pkg + ".core.encoder.mesh", fromlist=["encode_obj_with_hash"])
    bpy.ops.wm.read_homefile(use_empty=True)
    me = bpy.data.meshes.new("Cloth")
    me.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
    ob = bpy.data.objects.new("Cloth", me)
    bpy.context.scene.collection.objects.link(ob)
    def call(tool, args):
        return steps.run_recorded(tool, reg[tool]["func"], args)
    made = call("create_group", {"name": "g", "type": "SHELL"})
    added = call("add_objects_to_group", {"group_uuid": made["group_uuid"], "object_names": ["Cloth"]})
    del ob["_solver_uuid"]
    kind = detail = None
    try:
        enc.encode_obj_with_hash(bpy.context)
        kind = "accepted"
    except Exception as exc:
        kind, detail = type(exc).__name__, str(exc)[:200]
    result["checks"]["A_unresolved_member_is_a_refusal"] = {
        "ok": kind == "ValueError" and "Cloth" in (detail or ""),
        "details": {"raised": kind, "message": detail, "group": str(made)[:100], "added": str(added)[:100]},
    }
    # B: a curve left in a group retyped to one that takes meshes only.
    cu = bpy.data.curves.new("Strand", "CURVE")
    sp = cu.splines.new("POLY")
    sp.points.add(2)
    for i, pt in enumerate(sp.points):
        pt.co = (i, 0, 0, 1)
    co = bpy.data.objects.new("Strand", cu)
    bpy.context.scene.collection.objects.link(co)
    rod = call("create_group", {"name": "r", "type": "ROD"})
    call("add_objects_to_group", {"group_uuid": rod["group_uuid"], "object_names": ["Strand"]})
    call("delete_group", {"group_uuid": made["group_uuid"]})
    call("set_group_type", {"group_uuid": rod["group_uuid"], "type": "STATIC"})
    kind2 = detail2 = None
    try:
        enc.encode_obj_with_hash(bpy.context)
        kind2 = "accepted"
    except Exception as exc:
        kind2, detail2 = type(exc).__name__, str(exc)[:200] + " | " + " <- ".join(f"{f.name}:{f.lineno}" for f in traceback.extract_tb(exc.__traceback__)[::-1][:4])
    result["checks"]["B_retyped_group_with_a_curve_is_a_refusal"] = {
        "ok": kind2 == "ValueError" and "Strand" in (detail2 or ""),
        "details": {"raised": kind2, "message": detail2},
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
