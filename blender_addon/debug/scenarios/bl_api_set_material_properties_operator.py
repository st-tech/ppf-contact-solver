# File: scenarios/bl_api_set_material_properties_operator.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# ``bpy.ops.zozo_contact_solver.set_group_material_properties`` and
# ``solver.set_group_material_properties(...)`` write the group's parameters.
# The tool's argument is named ``properties``, which replaced the operator's
# own ``properties`` attribute with a string, so every call died on
# ``'str' object has no attribute 'is_property_set'`` before the handler ran.
#
#   A. operator_writes_and_reads_back: the operator and the solver method set
#      friction; the group's own property reads back each value.
#   B. empty_and_unset_arguments: an empty dict is read as given, and an
#      argument left out is not passed (the handler names the missing one).
#   C. other_shadowing_names_pass_through: every operator argument named like
#      an attribute of the operator itself (name, type, filepath) reaches the
#      handler as the value given.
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


def record(name, ok, details=None):
    result["checks"][name] = {"ok": bool(ok), "details": details or {}}


def attempt(call):
    try:
        return call(), None
    except Exception as exc:
        return None, type(exc).__name__ + ": " + str(exc)[:200]


try:
    groups = __import__(pkg + ".models.groups", fromlist=["get_group_by_uuid"])
    solver = __import__(pkg + ".ops.api", fromlist=["solver"]).solver
    scene = bpy.context.scene
    made = solver.create_group("Cloth", "SHELL")
    group = groups.get_group_by_uuid(scene, made.uuid)

    # A: both routes write.
    op_out, op_err = attempt(lambda: bpy.ops.zozo_contact_solver.set_group_material_properties(
        group_uuid=made.uuid, properties='{"friction": 0.2}'))
    after_op = group.friction
    solver.param  # the method route below is the fall-through to the operator
    api_out, api_err = attempt(lambda: solver.set_group_material_properties(
        group_uuid=made.uuid, properties='{"friction": 0.35}'))
    after_api = group.friction
    record("A_operator_writes_and_reads_back",
           op_err is None and api_err is None
           and abs(after_op - 0.2) < 1e-6 and abs(after_api - 0.35) < 1e-6,
           {"operator": [op_out, op_err, after_op], "method": [api_out, api_err, after_api]})

    # B: an empty dict, and an argument left out.
    group.friction = 0.4
    _, empty_err = attempt(lambda: bpy.ops.zozo_contact_solver.set_group_material_properties(
        group_uuid=made.uuid, properties="{}"))
    kept = group.friction
    _, missing_err = attempt(lambda: bpy.ops.zozo_contact_solver.set_group_material_properties(
        group_uuid=made.uuid))
    record("B_empty_and_unset_arguments",
           abs(kept - 0.4) < 1e-6 and missing_err is not None
           and "properties" in missing_err and "is_property_set" not in missing_err
           and (empty_err is None or "is_property_set" not in empty_err),
           {"empty": empty_err, "kept": kept, "missing": missing_err})

    # C: arguments named like attributes of the operator itself.
    named, named_err = attempt(lambda: bpy.ops.zozo_contact_solver.create_group(
        name="Renamed", type="SOLID"))
    created = [g for g in groups.iterate_object_groups(scene) if g.active and g.name == "Renamed"]
    record("C_other_shadowing_names_pass_through",
           named_err is None and len(created) == 1
           and created[0].object_type == "SOLID",
           {"result": repr(named), "error": named_err,
            "groups": [g.name for g in groups.iterate_object_groups(scene) if g.active]})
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
