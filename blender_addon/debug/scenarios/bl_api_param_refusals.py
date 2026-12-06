# File: scenarios/bl_api_param_refusals.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The scripting API's ``group.param.<name> = value`` refuses the writes MCP's
# set_group_material_properties refuses for a reason other than range: a
# closed padlock, keyframes on the parameter, and a withdrawn enum
# identifier. Each raises ValueError and writes nothing. A number past the
# parameter's limits is still stored as the nearest limit, as Blender has
# always done for a script, and an identifier the property does not carry
# still raises TypeError from the assignment.
#
#   A. padlocked_write_refused: friction locked, a write raises and the value
#      stays.
#   B. keyframed_write_refused: bend keyed at frames 1 and 4, a write raises,
#      the value and the keys stay.
#   C. withdrawn_identifier_refused: shell_model = "STABLE_NEOHOOKEAN" raises
#      and the model stays.
#   D. out_of_range_number_clamped: contact_gap_limit_percent written past
#      each limit is accepted and stored as that limit; an unlocked, unkeyed
#      friction write lands.
#   E. unknown_identifier_still_type_error: shell_model = "NO_SUCH_MODEL"
#      raises TypeError and the model stays.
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


def attempt(write):
    try:
        write()
    except Exception as exc:
        return type(exc).__name__, str(exc)
    return None, ""


def keys_of(group, name):
    path = group.path_from_id(name)
    for fc in utils.get_id_fcurves(group.id_data):
        if fc.data_path == path:
            return [tuple(p.co) for p in fc.keyframe_points]
    return None


try:
    groups = __import__(pkg + ".models.groups", fromlist=["get_group_by_uuid"])
    utils = __import__(pkg + ".core.utils", fromlist=["get_id_fcurves"])
    solver_api = __import__(pkg + ".ops.api", fromlist=["solver"]).solver
    scene = bpy.context.scene
    scene.frame_set(1)
    api_group = solver_api.create_group("Cloth", "SHELL")
    group = groups.get_group_by_uuid(scene, api_group.uuid)
    param = api_group.param

    # A: padlock.
    param.friction = 0.3
    group.lock_friction = True
    a_exc, a_msg = attempt(lambda: setattr(param, "friction", 0.7))
    a_after = group.friction
    group.lock_friction = False
    record("A_padlocked_write_refused",
           a_exc == "ValueError" and abs(a_after - 0.3) < 1e-6,
           {"exception": a_exc, "message": a_msg, "friction_after": a_after})

    # B: keyframes.
    group.bend = 1.0
    group.keyframe_insert(data_path="bend", frame=1)
    group.bend = 2.0
    group.keyframe_insert(data_path="bend", frame=4)
    scene.frame_set(1)
    b_before = (group.bend, keys_of(group, "bend"))
    b_exc, b_msg = attempt(lambda: setattr(param, "bend", 5.0))
    b_after = (group.bend, keys_of(group, "bend"))
    record("B_keyframed_write_refused",
           b_exc == "ValueError" and b_after == b_before
           and b_before[1] is not None,
           {"exception": b_exc, "message": b_msg,
            "before": repr(b_before), "after": repr(b_after)})

    # C: withdrawn identifier.
    c_before = group.shell_model
    c_exc, c_msg = attempt(lambda: setattr(param, "shell_model", "STABLE_NEOHOOKEAN"))
    c_after = group.shell_model
    record("C_withdrawn_identifier_refused",
           c_exc == "ValueError" and c_after == c_before
           and c_before != "STABLE_NEOHOOKEAN",
           {"exception": c_exc, "message": c_msg,
            "before": c_before, "after": c_after})

    # D: out-of-range numbers keep Blender's clamp; a plain write lands.
    prop = group.bl_rna.properties["contact_gap_limit_percent"]
    low, high = float(prop.hard_min), float(prop.hard_max)
    d_hi_exc, _ = attempt(lambda: setattr(param, "contact_gap_limit_percent", high * 10.0))
    d_hi = group.contact_gap_limit_percent
    d_lo_exc, _ = attempt(lambda: setattr(param, "contact_gap_limit_percent", low - 100.0))
    d_lo = group.contact_gap_limit_percent
    d_fr_exc, _ = attempt(lambda: setattr(param, "friction", 0.55))
    d_fr = group.friction
    record("D_out_of_range_number_clamped",
           d_hi_exc is None and d_lo_exc is None and d_fr_exc is None
           and d_hi == high and d_lo == low and abs(d_fr - 0.55) < 1e-6,
           {"limits": [low, high], "high_write": [d_hi_exc, d_hi],
            "low_write": [d_lo_exc, d_lo], "friction_write": [d_fr_exc, d_fr]})

    # E: an identifier the property does not carry.
    e_before = group.shell_model
    e_exc, e_msg = attempt(lambda: setattr(param, "shell_model", "NO_SUCH_MODEL"))
    record("E_unknown_identifier_still_type_error",
           e_exc == "TypeError" and group.shell_model == e_before,
           {"exception": e_exc, "message": e_msg})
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
