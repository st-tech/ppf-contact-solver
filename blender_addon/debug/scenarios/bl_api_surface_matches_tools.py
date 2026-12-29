# File: scenarios/bl_api_surface_matches_tools.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Three places where the scripting API took what an MCP tool refused, or
# refused what the tool takes, found by running both on the same input.
#
#   A. group_param_takes_every_material_parameter: group.param.<name> = v
#      lands for the fifteen parameters set_group_material_properties offers
#      that the API's whitelist did not name (damping, the warp/weft bend
#      split, the four intersection allowances and their switches, the static
#      soft constraint), and the whitelist covers every name of the tool's
#      per-type table.
#   B. curve_builder_refuses_what_the_tools_refuse: solver.create_curve
#      refuses an empty name, add_spline refuses a point that is not three
#      finite numbers and adds nothing, and a builder that was finalized
#      refuses add_spline and set_material (the pending builder of the MCP
#      tools is gone after finalize_curve, so they refuse it too).
#   C. operator_route_takes_a_value_at_its_minimum: solver.add_pin_operation
#      (the tool as an operator, the route the API documents for every tool
#      without a method) takes scale_factor=0.01, the property's minimum, as
#      the same call over MCP does. A float operator property is single
#      precision, so the handler used to receive 0.00999999977 and refuse it.
#   D. api_reads_arguments_as_the_tool_does: a script's call to a tool body
#      (pin.spin, pin.move_by, group.set_overlay_color, solver.scan_meshes)
#      is refused for a NaN or a number past single precision, takes an enum
#      in another case, and takes NumPy numbers, as the tool's wrapper reads
#      them. The API called the body without the wrapper, so a NaN reached
#      the operation's property.
#   E. proxies_refuse_non_finite_numbers: solver.param, group.param, the
#      collider param proxy, the collider and pin builders and the curve
#      builder refuse a NaN or an infinity with a ValueError and keep the
#      value they held, as set_scene_parameters, set_group_material_properties,
#      set_collider_properties and add_collider_keyframe refuse it. Blender
#      stores a NaN in a float property, so a script's step_size = nan
#      reached the solve.
#   F. scene_param_reads_values_as_set_scene_parameters_does: solver.param
#      takes an enum in another case or with spaces around it, a whole number
#      given as a float for an integer setting, and refuses a project name
#      holding a line break, as set_scene_parameters does.
#   G. curve_builder_whose_curve_is_gone_says_so: a builder whose curve was
#      purged before finalize raises RuntimeError saying so, as the MCP
#      tools' pending builder does, instead of reaching into freed memory (an
#      undo or a file load frees it without any Python-side notice).
#   H. solver_names_only_tools: solver.<name> answers a tool as an operator and
#      raises AttributeError for a name that is none (a misspelled tool, a
#      probe such as _repr_html_), so hasattr tells the truth.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, json, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})


def record(name, ok, details=None):
    result["checks"][name] = {"ok": bool(ok), "details": details or {}}


def attempt(call):
    try:
        call()
    except Exception as exc:
        return type(exc).__name__, str(exc)
    return None, ""


try:
    groups = __import__(pkg + ".models.groups", fromlist=["get_group_by_uuid"])
    group_tools = __import__(pkg + ".mcp.handlers.group", fromlist=["_MATERIAL_PROPERTIES_BY_TYPE"])
    api_group_mod = __import__(pkg + ".ops.api.group", fromlist=["_PARAM_PROPS"])
    solver = __import__(pkg + ".ops.api", fromlist=["solver"]).solver
    scene = bpy.context.scene

    # A: the whitelist covers the tool's table, and the writes land.
    offered = set()
    for names in group_tools._MATERIAL_PROPERTIES_BY_TYPE.values():
        offered |= names
    missing = sorted(offered - api_group_mod._PARAM_PROPS)
    shell = solver.create_group("Cloth", "SHELL")
    shell_group = groups.get_group_by_uuid(scene, shell.uuid)
    static = solver.create_group("Floor", "STATIC")
    static_group = groups.get_group_by_uuid(scene, static.uuid)

    def one_step(group, name):
        prop = group.bl_rna.properties[name]
        current = getattr(group, name)
        if prop.type == "BOOLEAN":
            return not current
        low, high = float(prop.hard_min), float(prop.hard_max)
        target = current + 0.25 * (high - current) if high < 1e30 else current * 2.0 + 1.0
        return max(low, min(high, target)) if target != current else low

    wrote = {}
    for group, proxy, names in (
        (shell_group, shell, [
            "deformation_damping", "bending_damping", "young_mod_density_normalized",
            "bend_warp", "bend_weft", "warp_scale", "weft_scale",
            "allow_self_intersection", "allow_self_intersection_all_objects",
            "allow_inter_object_intersection", "allow_inter_object_intersection_all_objects",
            "allow_inter_group_intersection", "allow_inter_group_intersection_all_objects",
            "allow_existing_intersection", "allow_existing_intersection_all_objects"]),
        (static_group, static, ["enable_soft_constraint", "soft_constraint_stiffness"]),
    ):
        for name in names:
            value = one_step(group, name)
            exc, msg = attempt(lambda: setattr(proxy.param, name, value))
            stored = getattr(group, name)
            same = (stored == value) if isinstance(value, bool) else abs(stored - value) <= 1e-5 * max(1.0, abs(value))
            try:
                read = getattr(proxy.param, name)
            except AttributeError:
                read = None
            wrote[name] = [exc, msg[:80], value, stored, same and read == stored]
    bad = {k: v for k, v in wrote.items() if v[0] is not None or not v[4]}
    record("A_group_param_takes_every_material_parameter",
           not missing and not bad and len(wrote) == 17,
           {"missing_from_whitelist": missing, "bad_writes": bad, "count": len(wrote)})

    # B: curve builder.
    curves_before = len(bpy.data.curves)
    empty_exc, empty_msg = attempt(lambda: solver.create_curve(""))
    unreadable_exc, _ = attempt(lambda: solver.create_curve("a\nb"))
    curves_after_refusals = len(bpy.data.curves)
    builder = solver.create_curve("Strands")
    builder.add_spline([(0, 0, 0), (1, 0, 0)])
    nan_exc, nan_msg = attempt(lambda: builder.add_spline([(0, 0, float("nan")), (1, 0, 0)]))
    short_exc, short_msg = attempt(lambda: builder.add_spline([(0, 0), (1, 0)]))
    splines_before_finalize = len(builder._curve.splines)
    obj = builder.finalize()
    after_exc, after_msg = attempt(lambda: builder.add_spline([(0, 0, 0), (0, 1, 0)]))
    material = bpy.data.materials.new("M47")
    mat_exc, mat_msg = attempt(lambda: builder.set_material(0, material))
    record("B_curve_builder_refuses_what_the_tools_refuse",
           empty_exc == "ValueError" and unreadable_exc == "ValueError"
           and curves_after_refusals == curves_before
           and nan_exc == "ValueError" and short_exc == "ValueError"
           and splines_before_finalize == 1
           and after_exc == "RuntimeError" and mat_exc == "RuntimeError"
           and len(obj.data.splines) == 1 and len(obj.data.materials) == 0,
           {"empty": [empty_exc, empty_msg], "unreadable": unreadable_exc,
            "curves": [curves_before, curves_after_refusals],
            "nan": [nan_exc, nan_msg], "short": [short_exc, short_msg],
            "splines_before_finalize": splines_before_finalize,
            "add_after_finalize": [after_exc, after_msg],
            "material_after_finalize": [mat_exc, mat_msg],
            "splines_after": len(obj.data.splines),
            "materials_after": len(obj.data.materials)})

    # C: the operator route takes a value at the property's minimum.
    mesh = bpy.data.meshes.new("PinMesh")
    mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
    pin_obj = bpy.data.objects.new("PinMesh", mesh)
    scene.collection.objects.link(pin_obj)
    pin_obj.vertex_groups.new(name="hem").add([0, 1], 1.0, "REPLACE")
    pin_group = solver.create_group("Pinned", "SHELL")
    pin_group.add("PinMesh")
    pin = pin_group.create_pin("PinMesh", "hem")
    item = groups.get_group_by_uuid(scene, pin_group.uuid).pin_vertex_groups[0]
    op_exc, op_msg = attempt(lambda: solver.add_pin_operation(
        group_uuid=pin_group.uuid, vertex_group_identifier="PinMesh::hem",
        op_type="SCALE", scale_factor=0.01))
    stored = [float(o.scale_factor) for o in item.operations]
    record("C_operator_route_takes_a_value_at_its_minimum",
           op_exc is None and len(stored) == 1 and abs(stored[0] - 0.01) < 1e-7,
           {"exception": op_exc, "message": op_msg, "stored": stored})

    # D: arguments read as the tool reads them.
    import numpy as np
    ops = item.operations
    before = len(ops)
    nan_exc, nan_msg = attempt(lambda: pin.move_by(delta=(float("nan"), 0, 0)))
    big_exc, big_msg = attempt(lambda: pin.spin(angular_velocity=1e300))
    after_refusals = len(ops)
    smooth_exc, smooth_msg = attempt(lambda: pin.spin(transition="smooth"))
    spin_transition = "SMOOTH" if [o.transition for o in ops].count("SMOOTH") == 1 else None
    np_exc, np_msg = attempt(lambda: pin.move_by(
        delta=np.array([1, 0, 0], dtype=np.float32), frame_end=np.int64(30)))
    color_before = tuple(groups.get_group_by_uuid(scene, pin_group.uuid).color)
    color_exc, _ = attempt(lambda: pin_group.set_overlay_color(float("nan"), 0, 0))
    color_after = tuple(groups.get_group_by_uuid(scene, pin_group.uuid).color)
    scan_exc, _ = attempt(lambda: solver.scan_meshes("PinMesh", merge_threshold=float("nan")))
    record("D_api_reads_arguments_as_the_tool_does",
           nan_exc == "ValueError" and big_exc == "ValueError"
           and after_refusals == before
           and smooth_exc is None and spin_transition == "SMOOTH"
           and np_exc is None and len(ops) == before + 2
           and color_exc == "ValueError" and color_after == color_before
           and scan_exc == "ValueError",
           {"nan": [nan_exc, nan_msg], "huge": [big_exc, big_msg],
            "ops": [before, after_refusals, len(ops)], "transitions": [o.transition for o in ops],
            "smooth": [smooth_exc, smooth_msg, spin_transition],
            "numpy": [np_exc, np_msg], "color": [color_exc, color_before, color_after],
            "scan": scan_exc})

    # E: non-finite numbers through the proxies.
    nan, inf = float("nan"), float("inf")
    state = scene.zozo_contact_solver.state
    shell_group = groups.get_group_by_uuid(scene, pin_group.uuid)
    wall = solver.add_wall(position=(0, 0, 0), normal=(0, 0, 1))
    ball = solver.add_sphere(position=(0, 0, 0), radius=1.0)
    n_colliders = len(state.invisible_colliders)
    kf_walls = len(state.invisible_colliders[n_colliders - 2].keyframes)
    step_before, friction_before = state.step_size, shell_group.friction
    gravity_before = tuple(state.gravity_3d)
    curves_before = len(bpy.data.curves)
    attempts = {
        "step_size": attempt(lambda: setattr(solver.param, "step_size", nan)),
        "gravity": attempt(lambda: setattr(solver.param, "gravity", (nan, 0, 0))),
        "group_friction": attempt(lambda: setattr(pin_group.param, "friction", inf)),
        "collider_friction": attempt(lambda: setattr(wall.param, "friction", nan)),
        "wall_move_to": attempt(lambda: wall.time(5).move_to((nan, 0, 0))),
        "sphere_radius": attempt(lambda: ball.time(5).radius(nan)),
        "pin_pull": attempt(lambda: pin.pull(strength=nan)),
        "bevel_depth": attempt(lambda: solver.create_curve("Tube", bevel_depth=inf)),
    }
    refused = {k: v[0] for k, v in attempts.items()}
    record("E_proxies_refuse_non_finite_numbers",
           all(v == "ValueError" for v in refused.values())
           and state.step_size == step_before
           and tuple(state.gravity_3d) == gravity_before
           and shell_group.friction == friction_before
           and len(state.invisible_colliders[n_colliders - 2].keyframes) == kf_walls
           and len(bpy.data.curves) == curves_before,
           {"refused": refused, "messages": {k: v[1][:80] for k, v in attempts.items()}})

    # F: scene settings read as set_scene_parameters reads them.
    state.friction_mode = "MIN"
    mode_exc, mode_msg = attempt(lambda: setattr(solver.param, "friction_mode", " max "))
    mode_after = state.friction_mode
    count_exc, count_msg = attempt(lambda: setattr(solver.param, "frame_count", 120.0))
    count_after = state.frame_count
    name_before = state.project_name
    name_exc, name_msg = attempt(lambda: setattr(solver.param, "project_name", "a\nb"))
    name_after = state.project_name
    record("F_scene_param_reads_values_as_set_scene_parameters_does",
           mode_exc is None and mode_after == "MAX"
           and count_exc is None and count_after == 120
           and name_exc is not None and name_after == name_before,
           {"enum": [mode_exc, mode_msg, mode_after],
            "whole_float": [count_exc, count_msg, count_after],
            "project_name": [name_exc, name_msg, name_before, name_after]})

    # G: a purged builder curve.
    gone = solver.create_curve("Gone")
    gone.add_spline([(0, 0, 0), (1, 0, 0)])
    bpy.data.curves.remove(gone._curve)
    gone_add, gone_msg = attempt(lambda: gone.add_spline([(0, 0, 0), (0, 1, 0)]))
    gone_fin, _ = attempt(lambda: gone.finalize())
    record("G_curve_builder_whose_curve_is_gone_says_so",
           gone_add == "RuntimeError" and gone_fin == "RuntimeError"
           and "Gone" not in bpy.data.objects,
           {"add": [gone_add, gone_msg], "finalize": gone_fin})

    # H: only registered tools fall through.
    probes = {n: hasattr(solver, n) for n in
              ("no_such_tool", "_repr_html_", "__array__", "transfer_data", "set", "add_pin_operation")}
    missing_exc, _ = attempt(lambda: solver.crate_group(name="x"))
    record("H_solver_names_only_tools",
           probes == {"no_such_tool": False, "_repr_html_": False, "__array__": False,
                      "transfer_data": True, "set": True, "add_pin_operation": True}
           and missing_exc == "AttributeError",
           {"hasattr": probes, "misspelled": missing_exc})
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
