# File: scenarios/bl_api_numeric_arguments.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A number a script hands the Python API is read by the one reader the MCP
# tools use (``number_argument``, ``integer_argument``, ``check_vec3``), and
# a limit the tools state is stated by Python too.
#
#   A. non_finite_and_non_numbers_refused: add_sphere with a NaN, infinite,
#      boolean or text radius, a sphere or wall position holding NaN,
#      solver.set with "nan" for a float and for a vector, unpin(nan) and a
#      builder's time(nan) raise and write nothing. Each message names the
#      argument.
#   B. ordinary_numbers_accepted: radius 0.5 and "0.5", a step size 0.002 by
#      text, unpin(0) and a frame 5 are taken and read back.
#   C. any_three_sequence_is_a_position: a mathutils.Vector is taken by
#      add_wall and add_sphere, as move_to takes it; a text, a mapping and a
#      pair are refused.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, traceback
import mathutils
result.setdefault("errors", [])
result.setdefault("checks", {})
NAN, INF = float("nan"), float("inf")


def record(name, ok, details=None):
    result["checks"][name] = {"ok": bool(ok), "details": details or {}}


def attempt(call):
    try:
        call()
    except Exception as exc:
        return type(exc).__name__ + ": " + str(exc)[:240]
    return None


try:
    groups = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])
    solver = __import__(pkg + ".ops.api", fromlist=["solver"]).solver
    scene = bpy.context.scene
    state = groups.get_addon_data(scene).state
    for leftover in list(bpy.data.objects):
        bpy.data.objects.remove(leftover)
    solver.clear()

    def colliders():
        return len(state.invisible_colliders)

    # A: refused, and nothing written.
    sphere = solver.add_sphere((0, 0, 0), 1.0)
    pin_mesh = bpy.data.meshes.new("m")
    pin_mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
    pin_obj = bpy.data.objects.new("PinObj", pin_mesh)
    scene.collection.objects.link(pin_obj)
    pin_obj.vertex_groups.new(name="v").add([0, 1], 1.0, "REPLACE")
    cloth = solver.create_group("Cloth", "SHELL")
    cloth.add("PinObj")
    pin = cloth.create_pin("PinObj", "v")
    step_before = state.step_size
    pin_item = None
    for item in groups.get_group_by_uuid(scene, cloth.uuid).pin_vertex_groups:
        pin_item = item
    duration_before = pin_item.pin_duration
    n = colliders()
    cases = {
        "radius_nan": (lambda: solver.add_sphere((0, 0, 0), NAN), "radius"),
        "radius_inf": (lambda: solver.add_sphere((0, 0, 0), INF), "radius"),
        "radius_bool": (lambda: solver.add_sphere((0, 0, 0), True), "radius"),
        "radius_text": (lambda: solver.add_sphere((0, 0, 0), "x"), "radius"),
        "sphere_position_nan": (lambda: solver.add_sphere((NAN, 0, 0), 1.0), "position"),
        "wall_normal_inf": (lambda: solver.add_wall((0, 0, 0), (0, INF, 1)), "normal"),
        "set_float_nan": (lambda: solver.set(key="step_size", value="nan"), "step_size"),
        "set_vector_inf": (lambda: solver.set(key="gravity_3d", value="(1e999, 0, 0)"), "gravity_3d"),
        "unpin_nan": (lambda: pin.unpin(NAN), "frame"),
        "unpin_fraction": (lambda: pin.unpin(1.5), "frame"),
        "sphere_time_nan": (lambda: sphere.time(NAN), "frame"),
        "sphere_radius_nan": (lambda: sphere.time(2).radius(NAN), "radius"),
    }
    outcome = {k: attempt(call) for k, (call, _) in cases.items()}
    named = {k: (outcome[k] is not None and cases[k][1] in outcome[k]) for k in cases}
    record("A_non_finite_and_non_numbers_refused",
           all(named.values()) and colliders() == n
           and state.step_size == step_before
           and pin_item.pin_duration == duration_before,
           {"outcome": outcome, "unnamed": [k for k, v in named.items() if not v],
            "colliders": [n, colliders()], "step": [step_before, state.step_size],
            "duration": [duration_before, pin_item.pin_duration]})

    # B: ordinary numbers, the zero case included.
    n = colliders()
    errs = [
        attempt(lambda: solver.add_sphere((0, 0, 0), 0.5)),
        attempt(lambda: solver.add_sphere((0, 0, 0), "0.5")),
        attempt(lambda: solver.set(key="step_size", value="0.002")),
        attempt(lambda: pin.unpin(0)),
        attempt(lambda: sphere.time(5)),
    ]
    record("B_ordinary_numbers_accepted",
           all(e is None for e in errs) and colliders() == n + 2
           and abs(state.step_size - 0.002) < 1e-9
           and pin_item.use_pin_duration and pin_item.pin_duration == 1,
           {"errors": errs, "colliders": [n, colliders()], "step": state.step_size,
            "duration": pin_item.pin_duration})

    # C: any three numbers are a position.
    n = colliders()
    errs = [
        attempt(lambda: solver.add_wall(mathutils.Vector((0, 0, 1)), mathutils.Vector((0, 0, 1)))),
        attempt(lambda: solver.add_sphere(mathutils.Vector((0, 0, 1)), 0.25)),
        attempt(lambda: solver.add_sphere([0, 0, 1], 0.25)),
    ]
    taken = colliders() - n
    bad = {
        "text": attempt(lambda: solver.add_sphere("abc", 1.0)),
        "mapping": attempt(lambda: solver.add_sphere({"x": 0, "y": 0, "z": 0}, 1.0)),
        "pair": attempt(lambda: solver.add_sphere((0, 0), 1.0)),
        "vector2": attempt(lambda: solver.add_wall(mathutils.Vector((0, 0)), (0, 0, 1))),
    }
    record("C_any_three_sequence_is_a_position",
           all(e is None for e in errs) and taken == 3
           and all(v is not None and "position" in v for v in bad.values())
           and colliders() == n + 3,
           {"errors": errs, "taken": taken, "refused": bad})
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
