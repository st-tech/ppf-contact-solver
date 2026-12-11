# File: scenarios/bl_mcp_optional_and_float_arguments.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# An MCP argument typed ``float``, or written ``T | None``, is read the same
# way as every other argument of its type, or the call is refused and changes
# nothing.
#
# Background: the argument check let a JSON boolean through a float
# parameter as 1.0, and it recognised ``Optional[T]`` but not the ``T | None``
# spelling, so such an argument reached the handler exactly as sent. A call
# to add_velocity_keyframe with enable_angular "false" switched the angular
# velocity ON, where set_velocity_keyframe, typed ``Optional[bool]``, read
# the same text as off.
#
#   A. float_bool_refused: set_scene_parameters with wind_strength true and
#      add_invisible_sphere with radius true are refused and change nothing,
#      and wind_strength 2 (an integer) still sets 2.0.
#   B. union_none_bool_text: add_velocity_keyframe with enable_angular
#      "false" stores the keyframe with its angular velocity off.
#   C. union_none_converted: a handler signature with ``int | None``,
#      ``float | None`` and ``bool | None`` gets "10", "2.5" and "false" as
#      10, 2.5 and False, and refuses 10.5 and true where they are wrong.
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
    groups_mod = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])
    dec = __import__(pkg + ".mcp.decorators", fromlist=["get_handler_registry"])
    registry = dec.get_handler_registry()
    state = groups_mod.get_addon_data(bpy.context.scene).state

    def call(tool, **args):
        return registry[tool]["func"](args)

    # A wind with strength needs a direction: set_scene_parameters refuses a
    # nonzero strength along a zero-length one, whatever its type.
    state.wind_direction = (1.0, 0.0, 0.0)
    state.wind_strength = 1.5
    colliders_before = len(state.invisible_colliders)
    calls = {
        "strength_bool": call("set_scene_parameters", wind_strength=True),
        "after_strength_bool": round(float(state.wind_strength), 6),
        "radius_bool": call(
            "add_invisible_sphere", position=[0.0, 0.0, 0.0], radius=True
        ),
        "colliders_added": len(state.invisible_colliders) - colliders_before,
        "strength_int": call("set_scene_parameters", wind_strength=2),
        "after_strength_int": round(float(state.wind_strength), 6),
    }
    result["checks"]["A_float_bool_refused"] = {
        "ok": calls["strength_bool"].get("status") == "error"
        and calls["after_strength_bool"] == 1.5
        and calls["radius_bool"].get("status") == "error"
        and calls["colliders_added"] == 0
        and calls["strength_int"].get("status") == "success"
        and calls["after_strength_int"] == 2.0,
        "details": calls,
    }

    bpy.ops.mesh.primitive_plane_add()
    plane = bpy.context.active_object
    created = call("create_group", name="VelGroup", type="SHELL")
    group_uuid = created.get("group_uuid") or created.get("uuid")
    added = call("add_objects_to_group", group_uuid=group_uuid,
                 object_names=[plane.name])
    keyed = call(
        "add_velocity_keyframe", group_uuid=group_uuid,
        object_name=plane.name, frame=5, direction=[1.0, 0.0, 0.0],
        speed=1.0, enable_angular="false",
    )
    group = next(g for g in groups_mod.iterate_active_object_groups(
        bpy.context.scene) if g.uuid == group_uuid)
    assigned = next(a for a in group.assigned_objects if a.name == plane.name)
    stored = [bool(kf.enable_angular) for kf in assigned.velocity_keyframes]
    result["checks"]["B_union_none_bool_text"] = {
        "ok": keyed.get("status") == "success" and stored == [False],
        "details": {"created": created, "added": added, "keyed": keyed,
                    "enable_angular": stored},
    }

    def probe(x: int | None = None, y: float | None = None,
              z: bool | None = None):
        return None

    def convert(**args):
        try:
            return dec.validate_and_convert_args(probe, args)
        except dec.ValidationError as exc:
            return "refused: " + str(exc)

    conv = {
        "text": convert(x="10", y="2.5", z="false"),
        "int_fraction": convert(x=10.5),
        "float_bool": convert(y=True),
    }
    result["checks"]["C_union_none_converted"] = {
        "ok": conv["text"] == {"x": 10, "y": 2.5, "z": False}
        and isinstance(conv["int_fraction"], str)
        and conv["int_fraction"].startswith("refused")
        and isinstance(conv["float_bool"], str)
        and conv["float_bool"].startswith("refused"),
        "details": {k: repr(v) for k, v in conv.items()},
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
