# File: scenarios/bl_mcp_capture_refusal_names_job.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The capture tools say which job is in their way.
#
# While a bake runs, capture_static_deformation and capture_pin_deformation
# fell through to the operator's poll and answered with bpy.ops' own text,
# "Operator bpy.ops.object.capture_static_deformation.poll() A bake is in
# progress...", which names an API function and trails the reason. The other
# job-gated tools (recapture_all_deformations, the clear tools, bake) gave
# the reason alone. A STATIC mesh with a Wave modifier and a pinned plane
# with one, in their groups, the bake held running as the panel sees it
# (the job's "active" flag).
#
#   A. static_capture_names_the_bake -- capture_static_deformation is
#      refused with "A bake is in progress", and the text has no "bpy.ops" or
#      "poll()".
#   B. pin_capture_names_the_bake -- the same for capture_pin_deformation.
#   C. recapture_all_names_the_bake -- the reference: recapture_all_deformations
#      gives the same reason, so all three agree.
#   D. capture_starts_when_idle -- with no job, capture_static_deformation
#      starts.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_DRIVER_BODY = r"""
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})


def check(name, ok, details):
    result["checks"][name] = {"ok": bool(ok), "details": details}


try:
    dh = DriverHelpers(pkg, result)
    decorators = __import__(pkg + ".mcp.decorators", fromlist=["get_handler_registry"])
    registry = decorators.get_handler_registry()
    bake = __import__(pkg + ".ui.dynamics.bake_ops", fromlist=["_bake_job"])
    static_capture = __import__(pkg + ".ui.dynamics.static_deform_ops", fromlist=["x"])

    plane = dh.reset_scene_to_pinned_plane(name="PinSheet")
    plane.modifiers.new("Wave", "WAVE")
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0.0, 0.0, -1.0))
    floor = bpy.context.active_object
    floor.name = "Deformer"
    floor.modifiers.new("Wave", "WAVE")
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add(plane.name)
    cloth.create_pin(plane.name, "AllPin")
    static = dh.api.solver.create_group("Floor", "STATIC")
    static.add(floor.name)
    groups = registry["get_active_groups"]["func"]({})["groups"]
    uuid = {g["name"]: g["uuid"] for g in groups}

    def call(name, **arguments):
        answer = registry[name]["func"](dict(arguments))
        return answer.get("status") == "error", str(answer.get("message", answer))

    bake._bake_job["active"] = True
    try:
        e1, t1 = call("capture_static_deformation", group_uuid=uuid["Floor"],
                      object_name=floor.name)
        e2, t2 = call("capture_pin_deformation", group_uuid=uuid["Cloth"],
                      vertex_group_identifier=plane.name + "::AllPin")
        e3, t3 = call("recapture_all_deformations")
    finally:
        bake._bake_job["active"] = False
    clean = lambda t: "bpy.ops" not in t and "poll()" not in t
    check("A_static_capture_names_the_bake",
          e1 and "A bake is in progress" in t1 and clean(t1), {"text": t1})
    check("B_pin_capture_names_the_bake",
          e2 and "A bake is in progress" in t2 and clean(t2), {"text": t2})
    check("C_recapture_all_names_the_bake",
          e3 and "A bake is in progress" in t3 and clean(t3), {"text": t3})
    e4, t4 = call("capture_static_deformation", group_uuid=uuid["Floor"],
                  object_name=floor.name)
    check("D_capture_starts_when_idle", not e4, {"text": t4})
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return dl.DRIVER_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    verdict = r.report_named_checks(result.get("checks", {}))
    if result.get("errors"):
        verdict["status"] = "fail"
        verdict.setdefault("violations", []).extend(result["errors"][:2])
    return verdict
