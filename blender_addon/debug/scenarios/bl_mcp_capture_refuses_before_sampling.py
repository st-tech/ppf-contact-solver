# File: scenarios/bl_mcp_capture_refuses_before_sampling.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A capture the add-on refuses for a running job steps nothing.
#
# capture_static_deformation asked whether the mesh deforms (which steps the
# timeline to the first and last frame and reads the depsgraph) before it
# asked whether a job was in the way. While a bake, a capture or an encode
# held the scene, a refused call still moved the frame under that job. The
# Capture Deformation button's poll reads the job first.
#
#   A. refused_capture_steps_no_frame: with a bake held running and a STATIC
#      mesh a keyframed parent moves, the tool answers "A bake is in progress"
#      and no frame change happened.
#   B. idle_capture_still_samples_and_starts: with no job the same call starts
#      (the sampler is what accepts a parent-moved mesh), and the frame it
#      stepped is restored.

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
    scene = bpy.context.scene

    dh.reset_scene_to_pinned_plane(name="Unused")
    parent = bpy.data.objects.new("Mover", None)
    scene.collection.objects.link(parent)
    parent.location = (0.0, 0.0, 0.0)
    parent.keyframe_insert("location", frame=1)
    parent.location = (2.0, 0.0, 0.0)
    parent.keyframe_insert("location", frame=10)
    scene.frame_start = 1
    scene.frame_end = 10
    bpy.ops.mesh.primitive_cube_add(size=0.5, location=(0.0, 0.0, -2.0))
    wall = bpy.context.active_object
    wall.name = "Wall"
    wall.parent = parent
    static = dh.api.solver.create_group("Floor", "STATIC")
    static.add(wall.name)
    groups = registry["get_active_groups"]["func"]({})["groups"]
    uuid = {g["name"]: g["uuid"] for g in groups}

    stepped = []

    def on_frame(_scene, *_rest):
        stepped.append(scene.frame_current)

    def call():
        answer = registry["capture_static_deformation"]["func"](
            {"group_uuid": uuid["Floor"], "object_name": wall.name})
        return answer.get("status") == "error", str(answer.get("message", answer))

    scene.frame_set(4)
    bpy.app.handlers.frame_change_pre.append(on_frame)
    try:
        bake._bake_job["active"] = True
        try:
            refused, text = call()
        finally:
            bake._bake_job["active"] = False
        seen = list(stepped)
        check("A_refused_capture_steps_no_frame",
              refused and "A bake is in progress" in text and not seen
              and scene.frame_current == 4,
              {"text": text, "frames_stepped": seen,
               "frame": scene.frame_current})
        del stepped[:]
        refused, text = call()
        check("B_idle_capture_still_samples_and_starts",
              not refused and bool(stepped) and scene.frame_current == 4,
              {"text": text, "frames_stepped": list(stepped),
               "frame": scene.frame_current})
    finally:
        bpy.app.handlers.frame_change_pre.remove(on_frame)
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
