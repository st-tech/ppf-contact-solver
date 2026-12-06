# File: scenarios/bl_overlay_follows_scene_switch.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The viewport overlay draws the pins of the scene the window shows.
#
# Background: the overlay rebuilds its pin, rod and snap batches (and the
# view-scaled arrows and gizmos) when its cache key changes. The key was the
# scene's overlay version, the object-update count and the frame, and every
# scene counts its own overlay version, so two scenes that reached the same
# version on the same frame shared a key: after switching the window to the
# other scene, the dots of the scene shown before stayed on screen.
#
#   A. pin_dots_follow_scene_switch: two scenes, each with one pinned plane
#      at a different place and the same overlay version; draw each in turn
#      and find exactly the shown scene's pin dot.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)

# NOT ON WINDOWS, WHICH RUNS THE RIG HEADLESS: `redraw_timer` has no window
# to draw there, so the overlay would never be built.
PLATFORMS = ("linux", "darwin")


_DRIVER_TEMPLATE = r"""
import bpy, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    api_mod = __import__(pkg + ".ops.api", fromlist=["solver"])
    groups_mod = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])
    overlay_mod = __import__(pkg + ".ui.dynamics.overlay",
                             fromlist=["_overlay_cache"])

    if bpy.context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    window = bpy.context.window_manager.windows[0]
    scene_a = window.scene

    def make_pinned(name, x):
        bpy.ops.mesh.primitive_plane_add(size=2.0, location=(x, 0.0, 0.0))
        plane = bpy.context.active_object
        plane.name = name
        plane.vertex_groups.new(name="OnePin").add([0], 1.0, "REPLACE")
        cloth = api_mod.solver.create_group("Cloth", "SHELL")
        cloth.add(plane.name)
        cloth.create_pin(plane.name, "OnePin")
        return plane

    def drawn_dots():
        bpy.context.view_layer.update()
        for w in bpy.context.window_manager.windows:
            for area in w.screen.areas:
                area.tag_redraw()
        bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=2)
        return [tuple(p[0]) for p in overlay_mod._overlay_cache["pin_data"]]

    def has_dot(cos, at):
        return any(all(abs(c[k] - at[k]) < 1e-4 for k in range(3)) for c in cos)

    plane_a = make_pinned("PlaneA", 0.0)
    co_a = tuple(plane_a.matrix_world @ plane_a.data.vertices[0].co)
    scene_b = bpy.data.scenes.new("SceneB")
    window.scene = scene_b
    with bpy.context.temp_override(window=window, screen=window.screen, scene=scene_b):
        plane_b = make_pinned("PlaneB", 5.0)
    co_b = tuple(plane_b.matrix_world @ plane_b.data.vertices[0].co)
    dots_b1 = drawn_dots()
    window.scene = scene_a
    dots_a = drawn_dots()
    window.scene = scene_b
    dots_b2 = drawn_dots()
    va = groups_mod.get_addon_data(scene_a).state.overlay_version
    vb = groups_mod.get_addon_data(scene_b).state.overlay_version
    result["checks"]["A_pin_dots_follow_scene_switch"] = {
        "ok": has_dot(dots_b1, co_b) and has_dot(dots_a, co_a)
        and not has_dot(dots_a, co_b) and has_dot(dots_b2, co_b)
        and not has_dot(dots_b2, co_a),
        "details": {"co_a": co_a, "co_b": co_b, "dots_b1": dots_b1,
                    "dots_a": dots_a, "dots_b2": dots_b2,
                    "version_a": va, "version_b": vb,
                    "frames": [scene_a.frame_current, scene_b.frame_current]},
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
