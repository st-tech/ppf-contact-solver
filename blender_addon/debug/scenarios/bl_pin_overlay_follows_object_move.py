# File: scenarios/bl_pin_overlay_follows_object_move.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The pin overlay follows a pinned object that is moved in Object Mode.
#
# Background: the viewport overlay rebuilds its pin dots when its cache key
# changes, and moving an object touches no add-on state. The dots used to
# follow a move only by accident: the UUID handler compared each update's
# evaluated object with the original that owns the UUID, took every moved
# object for a copy of itself, and rebuilt every overlay on every move. With
# that comparison fixed, the key carries a count of object updates instead.
#
#   A. pin_dot_follows_object_move: draw the real viewport, move the pinned
#      plane, draw again, and find the pin dot at the vertex's new world
#      position and none at the old one.
#   B. plain_move_is_not_a_duplicate: the move leaves the overlay version and
#      the plane's UUID alone.
#   C. real_duplicate_loses_its_uuid: a linked copy of the plane loses the
#      copied UUID on the next update and the plane keeps its own.
#   D. pin_dot_follows_move_after_open: after File > Open of a saved copy of
#      the scene, moving the plane still moves its pin dot. Blender drops
#      every handler that is not persistent when a file is opened, and the
#      one counting object updates was not, so from then on no move rebuilt
#      the dots.
#   E. undo_handler_survives_open: the undo/redo handler that re-applies the
#      group tints is still registered after that File > Open.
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
import bpy, os, tempfile, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    api_mod = __import__(pkg + ".ops.api", fromlist=["solver"])
    groups_mod = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])
    UUID_KEY = __import__(pkg + ".core.uuid_registry",
                          fromlist=["_OBJ_UUID_KEY"])._OBJ_UUID_KEY
    overlay_mod = __import__(pkg + ".ui.dynamics.overlay",
                             fromlist=["_overlay_cache"])

    if bpy.context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 0.0, 0.0))
    plane = bpy.context.active_object
    plane.name = "MovePlane"
    plane.vertex_groups.new(name="OnePin").add([0], 1.0, "REPLACE")
    cloth = api_mod.solver.create_group("Cloth", "SHELL")
    cloth.add(plane.name)
    cloth.create_pin(plane.name, "OnePin")

    if not any(area.type == "VIEW_3D"
               for window in bpy.context.window_manager.windows
               for area in window.screen.areas):
        raise RuntimeError("no 3D Viewport to draw the overlay in")

    def drawn_dots():
        bpy.context.view_layer.update()
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                area.tag_redraw()
        bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=2)
        return [tuple(p[0]) for p in overlay_mod._overlay_cache["pin_data"]]

    def has_dot(cos, at):
        return any(all(abs(c[k] - at[k]) < 1e-4 for k in range(3)) for c in cos)

    before_co = tuple(plane.matrix_world @ plane.data.vertices[0].co)
    dots_before = drawn_dots()
    state = groups_mod.get_addon_data(bpy.context.scene).state
    uuid_before = plane.get(UUID_KEY)
    version_before = state.overlay_version
    plane.location.x += 3.0
    bpy.context.view_layer.update()
    after_co = tuple(plane.matrix_world @ plane.data.vertices[0].co)
    dots_after = drawn_dots()
    result["checks"]["A_pin_dot_follows_object_move"] = {
        "ok": has_dot(dots_before, before_co)
        and has_dot(dots_after, after_co)
        and not has_dot(dots_after, before_co),
        "details": {"before_co": before_co, "after_co": after_co,
                    "dots_before": dots_before, "dots_after": dots_after},
    }
    result["checks"]["B_plain_move_is_not_a_duplicate"] = {
        "ok": bool(uuid_before) and plane.get(UUID_KEY) == uuid_before
        and state.overlay_version == version_before,
        "details": {"uuid_before": uuid_before, "uuid_after": plane.get(UUID_KEY),
                    "version_before": version_before,
                    "version_after": state.overlay_version},
    }

    copy = plane.copy()
    bpy.context.collection.objects.link(copy)
    copy.location.y += 3.0
    bpy.context.view_layer.update()
    result["checks"]["C_real_duplicate_loses_its_uuid"] = {
        "ok": plane.get(UUID_KEY) == uuid_before and copy.get(UUID_KEY) != uuid_before,
        "details": {"plane": plane.get(UUID_KEY), "copy": copy.get(UUID_KEY)},
    }

    bpy.data.objects.remove(copy)
    path = os.path.join(tempfile.mkdtemp(), "moved.blend")
    bpy.ops.wm.save_as_mainfile(filepath=path)
    bpy.ops.wm.open_mainfile(filepath=path)
    # The driver's context lost its window with the file it came from.
    window = bpy.context.window_manager.windows[0]
    with bpy.context.temp_override(window=window, screen=window.screen):
        plane = bpy.data.objects["MovePlane"]
        opened_co = tuple(plane.matrix_world @ plane.data.vertices[0].co)
        dots_opened = drawn_dots()
        plane.location.z += 2.0
        bpy.context.view_layer.update()
        moved_co = tuple(plane.matrix_world @ plane.data.vertices[0].co)
        dots_moved = drawn_dots()
    result["checks"]["D_pin_dot_follows_move_after_open"] = {
        "ok": has_dot(dots_opened, opened_co)
        and has_dot(dots_moved, moved_co)
        and not has_dot(dots_moved, opened_co),
        "details": {"opened_co": opened_co, "moved_co": moved_co,
                    "dots_opened": dots_opened, "dots_moved": dots_moved},
    }
    undo_names = [getattr(h, "__name__", "") for h in bpy.app.handlers.undo_post]
    redo_names = [getattr(h, "__name__", "") for h in bpy.app.handlers.redo_post]
    result["checks"]["E_undo_handler_survives_open"] = {
        "ok": "_on_undo_redo" in undo_names and "_on_undo_redo" in redo_names,
        "details": {"undo_post": undo_names, "redo_post": redo_names},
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
