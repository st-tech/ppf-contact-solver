# File: scenarios/bl_undo_keeps_outside_records.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The record of fetched frames says what the animation caches on disk hold, so
# nothing that changes the .blend alone may make it claim more than they do.
#
# Background: the record is scene data, so undo brought back an earlier run's
# list while the caches held the new run, and Fetch All skipped those frames.
# A cache deleted by a bake or a removal left the record listing its frames.
# Undo during a bake took shape keys back and the bake still deleted the
# caches. A failed Fetch All was reported finished.
#
#   A. undo_keeps_record: the record is the same after undo and after redo.
#   B. cleared_stays_cleared: undo does not bring a cleared record back.
#   C. deleted_cache_forgets_record: once an object whose cache was deleted is
#      assigned again, the record reads empty.
#   D. undo_stops_bake: a running bake is told to abort.
#   E. other_scene_holds_frames: queued frames wait while another scene is
#      active.
#   F. unfinished_fetch_is_an_error: Fetch All reports an error unless its own
#      fetch completed.
#   G. other_project_refuses: Fetch All and Delete Remote Data are refused
#      while the panel names another project than the connection.
#
# No server, no solver.

from __future__ import annotations

from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import os, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})


def check(name, ok, details):
    result["checks"][name] = {"ok": bool(ok), "details": details}


try:
    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    facade = imp(".core.facade")
    client = imp(".core.client")
    pc2 = imp(".core.pc2")
    registry = imp(".core.uuid_registry")
    groups = imp(".models.groups")
    bake_ops = imp(".ui.dynamics.bake_ops")
    solver_ui = imp(".ui.solver")

    def state():
        # Read anew each time: undo replaces the data behind it.
        return groups.get_addon_data(bpy.context.scene).state

    def record():
        return state().convert_fetched_frames_to_list()

    state().clear_fetched_frames()
    state().add_fetched_frame(1)
    bpy.ops.ed.undo_push(message="one frame")
    state().add_fetched_frame(2)
    bpy.context.scene.frame_end = 99
    bpy.ops.ed.undo_push(message="two frames")
    bpy.ops.ed.undo()
    after_undo = record()
    bpy.ops.ed.redo()
    check("A_undo_keeps_record", after_undo == [1, 2] and record() == [1, 2],
          {"after_undo": after_undo, "after_redo": record()})

    bpy.context.scene.frame_end = 100
    bpy.ops.ed.undo_push(message="before clear")
    state().clear_fetched_frames()
    bpy.ops.ed.undo()
    check("B_cleared_stays_cleared", record() == [], {"record": record()})

    mesh = bpy.data.meshes.new("rig-rec")
    mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
    obj = bpy.data.objects.new("rig-rec", mesh)
    bpy.context.scene.collection.objects.link(obj)
    uid = registry.get_or_create_object_uuid(obj)
    group = groups.get_addon_data(bpy.context.scene).object_group_0
    group.active = True

    def assign():
        item = group.assigned_objects.add()
        item.name, item.uuid = obj.name, uid

    assign()
    path = pc2.get_pc2_path(uid)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"rig")
    state().add_fetched_frame(1)
    pc2.cleanup_mesh_cache(obj)
    group.assigned_objects.clear()
    removed = record()
    assign()
    readded = record()
    check("C_deleted_cache_forgets_record", removed == [1] and readded == [],
          {"while_removed": removed, "assigned_again": readded})
    group.assigned_objects.clear()
    group.active = False
    state().clear_fetched_frames()

    bake_ops._bake_job["active"] = True
    bake_ops._bake_job["aborted"] = False
    bpy.context.scene.frame_end = 101
    bpy.ops.ed.undo_push(message="during bake")
    bpy.ops.ed.undo()
    aborted = bake_ops._bake_job["aborted"]
    bake_ops._reset_job()
    check("D_undo_stops_bake", aborted, {"aborted": aborted})

    first = bpy.context.scene
    client.bind_apply_scene(first)
    here = client._other_scene_is_active()
    bpy.context.window.scene = bpy.data.scenes.new("rig-other")
    there = client._other_scene_is_active()
    bpy.context.window.scene = first
    check("E_other_scene_holds_frames", not here and there,
          {"in_its_scene": here, "in_another": there})

    class _Op:
        _fetch_id = 7

        def __init__(self):
            self.reports = []

        def report(self, kind, text):
            self.reports.append((sorted(kind)[0], text))

    op = _Op()
    solver_ui.SOLVER_OT_FetchData.on_complete(op, bpy.context)
    check("F_unfinished_fetch_is_an_error",
          [k for k, _ in op.reports] == ["ERROR"], {"reports": op.reports})

    runner = facade.runner
    saved = runner.project_name
    saved_field = state().project_name
    try:
        state().project_name = "rig-shown"
        runner.project_name = "rig-other-project"
        differ = solver_ui._panel_names_connected_project(bpy.context)
        polls = (solver_ui.SOLVER_OT_FetchData.poll(bpy.context),
                 solver_ui.SOLVER_OT_DeleteRemoteData.poll(bpy.context))
        runner.project_name = "rig-shown"
        same = solver_ui._panel_names_connected_project(bpy.context)
    finally:
        runner.project_name = saved
        state().project_name = saved_field
    check("G_other_project_refuses", not differ and same and polls == (False, False),
          {"differ": differ, "same": same, "polls": polls})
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
