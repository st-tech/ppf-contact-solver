# File: scenarios/bl_migrate_every_scene.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Opening an older .blend carries every scene of it forward, not only the one
# the window shows.
#
# A file keeps one add-on state per scene. The load handler migrated only
# bpy.context.scene, so a second scene kept its legacy keys: the pre-rename
# frame-rate flag read its default (a changed simulation time base), the
# retired Local connection read as no connection with its directory stranded,
# the retired From Reference checkbox, the scene-parameter keyframe list and
# the identifier-less group members stayed as saved, and Transfer from that
# scene met all of it. Nothing said so.
#
#   A. second_scene_migrated_on_open -- each of the above is migrated in the
#      scene that is not shown, as it is in the shown one.
#   B. shown_scene_still_migrated -- the shown scene is migrated as before.
#   D. appended_scene_migrated_by_the_timer -- a scene appended from an older
#      file fires no load_post; the add-on's timer migrates it.
#   C. failed_migration_is_told -- a migration that raises for one scene is
#      written to the console naming the scene and raised once the other
#      scenes are done, rather than dropped.
#   E. unreadable_stitch_is_a_failure -- an identifier migration that cannot
#      read a pair's stored stitch is collected as a failure (raised at the
#      end of the load handler), not returned as a summary line and forgotten.
#   G. a_carried_scene_is_migrated_once -- the timer migrates a scene it has
#      not carried forward yet, once, and no scene it has.
#   F. undone_migration_is_redone -- undo to a step taken before the timer
#      migrated an appended scene brings its legacy keys back under the same
#      session_uid; the timer migrates it again.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_BODY = r"""
import os
import sys
import tempfile
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    groups = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])
    utils = __import__(pkg + ".core.utils", fromlist=["get_id_fcurves"])
    renames = __import__(pkg + ".core.compat.scene_renames", fromlist=["x"])
    console_mod = __import__(pkg + ".models.console", fromlist=["console"])
    native, path_field = renames._PLATFORM_NATIVE.get(
        sys.platform, renames._DEFAULT_NATIVE)
    work = tempfile.mkdtemp()

    bpy.ops.wm.read_homefile(use_empty=True)
    second = bpy.data.scenes.new("SceneB")

    def legacy(scene, tag):
        root = groups.get_addon_data(scene)
        state = root.state
        state.use_scene_frame_start = False
        state.frame_start = 1
        state["use_frame_rate_in_output"] = 1
        root.ssh_state["server_type"] = renames._RETIRED_LOCAL_ID
        root.ssh_state[renames._RETIRED_LOCAL_PATH_KEY] = "/where/" + tag
        entry = state.dyn_params.add()
        entry.param_type = "GRAVITY"
        entry.keyframes.add().frame = 1
        later = entry.keyframes.add()
        later.frame = 6
        later.gravity_value = (0.0, 0.0, -2.0)
        obj = bpy.data.objects.new("Cloth" + tag, bpy.data.meshes.new("M" + tag))
        scene.collection.objects.link(obj)
        group = root.object_group_0
        group.active = True
        group.name = "G" + tag
        item = group.assigned_objects.add()
        item.name = obj.name
        group["bend_rest_from_reference"] = 1

    legacy(bpy.context.scene, "A")
    legacy(second, "B")
    path = os.path.join(work, "legacy.blend")
    bpy.ops.wm.save_as_mainfile(filepath=path)
    bpy.ops.wm.open_mainfile(filepath=path)

    def read(scene):
        root = groups.get_addon_data(scene)
        state = root.state
        group = root.object_group_0
        keys = sorted(
            (float(p.co[0]), round(float(p.co[1]), 4))
            for c in utils.get_id_fcurves(scene)
            if c.data_path.endswith("gravity_3d") and c.array_index == 2
            for p in c.keyframe_points)
        return {
            "legacy_flag_left": "use_frame_rate_in_output" in state.keys(),
            "use_scene_fps": state.use_scene_fps,
            "connection": root.ssh_state.server_type,
            "path": getattr(root.ssh_state, path_field),
            "list_left": len(state.dyn_params),
            "gravity_keys": keys,
            "checkbox_left": "bend_rest_from_reference" in group.keys(),
            "rest_angle": group.bend_rest_angle_source,
            "member_uuid": bool(group.assigned_objects[0].uuid),
        }

    def migrated(read_back, tag):
        return (read_back["legacy_flag_left"] is False
                and read_back["use_scene_fps"] is True
                and read_back["connection"] == native
                and read_back["path"] == "/where/" + tag
                and read_back["list_left"] == 0
                and (6.0, -2.0) in read_back["gravity_keys"]
                and read_back["checkbox_left"] is False
                and read_back["rest_angle"] == "FROM_REFERENCE"
                and read_back["member_uuid"] is True)

    shown = read(bpy.data.scenes[bpy.context.scene.name])
    other = read(bpy.data.scenes["SceneB"] if bpy.context.scene.name != "SceneB"
                 else bpy.data.scenes["Scene"])
    other_tag = "B" if bpy.context.scene.name != "SceneB" else "A"
    result["checks"]["A_second_scene_migrated_on_open"] = {
        "ok": migrated(other, other_tag), "details": other}
    result["checks"]["B_shown_scene_still_migrated"] = {
        "ok": migrated(shown, "A" if other_tag == "B" else "B"), "details": shown}

    # C: a failing migration of one scene is told and does not stop the rest.
    bpy.ops.wm.open_mainfile(filepath=path)
    said = []
    console = console_mod.console
    real_write = console.write
    console.write = lambda text, *a, **k: said.append(str(text))
    real = renames.migrate_renamed_state_props
    shown_name = bpy.context.scene.name

    def failing(scene=None):
        if scene is not None and scene.name != shown_name:
            raise RuntimeError("rig failure")
        return real(scene)

    renames.migrate_renamed_state_props = failing
    try:
        main = __import__(pkg, fromlist=["_reconcile_manifest_on_load"])
        try:
            main._reconcile_manifest_on_load()
            raised = None
        except RuntimeError as exc:
            raised = str(exc)
    finally:
        renames.migrate_renamed_state_props = real
        console.write = real_write
    told = [t for t in said if "rig failure" in t and "scene" in t]
    result["checks"]["C_failed_migration_is_told"] = {
        "ok": len(told) == 1 and "renamed settings" in told[0]
        and raised is not None and "rig failure" in raised
        and any("SceneB" in t or "Scene'" in t for t in said),
        "details": {"said": said, "raised": raised}}

    # D: a scene appended from an older file fires no load_post; the timer
    # migrates it.
    bpy.ops.wm.read_homefile(use_empty=True)
    main = __import__(pkg, fromlist=["_migrate_appended_scenes_tick"])
    main._migrate_appended_scenes_tick()
    with bpy.data.libraries.load(path, link=False) as (src, dst):
        dst.scenes = ["SceneB"]
    before = read(bpy.data.scenes["SceneB"])
    main._migrate_appended_scenes_tick()
    after = read(bpy.data.scenes["SceneB"])
    result["checks"]["D_appended_scene_migrated_by_the_timer"] = {
        "ok": before["legacy_flag_left"] and migrated(after, "B")
        and bpy.app.timers.is_registered(main._migrate_appended_scenes_tick),
        "details": {"before": before, "after": after,
                    "registered": bpy.app.timers.is_registered(
                        main._migrate_appended_scenes_tick)}}

    # E: a pair whose stored stitch cannot be read fails the identifier step.
    bpy.ops.wm.read_homefile(use_empty=True)
    main = __import__(pkg, fromlist=["_migrate_appended_scenes_tick"])
    compat = __import__(pkg + ".core.compat", fromlist=["x"])
    scene_e = bpy.context.scene
    root_e = groups.get_addon_data(scene_e)
    cloth = bpy.data.objects.new("ClothE", bpy.data.meshes.new("ME"))
    scene_e.collection.objects.link(cloth)
    pair = root_e.state.merge_pairs.add()
    pair.object_a = cloth.name
    pair.object_b = cloth.name
    pair.cross_stitch_json = "{not json"
    compat._migrated_scene_uids.clear()
    said_e = []
    real_write = console_mod.console.write
    console_mod.console.write = lambda text, *a, **k: said_e.append(str(text))
    try:
        failures_e = compat.migrate_new_scenes(console_mod.console)
    finally:
        console_mod.console.write = real_write
    result["checks"]["E_unreadable_stitch_is_a_failure"] = {
        "ok": len(failures_e) == 1 and "identifiers" in failures_e[0]
        and scene_e.name in failures_e[0],
        "details": {"failures": failures_e, "said": said_e}}

    # F: an undo step restores a scene as an earlier step held it, legacy keys
    # included, under the same session_uid. A background Blender keeps no undo
    # history, so the restore is written by hand and the handlers Blender runs
    # after it are run here.
    bpy.ops.wm.read_homefile(use_empty=True)
    main = __import__(pkg, fromlist=["_migrate_appended_scenes_tick"])
    main._migrate_appended_scenes_tick()
    with bpy.data.libraries.load(path, link=False) as (src, dst):
        dst.scenes = ["SceneB"]
    main._migrate_appended_scenes_tick()
    migrated_once = migrated(read(bpy.data.scenes["SceneB"]), "B")
    groups.get_addon_data(bpy.data.scenes["SceneB"]).state["use_frame_rate_in_output"] = 1
    for handler in list(bpy.app.handlers.undo_post):
        handler(None)
    main._migrate_appended_scenes_tick()
    again = read(bpy.data.scenes["SceneB"])
    result["checks"]["F_undone_migration_is_redone"] = {
        "ok": migrated_once and again["legacy_flag_left"] is False
        and again["use_scene_fps"] is True,
        "details": {"once": migrated_once, "again": again}}

    # G: a scene carried forward is not migrated again by the next tick (a
    # timer that migrated every scene every second would rewrite them all),
    # and one made after the last tick is migrated once.
    bpy.ops.wm.read_homefile(use_empty=True)
    main = __import__(pkg, fromlist=["_migrate_appended_scenes_tick"])
    compat = __import__(pkg + ".core.compat", fromlist=["x"])
    compat._migrated_scene_uids.clear()
    seen = []
    real_step = compat.migrate_scene
    compat.migrate_scene = lambda scene, console: (seen.append(scene.name) or [])
    try:
        first = compat.migrate_new_scenes(console_mod.console)
        again = compat.migrate_new_scenes(console_mod.console)
        bpy.data.scenes.new("SceneG")
        added = compat.migrate_new_scenes(console_mod.console)
        last = list(seen)
    finally:
        compat.migrate_scene = real_step
    names = sorted(s.name for s in bpy.data.scenes)
    result["checks"]["G_a_carried_scene_is_migrated_once"] = {
        "ok": first == [] and again == [] and added == []
        and sorted(last) == sorted(names) and last.count("SceneG") == 1
        and len(last) == len(names),
        "details": {"seen": last, "scenes": names}}
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
