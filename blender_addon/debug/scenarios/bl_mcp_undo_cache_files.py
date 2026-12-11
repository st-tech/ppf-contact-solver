# File: scenarios/bl_mcp_undo_cache_files.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# An undo or a redo never leaves a record that names a cache file the add-on
# deleted or moved.
#
# Background: a cache is a file outside the .blend. Removing an object from
# its group, Clear All Deformations and a pin rename delete or rename files,
# and an undo brought back the Mesh Cache modifier (playing a file that was
# gone), the pin's captured flag (encoding a capture that was gone) or the
# old pin name (while the file carried the new one).
#
#   A. undo_remove_last_holder: after the removal of the last holder is
#      undone and redone, no modifier names a missing file.
#   B. undo_remove_shared: the removal that left the cache to another scene's
#      group is undone with the cache still whole; the last holder's is not.
#   C. undo_clear_deformations: a pin whose capture Clear All Deformations
#      deleted is not flagged captured after the undo; one whose capture
#      another scene still held is.
#   D. undo_pin_rename: the undo of a pin rename finds the capture under the
#      old name, and the redo under the new one.
#   E. foreign_missing_file_is_left: a modifier whose file the add-on never
#      deleted is not touched by an undo.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

BACKENDS = ("real",)

NEEDS_BLENDER = True

PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

_rid = [1100]


def call(name, args=None):
    _rid[0] += 1
    payload, _raw = mcp_tool(pkg, url, name, args or {}, request_id=_rid[0])
    return payload


try:
    import os
    import numpy as np
    pc2 = __import__(pkg + ".core.pc2", fromlist=["x"])
    groups_mod = __import__(pkg + ".models.groups", fromlist=["x"])
    window = bpy.context.window_manager.windows[0]

    def undo():
        with bpy.context.temp_override(window=window):
            if bpy.ops.ed.undo.poll():
                bpy.ops.ed.undo()

    def redo():
        with bpy.context.temp_override(window=window):
            if bpy.ops.ed.redo.poll():
                bpy.ops.ed.redo()

    def push(message):
        with bpy.context.temp_override(window=window):
            bpy.ops.ed.undo_push(message=message)

    def show(name):
        window.scene = bpy.data.scenes[name]
        bpy.context.view_layer.update()

    def sheet(name, scenes):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [],
                         [(0, 1, 2, 3)])
        obj = bpy.data.objects.new(name, mesh)
        for scene in scenes:
            bpy.data.scenes[scene].collection.objects.link(obj)
        return obj

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    s1 = bpy.context.scene
    s2 = bpy.data.scenes.new("second")
    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port

    frames = np.zeros((2, 4, 3), dtype=np.float32)

    def make_cache(name):
        obj = bpy.data.objects[name]
        path = pc2.get_pc2_path(pc2.object_pc2_key(obj))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        pc2.write_pc2(path, [frames[0]] * 2)
        pc2.setup_mesh_cache_modifier(obj, path, frame_start=1.0)

    def cache(name):
        # (modifier present, the file it names exists); a file without a
        # modifier is not a dangling record.
        obj = bpy.data.objects[name]
        mod = obj.modifiers.get(pc2.MODIFIER_NAME)
        if mod is None:
            return (False, None)
        return (True, os.path.exists(bpy.path.abspath(mod.filepath)))

    def dangling(name):
        return cache(name) == (True, False)

    def members(scene_name):
        scene = bpy.data.scenes[scene_name]
        return sorted(a.name for g in groups_mod.iterate_active_object_groups(scene)
                      for a in g.assigned_objects)

    def flagged(scene_name):
        scene = bpy.data.scenes[scene_name]
        return [(bool(p.has_captured_anim),
                 os.path.exists(pc2.get_pc2_path(
                     "%s__%s%s" % (p.object_uuid, "hold", pc2.PIN_DEFORM_SUFFIX))))
                for g in groups_mod.iterate_active_object_groups(scene)
                for p in g.pin_vertex_groups]

    # ----- A ----------------------------------------------------------
    solo = sheet("Solo", ["Scene"])
    push("setup")
    call("clear_solver")
    g = call("create_group", {"type": "SHELL"})["group_uuid"]
    call("add_objects_to_group", {"group_uuid": g, "object_names": ["Solo"]})
    make_cache("Solo")
    push("cache")
    call("remove_object_from_group", {"group_uuid": g, "object_name": "Solo"})
    removed = cache("Solo")
    undo()
    after_undo = (cache("Solo"), members("Scene"))
    redo()
    after_redo = (cache("Solo"), members("Scene"))
    undo()
    after_undo2 = cache("Solo")
    mcp_check(result, "A_undo_remove_last_holder",
              removed == (False, None) and not dangling("Solo")
              and after_undo[1] == ["Solo"] and not dangling("Solo")
              and after_redo == ((False, None), [])
              and after_undo2 in ((False, None), (True, True)),
              {"removed": removed, "undo": after_undo, "redo": after_redo,
               "undo_again": after_undo2})

    # ----- B ----------------------------------------------------------
    both = sheet("Both", ["Scene", "second"])
    show("Scene")
    call("clear_solver")
    g1 = call("create_group", {"type": "SHELL"})["group_uuid"]
    call("add_objects_to_group", {"group_uuid": g1, "object_names": ["Both"]})
    show("second")
    call("clear_solver")
    g2 = call("create_group", {"type": "SHELL"})["group_uuid"]
    call("add_objects_to_group", {"group_uuid": g2, "object_names": ["Both"]})
    make_cache("Both")
    push("cache both")
    show("Scene")
    call("remove_object_from_group", {"group_uuid": g1, "object_name": "Both"})
    kept = cache("Both")
    undo()
    kept_undone = cache("Both")
    redo()
    show("second")
    call("remove_object_from_group", {"group_uuid": g2, "object_name": "Both"})
    last = cache("Both")
    undo()
    last_undone = cache("Both")
    mcp_check(result, "B_undo_remove_shared",
              kept == (True, True) and kept_undone == (True, True)
              and last == (False, None) and not dangling("Both"),
              {"kept": kept, "kept_undone": kept_undone, "last": last,
               "last_undone": last_undone})

    # ----- C and D ----------------------------------------------------
    cloth = sheet("Cloth", ["Scene", "second"])
    cloth.vertex_groups.new(name="hold").add([0], 1.0, "ADD")
    show("Scene")
    call("clear_solver")
    h1 = call("create_group", {"type": "SHELL"})["group_uuid"]
    call("add_objects_to_group", {"group_uuid": h1, "object_names": ["Cloth"]})
    call("add_pin_vertex_group",
         {"group_uuid": h1, "vertex_group_identifier": "Cloth::hold"})
    show("second")
    call("clear_solver")
    h2 = call("create_group", {"type": "SHELL"})["group_uuid"]
    call("add_objects_to_group", {"group_uuid": h2, "object_names": ["Cloth"]})
    call("add_pin_vertex_group",
         {"group_uuid": h2, "vertex_group_identifier": "Cloth::hold"})
    pc2.write_pin_anim_pc2(bpy.data.objects["Cloth"], "hold", frames[:, :1, :], pc2.written_capture_record(bpy.data.objects["Cloth"]))
    for name in ("Scene", "second"):
        for grp in groups_mod.iterate_active_object_groups(bpy.data.scenes[name]):
            if grp.pin_vertex_groups:
                for item in grp.pin_vertex_groups:
                    item.has_captured_anim = True
    push("captured")
    show("Scene")
    call("clear_all_deformations")
    first_cleared = (flagged("Scene"), flagged("second"))
    undo()
    first_undone = (flagged("Scene"), flagged("second"))
    redo()
    show("second")
    call("clear_all_deformations")
    last_cleared = (flagged("Scene"), flagged("second"))
    undo()
    last_undone = (flagged("Scene"), flagged("second"))
    broken = [pair for scene in last_undone for pair in scene
              if pair[0] and not pair[1]]
    mcp_check(result, "C_undo_clear_deformations",
              first_cleared == ([(False, True)], [(True, True)])
              and first_undone == ([(True, True)], [(True, True)])
              and last_cleared[1] == [(False, False)] and not broken,
              {"first_cleared": first_cleared, "first_undone": first_undone,
               "last_cleared": last_cleared, "last_undone": last_undone})

    # D: both scenes flagged again, then a rename and its undo and redo.
    pc2.write_pin_anim_pc2(bpy.data.objects["Cloth"], "hold", frames[:, :1, :], pc2.written_capture_record(bpy.data.objects["Cloth"]))
    for name in ("Scene", "second"):
        for grp in groups_mod.iterate_active_object_groups(bpy.data.scenes[name]):
            for item in grp.pin_vertex_groups:
                item.has_captured_anim = True
    push("captured again")
    show("Scene")
    renamed = call("rename_pin_vertex_group",
                   {"group_uuid": h1, "vertex_group_identifier": "Cloth::hold",
                    "new_name": "top"})
    uid = bpy.data.objects["Cloth"].get("_solver_uuid")

    def pin_file(vg):
        return os.path.exists(pc2.get_pc2_path(
            "%s__%s%s" % (uid, vg, pc2.PIN_DEFORM_SUFFIX)))

    def pin_names():
        return sorted(p.name for name in ("Scene", "second")
                      for grp in groups_mod.iterate_active_object_groups(
                          bpy.data.scenes[name])
                      for p in grp.pin_vertex_groups)

    done = (pin_names(), pin_file("hold"), pin_file("top"))
    undo()
    back = (pin_names(), pin_file("hold"), pin_file("top"),
            [v.name for v in bpy.data.objects["Cloth"].vertex_groups])
    redo()
    again = (pin_names(), pin_file("hold"), pin_file("top"),
             [v.name for v in bpy.data.objects["Cloth"].vertex_groups])
    mcp_check(result, "D_undo_pin_rename",
              renamed.get("status") == "success"
              and done == (["[Cloth][top]"] * 2, False, True)
              and back == (["[Cloth][hold]"] * 2, True, False, ["hold"])
              and again == (["[Cloth][top]"] * 2, False, True, ["top"]),
              {"renamed": renamed, "done": done, "undo": back, "redo": again})

    # ----- E ----------------------------------------------------------
    odd = sheet("Odd", ["second"])
    show("second")
    call("clear_solver")
    h3 = call("create_group", {"type": "SHELL"})["group_uuid"]
    call("add_objects_to_group", {"group_uuid": h3, "object_names": ["Odd"]})
    odd = bpy.data.objects["Odd"]
    gone = os.path.join(os.path.dirname(pc2.get_pc2_path("x")), "never-made.pc2")
    mod = odd.modifiers.new(pc2.MODIFIER_NAME, "MESH_CACHE")
    mod.cache_format = "PC2"
    mod.filepath = gone
    push("odd")
    bpy.data.objects["Odd"].location.x = 1.0
    push("moved")
    undo()
    mcp_check(result, "E_foreign_missing_file_is_left",
              cache("Odd") == (True, False),
              {"odd": cache("Odd")})

    mcp_mod.stop_mcp_server()

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = ml.MCP_LIB + "\nimport traceback\n" + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
