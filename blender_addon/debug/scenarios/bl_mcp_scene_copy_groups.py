# File: scenarios/bl_mcp_scene_copy_groups.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A scene made from another scene's objects (Scene > Full Copy, a scene
# appended from a copy of this file) keeps its own groups on its own objects.
#
# Background: the copied objects carry the original's UUID until the next
# update strips it, and the copied groups, pins and merge pairs keep naming
# that UUID. The original is not in the new scene, so every tool and button of
# the new scene read and wrote the original's cache, captures and pins, while
# the copy sat in no group. A linked object with the same UUID as an object of
# this file could take the group's place the same way.
#
#   A. full_copy_follows_its_objects: the copy's group names the copied
#      objects (name, UUID, pin identifier), the original scene is untouched,
#      and the copy carries neither the solve cache nor the captured flag of
#      the original, which keep their files.
#      A2: merge pairs and force field targets follow the copy as well.
#   B. tools_read_the_copy: get_group and list_pins of the new scene name the
#      copied objects, and no stale cache is listed.
#   C. appended_scene_follows_its_objects: the same for a scene appended from
#      a copy of the file.
#   D. linked_twin_does_not_take_the_uuid: a linked object with a member's
#      UUID is not what the group resolves to, whatever order Blender lists
#      them in.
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

_rid = [1200]


def call(name, args=None):
    _rid[0] += 1
    payload, _raw = mcp_tool(pkg, url, name, args or {}, request_id=_rid[0])
    return payload


try:
    import os
    import shutil
    import tempfile
    import numpy as np
    pc2 = __import__(pkg + ".core.pc2", fromlist=["x"])
    registry = __import__(pkg + ".core.uuid_registry", fromlist=["x"])
    groups_mod = __import__(pkg + ".models.groups", fromlist=["x"])
    window = bpy.context.window_manager.windows[0]
    work = tempfile.mkdtemp()

    def sheet(name):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [],
                         [(0, 1, 2, 3)])
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.scene.collection.objects.link(obj)
        return obj

    def tick():
        # The handler that tells a copy from its original runs on a depsgraph
        # update that names an object.
        for obj in bpy.data.objects:
            obj.location.x += 0.01
        bpy.context.view_layer.update()
        bpy.context.evaluated_depsgraph_get().update()

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    cloth = sheet("Cloth")
    wall = sheet("Wall")
    cloth.vertex_groups.new(name="hold").add([0], 1.0, "ADD")
    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port

    call("clear_solver")
    shell = call("create_group", {"type": "SHELL"})["group_uuid"]
    call("add_objects_to_group", {"group_uuid": shell, "object_names": ["Cloth"]})
    call("add_pin_vertex_group",
         {"group_uuid": shell, "vertex_group_identifier": "Cloth::hold"})
    static = call("create_group", {"type": "STATIC"})["group_uuid"]
    call("add_objects_to_group", {"group_uuid": static, "object_names": ["Wall"]})
    # A merge pair and a force field's target name the objects by UUID too.
    state = groups_mod.get_addon_data(bpy.context.scene).state
    pair = state.merge_pairs.add()
    pair.object_a, pair.object_b = "Cloth", "Wall"
    pair.object_a_uuid, pair.object_b_uuid = cloth["_solver_uuid"], wall["_solver_uuid"]
    target = state.force_field_targets.add()
    target.source_uuid, target.source_name = wall["_solver_uuid"], "Wall"
    blend = os.path.join(work, "A.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend)
    cloth = bpy.data.objects["Cloth"]
    wall = bpy.data.objects["Wall"]
    frames = np.zeros((2, 4, 3), dtype=np.float32)
    path = pc2.get_pc2_path(pc2.object_pc2_key(cloth))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pc2.write_pc2(path, [frames[0]] * 2)
    pc2.setup_mesh_cache_modifier(cloth, path, frame_start=1.0)
    pc2.write_static_deform_pc2(wall, frames, pc2.written_capture_record(wall))
    pc2.write_pin_anim_pc2(cloth, "hold", frames[:, :1, :], pc2.written_capture_record(cloth))
    for grp in groups_mod.iterate_active_object_groups(bpy.context.scene):
        for item in grp.pin_vertex_groups:
            item.has_captured_anim = True
    cloth_uid = cloth["_solver_uuid"]
    wall_uid = wall["_solver_uuid"]
    pin_file = pc2.get_pc2_path("%s__hold%s" % (cloth_uid, pc2.PIN_DEFORM_SUFFIX))
    wall_file = pc2.get_pc2_path(pc2.static_deform_pc2_key(wall))
    solve_file = pc2.get_pc2_path(cloth_uid)

    def scene_groups(scene):
        out = {}
        for grp in groups_mod.iterate_active_object_groups(scene):
            out[grp.object_type] = {
                "members": sorted((a.name, a.uuid) for a in grp.assigned_objects),
                "pins": sorted((p.name, p.object_uuid, bool(p.has_captured_anim))
                               for p in grp.pin_vertex_groups),
            }
        return out

    # ----- A and B ----------------------------------------------------
    first = bpy.context.scene
    with bpy.context.temp_override(window=window):
        bpy.ops.scene.new(type="FULL_COPY")
    copy = window.scene
    tick()
    copied = {o.name: str(o.get("_solver_uuid", "")) for o in copy.objects}
    mine = scene_groups(copy)
    theirs = scene_groups(bpy.data.scenes[first.name])
    cloth2 = bpy.data.objects.get("Cloth.001")
    wall2 = bpy.data.objects.get("Wall.001")
    mcp_check(result, "A_full_copy_follows_its_objects",
              cloth2 is not None and wall2 is not None
              and mine.get("SHELL", {}).get("members") == [("Cloth.001", copied["Cloth.001"])]
              and mine.get("STATIC", {}).get("members") == [("Wall.001", copied["Wall.001"])]
              and copied["Cloth.001"] not in ("", cloth_uid)
              and copied["Wall.001"] not in ("", wall_uid)
              and mine["SHELL"]["pins"] == [("[Cloth.001][hold]", copied["Cloth.001"], False)]
              and theirs["SHELL"]["members"] == [("Cloth", cloth_uid)]
              and theirs["SHELL"]["pins"] == [("[Cloth][hold]", cloth_uid, True)]
              and cloth2.modifiers.get(pc2.MODIFIER_NAME) is None
              and bpy.data.objects["Cloth"].modifiers.get(pc2.MODIFIER_NAME) is not None
              and os.path.exists(pin_file) and os.path.exists(wall_file)
              and os.path.exists(solve_file),
              {"copied": copied, "copy_groups": mine, "original_groups": theirs})

    copy_state = groups_mod.get_addon_data(copy).state
    pair2 = copy_state.merge_pairs[0]
    target2 = copy_state.force_field_targets[0]
    own_state = groups_mod.get_addon_data(bpy.data.scenes[first.name]).state
    mcp_check(result, "A2_records_follow_the_copy",
              (pair2.object_a, pair2.object_a_uuid) == ("Cloth.001", copied["Cloth.001"])
              and (pair2.object_b, pair2.object_b_uuid) == ("Wall.001", copied["Wall.001"])
              and (target2.source_name, target2.source_uuid) == ("Wall.001", copied["Wall.001"])
              and (own_state.merge_pairs[0].object_a, own_state.merge_pairs[0].object_a_uuid)
              == ("Cloth", cloth_uid)
              and own_state.force_field_targets[0].source_uuid == wall_uid,
              {"pair": [pair2.object_a, pair2.object_a_uuid, pair2.object_b],
               "target": [target2.source_name, target2.source_uuid]})

    shown = call("get_group", {"group_uuid": shell})
    pins = call("list_pins", {"group_uuid": shell})
    status = call("get_cache_status")
    mcp_check(result, "B_tools_read_the_copy",
              [a["name"] for a in shown["group"]["assigned_objects"]] == ["Cloth.001"]
              and [p["object_name"] for p in pins["pins"]] == ["Cloth.001"]
              and status.get("stale_caches") == [],
              {"group": shown, "pins": pins, "status": status})

    # ----- C ----------------------------------------------------------
    window.scene = bpy.data.scenes[first.name]
    other = os.path.join(work, "other")
    os.makedirs(other)
    shutil.copyfile(blend, os.path.join(other, "B.blend"))
    before = {s.name for s in bpy.data.scenes}
    with bpy.data.libraries.load(os.path.join(other, "B.blend"), link=False) as (src, dst):
        dst.scenes = [first.name]
    added = [s for s in bpy.data.scenes if s.name not in before][0]
    tick()
    appended = scene_groups(added)
    names = {o.name: str(o.get("_solver_uuid", "")) for o in added.objects}
    shell_members = appended.get("SHELL", {}).get("members", [])
    mcp_check(result, "C_appended_scene_follows_its_objects",
              len(shell_members) == 1
              and shell_members[0][0] in names
              and shell_members[0][1] == names[shell_members[0][0]]
              and shell_members[0][0] not in ("Cloth",)
              and shell_members[0][1] != cloth_uid
              and scene_groups(bpy.data.scenes[first.name])["SHELL"]["members"] == [("Cloth", cloth_uid)],
              {"appended": appended, "objects": names})

    # ----- D ----------------------------------------------------------
    with bpy.data.libraries.load(os.path.join(other, "B.blend"), link=True) as (src, dst):
        dst.objects = ["Cloth"]
    linked = [o for o in dst.objects if o is not None][0]
    local = bpy.data.objects["Cloth"]
    registry._cache.clear()
    found = registry.get_object_by_uuid(cloth_uid)
    owner_a = registry.resolve_uuid_owner([linked, local], None)
    owner_b = registry.resolve_uuid_owner([local, linked], None)
    mcp_check(result, "D_linked_twin_does_not_take_the_uuid",
              linked.library is not None and found is local
              and owner_a is local and owner_b is local,
              {"found_library": found.library.name if found.library else "",
               "owner_a_linked": owner_a.library is not None,
               "owner_b_linked": owner_b.library is not None})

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
