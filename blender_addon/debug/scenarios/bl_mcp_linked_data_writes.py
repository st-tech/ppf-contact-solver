# File: scenarios/bl_mcp_linked_data_writes.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The tools that write into object data refuse data linked from another
# .blend, and accept it once it is made local.
#
# Background: a local object, or a library override, can hold a mesh linked
# from another file. Blender takes writes into it and drops them on save. A
# bake reported success and deleted the solve cache, so the baked animation
# was gone on the next open with nothing to fetch it from; pin keyframes,
# pin renames and the mesh repairs reported work that vanished the same way.
#
#   A. <tool>_refused (bakes, keyframe, rename, repair): the reply names the
#      linked data, and the mesh, the group and the solve cache are as before.
#   B. hair_pin_refused: a Hair Curves pin is not written into linked data.
#   C. keyframe_and_bake_accept_local_data: after Make Local, add_pin_keyframe
#      and bake_group_single_frame succeed, and the baked pose and the keys
#      survive a save and reopen.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

BACKENDS = ("real",)

NEEDS_BLENDER = True

# macOS GitHub-hosted runners block loopback HTTP to Blender's MCP server.
PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
import os, tempfile, traceback
import numpy as np

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    pc2 = __import__(pkg + ".core.pc2", fromlist=["write_pc2"])
    solver = __import__(pkg + ".ops.api", fromlist=["solver"]).solver
    groups_mod = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])
    work = tempfile.mkdtemp()
    lib, main = os.path.join(work, "lib.blend"), os.path.join(work, "main.blend")

    # The library is written from this session's data: loading a file inside
    # the driver would leave no window for the tool calls that follow.
    for old in list(bpy.data.objects):
        bpy.data.objects.remove(old)
    mesh = bpy.data.meshes.new("Quad")
    mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [],
                     [(0, 1, 2, 3)])
    source = bpy.data.objects.new("Source", mesh)
    source.vertex_groups.new(name="Pin").add([0], 1.0, "REPLACE")
    hair = bpy.data.hair_curves.new("Groom")
    hair.add_curves([3])
    mesh.use_fake_user = hair.use_fake_user = True
    bpy.data.libraries.write(lib, {mesh, hair}, fake_user=True)
    bpy.data.objects.remove(source)
    bpy.data.meshes.remove(mesh)
    bpy.data.hair_curves.remove(hair)

    with bpy.data.libraries.load(lib, link=True) as (src, dst):
        dst.meshes = ["Quad"]
        dst.hair_curves = ["Groom"]
    obj = bpy.data.objects.new("Sheet", dst.meshes[0])
    fur = bpy.data.objects.new("Fur", dst.hair_curves[0])
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.scene.collection.objects.link(fur)
    bpy.ops.wm.save_as_mainfile(filepath=main)

    group = solver.create_group("Cloths", "SHELL")
    group.add("Sheet")
    group.create_pin("Sheet", "Pin")
    rods = solver.create_group("Hairs", "ROD")
    rods.add("Fur")
    key = pc2.object_pc2_key(obj)
    path = pc2.get_pc2_path(key)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pc2.write_pc2(path, [np.full((4, 3), float(i), dtype="<f")
                         for i in range(3)])
    pc2.setup_mesh_cache_modifier(obj, path)
    bpy.ops.wm.save_mainfile()
    uuid, hair_uuid = group.uuid, rods.uuid

    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    counter = [100]

    def call(name, arguments=None):
        counter[0] += 1
        envelope, _resp = mcp_call(pkg, url, "tools/call",
                                   {"name": name, "arguments": arguments or {}},
                                   request_id=counter[0], timeout=60.0)
        res = envelope.get("result") or {}
        failed = bool(res.get("isError") or envelope.get("error"))
        return failed, json.dumps(envelope.get("error") or mcp_tool_payload(envelope))

    def state():
        sheet = bpy.data.objects["Sheet"]
        owners = [g for g in groups_mod.iterate_active_object_groups(
            bpy.context.scene) if g.uuid == uuid]
        return {
            "cache": os.path.isfile(path),
            "modifiers": len(sheet.modifiers),
            "assigned": len(owners[0].assigned_objects),
            "operations": [o.op_type for o in
                           owners[0].pin_vertex_groups[0].operations],
            "verts": len(sheet.data.vertices),
            "polys": len(sheet.data.polygons),
            "co": [round(c, 4) for c in sheet.data.vertices[2].co],
            "vgs": [v.name for v in sheet.vertex_groups],
            "keys": sheet.data.shape_keys is not None,
        }

    before = state()
    target = {"group_uuid": uuid, "object_name": "Sheet"}
    pin = {"group_uuid": uuid, "vertex_group_identifier": "Sheet::Pin"}
    for name, arguments in (
        ("bake_group_single_frame", target),
        ("bake_group_animation", target),
        ("bake_all_single_frame", {}),
        ("bake_all_animation", {}),
        ("add_pin_keyframe", pin),
        ("rename_pin_vertex_group", dict(pin, new_name="Other")),
        ("triangulate_for_solver", {"object_names": ["Sheet"]}),
    ):
        failed, text = call(name, arguments)
        # A bake job that did start would still be running here.
        mcp_check(result, "A_%s_refused" % name,
                  failed and "linked from another .blend" in text
                  and state() == before,
                  {"reply": text[:600], "state": state()})

    failed, text = call("add_pin_vertex_group", {
        "group_uuid": hair_uuid, "vertex_group_identifier": "Fur::Tip",
        "indices": [2]})
    attributes = [a.name for a in bpy.data.objects["Fur"].data.attributes]
    mcp_check(result, "B_hair_pin_refused",
              failed and "linked from another .blend" in text
              and "Tip" not in attributes,
              {"reply": text[:600], "attributes": attributes})

    sheet = bpy.data.objects["Sheet"]
    bpy.context.view_layer.objects.active = sheet
    sheet.select_set(True)
    bpy.ops.object.make_local(type="SELECT_OBDATA")
    made_local = sheet.data.library is None
    keyed_failed, keyed_text = call("add_pin_keyframe", pin)
    bpy.context.scene.frame_set(3)
    baked_failed, baked_text = call("bake_group_single_frame", target)
    baked = [round(c, 4) for c in sheet.data.vertices[2].co]
    bpy.ops.wm.save_mainfile()
    bpy.ops.wm.open_mainfile(filepath=main)
    sheet = bpy.data.objects["Sheet"]
    reopened = [round(c, 4) for c in sheet.data.vertices[2].co]
    anim = sheet.data.animation_data
    mcp_check(result, "C_keyframe_and_bake_accept_local_data",
              made_local and not keyed_failed and not baked_failed and reopened == baked
              and baked != before["co"] and anim is not None
              and anim.action is not None,
              {"keyframe": keyed_text[:300], "bake": baked_text[:300],
               "baked": baked, "reopened": reopened})

    mcp_mod.stop_mcp_server()

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return ml.MCP_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
