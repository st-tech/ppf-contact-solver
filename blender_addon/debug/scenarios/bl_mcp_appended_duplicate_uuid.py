# File: scenarios/bl_mcp_appended_duplicate_uuid.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# An object appended from another file with a member's UUID does not take the
# member's place in its group.
#
# Background: when two objects share a UUID the shorter name kept it, so an
# object appended as "Cloth" took over the group slot, pins and cache of the
# member that had been renamed "Cloth_final", and the member was handed a new
# UUID, leaving the group naming the stranger. The group stores the name it
# last saw, and that name now decides when no earlier name is remembered.
#
#   A. member_keeps_its_uuid: after the append the grouped object still owns
#      the UUID, the appended object has its own, and the group lists the
#      member.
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
    import os, tempfile
    uu = __import__(pkg + ".core.uuid_registry", fromlist=["x"])
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    scene = bpy.context.scene

    def quad(name):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
        obj = bpy.data.objects.new(name, mesh)
        scene.collection.objects.link(obj)
        return obj

    member = quad("Cloth_final")
    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    call("clear_solver")
    group = call("create_group", {"type": "SHELL"})["group_uuid"]
    call("add_objects_to_group", {"group_uuid": group, "object_names": ["Cloth_final"]})
    uid = uu.get_object_uuid(member)

    # Another file with an object of the same UUID under a shorter name.
    stranger = quad("Cloth")
    keys = [k for k in member.keys() if member[k] == uid]
    for k in keys:
        stranger[k] = uid
    path = os.path.join(tempfile.mkdtemp(), "lib.blend")
    bpy.data.libraries.write(path, {stranger})
    bpy.data.objects.remove(stranger)
    with bpy.data.libraries.load(path, link=False) as (src, dst):
        dst.objects = ["Cloth"]
    appended = dst.objects[0]
    scene.collection.objects.link(appended)
    uu._prev_names.clear()
    uu._cache.clear()
    owner_of_appended = uu.get_or_create_object_uuid(appended)
    owner_of_member = uu.get_or_create_object_uuid(member)
    listed = call("get_group", {"group_uuid": group}).get("group") or {}
    names = [o.get("name") for o in listed.get("assigned_objects") or []]
    mcp_check(result, "A_member_keeps_its_uuid",
              owner_of_member == uid and owner_of_appended != uid
              and appended.name == "Cloth" and names == ["Cloth_final"],
              {"uid": uid, "member": owner_of_member, "appended": owner_of_appended,
               "names": names, "stored_keys": keys})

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
