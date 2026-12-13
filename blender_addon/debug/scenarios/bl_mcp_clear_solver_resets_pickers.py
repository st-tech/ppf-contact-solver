# File: scenarios/bl_mcp_clear_solver_resets_pickers.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# clear_solver resets every scene setting to its default. The pickers whose
# items are made when read (snap objects) offer no "" default, so the reset
# raised TypeError and the old code swallowed it: the picker kept its object
# after a clear that reported success. They reset to NONE now, and a setting
# that cannot be reset raises.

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

_rid = [3800]


def call(name, args=None):
    _rid[0] += 1
    payload, _raw = mcp_tool(pkg, url, name, args or {}, request_id=_rid[0])
    return payload


try:
    groups_mod = __import__(pkg + ".models.groups", fromlist=["x"])
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    mesh = bpy.data.meshes.new("Cloth")
    mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
    bpy.context.scene.collection.objects.link(bpy.data.objects.new("Cloth", mesh))
    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    call("clear_solver")
    group = call("create_group", {"type": "SHELL"})["group_uuid"]
    call("add_objects_to_group", {"group_uuid": group, "object_names": ["Cloth"]})
    state = groups_mod.get_addon_data(bpy.context.scene).state
    uid = bpy.data.objects["Cloth"].get("_solver_uuid")
    state.snap_object_a = uid
    mcp_check(result, "A_the_picker_holds_the_object_before_the_clear",
              state.snap_object_a == uid, {"snap_object_a": state.snap_object_a})
    call("clear_solver")
    state = groups_mod.get_addon_data(bpy.context.scene).state
    mcp_check(result, "B_clear_solver_resets_the_picker",
              state.snap_object_a == "NONE", {"snap_object_a": state.snap_object_a})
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
