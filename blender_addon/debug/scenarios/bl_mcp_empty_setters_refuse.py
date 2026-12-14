# File: scenarios/bl_mcp_empty_setters_refuse.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A setter called with nothing to set is refused, as every sibling is.
#
# set_visualization_settings, set_viewport_preview and set_connection_settings
# refuse an empty call by name; set_scene_parameters and
# set_force_field_settings answered success ("Updated 0 scene parameters", or
# the unchanged settings) with nothing written, which reads as a change that
# happened.
#
#   A. scene_parameters_empty: an empty call is refused, and an argument given
#      still writes.
#   B. force_field_empty: an empty call is refused, and each argument given
#      alone (visualize, a script switch off) is taken.
#   C. row_setters_empty: set_pin_settings, set_object_locks,
#      set_object_tet_settings and set_collider_properties named a row and
#      nothing to change, and answered "Updated 0 ..." as a success; each is
#      refused with nothing written, and each takes one field given.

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

_rid = [3100]


def call(name, args=None):
    _rid[0] += 1
    payload, _raw = mcp_tool(pkg, url, name, args or {}, request_id=_rid[0])
    return payload


try:
    groups = __import__(pkg + ".models.groups", fromlist=["x"])
    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    state = groups.get_addon_data(bpy.context.scene).state

    empty = call("set_scene_parameters", {})
    given = call("set_scene_parameters", {"step_size": 0.0125})
    mcp_check(
        result, "A_scene_parameters_empty",
        empty.get("status") == "error"
        and "Nothing to set" in empty.get("message", "")
        and given.get("status") == "success"
        and abs(state.step_size - 0.0125) < 1e-6,
        {"empty": empty.get("message"), "given": given.get("status")},
    )

    empty_ff = call("set_force_field_settings", {})
    shown = call("set_force_field_settings", {"visualize": True})
    hidden = call("set_force_field_settings", {"visualize": False})
    mcp_check(
        result, "B_force_field_empty",
        empty_ff.get("status") == "error"
        and "Nothing to set" in empty_ff.get("message", "")
        and shown.get("status") == "success"
        and hidden.get("status") == "success"
        and state.force_field_visualize is False,
        {"empty": empty_ff.get("message"), "shown": shown.get("status"),
         "hidden": hidden.get("status")},
    )
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4, size=2)
    sheet = bpy.context.object
    sheet.name = "Sheet"
    sheet.vertex_groups.new(name="vg").add([0, 1, 2], 1.0, "REPLACE")
    bpy.ops.mesh.primitive_cube_add(size=2, location=(4, 0, 0))
    bpy.context.object.name = "Block"
    call("clear_solver")
    shell = call("create_group", {"name": "S", "type": "SHELL"})["group"]["uuid"]
    call("add_objects_to_group", {"group_uuid": shell, "object_names": ["Sheet"]})
    solid = call("create_group", {"name": "B", "type": "SOLID"})["group"]["uuid"]
    call("add_objects_to_group", {"group_uuid": solid, "object_names": ["Block"]})
    call("add_pin_vertex_group", {
        "group_uuid": shell, "vertex_group_identifier": "Sheet::vg"})
    call("add_invisible_sphere", {"position": [0, 0, 0], "radius": 1.0})

    def nothing(reply):
        return (reply.get("status") == "error"
                and "Nothing to set" in reply.get("message", ""))

    pin = {"group_uuid": shell, "vertex_group_identifier": "Sheet::vg"}
    locks = {"group_uuid": shell, "object_name": "Sheet"}
    tet = {"group_uuid": solid, "object_name": "Block"}
    empties = {
        "set_pin_settings": call("set_pin_settings", pin),
        "set_object_locks": call("set_object_locks", locks),
        "set_object_tet_settings": call("set_object_tet_settings", tet),
        "set_collider_properties": call("set_collider_properties", {"index": 0}),
    }
    takes = {
        "set_pin_settings": call(
            "set_pin_settings", {**pin, "allow_intersection": True}),
        "set_object_locks": call(
            "set_object_locks", {**locks, "lock_translation_enable": True}),
        "set_object_tet_settings": call(
            "set_object_tet_settings", {**tet, "tet_backend": "TETGEN"}),
        "set_collider_properties": call(
            "set_collider_properties", {"index": 0, "radius": 2.0}),
    }
    mcp_check(
        result, "C_row_setters_empty",
        all(nothing(reply) for reply in empties.values())
        and all(reply.get("status") == "success" for reply in takes.values()),
        {"empties": {k: v.get("message") for k, v in empties.items()},
         "takes": {k: v.get("status") for k, v in takes.items()}},
    )
    call("clear_solver")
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
