# File: scenarios/bl_mcp_paste_keeps_selected_rows.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A pasted material clipboard carries parameters, not the row the source had
# selected in its own list of material maps.
#
# Assertions:
#   A. ``paste_leaves_the_destinations_map_selection`` -- a group whose third
#      map is selected is copied onto a group with one map selected, and onto a
#      group with none: neither takes the source's row index, and the copy and
#      paste replies do not name material_maps_index as a parameter.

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

_rid = [900]


def call(name, args=None):
    _rid[0] += 1
    payload, _raw = mcp_tool(pkg, url, name, args or {}, request_id=_rid[0])
    return payload


try:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    for name, x in (("Src", 0), ("One", 3), ("None", 6)):
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=2, y_subdivisions=2,
                                        size=1, location=(x, 0, 0))
        bpy.context.object.name = name
        bpy.context.object.vertex_groups.new(name="W")
    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    call("clear_solver")
    groups_mod = __import__(pkg + ".models.groups", fromlist=["get_active_group_by_uuid"])
    scene = bpy.context.scene

    uuids = {}
    for name in ("Src", "One", "None"):
        uuids[name] = call("create_group", {"type": "SHELL"})["group_uuid"]
        call("add_objects_to_group", {"group_uuid": uuids[name], "object_names": [name]})

    def add_map(name, parameter):
        return call("add_material_map", {
            "group_uuid": uuids[name], "parameter": parameter,
            "source_type": "VERTEX_GROUP", "source_name": "W", "target_value": 0.5})

    for parameter in ("friction", "bend", "deformation-damping"):
        add_map("Src", parameter)
    add_map("One", "friction")

    def selected(name):
        group = groups_mod.get_active_group_by_uuid(scene, uuids[name])
        return group.material_maps_index, len(group.material_maps)

    before = {name: selected(name) for name in uuids}
    copied = call("copy_material_parameters", {"group_uuid": uuids["Src"]})
    pasted_one = call("paste_material_parameters", {"group_uuid": uuids["One"]})
    pasted_none = call("paste_material_parameters", {"group_uuid": uuids["None"]})
    after = {name: selected(name) for name in uuids}
    mcp_check(result, "A_paste_leaves_the_destinations_map_selection",
              before == {"Src": (2, 3), "One": (0, 1), "None": (0, 0)}
              and after["One"] == before["One"] and after["None"] == before["None"]
              and "material_maps_index" not in copied.get("parameters", [])
              and "material_maps_index" not in pasted_one.get("pasted", [])
              and pasted_one.get("status") == "success"
              and pasted_none.get("status") == "success",
              {"before": before, "after": after, "copied": copied.get("parameters"),
               "pasted": pasted_one.get("pasted")})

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
