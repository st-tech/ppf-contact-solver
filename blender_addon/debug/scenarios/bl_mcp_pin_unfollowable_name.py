# File: scenarios/bl_mcp_pin_unfollowable_name.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A pinned vertex group renamed in Blender's own list to a name holding "]["
# cannot be followed: a pin is stored as [object][name], and the followed name
# read back as a pin on an object that does not exist. The pin keeps its name,
# list_pins says why it is missing, and renaming the group back restores it.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

BACKENDS = ("real",)
NEEDS_BLENDER = True
# The macOS rig cannot bind the in-process MCP server.
PLATFORMS = ("linux", "win32")

_DRIVER_BODY = r"""
result.setdefault("errors", [])
result.setdefault("checks", {})
try:
    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    ids = iter(range(1, 100))

    def tool(name, args=None):
        return mcp_tool(pkg, url, name, args or {}, request_id=next(ids))[0]

    bpy.ops.mesh.primitive_grid_add(x_subdivisions=3, y_subdivisions=3)
    obj = bpy.context.object
    obj.name = "UFCloth"
    obj.vertex_groups.new(name="Edge").add([0, 1, 2], 1.0, "REPLACE")
    gid = tool("create_group", {"name": "UF", "type": "SHELL"})["group_uuid"]
    tool("add_objects_to_group", {"group_uuid": gid, "object_names": ["UFCloth"]})
    tool("add_pin_vertex_group",
         {"group_uuid": gid, "vertex_group_identifier": "UFCloth::Edge"})

    for label, bad in (("plain", "a][b"), ("colons", "x::][y")):
        obj.vertex_groups[0].name = bad
        pin = tool("list_pins", {"group_uuid": gid})["pins"][0]
        notes = [n["text"] for n in pin["notes"]]
        mcp_check(result, "A_%s_pin_keeps_its_name" % label,
                  pin["object_name"] == "UFCloth"
                  and pin["vertex_group_identifier"] == "UFCloth::Edge", pin)
        mcp_check(result, "B_%s_says_why" % label,
                  any("(Missing)" in n for n in notes)
                  and any(bad in n and "cannot be named" in n for n in notes), notes)

    obj.vertex_groups[0].name = "Edge"
    pin = tool("list_pins", {"group_uuid": gid})["pins"][0]
    mcp_check(result, "C_renamed_back_restores",
              pin["vertex_group_identifier"] == "UFCloth::Edge"
              and pin["notes"] == [], pin)

    # A name a pin can hold is still followed.
    obj.vertex_groups[0].name = "Hem"
    pin = tool("list_pins", {"group_uuid": gid})["pins"][0]
    mcp_check(result, "D_a_plain_rename_is_followed",
              pin["vertex_group_identifier"] == "UFCloth::Hem"
              and pin["notes"] == [], pin)
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""
_DRIVER_TEMPLATE = ml.MCP_LIB + "\nimport traceback\n" + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 60.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
