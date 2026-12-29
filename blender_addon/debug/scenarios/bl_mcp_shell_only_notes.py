# File: scenarios/bl_mcp_shell_only_notes.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The Rest Angle Maps and Stitch Lines panels say when a mesh carries maps or
# lines that nothing reads, because it is in no Shell group. The tools' replies
# carried no word of it, so a client saw a success that the solve ignores.
#
# Assertions:
#   A. ``maps_outside_shell_say_so`` -- add, set and list of a rest angle map
#      note it on a mesh in no group, and stop once the mesh is in a Shell group.
#   B. ``lines_outside_shell_say_so`` -- the same for a stitch line.
#
# Pure UI scenario: no server, no solver.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_BODY = r"""
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    import bpy

    dh = DriverHelpers(pkg, result)

    decorators = __import__(pkg + ".mcp.decorators", fromlist=["x"])
    registry = decorators.get_handler_registry()

    def tool(name, arguments):
        return registry[name]["func"](arguments)

    bpy.ops.mesh.primitive_grid_add(x_subdivisions=10, y_subdivisions=10, size=1.0)
    bpy.context.object.name = "Cloth"

    def texts(reply):
        return [n["text"] for n in reply.get("notes", [])]

    maps = [
        tool("add_rest_angle_map", {"object_name": "Cloth", "name": "W", "size": 0.6}),
        tool("set_rest_angle_map", {"object_name": "Cloth", "map_name": "W", "seed": 3}),
        tool("list_rest_angle_maps", {"object_name": "Cloth"}),
    ]
    edge = list(bpy.data.objects["Cloth"].data.edges[0].vertices)
    lines = [
        tool("add_stitch_line", {"object_name": "Cloth", "name": "L", "edges": [edge]}),
        tool("set_stitch_line", {"object_name": "Cloth", "line": "L", "shorten": 0.1}),
        tool("list_stitch_lines", {"object_name": "Cloth"}),
    ]
    group = tool("create_group", {"type": "SHELL"})
    uuid = group.get("group_uuid")
    added = tool("add_objects_to_group", {"group_uuid": uuid, "object_names": ["Cloth"]})
    after_maps = tool("list_rest_angle_maps", {"object_name": "Cloth"})
    after_lines = tool("list_stitch_lines", {"object_name": "Cloth"})

    dh.record(
        "A_maps_outside_shell_say_so",
        all(texts(m) == ["Maps act only in a Shell group"] for m in maps)
        and after_maps.get("notes") == [],
        {"maps": maps, "after": after_maps, "group": group, "added": added})
    dh.record(
        "B_lines_outside_shell_say_so",
        all(texts(m) == ["Lines act only in a Shell group"] for m in lines)
        and after_lines.get("notes") == [],
        {"lines": lines, "after": after_lines})

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return dl.DRIVER_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 300.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
