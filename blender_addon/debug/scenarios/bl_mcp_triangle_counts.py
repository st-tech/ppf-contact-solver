# File: scenarios/bl_mcp_triangle_counts.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The Multi-Pass Cloth box says how many triangles the shells have before
# refining and may have after. No tool returned the count of the original mesh.
#
# Assertions:
#   A. ``counts_match_the_panel`` -- get_group_objects gives both counts of a
#      shell, equal to what the box sums.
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

    bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4, size=1.0)
    bpy.context.object.name = "Cloth"
    group = tool("create_group", {"type": "SHELL"})
    uuid = group.get("group_uuid")
    tool("add_objects_to_group", {"group_uuid": uuid, "object_names": ["Cloth"]})
    reply = tool("get_group_objects", {"group_uuid": uuid})
    refine_ops = __import__(pkg + ".mesh_ops.refine_ops", fromlist=["x"])
    box = refine_ops.coarse_triangles(refine_ops.wanted(bpy.context.scene))
    row = (reply.get("objects") or [{}])[0]
    dh.record(
        "A_counts_match_the_panel",
        box == 32 and row.get("triangle_count") == 32 and row.get("original_triangle_count") == box,
        {"reply": reply, "box": box})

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
