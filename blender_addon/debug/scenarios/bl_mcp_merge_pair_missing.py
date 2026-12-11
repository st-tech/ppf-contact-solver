# File: scenarios/bl_mcp_merge_pair_missing.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A merge pair whose object was deleted. The panel's list draws that row with
# the error icon and "(missing)" for a name it cannot give; list_merge_pairs
# gave neither, and its ``problem`` read "no stitch points", which sent the
# artist to Re-snap a pair that could never be re-snapped.
#
# Assertions:
#   A. ``whole_pair_is_not_missing`` -- a pair of two existing objects reports
#      missing false.
#   B. ``deleted_object_is_missing`` -- after one object is deleted the pair
#      reports missing true, the name the panel draws, and a problem that says
#      the object no longer exists, not that the stitch has no points.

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

_rid = [400]


def call(name, args=None):
    _rid[0] += 1
    payload, _raw = mcp_tool(pkg, url, name, args or {}, request_id=_rid[0])
    return payload


try:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4, size=2,
                                    location=(0, 0, 0))
    bpy.context.object.name = "Upper"
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4, size=2,
                                    location=(0, 0, -1))
    bpy.context.object.name = "Lower"

    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port

    group = call("create_group")["group_uuid"]
    call("set_group_type", {"group_uuid": group, "type": "SHELL"})
    call("add_objects_to_group", {"group_uuid": group, "object_names": ["Upper", "Lower"]})
    call("clear_merge_pairs")
    call("add_merge_pair", {"object_a": "Upper", "object_b": "Lower"})
    resnap = call("resnap_merge_pair", {"object_a": "Upper", "object_b": "Lower"})

    whole = (call("list_merge_pairs").get("pairs") or [{}])[0]
    mcp_check(result, "A_whole_pair_is_not_missing",
              resnap.get("status") == "success" and whole.get("missing") is False
              and whole.get("problem") is None,
              {"resnap": resnap, "pair": whole})

    bpy.data.objects.remove(bpy.data.objects["Lower"], do_unlink=True)
    pairs = call("list_merge_pairs").get("pairs") or []
    p = pairs[0] if pairs else {}
    mcp_check(result, "B_deleted_object_is_missing",
              len(pairs) == 1 and p.get("missing") is True
              and p.get("object_a") == "Upper"
              and p.get("object_b") in ("Lower", "(missing)")
              and "no longer exists" in (p.get("problem") or ""),
              {"pairs": pairs})

    call("clear_merge_pairs")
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
