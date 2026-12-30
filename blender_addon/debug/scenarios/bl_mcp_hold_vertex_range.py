# File: scenarios/bl_mcp_hold_vertex_range.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# hold_edge and release_edge given a vertex the piece does not have refused with
# the seam tools' message ("The seam names a vertex ..."), though no seam is
# involved. The refusal names the piece, its vertex count and the vertex.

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
    obj.name = "HRCloth"
    bpy.ops.mesh.primitive_uv_sphere_add(location=(0.0, 0.0, -1.5))
    bpy.context.object.name = "HRBody"
    for gname, kind, name in (("HRS", "SHELL", "HRCloth"), ("HRB", "STATIC", "HRBody")):
        gid = tool("create_group", {"name": gname, "type": kind})["group_uuid"]
        tool("add_objects_to_group", {"group_uuid": gid, "object_names": [name]})

    def refusal(name, args):
        envelope, _ = mcp_call(pkg, url, "tools/call",
                               {"name": name, "arguments": args}, request_id=next(ids))
        res = envelope.get("result") or {}
        if "error" in envelope or res.get("isError"):
            return str(envelope.get("error") or res.get("content"))
        return None

    def held():
        return [sum(1 for v in obj.data.vertices for g in v.groups if g.group == vg.index)
                for vg in obj.vertex_groups]

    count = len(obj.data.vertices)
    want = "has %d vertices; no vertex 99" % count
    for label, name in (("hold", "hold_edge"), ("release", "release_edge")):
        args = {"object_name": "HRCloth", "vertices": [0, 99]}
        if label == "release":
            tool("hold_edge", {"object_name": "HRCloth", "vertices": [0, 1, 2]})
        before = held()
        said = refusal(name, args)
        mcp_check(result, "A_%s_names_the_vertex" % label,
                  said is not None and want in said and "seam" not in said.lower(), said)
        mcp_check(result, "B_%s_writes_nothing" % label, held() == before, [before, held()])
    mcp_check(result, "C_release_of_a_held_vertex_works",
              tool("release_edge", {"object_name": "HRCloth", "vertices": [0]})["count"] == 1
              and held() == [2], held())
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
