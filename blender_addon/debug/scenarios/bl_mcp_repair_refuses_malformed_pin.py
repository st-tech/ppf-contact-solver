# File: scenarios/bl_mcp_repair_refuses_malformed_pin.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A pin that names no object (an empty object_uuid, as a half-migrated file can
# hold) is refused by the mesh scan and the repairs. They used to skip it and
# take its vertices for stray ones, so remove_loose_vertices deleted a pinned
# vertex. An intact pin keeps its vertex exempt.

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

_rid = [3700]


def call_raw(name, args=None):
    _rid[0] += 1
    payload, raw = mcp_tool(pkg, url, name, args or {}, request_id=_rid[0])
    return payload, raw


try:
    groups_mod = __import__(pkg + ".models.groups", fromlist=["x"])
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    mesh = bpy.data.meshes.new("Curtain")
    mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (5, 5, 5)],
                     [], [(0, 1, 2, 3)])
    ob = bpy.data.objects.new("Curtain", mesh)
    bpy.context.scene.collection.objects.link(ob)
    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    call_raw("clear_solver")
    group = call_raw("create_group", {"type": "SHELL"})[0]["group_uuid"]
    call_raw("add_objects_to_group", {"group_uuid": group, "object_names": ["Curtain"]})
    ob = bpy.data.objects["Curtain"]
    ob.vertex_groups.new(name="hook").add([4], 1.0, "REPLACE")
    call_raw("add_pin_vertex_group",
             {"group_uuid": group, "vertex_group_identifier": "Curtain::hook"})

    def n_verts():
        return len(bpy.data.objects["Curtain"].data.vertices)

    ok, _ = call_raw("remove_loose_vertices", {"object_names": ["Curtain"], "acknowledge": True})
    mcp_check(result, "A_intact_pin_keeps_its_vertex", n_verts() == 5, {"verts": n_verts(), "reply": str(ok)[:200]})

    rna = groups_mod.get_active_group_by_uuid(bpy.context.scene, group)
    rna.pin_vertex_groups[0].object_uuid = ""
    scan, raw_scan = call_raw("scan_meshes", {"object_names": ["Curtain"]})
    scan_text = str(raw_scan)
    mcp_check(result, "B_scan_refuses_a_pin_naming_no_object",
              "empty object_uuid" in scan_text or "isError" in scan_text and "empty" in scan_text,
              {"reply": scan_text[:400]})
    rep, raw_rep = call_raw("remove_loose_vertices", {"object_names": ["Curtain"], "acknowledge": True})
    mcp_check(result, "C_repair_refuses_and_keeps_the_pinned_vertex",
              n_verts() == 5, {"verts": n_verts(), "reply": str(raw_rep)[:400]})
    call_raw("clear_solver")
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
