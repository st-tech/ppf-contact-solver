# File: scenarios/bl_scan_cache_does_not_keep_deleted_objects.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Each scan stores a report under the object's name. A report of an object
# deleted since was dropped only if something asked for that name again, so a
# session that scanned and deleted meshes kept every report. A scan now drops
# the reports of objects that are gone.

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

_rid = [3900]


def call(name, args=None):
    _rid[0] += 1
    payload, _raw = mcp_tool(pkg, url, name, args or {}, request_id=_rid[0])
    return payload


try:
    co = __import__(pkg + ".mesh_ops.cleaning_ops", fromlist=["x"])
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    co.clear_scan_report()

    def make(name):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
        bpy.context.scene.collection.objects.link(bpy.data.objects.new(name, mesh))

    for n in range(5):
        make("Tmp%d" % n)
        call("scan_meshes", {"object_names": ["Tmp%d" % n]})
    mcp_check(result, "A_every_scanned_object_has_its_report",
              len(co._scan_cache) == 5, {"n": len(co._scan_cache)})
    for n in range(5):
        bpy.data.objects.remove(bpy.data.objects["Tmp%d" % n])
    make("Keep")
    call("scan_meshes", {"object_names": ["Keep"]})
    mcp_check(result, "B_a_scan_drops_the_reports_of_deleted_objects",
              sorted(co._scan_cache) == ["Keep"], {"keys": sorted(co._scan_cache)})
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
