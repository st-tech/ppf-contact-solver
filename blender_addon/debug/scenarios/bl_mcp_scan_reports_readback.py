# File: scenarios/bl_mcp_scan_reports_readback.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# get_mesh_scan_reports: the Mesh Repair panel's held scan reports, read over
# MCP without scanning.
#
# The panel draws, for each selected mesh, the report its last Scan left, or
# "not scanned yet". scan_meshes always scans again and replaces the report,
# so before this tool an MCP client could not ask what the panel was showing
# (or whether a repair had dropped it) without redoing a scan that costs
# seconds on a large mesh and overwrites the held report.
#
# Assertions:
#   A. ``unscanned_before_any_scan`` -- two meshes never scanned are both
#      named in `unscanned`, with no report, and Blender holds none for them.
#   B. ``report_is_the_scans_own`` -- after scan_meshes on one of them, the
#      read returns that mesh's report, equal to the scan's reply and to the
#      report Blender holds (n_errors read from the cache directly), and
#      names the other as unscanned.
#   C. ``reading_changes_nothing`` -- the read leaves the other mesh without
#      a held report (it did not scan), the mesh's vertex count and the held
#      report as they were, and two reads agree.
#   D. ``repair_drops_the_report`` -- remove_loose_vertices changes the vertex
#      count, after which the read names that mesh unscanned (the panel's
#      "not scanned yet"), as Blender's own cache lookup says.
#   E. ``refusals_name_the_input`` -- an unknown name, a non-mesh object and
#      an empty list are refused naming the input, and nothing is written.
#   F. ``repeated_name_is_read_once`` -- a name given twice is reported once.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

# RUNS ON THE REAL BACKEND, established by RUNNING it rather than by reading
# it. It drives the add-on's in-process MCP server and never asks the solver to
# step, so nothing in it is backend-specific.
BACKENDS = ("real",)

NEEDS_BLENDER = True

# macOS GitHub-hosted runners block loopback HTTP from urllib to Blender's
# in-process MCP server, so the rig does not select this scenario there.
PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

DIRTY = "ScanReadDirty"
CLEAN = "ScanReadClean"
EMPTY = "ScanReadEmpty"

try:
    cleaning = __import__(pkg + ".mesh_ops.cleaning_ops", fromlist=["get_scan_report"])

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    bpy.ops.mesh.primitive_grid_add(
        x_subdivisions=3, y_subdivisions=3, size=2.0, location=(0.0, 0.0, 0.0)
    )
    dirty = bpy.context.active_object
    dirty.name = DIRTY
    # A vertex in no face: an error the scan reports.
    dirty.data.vertices.add(1)
    dirty.data.vertices[-1].co = (0.0, 0.0, 5.0)
    dirty.data.update()

    bpy.ops.mesh.primitive_grid_add(
        x_subdivisions=3, y_subdivisions=3, size=2.0, location=(4.0, 0.0, 0.0)
    )
    clean = bpy.context.active_object
    clean.name = CLEAN

    bpy.ops.object.empty_add(location=(8.0, 0.0, 0.0))
    bpy.context.active_object.name = EMPTY

    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port

    def call(request_id, name, arguments):
        payload, raw = mcp_tool(pkg, url, name, arguments, request_id=request_id)
        return payload

    def refuse(request_id, name, arguments):
        envelope, _resp = mcp_call(
            pkg, url, "tools/call",
            {"name": name, "arguments": arguments},
            request_id=request_id,
        )
        return mcp_tool_payload(envelope), (envelope.get("result") or {})

    def held(name):
        report = cleaning.get_scan_report(name)
        return None if report is None else report["n_errors"]

    # ----- A. nothing scanned yet --------------------------------
    cleaning.clear_scan_report()
    a = call(1, "get_mesh_scan_reports", {"object_names": [DIRTY, CLEAN]})
    mcp_check(
        result, "A_unscanned_before_any_scan",
        a.get("reports") == []
        and a.get("unscanned") == [DIRTY, CLEAN]
        and a.get("total_errors") == 0
        and held(DIRTY) is None and held(CLEAN) is None,
        {"reply": a},
    )

    # ----- B. the scan's own report -------------------------------
    scan = call(2, "scan_meshes", {"object_names": [DIRTY]})
    b = call(3, "get_mesh_scan_reports", {"object_names": [DIRTY, CLEAN]})
    reported = (b.get("reports") or [{}])[0]
    mcp_check(
        result, "B_report_is_the_scans_own",
        len(b.get("reports") or []) == 1
        and reported == (scan.get("reports") or [None])[0]
        and reported.get("object") == DIRTY
        and reported.get("n_errors", 0) >= 1
        and reported.get("n_errors") == held(DIRTY)
        and b.get("unscanned") == [CLEAN]
        and b.get("objects_needing_attention") == [DIRTY]
        and b.get("total_errors") == held(DIRTY),
        {"scan": scan.get("reports"), "read": b, "held": held(DIRTY)},
    )

    # ----- C. a read changes nothing ------------------------------
    verts_before = len(dirty.data.vertices)
    again = call(4, "get_mesh_scan_reports", {"object_names": [DIRTY, CLEAN]})
    mcp_check(
        result, "C_reading_changes_nothing",
        again == b
        and held(CLEAN) is None
        and held(DIRTY) == reported.get("n_errors")
        and len(dirty.data.vertices) == verts_before,
        {"first": b, "second": again, "clean_held": held(CLEAN)},
    )

    # ----- D. a repair drops the held report ----------------------
    fixed = call(5, "remove_loose_vertices",
                 {"object_names": [DIRTY], "acknowledge": True})
    d = call(6, "get_mesh_scan_reports", {"object_names": [DIRTY]})
    mcp_check(
        result, "D_repair_drops_the_report",
        len(dirty.data.vertices) == verts_before - 1
        and d.get("reports") == []
        and d.get("unscanned") == [DIRTY]
        and held(DIRTY) is None,
        {"repair": fixed, "read": d, "vertices": len(dirty.data.vertices)},
    )

    # ----- E. refusals --------------------------------------------
    unknown, unknown_raw = refuse(7, "get_mesh_scan_reports", {"object_names": ["NoSuchMesh"]})
    wrong, wrong_raw = refuse(8, "get_mesh_scan_reports", {"object_names": [EMPTY]})
    empty, empty_raw = refuse(9, "get_mesh_scan_reports", {"object_names": []})
    mcp_check(
        result, "E_refusals_name_the_input",
        unknown_raw.get("isError") is True
        and "NoSuchMesh" in (unknown.get("message") or "")
        and wrong_raw.get("isError") is True
        and EMPTY in (wrong.get("message") or "")
        and empty_raw.get("isError") is True
        and "object_names" in (empty.get("message") or ""),
        {"unknown": unknown, "wrong": wrong, "empty": empty},
    )

    # ----- F. a repeated name is read once -------------------------
    call(10, "scan_meshes", {"object_names": [CLEAN]})
    f = call(11, "get_mesh_scan_reports", {"object_names": [CLEAN, CLEAN]})
    mcp_check(
        result, "F_repeated_name_is_read_once",
        len(f.get("reports") or []) == 1
        and (f["reports"][0] or {}).get("object") == CLEAN
        and f.get("unscanned") == [],
        {"read": f},
    )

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
    if result.get("errors"):
        return r.failed(result["errors"])
    return r.report_named_checks(result.get("checks", {}))
