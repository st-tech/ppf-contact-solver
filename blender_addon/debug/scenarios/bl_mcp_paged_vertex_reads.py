# File: scenarios/bl_mcp_paged_vertex_reads.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# get_object_vertices answers a page, never the whole mesh: one call used to
# build a 187 MB reply on Blender's main thread for a million-vertex mesh.
#
# Assertions:
#   A. ``a_page_over_the_cap_is_refused`` -- limit above MAX_VERTEX_ROWS is
#      refused by name with nothing listed, the cap itself is taken, and
#      tools/list states the same maximum.
#   B. ``pages_cover_the_mesh_in_order`` -- offset/limit pages put side by
#      side are the mesh's vertices in index order, count and centroid
#      unchanged from page to page.
#   C. ``positions_are_world_positions`` -- a rotated, scaled, moved object
#      reads as matrix_world @ co, in Object Mode and in Edit Mode (selected).
#   D. ``average_edge_length_matches_the_edges`` -- the bulk edge-length
#      read equals the sum over the mesh's edges in world space.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

BACKENDS = ("real",)

NEEDS_BLENDER = True

# headless-ok: nothing here needs a window; Edit Mode is entered by mode_set.

PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
result.setdefault("errors", [])
result.setdefault("checks", {})
_rid = [5100]


def call(name, args=None):
    _rid[0] += 1
    payload, _raw = mcp_tool(pkg, url, name, args or {}, request_id=_rid[0])
    return payload


try:
    import mathutils
    limits = __import__(pkg + ".core.limits", fromlist=["MAX_VERTEX_ROWS"])
    cap = limits.MAX_VERTEX_ROWS
    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port

    n = 120
    mesh = bpy.data.meshes.new("PagedMesh")
    mesh.from_pydata([(i * 0.5, (i % 7) * 0.25, (i % 5) * 0.125) for i in range(n)],
                     [(i, i + 1) for i in range(n - 1)], [])
    obj = bpy.data.objects.new("Paged", mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.location = (1.0, -2.0, 3.0)
    obj.rotation_euler = (0.3, 0.5, 0.7)
    obj.scale = (1.5, 0.5, 2.0)
    bpy.context.view_layer.update()

    # ----- A --------------------------------------------------------
    over = call("get_object_vertices", {"object_name": "Paged", "limit": cap + 1})
    at = call("get_object_vertices", {"object_name": "Paged", "limit": cap})
    schema = {t["name"]: t for t in __import__(
        pkg + ".mcp.tool_schemas", fromlist=["get_tools_list"]).get_tools_list()}
    stated = schema["get_object_vertices"]["inputSchema"]["properties"]["limit"]
    mcp_check(result, "A_a_page_over_the_cap_is_refused",
              over.get("status") == "error" and str(cap) in over.get("message", "")
              and "vertices" not in over
              and at.get("status") == "success" and at["count"] == n
              and stated.get("maximum") == cap,
              {"over": over, "at_count": at.get("count"), "stated": stated})

    # ----- B --------------------------------------------------------
    pages = [call("get_object_vertices", {"object_name": "Paged", "offset": o, "limit": 50})
             for o in (0, 50, 100)]
    rows = [row for p in pages for row in p["vertices"]]
    mcp_check(result, "B_pages_cover_the_mesh_in_order",
              [row["index"] for row in rows] == list(range(n))
              and len({p["count"] for p in pages}) == 1
              and len({tuple(p["centroid"]) for p in pages}) == 1,
              {"counts": [p["count"] for p in pages], "rows": len(rows)})

    # ----- C --------------------------------------------------------
    matrix = obj.matrix_world.copy()

    def worst(rows_):
        return max(
            (mathutils.Vector(row["position"]) - matrix @ mesh.vertices[row["index"]].co).length
            for row in rows_)

    object_error = worst(rows)
    centroid = [sum(row["position"][a] for row in rows) / n for a in range(3)]
    centroid_error = max(abs(centroid[a] - pages[0]["centroid"][a]) for a in range(3))
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    import bmesh
    bm = bmesh.from_edit_mesh(mesh)
    for v in bm.verts:
        v.select = v.index in (3, 9, 77)
    bmesh.update_edit_mesh(mesh)
    edit = call("get_object_vertices", {"object_name": "Paged", "selected": True})
    bpy.ops.object.mode_set(mode="OBJECT")
    edit_error = worst(edit.get("vertices", []))
    mcp_check(result, "C_positions_are_world_positions",
              object_error < 1e-4 and centroid_error < 1e-4
              and [row["index"] for row in edit.get("vertices", [])] == [3, 9, 77]
              and edit_error < 1e-4,
              {"object_error": object_error, "centroid_error": centroid_error,
               "edit": edit})

    # ----- D --------------------------------------------------------
    reply = call("get_average_edge_length", {"object_name": "Paged"})
    expected = sum(
        (matrix @ mesh.vertices[e.vertices[1]].co
         - matrix @ mesh.vertices[e.vertices[0]].co).length
        for e in mesh.edges) / len(mesh.edges)
    got = reply.get("average_edge_length", -1.0)
    mcp_check(result, "D_average_edge_length_matches_the_edges",
              reply.get("status") == "success" and abs(got - expected) < 1e-4 * expected,
              {"got": got, "expected": expected})

    # ----- E: a repeated index is one vertex ---------------------
    once = call("get_object_vertices", {"object_name": "Paged", "indices": [5, 9]})
    twice = call("get_object_vertices", {"object_name": "Paged", "indices": [5, 9, 5, 5]})
    mcp_check(result, "E_a_repeated_index_is_one_vertex",
              once.get("status") == "success" and twice.get("status") == "success"
              and twice["count"] == 2 and twice["vertices"] == once["vertices"]
              and twice["centroid"] == once["centroid"],
              {"once": once, "twice": twice})

    mcp_mod.stop_mcp_server()

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""

_DRIVER_TEMPLATE = (
    ml.MCP_LIB + "\nimport re, time, traceback\n" + _DRIVER_BODY)


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 120.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
