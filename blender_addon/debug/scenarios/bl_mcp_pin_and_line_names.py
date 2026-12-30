# File: scenarios/bl_mcp_pin_and_line_names.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Names a later call could not address are not stored. Judged by what Blender
# holds afterwards.
#
#   A. rename_refused_writes_nothing: a pin renamed to a name holding "][" is
#      refused with the vertex group and the pin as they were.
#   B. pin_refused: such a vertex group is not pinned, over MCP or the panel's
#      Add.
#   C. blank_line_name_refused: set_stitch_line refuses a name of spaces.
#   D. line_name_stripped: a renamed line is stored as add_stitch_line stores
#      one, so that call replaces it; the panel's field does the same.
#   E. preset_case: set_stitch_line takes a preset as add_stitch_line does.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

BACKENDS = ("real",)
NEEDS_BLENDER = True
# macOS runners block loopback HTTP to Blender's in-process MCP server.
PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
import traceback

import bmesh

result.setdefault("errors", [])
result.setdefault("checks", {})

_rid = [900]


def call(name, args=None):
    _rid[0] += 1
    payload, _raw = mcp_tool(pkg, url, name, args or {}, request_id=_rid[0])
    return payload


try:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=4, y_segments=4, size=0.5)
    mesh = bpy.data.meshes.new("A")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("A", mesh)
    scene.collection.objects.link(obj)

    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    call("clear_solver")
    group = call("create_group", {"type": "SHELL"})["group_uuid"]
    call("add_objects_to_group", {"group_uuid": group, "object_names": ["A"]})
    call("create_vertex_group", {"object_name": "A", "name": "p", "indices": [0, 1]})
    call("add_pin_vertex_group", {"group_uuid": group, "vertex_group_identifier": "A::p"})
    groups = __import__(pkg + ".models.groups", fromlist=["x"])

    def state():
        g = next(groups.iterate_active_object_groups(scene))
        return ([v.name for v in obj.vertex_groups], [p.name for p in g.pin_vertex_groups])

    before = state()
    renamed = call("rename_pin_vertex_group", {
        "group_uuid": group, "vertex_group_identifier": "A::p", "new_name": "x][y"})
    mcp_check(result, "A_rename_refused_writes_nothing",
              renamed.get("status") == "error" and "][" in renamed.get("message", "")
              and state() == before,
              {"renamed": renamed, "before": before, "after": state()})

    obj.vertex_groups.new(name="x][y").add([2], 1.0, "REPLACE")
    before = state()
    pinned = call("add_pin_vertex_group", {"group_uuid": group, "vertex_group_identifier": "A::x][y"})
    g = next(groups.iterate_active_object_groups(scene))
    scene_slot = groups.get_group_slot_index(scene, g.uuid)
    g.pin_vertex_group_items = "[A][x][y]"
    try:
        pressed = bpy.ops.object.add_pin_vertex_group(group_index=scene_slot)
    except RuntimeError as exc:
        pressed = str(exc)
    mcp_check(result, "B_pin_refused",
              pinned.get("status") == "error" and "][" in pinned.get("message", "")
              and "][" in str(pressed) and state() == before,
              {"pinned": pinned, "pressed": str(pressed), "after": state()})

    call("add_stitch_line", {"object_name": "A", "edges": [[0, 1]], "name": "seam"})

    def names():
        return [item.name for item in obj.ppf_stitch_lines]

    blank = call("set_stitch_line", {"object_name": "A", "line": "seam", "new_name": "   "})
    mcp_check(result, "C_blank_line_name_refused",
              blank.get("status") == "error" and names() == ["seam"],
              {"blank": blank, "names": names()})

    moved = call("set_stitch_line", {"object_name": "A", "line": "seam", "new_name": " hem "})
    stored = names()
    call("add_stitch_line", {"object_name": "A", "edges": [[5, 6]], "name": "hem"})
    after_add = names()
    obj.ppf_stitch_lines[0].name = "  cuff "
    typed = names()
    obj.ppf_stitch_lines[0].name = "  "
    mcp_check(result, "D_line_name_stripped",
              moved.get("line") == "hem" and stored == ["hem"] and after_add == ["hem"]
              and typed == ["cuff"] and names() == ["Line 1"],
              {"moved": moved, "stored": stored, "after_add": after_add,
               "typed": typed, "blank_typed": names()})

    cased = call("set_stitch_line", {"object_name": "A", "line": "Line 1", "preset": "gather"})
    mcp_check(result, "E_preset_case",
              cased.get("status") == "success" and abs(cased.get("shorten", 0) - 0.2) < 1e-6,
              {"cased": cased})
except Exception:
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = ml.MCP_LIB + "\n" + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 120.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
