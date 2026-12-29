# File: scenarios/bl_mcp_remove_selection_like_panel.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Removing a row over MCP against the panel's Remove button, on the same list:
# the row selected afterwards, and the viewport refresh that follows an add.
#
# The panel's Remove acts on the selected row and leaves the selection on the
# row that slid into its place. A tool names the row, so it is "select that
# row, then Remove" (selected_row's convention). remove_invisible_collider and
# remove_merge_pair clamped the row selected BEFORE the call instead, so
# removing an earlier row left the selection one row past where the panel
# leaves it, on the neighbour of the row the artist had picked.
# add_merge_pair also never reached the overlay refresh it was written to run
# (the call sat after its return).
#
# Assertions:
#   A. ``collider_remove_selects_like_panel`` -- four colliders, the panel's
#      Remove on row 1 and the tool's remove of row 1 (row 3 selected before)
#      leave the same selected row, 1.
#   B. ``merge_pair_remove_selects_like_panel`` -- the same for three pairs
#      removed at row 0, with row 2 selected before.
#   C. ``add_merge_pair_refreshes_overlays`` -- the overlay version moves.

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

_rid = [600]


def call(name, args=None):
    _rid[0] += 1
    payload, _raw = mcp_tool(pkg, url, name, args or {}, request_id=_rid[0])
    return payload


try:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    for i, name in enumerate(("A", "B", "C", "D")):
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=2, y_subdivisions=2, size=1,
                                        location=(i * 2, 0, 0))
        bpy.context.object.name = name

    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    state = bpy.context.scene.zozo_contact_solver.state

    group = call("create_group")["group_uuid"]
    call("set_group_type", {"group_uuid": group, "type": "SHELL"})
    call("add_objects_to_group", {"group_uuid": group,
                                  "object_names": ["A", "B", "C", "D"]})

    # ----- A --------------------------------------------------------
    def fill_colliders():
        call("clear_invisible_colliders")
        for z in range(4):
            call("add_invisible_wall", {"position": [0, 0, z], "normal": [0, 0, 1]})

    fill_colliders()
    state.invisible_colliders_index = 1
    bpy.ops.scene.remove_invisible_collider()
    panel = (state.invisible_colliders_index,
             [c.name for c in state.invisible_colliders])
    fill_colliders()
    selected_before = state.invisible_colliders_index
    reply = call("remove_invisible_collider", {"index": 1})
    tool = (state.invisible_colliders_index,
            [c.name for c in state.invisible_colliders])
    mcp_check(result, "A_collider_remove_selects_like_panel",
              reply.get("status") == "success" and selected_before == 3
              and panel == tool and panel[0] == 1,
              {"panel": panel, "tool": tool, "selected_before": selected_before})
    call("clear_invisible_colliders")

    # ----- B --------------------------------------------------------
    def fill_pairs():
        call("clear_merge_pairs")
        for other in ("B", "C", "D"):
            call("add_merge_pair", {"object_a": "A", "object_b": other})

    fill_pairs()
    state.merge_pairs_index = 0
    bpy.ops.object.remove_merge_pair()
    panel = (state.merge_pairs_index,
             [(p.object_a, p.object_b) for p in state.merge_pairs])
    fill_pairs()
    selected_before = state.merge_pairs_index
    reply = call("remove_merge_pair", {"object_a": "A", "object_b": "B"})
    tool = (state.merge_pairs_index,
            [(p.object_a, p.object_b) for p in state.merge_pairs])
    mcp_check(result, "B_merge_pair_remove_selects_like_panel",
              reply.get("status") == "success" and selected_before == 2
              and panel == tool and panel[0] == 0,
              {"panel": panel, "tool": tool, "selected_before": selected_before})

    # ----- C --------------------------------------------------------
    call("clear_merge_pairs")
    version = state.overlay_version
    added = call("add_merge_pair", {"object_a": "A", "object_b": "B"})
    mcp_check(result, "C_add_merge_pair_refreshes_overlays",
              added.get("status") == "success" and state.overlay_version > version,
              {"before": version, "after": state.overlay_version})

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
