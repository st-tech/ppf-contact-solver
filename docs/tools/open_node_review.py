"""Open the dialog Run Actions asks with (``--action`` of capture.sh)."""

import sys

import bpy

nodes = sys.modules["bl_ext.user_default.ppf_contact_solver.nodes.tree"]
window = bpy.context.window_manager.windows[0]
area = next(a for a in window.screen.areas if a.ui_type == nodes.TREE_ID)
region = next(r for r in area.regions if r.type == "WINDOW")
window.cursor_warp(region.x + region.width // 2, region.y + region.height * 3 // 4)


def ask():
    with bpy.context.temp_override(window=window, area=area, region=region, space_data=area.spaces.active):
        bpy.ops.ppf_nodes.run_actions("INVOKE_DEFAULT")


bpy.app.timers.register(ask, first_interval=0.05)
