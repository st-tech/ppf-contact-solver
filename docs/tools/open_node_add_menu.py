"""Open the node editor's Add menu (``--action`` of capture.sh)."""

import sys

import bpy

addon = "bl_ext.user_default.ppf_contact_solver."
nodes = sys.modules[addon + "nodes.tree"]
window = bpy.context.window_manager.windows[0]
area = next(a for a in window.screen.areas if a.ui_type == nodes.TREE_ID)
region = next(r for r in area.regions if r.type == "WINDOW")
x, y = region.x + region.width // 3, region.y + region.height * 3 // 4
window.cursor_warp(x, y)


def open_menu():
    with bpy.context.temp_override(window=window, area=area, region=region,
                                   space_data=area.spaces.active):
        bpy.ops.wm.call_menu(name="NODE_MT_add")


bpy.app.timers.register(open_menu, first_interval=0.05)
