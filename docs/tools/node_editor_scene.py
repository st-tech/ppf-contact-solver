"""A node editor beside the 3D View, set up before the shot's baseline.

The 3D View is split, because capture.sh needs one to stay on screen.
"""

import sys

import bpy

nodes = sys.modules["bl_ext.user_default.ppf_contact_solver.nodes.tree"]
window = bpy.context.window_manager.windows[0]
view = next(a for a in window.screen.areas if a.type == "VIEW_3D")
with bpy.context.temp_override(window=window, area=view):
    bpy.ops.screen.area_split(direction="VERTICAL", factor=0.25)
area = max((a for a in window.screen.areas if a.type == "VIEW_3D"), key=lambda a: a.width)
area.ui_type = nodes.TREE_ID
area.spaces.active.node_tree = bpy.data.node_groups.new("Setup", nodes.TREE_ID)
area.spaces.active.show_region_ui = False
