"""Show an example's node graph in the node editor (``--action`` of capture.sh)."""

import sys

import bpy

addon = "bl_ext.user_default.ppf_contact_solver."
examples = sys.modules[addon + "ui.examples"]
nodes = sys.modules[addon + "nodes.tree"]
entry = next(e for e in examples._load_catalog() if e.key == "noodle")
examples.populate_example(bpy.context, entry, {}, "NEW", "NODES")


def region(area, kind):
    return next(r for r in area.regions if r.type == kind)


window = bpy.context.window_manager.windows[0]
area = max(window.screen.areas, key=lambda a: a.width * a.height)
area.ui_type = nodes.TREE_ID
area.spaces.active.node_tree = nodes.scene_nodes().tree
area.spaces.active.show_region_ui = True
with bpy.context.temp_override(window=window, area=area, region=region(area, "WINDOW")):
    bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=2)
region(area, "UI").active_panel_category = "Solver"
with bpy.context.temp_override(window=window, area=area, region=region(area, "WINDOW"),
                               space_data=area.spaces.active):
    bpy.ops.ppf_nodes.check()
    bpy.ops.node.select_all(action="DESELECT")
    bpy.ops.node.view_all()
