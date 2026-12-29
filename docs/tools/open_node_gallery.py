"""Show every node of some categories, as added (``--action`` of capture.sh).

``PPF_NODE_CATEGORIES`` names them, separated by commas; ``PPF_NODE_COLUMNS``
is the number of columns.
"""

import os
import sys

import bpy

addon = "bl_ext.user_default.ppf_contact_solver."
nodes = sys.modules[addon + "nodes.tree"]
catalog = sys.modules[addon + "nodes.facts"].catalog()
wanted = os.environ["PPF_NODE_CATEGORIES"].split(",")
columns = int(os.environ.get("PPF_NODE_COLUMNS", "4"))

tree = bpy.data.node_groups.new(wanted[0], nodes.TREE_ID)
made = [tree.nodes.new(nodes.NODE_PREFIX + t.id)
        for name in wanted for t in catalog.types.values() if t.category == name]

# The Objects node is shown holding two objects, as it is used.
names = [n for n in made if n.type_id == "objects"]
if names:
    for at, name in enumerate(("Shirt", "Skirt")):
        bpy.ops.mesh.primitive_grid_add(size=1, location=(2 * at, 0, 1))
        bpy.context.object.name = name
    sys.modules[addon + "nodes.pickers"].set_names(names[0], ["Shirt", "Skirt"])

window = bpy.context.window_manager.windows[0]
area = max(window.screen.areas, key=lambda a: a.width * a.height)
area.ui_type = nodes.TREE_ID
area.spaces.active.node_tree = tree
area.spaces.active.show_region_ui = False
region = next(r for r in area.regions if r.type == "WINDOW")


def redraw():
    with bpy.context.temp_override(window=window, area=area, region=region):
        bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=2)


redraw()
# Each node goes under the shortest column, so the sheet stays compact.
width = max(n.width for n in made) + 30
heights = [0.0] * columns
for node in made:
    at = heights.index(min(heights))
    node.location = (at * width, -heights[at])
    node.select = False
    heights[at] += node.dimensions.y / bpy.context.preferences.system.ui_scale + 30
redraw()
with bpy.context.temp_override(window=window, area=area, region=region,
                               space_data=area.spaces.active):
    bpy.ops.node.view_all()
