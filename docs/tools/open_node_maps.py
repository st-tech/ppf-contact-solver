"""Show the weight-maps example: its graph beside the cloths it colors (``--action`` of capture.sh)."""

import importlib
import sys

import bpy
from mathutils import Euler

addon = "bl_ext.user_default.ppf_contact_solver."
examples = sys.modules[addon + "ui.examples"]
nodes = sys.modules[addon + "nodes.tree"]
view_of = importlib.import_module(addon + "nodes.map_view")
entry = next(e for e in examples._load_catalog() if e.key == "weight-maps")
examples.populate_example(bpy.context, entry, {}, "NEW", "NODES")
tree = nodes.scene_nodes().tree
window = bpy.context.window_manager.windows[0]


def arrange():
    graph, view = sorted(sorted(window.screen.areas, key=lambda a: -a.width * a.height)[:2], key=lambda a: a.x)
    view.ui_type = "VIEW_3D"
    view.spaces.active.show_region_ui = False
    view.spaces.active.overlay.show_overlays = False
    look = view.spaces.active.region_3d
    look.view_perspective = "PERSP"
    look.view_rotation = Euler((0.45, 0.0, 0.0)).to_quaternion()
    look.view_location, look.view_distance = (0.7, -0.75, 0.3), 4.6
    graph.ui_type = nodes.TREE_ID
    graph.spaces.active.node_tree = tree
    graph.spaces.active.show_region_ui = False
    # An editor just made looks at the origin, so two of the maps are moved there.
    seen = [n for n in tree.nodes if n.name.startswith(("Image", "Hem", "Checker", "Open Edge"))]
    left, top = min(n.location.x for n in seen), max(n.location.y for n in seen)
    for node in tree.nodes:
        node.location.x += -532 - left
        node.location.y += 700 - top
        node.select = False
    view_of.show(tree, "bend")
    bpy.app.timers.register(lambda: zoom_out(graph), first_interval=0.5)


def zoom_out(graph):
    """Fit all four columns of the graph into its half of the window."""
    region = next(r for r in graph.regions if r.type == "WINDOW")
    with bpy.context.temp_override(window=window, area=graph, region=region):
        bpy.ops.view2d.zoom_out()


# The UV workspace has two editors side by side. The switch waits for the event loop.
window.workspace = bpy.data.workspaces["UV Editing"]
bpy.app.timers.register(arrange, first_interval=0.01)
