"""Show a graph that transfers, runs and fetches (``--action`` of capture.sh)."""

import sys

import bpy

addon = "bl_ext.user_default.ppf_contact_solver."
nodes = sys.modules[addon + "nodes.tree"]
registry = sys.modules[addon + "mcp.decorators"].get_handler_registry()


def node(id, type, x, y, props=None, **values):
    return {"id": id, "type": type, "props": props or {}, "values": values, "location": [x, y]}


graph = {
    "nodes": [
        node("Transfer", "action", 0, 0, {"tool": "transfer_data"}),
        node("Run", "action", 260, 0, {"tool": "run_simulation"}),
        node("Fetch", "action", 520, 0, {"tool": "fetch_animation"}),
        node("Solver Output", "output", 780, 0),
    ],
    "links": [["Transfer.then", "Run.after"], ["Run.then", "Fetch.after"],
              ["Fetch.then", "Solver Output.actions"]],
}
registry["create_node_graph"]["func"]({"name": "Actions"})
registry["set_node_graph"]["func"]({"name": "Actions", "graph": graph})


def region(area, kind):
    return next(r for r in area.regions if r.type == kind)


window = bpy.context.window_manager.windows[0]
area = max(window.screen.areas, key=lambda a: a.width * a.height)
area.ui_type = nodes.TREE_ID
area.spaces.active.node_tree = nodes.find_tree("Actions")
area.spaces.active.show_region_ui = True
with bpy.context.temp_override(window=window, area=area, region=region(area, "WINDOW")):
    bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=2)
region(area, "UI").active_panel_category = "Solver"
with bpy.context.temp_override(window=window, area=area, region=region(area, "WINDOW"),
                               space_data=area.spaces.active):
    bpy.ops.node.select_all(action="DESELECT")
    bpy.ops.node.view_all()
