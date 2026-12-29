"""A node editor showing a graph whose actions Run Actions asks about."""

import sys

import bpy

addon = "bl_ext.user_default.ppf_contact_solver."
nodes = sys.modules[addon + "nodes.tree"]
registry = sys.modules[addon + "mcp.decorators"].get_handler_registry()


def node(id, type, x, y, props=None, **values):
    return {"id": id, "type": type, "props": props or {}, "values": values, "location": [x, y]}


graph = {
    "nodes": [
        node("Host", "connection", 0, -200, server_type="CUSTOM", host="solver.example.com", username="user"),
        node("Script", "action", 0, 0, {"tool": "run_python_script"}, code="print('start')"),
        node("Connect", "action", 260, 0, {"tool": "connect"}),
        node("Run", "action", 520, 0, {"tool": "run_simulation"}),
        node("Solver Output", "output", 780, 0),
    ],
    "links": [["Host.scene", "Solver Output.scene"], ["Script.then", "Connect.after"],
              ["Connect.then", "Run.after"], ["Run.then", "Solver Output.actions"]],
}
# The dialog shows the values the graph replaces: none from this machine.
models = sys.modules[addon + "models.groups"]
models.get_addon_data(bpy.context.scene).ssh_state.key_path = "~/.ssh/id_ed25519"
registry["create_node_graph"]["func"]({"name": "Review"})
registry["set_node_graph"]["func"]({"name": "Review", "graph": graph})


window = bpy.context.window_manager.windows[0]
view = next(a for a in window.screen.areas if a.type == "VIEW_3D")
with bpy.context.temp_override(window=window, area=view):
    bpy.ops.screen.area_split(direction="VERTICAL", factor=0.25)
area = max((a for a in window.screen.areas if a.type == "VIEW_3D"), key=lambda a: a.width)
area.ui_type = nodes.TREE_ID
area.spaces.active.node_tree = nodes.find_tree("Review")
area.spaces.active.show_region_ui = False
