"""Show one worked example graph (``--action`` of capture.sh).

``PPF_NODE_EXAMPLE`` names it: ``varies``, ``pin``, ``check``, ``error``,
``scene`` or ``force``.
"""

import os
import sys

import bpy

addon = "bl_ext.user_default.ppf_contact_solver."
nodes = sys.modules[addon + "nodes.tree"]
registry = sys.modules[addon + "mcp.decorators"].get_handler_registry()
which = os.environ["PPF_NODE_EXAMPLE"]


def node(id, type, x, y, props=None, **values):
    return {"id": id, "type": type, "props": props or {}, "values": values, "location": [x, y]}


def group(x, y, material=True):
    rows = [node("Objects", "objects", x - 300, y + 110, names="Shirt, Skirt"),
            node("Group", "group", x, y), node("Solver Output", "output", x + 280, y)]
    links = [["Objects.objects", "Group.objects"], ["Group.group", "Solver Output.groups"]]
    return rows, links


for at, name in enumerate(("Shirt", "Skirt")):
    bpy.ops.mesh.primitive_grid_add(size=1, location=(2 * at, 0, 1))
    bpy.context.object.name = name

rows, links = group(0, 0)
if which == "varies":
    rows += [node("Friction", "expression", -720, -150, {"expression": "0.1 + 0.3 * index", "variables": ""}),
             node("Material", "material", -320, -110, friction=0.1)]
    links += [["Friction.value", "Material.friction"], ["Material.material", "Group.material"]]
elif which == "pin":
    rows += [node("Pin", "pin", -280, -200, {"source": "SELECTION"}, selection=False),
             node("Top", "expression", -680, -180, {"expression": "v > 0.9", "variables": ""}),
             node("Spin", "pin_operation", -590, -360, {"op_type": "SPIN"},
                  frame_start=1, frame_end=60, spin_angular_velocity=180.0)]
    links += [["Top.value", "Pin.selection"], ["Spin.operation", "Pin.operations"],
              ["Pin.pin", "Group.pins"]]
elif which == "check":
    rows += [node("Material", "material", -280, -80, friction=0.3, bend=20.0)]
    links += [["Material.material", "Group.material"]]
elif which == "error":
    rows += [node("Material", "material", -280, -80, {"object_type": "SOLID"})]
    links += [["Material.material", "Group.material"]]
elif which == "scene":
    rows = [node("Wall", "wall", 0, 0, position=[0, 0, -0.5]),
            node("Sphere", "sphere", 0, -340, position=[0, 0, 0], radius=0.4),
            node("Wind", "dynamic_parameter", 0, -620, {"param_type": "WIND"}),
            node("Wind Keys", "keyframes", -300, -620, {"kind": "FLOAT"}, keys="1: 0, 60: 5"),
            node("Save", "checkpoints", 0, -920, frames="30, 60-120:10"),
            node("Solver Output", "output", 320, -340)]
    links = [[f"{n}.scene", "Solver Output.scene"] for n in ("Wall", "Sphere", "Wind", "Save")]
    links += [["Wind Keys.value", "Wind.wind_strength"]]

elif which == "force":
    rows, links = [node("Solver Output", "output", 0, 0)], []

registry["create_node_graph"]["func"]({"name": "Setup"})
made = registry["set_node_graph"]["func"]({"name": "Setup", "graph": {"nodes": rows, "links": links}})
if made.get("status") != "success":
    raise RuntimeError(f"the graph was refused: {made}")

if which == "force":
    registry["edit_node_graph"]["func"]({"name": "Setup", "edits": [{"op": "recipe", "recipe": "gust"}]})
    # Laid out by hand: each column feeds the next.
    places = {"Position": (0, 0), "Axes": (230, 0), "Time": (230, -160), "Flutter": (230, -270), "Front": (470, 0),
              "Push": (850, 0), "Force": (1090, 0), "Solver Output": (1330, 0)}
    for name, at in places.items():
        nodes.find_tree("Setup").nodes[name].location = at

window = bpy.context.window_manager.windows[0]
area = max(window.screen.areas, key=lambda a: a.width * a.height)
area.ui_type = nodes.TREE_ID
area.spaces.active.node_tree = nodes.find_tree("Setup")
area.spaces.active.show_region_ui = which == "check"


def region(kind):
    return next(r for r in area.regions if r.type == kind)


if which == "error":
    tree = nodes.find_tree("Setup")
    tree.nodes["Group"].width = 340
    tree.nodes["Solver Output"].location.x += 220
with bpy.context.temp_override(window=window, area=area, region=region("WINDOW")):
    bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=2)
if which == "check":
    region("UI").active_panel_category = "Solver"
with bpy.context.temp_override(window=window, area=area, region=region("WINDOW"),
                               space_data=area.spaces.active):
    if which in ("check", "error"):
        try:
            bpy.ops.ppf_nodes.check()
        except RuntimeError:
            pass  # an operator that reports an error raises; the node shows it
    bpy.ops.node.select_all(action="DESELECT")
    bpy.ops.node.view_all()
    if which == "check":
        bpy.ops.view2d.pan(deltax=170)  # clear of the sidebar
