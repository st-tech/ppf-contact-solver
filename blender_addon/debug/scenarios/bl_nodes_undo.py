# File: scenarios/bl_nodes_undo.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What the node editor does around an edit, in a real window.
#
#   A. undo_walks_back_with_auto_apply: each Undo goes one step further back
#      through the graph and the scene. Auto Apply does not apply it again.
#   B. redo_walks_forward_again.
#   C. the_starter_nodes_are_in_view.
#   D. a_failed_run_is_shown_whole: the sidebar wraps the message and offers
#      the failed node.
#   E. the_connection_panel_names_the_graph: only while a wired Connection node
#      is in the graph that sets the scene.
#
# Pure UI scenario: no server, no solver.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)
NEEDS_EVENT_LOOP = True

_CHECKS = (
    "A_undo_walks_back_with_auto_apply",
    "B_redo_walks_forward_again",
    "C_the_starter_nodes_are_in_view",
    "D_a_failed_run_is_shown_whole",
    "E_the_connection_panel_names_the_graph",
)

_DRIVER_BODY = r"""
try:
    sheets(1)
    tree_mod, editor, actions = mod("nodes.tree"), mod("nodes.editor"), mod("nodes.actions")
    window = bpy.context.window_manager.windows[0]
    area = max(window.screen.areas, key=lambda a: a.width * a.height)
    area.ui_type = tree_mod.TREE_ID
    space = area.spaces.active
    space.show_region_ui = True

    def here():
        region = next(r for r in area.regions if r.type == "WINDOW")
        return bpy.context.temp_override(window=window, area=area, region=region, space_data=space)

    class Recorder:
        # A layout that keeps what a draw function says and offers.
        def __init__(self, said=None):
            self.__dict__["said"] = [] if said is None else said

        def __getattr__(self, name):
            def call(*args, **kwargs):
                made = Recorder(self.said)
                if name == "label":
                    self.said.append(("label", kwargs.get("text", "")))
                elif name == "operator":
                    self.said.append(("operator", args[0], made))
                return made
            return call

    def grip():
        value = must("get_group_material_properties", group_uuid=groups()["One"]["uuid"])["properties"]["friction"]
        return round(value["value"] if isinstance(value, dict) else value, 3)

    def friction():
        inputs = bpy.data.node_groups["G"].nodes["m"].inputs
        return next(s for s in inputs if s.identifier == "friction")

    def both():
        return [round(friction().value, 3), grip()]

    def push(name):
        with here():
            bpy.ops.ed.undo_push(message=name)

    graph("G", [node("o", "objects", names="Cloth0"), node("m", "material", friction=0.5),
                node("g", "group", name="One")],
          [("o.objects", "g.objects"), ("m.material", "g.material"), ("g.group", "Setup.groups")])
    must("apply_node_graph", name="G")

    def rest():
        bpy.data.node_groups["G"].auto_apply = True
        yield 1.0
        push("ready")
        for value in (0.2, 0.4):
            friction().value = value
            push("edit")
            yield 1.2
        seen = []
        for _ in range(4):
            with here():
                bpy.ops.ed.undo()
            yield 1.2
            seen.append(both())
        record("A_undo_walks_back_with_auto_apply",
               seen == [[0.4, 0.2], [0.2, 0.2], [0.2, 0.5], [0.5, 0.5]], {"graph_and_scene": seen})
        seen = []
        for _ in range(4):
            with here():
                if bpy.ops.ed.redo.poll():
                    bpy.ops.ed.redo()
            yield 1.2
            seen.append(both())
        record("B_redo_walks_forward_again",
               seen == [[0.2, 0.5], [0.2, 0.2], [0.4, 0.2], [0.4, 0.4]], {"graph_and_scene": seen})

        bpy.data.node_groups["G"].auto_apply = False
        space.node_tree = bpy.data.node_groups.new("Fresh", tree_mod.TREE_ID)
        yield 0.3
        with here():
            bpy.ops.ppf_nodes.add_starter()
        yield 0.5
        with here():
            bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=2)
        region = next(r for r in area.regions if r.type == "WINDOW")
        scale = bpy.context.preferences.system.ui_scale
        outside = []
        for n in space.node_tree.nodes:
            x, y = n.location_absolute.x * scale, n.location_absolute.y * scale
            for corner in ((x, y), (x + n.dimensions.x, y - n.dimensions.y)):
                px, py = region.view2d.view_to_region(*corner, clip=False)
                if not (0 <= px <= region.width and 0 <= py <= region.height):
                    outside.append(n.name)
        record("C_the_starter_nodes_are_in_view", not outside and len(space.node_tree.nodes) == 4,
               {"outside": outside})

        graph("R", [node("send", "action", {"tool": "transfer_data"})], [("send.then", "Setup.actions")])
        tree = bpy.data.node_groups["R"]
        space.node_tree = tree
        actions.start(tree)
        for _ in range(100):
            yield 0.1
            if actions.status()["state"] != "RUNNING":
                break
        layout = Recorder()
        side = next(r for r in area.regions if r.type == "UI")
        with bpy.context.temp_override(window=window, area=area, region=side, space_data=space):
            editor.NODES_PT_Setup.draw(type("Panel", (), {"layout": layout})(), bpy.context)
        shown = [row[2].__dict__.get("node") for row in layout.said
                 if row[0] == "operator" and row[1] == "ppf_nodes.show_node"]
        lines = " ".join(row[1] for row in layout.said if row[0] == "label")
        message = actions.status()["message"]
        record("D_a_failed_run_is_shown_whole",
               actions.status()["state"] == "FAILED" and "send" in shown
               and " ".join(message.split()) in lines, {"shown": shown, "message": message})

        graph("C", [node("c", "connection")], [("c.scene", "Setup.scene")])

        def said():
            layout = Recorder()
            fake = type("Context", (), {
                "scene": bpy.context.scene, "preferences": bpy.context.preferences,
                "region": type("Region", (), {"width": 300})()})()
            editor.draw_connection_notice(layout, fake)
            return " ".join(row[1] for row in layout.said if row[0] == "label")
        other = said()
        tree_mod.scene_nodes().tree = bpy.data.node_groups["C"]
        wired = said()
        tree = bpy.data.node_groups["C"]
        tree.links.remove(tree.links[0])
        record("E_the_connection_panel_names_the_graph",
               other == "" and "'C'" in wired and said() == "", {"other": other, "wired": wired})
    steps = rest()

    def advance():
        try:
            return next(steps)
        except StopIteration:
            pass
        except Exception as exc:
            failed(exc)
        return None

    DEFERRED = advance
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS)
