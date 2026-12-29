# File: scenarios/bl_nodes_editor.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The node editor, used as an artist uses it, in a real window.
#
#   A. every_node_and_the_panel_draw: a graph with one node of each type, all its
#      settings added, draws with no error in any draw function.
#   B. the_add_menu_lists_every_type: each category menu draws an entry per type.
#   C. add_and_remove_setting: the buttons give and take one input.
#   D. objects_from_selection: the node names the selected objects.
#   E. check_and_apply_buttons: Check writes nothing and lists the changes, Apply
#      makes them in one undo step.
#   F. a_bad_graph_marks_its_node: Check fails, and the message is on the node.
#   G. reroutes_frames_and_mute_are_read_through: a value through a reroute counts, a
#      muted node's group is not made.
#   H. auto_apply_follows_an_edit: a changed socket reaches the scene by itself,
#      and an edit that deletes a fetched animation waits.
#   I. graph_from_scene_button: opens the new graph in the editor.
#   J. disable_and_enable_reads_no_tree: Blender updates every tree while the
#      add-on registers its classes. No code of ours may read one then (it failed,
#      and sometimes crashed Blender), and each tree keeps its settings.
#   K. the_new_graph_is_in_view: every node Graph from Scene made lies inside the editor.
#   L. pressing_again_hands_the_scene_to_the_new_graph.
#   M. auto_apply_follows_a_used_graph: an edit inside a subgraph reaches the scene.
#
# Pure UI scenario: no server, no solver.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)
NEEDS_EVENT_LOOP = True

_CHECKS = (
    "A_every_node_and_the_panel_draw",
    "B_the_add_menu_lists_every_type",
    "C_add_and_remove_setting",
    "D_objects_from_selection",
    "E_check_and_apply_buttons",
    "F_a_bad_graph_marks_its_node",
    "G_reroutes_frames_and_mute_are_read_through",
    "H_auto_apply_follows_an_edit",
    "M_auto_apply_follows_a_used_graph",
    "I_graph_from_scene_button",
    "J_disable_and_enable_reads_no_tree",
    "K_the_new_graph_is_in_view",
    "L_pressing_again_hands_the_scene_to_the_new_graph",
)

_DRIVER_BODY = r"""
try:
    sheets()
    tree_mod, editor = mod("nodes.tree"), mod("nodes.editor")
    catalog = mod("nodes.facts").catalog()
    window = bpy.context.window_manager.windows[0]
    area = max(window.screen.areas, key=lambda a: a.width * a.height)
    area.ui_type = tree_mod.TREE_ID
    space = area.spaces.active
    space.show_region_ui = True
    region = next(r for r in area.regions if r.type == "WINDOW")
    side = next(r for r in area.regions if r.type == "UI")

    def here():
        return bpy.context.temp_override(window=window, area=area, region=region, space_data=space)

    def redraw():
        with here():
            bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=2)

    # Blender prints an exception of a draw function and goes on, so each is
    # wrapped to be counted.
    drawn, broken = set(), []

    def seen(self, label, inner, *args):
        drawn.add(label or getattr(self, "type_id", "") or getattr(self, "kind", ""))
        try:
            return inner(self, *args)
        except Exception as exc:
            broken.append([str(self), repr(exc)])
            raise
    of_node, of_socket, of_panel = tree_mod._Node.draw_buttons, tree_mod._Socket.draw, editor.NODES_PT_Setup.draw

    # Blender counts a draw function's arguments, so each is spelled out.
    def draw_node(self, context, layout):
        seen(self, "", of_node, context, layout)

    def draw_socket(self, context, layout, node, text):
        seen(self, "", of_socket, context, layout, node, text)

    def draw_panel(self, context):
        seen(self, "panel", of_panel, context)
    tree_mod._Node.draw_buttons, tree_mod._Socket.draw = draw_node, draw_socket
    editor.NODES_PT_Setup.draw = draw_panel

    every = [node("n " + k, k, {"tool": "run_simulation"} if k == "action" else {}) for k in catalog.types if k != "output"]
    for at, row in enumerate(every):
        row["location"] = [60.0 * (at % 9), -40.0 * (at // 9)]
    graph("Every", every, [])
    space.node_tree = tree_mod.find_tree("Every")
    for n in space.node_tree.nodes:
        n.rebuild(tuple(s.name for s in n.addable()))
    redraw()
    side.active_panel_category = "Solver"
    with here():
        bpy.ops.node.view_all()
    redraw()
    kinds = {"FLOAT", "INT", "BOOL", "VECTOR", "STRING", "OBJECTS", "MATERIAL", "SETTING", "PIN", "GROUP", "SCENE", "FLOW"}
    record("A_every_node_and_the_panel_draw",
           set(catalog.types) <= drawn and "panel" in drawn and kinds <= drawn and not broken,
           {"undrawn": sorted((set(catalog.types) | kinds | {"panel"}) - drawn), "broken": broken[:4]})

    class Recorder:
        def __init__(self):
            self.made = []

        def operator(self, name, **kwargs):
            row = type("Row", (), {})()
            self.made.append(row)
            return row
    listed = []
    for menu in editor._menus:
        layout = Recorder()
        menu.draw(type("Menu", (), {"layout": layout})(), bpy.context)
        listed += [row.type for row in layout.made]
    record("B_the_add_menu_lists_every_type",
           sorted(listed) == sorted(tree_mod.NODE_PREFIX + k for k in catalog.types), {"listed": len(listed)})

    graph("G", [node("m", "material", {"object_type": "SHELL"}), node("g", "group", name="One")],
          [("m.material", "g.material"), ("g.group", "Setup.groups")])
    tree = tree_mod.find_tree("G")
    space.node_tree = tree
    with here():
        added = bpy.ops.ppf_nodes.add_setting(node="m", setting="friction")
        has = [s.identifier for s in tree.nodes["m"].inputs]
        removed = bpy.ops.ppf_nodes.remove_setting(node="m", socket="friction")
    record("C_add_and_remove_setting",
           added == {"FINISHED"} and "friction" in has and removed == {"FINISHED"}
           and "friction" not in [s.identifier for s in tree.nodes["m"].inputs], {"inputs": has})

    for obj in bpy.data.objects:
        obj.select_set(obj.name in ("Cloth0", "Cloth1"))
    with bpy.context.temp_override(window=window, area=area, region=region, space_data=space,
                                   selected_objects=[bpy.data.objects["Cloth0"], bpy.data.objects["Cloth1"]]):
        bpy.ops.ppf_nodes.use_selected()
    made = [n for n in tree.nodes if getattr(n, "type_id", "") == "objects"]
    picked = [[r.object.name for r in n.object_rows] for n in made]
    record("D_objects_from_selection", picked == [["Cloth0", "Cloth1"]], {"rows": picked})
    made[0].name = "o"
    edit("G", link("o.objects", "g.objects"), {"op": "set", "id": "m", "values": {"friction": 0.2}})

    with here():
        looked = bpy.ops.ppf_nodes.check()
        untouched = not groups()
        listed = [c["change"] for c in editor.checked[tree.session_uid]["changes"]]
        bpy.ops.ed.undo_push(message="before Apply")
        done = bpy.ops.ppf_nodes.apply()
    record("E_check_and_apply_buttons",
           looked == {"FINISHED"} and untouched and any("create SHELL" in c for c in listed)
           and done == {"FINISHED"} and members(groups()["One"]) == ["Cloth0", "Cloth1"], {"listed": listed})
    redraw()

    edit("G", {"op": "set", "id": "o", "values": {"names": "Nobody"}})
    try:
        with here():
            failed_check = bpy.ops.ppf_nodes.check()
    except RuntimeError as exc:
        failed_check = str(exc)
    redraw()
    marked = tree_mod.reports.get(tree.session_uid, {})
    record("F_a_bad_graph_marks_its_node", "Nobody" in str(failed_check) and "Nobody" in str(marked.get("o")) and not broken,
           {"check": str(failed_check), "marked": str(marked), "broken": broken[:4]})
    edit("G", {"op": "set", "id": "o", "values": {"names": "Cloth0, Cloth1"}},
         {"op": "add", "node": node("f", "float", value=0.45)}, {"op": "add", "node": node("o2", "objects", names="Cloth2")},
         {"op": "add", "node": node("g2", "group", name="Two")}, link("o2.objects", "g2.objects"),
         link("g2.group", "Setup.groups"))

    def socket(node_id, name, side="inputs"):
        return next(s for s in getattr(tree.nodes[node_id], side) if s.identifier == name)
    turn = tree.nodes.new("NodeReroute")
    frame = tree.nodes.new("NodeFrame")
    tree.nodes["f"].parent = frame
    tree.links.new(socket("f", "value", "outputs"), turn.inputs[0])
    tree.links.new(turn.outputs[0], socket("m", "friction"))
    tree.nodes["g2"].mute = True
    with here():
        bpy.ops.ppf_nodes.apply()

    def grip_of(name):
        value = must("get_group_material_properties", group_uuid=groups()[name]["uuid"])["properties"]["friction"]
        return round(value["value"] if isinstance(value, dict) else value, 5)

    def grip():
        return grip_of("One")
    record("G_reroutes_frames_and_mute_are_read_through", grip() == 0.45 and "Two" not in groups(),
           {"grip": grip(), "groups": sorted(groups())})

    def rest():
        tree.auto_apply = True
        socket("f", "value").value = 0.8
        for _ in range(60):
            yield 0.1
            if grip() == 0.8:
                break
        followed = grip()
        # A cache modifier is what a fetched animation is.
        bpy.data.objects["Cloth1"].modifiers.new("ContactSolverCache", "MESH_CACHE")
        socket("o", "names").value = "Cloth0"
        for _ in range(12):
            yield 0.1
        kept = members(groups()["One"])
        loses = editor.checked[tree.session_uid]["loses"]
        refused = tool("apply_node_graph", name="G")
        must("apply_node_graph", name="G", allow_cache_loss=True)
        record("H_auto_apply_follows_an_edit",
               followed == 0.8 and kept == ["Cloth0", "Cloth1"] and loses == ["the fetched animation of Cloth1"]
               and refused.get("status") == "error" and members(groups()["One"]) == ["Cloth0"],
               {"followed": followed, "kept": kept, "loses": loses, "refused": refused})
        tree.auto_apply = False
        with here():
            bpy.ops.ppf_nodes.graph_from_scene()
        redraw()
        record("I_graph_from_scene_button",
               space.node_tree is not None and space.node_tree.name == bpy.context.scene.name
               and changes(bpy.context.scene.name) == [] and not broken,
               {"tree": space.node_tree.name if space.node_tree else None, "broken": broken[:4]})
        yield 0.5  # the view follows the draw of the new graph
        redraw()
        made = space.node_tree
        region = next(r for r in area.regions if r.type == "WINDOW")
        scale = bpy.context.preferences.system.ui_scale
        outside = []
        for n in made.nodes:
            x, y = n.location_absolute.x * scale, n.location_absolute.y * scale
            for corner in ((x, y), (x + n.dimensions.x, y - n.dimensions.y)):
                px, py = region.view2d.view_to_region(*corner, clip=False)
                if not (0 <= px <= region.width and 0 <= py <= region.height):
                    outside.append(n.name)
        record("K_the_new_graph_is_in_view", not outside and len(made.nodes) > 3, {"outside": outside[:6]})
        with here():
            bpy.ops.ppf_nodes.graph_from_scene()
        redraw()
        second = space.node_tree
        record("L_pressing_again_hands_the_scene_to_the_new_graph",
               second != made and second.name.startswith(bpy.context.scene.name)
               and tree_mod.scene_nodes().tree == second, {"first": made.name, "second": second.name})
        yield 0.5
        must("create_node_graph", name="Used", graph={"nodes": [
            node("v", "float", value=0.3), node("out", "graph_output", {"name": "made", "kind": "FLOAT"})],
            "links": [["v.value", "out.value"]]})
        must("create_node_graph", name="Uses", graph={"nodes": [
            node("Setup", "output"), node("o", "objects", names="Cloth2"), node("g", "group", name="Via"),
            node("m", "material", {"object_type": "SHELL"}), node("kit", "subgraph", {"graph": "Used"})],
            "links": [["o.objects", "g.objects"], ["kit.made", "m.friction"], ["m.material", "g.material"],
                      ["g.group", "Setup.groups"]]})
        must("apply_node_graph", name="Uses")
        before = grip_of("Via")
        must("set_node_graph_auto_apply", name="Uses", enabled=True)
        yield 1.0  # turning it on schedules one Auto Apply
        must("edit_node_graph", name="Used", edits=[{"op": "set", "id": "v", "values": {"value": 0.7}}])
        for _ in range(60):
            yield 0.1
            if grip_of("Via") == 0.7:
                break
        record("M_auto_apply_follows_a_used_graph", before == 0.3 and grip_of("Via") == 0.7,
               {"before": before, "after": grip_of("Via")})
        must("set_node_graph_auto_apply", name="Uses", enabled=False)
        import os, sys, tempfile
        bpy.data.node_groups["G"].auto_apply = True
        nodes = mod("nodes")
        # Blender writes a failing update to the process's output, not to Python.
        with tempfile.TemporaryFile() as said:
            sys.stdout.flush(), sys.stderr.flush()
            kept_fds = os.dup(1), os.dup(2)
            os.dup2(said.fileno(), 1), os.dup2(said.fileno(), 2)
            try:
                nodes.unregister()
                nodes.register()
            finally:
                sys.stdout.flush(), sys.stderr.flush()
                for fd, kept_fd in zip((1, 2), kept_fds):
                    os.dup2(kept_fd, fd), os.close(kept_fd)
            said.seek(0)
            text = said.read().decode("utf-8", "replace")
        after = bpy.data.node_groups["G"]
        record("J_disable_and_enable_reads_no_tree",
               "script error" not in text and "Traceback" not in text and after.auto_apply
               and after.bl_idname == tree_mod.TREE_ID and len(after.nodes) > 3,
               {"said": text[-600:], "auto_apply": after.auto_apply, "nodes": len(after.nodes)})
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
