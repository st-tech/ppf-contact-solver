# File: scenarios/bl_nodes_names.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The inputs of a graph that name something of the file.
#
#   A. rows_hold_the_objects: names written as text or as a list become rows
#      that hold the objects, and read back as a list.
#   B. a_rename_writes_nothing: a setting on some of a group's objects, a pin
#      and a weight map stay on an object that is renamed, and Apply has nothing
#      to write. So it is for a graph made from the scene.
#   C. a_deleted_object_is_let_go: the row keeps the name, the object leaves the
#      file, undo gives it back, and Check names it.
#   D. text_of_names_becomes_rows: a graph saved with one text of names.
#   E. pickers_follow: an object input holds its object and follows a rename.
#   F. suggestions_are_of_the_objects_wired: vertex groups and attributes.
#   G. row_buttons: Add Selected, the empty row, Remove and Select.
#   H. a_deleted_object_marks_its_graph: deleted in the viewport or removed
#      outright, the graph no longer counts as applied.
#   I. force_field_targets_follow_the_field: a renamed field writes nothing, a
#      deleted one is cleared from the record, and so is a record filed by name.
#   J. action_objects_follow: an object argument holds its object.
#   K. an_unread_bend_reference_is_refused: before anything is written.
#   L. a_deleted_name_is_free: an object made after the delete takes the name
#      and the node holds it.
#   M. a_renamed_graph_is_followed: a Subgraph node follows a rename that no
#      tool made, and rename_node_graph still names the graphs it changed.
#   N. a_rename_keeps_what_is_shown: a running action list, Show Map and a shown
#      collider stay on a graph renamed by no tool.
#   O. a_renamed_then_deleted_graph_stays_gone: a Subgraph node whose graph was
#      renamed by no tool and then deleted names it as it was last called, and
#      does not take a new graph of the old name.
#
# Pure UI scenario: no server, no solver.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = (
    "A_rows_hold_the_objects",
    "B_a_rename_writes_nothing",
    "C_a_deleted_object_is_let_go",
    "D_text_of_names_becomes_rows",
    "E_pickers_follow",
    "F_suggestions_are_of_the_objects_wired",
    "G_row_buttons",
    "H_a_deleted_object_marks_its_graph",
    "I_force_field_targets_follow_the_field",
    "J_action_objects_follow",
    "K_an_unread_bend_reference_is_refused",
    "L_a_deleted_name_is_free",
    "M_a_renamed_graph_is_followed",
    "N_a_rename_keeps_what_is_shown",
    "O_a_renamed_then_deleted_graph_stays_gone",
)

_DRIVER_BODY = r"""
try:
    sheets()
    tree_mod, pickers = mod("nodes.tree"), mod("nodes.pickers")

    def held(name, node_id):
        rows = must("get_node_graph", name=name)["graph"]["nodes"]
        return next(n for n in rows if n["id"] == node_id)["values"]

    def settle():
        bpy.context.view_layer.update()

    for name, group in (("Cloth0", "Corner"), ("Cloth1", "Corner"), ("Cloth2", "Other")):
        bpy.data.objects[name].vertex_groups.new(name=group).add([0, 1], 1.0, "REPLACE")
    graph("G", [
        node("o", "objects", names="Cloth0, Cloth1"), node("some", "objects", names=["Cloth0"]),
        node("in", "in_objects"), node("v", "velocity", speed=1.0, direction=[0, 0, -1]),
        node("pin", "pin", vertex_group="Corner"),
        node("h", "vertex_info"), node("sep", "separate_xyz"), node("m", "material"),
        node("g", "group", name="One"),
    ], [("some.objects", "in.objects"), ("in.result", "v.where"), ("v.setting", "g.settings"),
        ("pin.pin", "g.pins"), ("o.objects", "g.objects"), ("h.bounds", "sep.vector"),
        ("sep.x", "m.friction"), ("m.material", "g.material"), ("g.group", "Setup.groups")])
    tree = tree_mod.find_tree("G")
    rows = tree.nodes["o"].object_rows
    record("A_rows_hold_the_objects",
           [r.object.name for r in rows] == ["Cloth0", "Cloth1"] and held("G", "o")["names"] == ["Cloth0", "Cloth1"]
           and held("G", "some")["names"] == ["Cloth0"],
           {"o": held("G", "o"), "rows": [r.stored for r in rows]})

    must("apply_node_graph", name="G")
    before = changes("G")
    bpy.data.objects["Cloth0"].name = "Shirt"
    settle()
    after = changes("G")
    must("node_graph_from_scene", name="S")
    kinds = sorted(n.type_id for n in tree_mod.find_tree("S").nodes)
    bpy.data.objects["Shirt"].name = "Coat"
    settle()
    made = changes("S")
    record("B_a_rename_writes_nothing",
           before == [] and after == [] and made == [] and "in_objects" in kinds
           and "match_text" not in kinds and held("G", "some")["names"] == ["Coat"],
           {"before": before, "after": after, "made": made, "kinds": kinds})

    graph("D", [node("o", "objects", names="Cloth2"), node("d", "distance", object="Cloth2")], [])
    bpy.ops.ed.undo_push(message="before delete")
    bpy.ops.object.select_all(action="DESELECT")
    bpy.data.objects["Cloth2"].select_set(True)
    bpy.context.view_layer.objects.active = bpy.data.objects["Cloth2"]
    bpy.ops.object.delete()
    settle()
    bpy.ops.ed.undo_push(message="delete")
    row = tree_mod.find_tree("D").nodes["o"].object_rows[0]
    gone = bpy.data.objects.get("Cloth2")
    kept = (row.object is None, row.stored, row.missing(), gone is None,
            held("D", "o")["names"], held("D", "d")["object"])
    errors = [e["message"] for e in must("check_node_graph", name="D")["errors"]]
    bpy.ops.ed.undo()
    settle()
    back = tree_mod.find_tree("D").nodes["o"].object_rows[0].object
    record("C_a_deleted_object_is_let_go",
           kept == (True, "Cloth2", True, True, ["Cloth2"], "Cloth2") and back is not None and back.name == "Cloth2",
           {"kept": kept, "errors": errors, "back": getattr(back, "name", None)})

    tree = tree_mod.find_tree("D")
    socket = tree.nodes["o"].inputs["names"]
    with tree_mod.writing():
        tree.nodes["o"].object_rows.clear()
        socket.value = "Cloth1, Cloth2"
    text_read = held("D", "o")["names"]
    pickers.load()
    record("D_text_of_names_becomes_rows",
           text_read == ["Cloth1", "Cloth2"] and socket.value == ""
           and [r.object.name for r in tree.nodes["o"].object_rows] == ["Cloth1", "Cloth2"],
           {"read": text_read, "value": socket.value})

    target = tree.nodes["d"].inputs["object"]
    picked = target.p_object.name if target.p_object else None
    bpy.data.objects["Cloth2"].name = "Post"
    settle()
    followed = (target.value, held("D", "d")["object"])
    target.p_object = bpy.data.objects["Floor"]
    record("E_pickers_follow",
           picked == "Cloth2" and followed == ("Post", "Post") and target.value == "Floor",
           {"picked": picked, "followed": followed, "value": target.value})

    cloth = bpy.data.objects["Cloth1"]
    cloth.data.attributes.new("stiff", "FLOAT", "POINT")
    tree = tree_mod.find_tree("G")
    pinned = pickers.suggestions(tree.nodes["pin"], "vertex_group")
    edit("G", {"op": "add", "node": node("a", "vertex_attribute")}, link("a.value", "m.bend"))
    attributes = pickers.suggestions(tree.nodes["a"], "name")
    record("F_suggestions_are_of_the_objects_wired",
           pinned == ["Corner"] and "stiff" in attributes and "Other" not in attributes,
           {"pin": pinned, "attribute": attributes})

    window = bpy.context.window_manager.windows[0]
    area = max(window.screen.areas, key=lambda a: a.width * a.height)
    area.ui_type = tree_mod.TREE_ID
    space = area.spaces.active
    space.node_tree = tree_mod.find_tree("D")
    region = next(r for r in area.regions if r.type == "WINDOW")

    def named():
        return held("D", "o")["names"]
    with bpy.context.temp_override(window=window, area=area, region=region, space_data=space,
                                   selected_objects=[bpy.data.objects["Floor"], cloth]):
        bpy.ops.ppf_nodes.add_objects(node="o")
        added = named()
        bpy.ops.ppf_nodes.add_object_row(node="o")
        empty = named()
        bpy.ops.ppf_nodes.remove_object(node="o", index=0)
        removed = named()
        bpy.ops.ppf_nodes.select_objects(node="o", index=-1)
    chosen = sorted(o.name for o in bpy.context.scene.objects if o.select_get())
    record("G_row_buttons",
           added == ["Cloth1", "Post", "Floor"] and empty == added and removed == ["Post", "Floor"]
           and chosen == ["Floor", "Post"],
           {"added": added, "empty": empty, "removed": removed, "selected": chosen})
    def afresh():
        # A scene no graph has written to, with the sheets again.
        for g in list(mod("models.groups").iterate_active_object_groups(bpy.context.scene)):
            must("delete_group", group_uuid=g.uuid)
        bpy.context.scene.zozo_contact_solver_nodes.record = "{}"
        sheets()

    afresh()

    def applied(name):
        return tree_mod.states.get(tree_mod.find_tree(name).session_uid)

    marks = []
    for name, how in (("H0", "viewport"), ("H1", "outright")):
        obj = bpy.data.objects["Cloth%d" % len(marks)]
        graph(name, [node("o", "objects", names=obj.name), node("g", "group", name=name)],
              [("o.objects", "g.objects"), ("g.group", "Setup.groups")])
        must("apply_node_graph", name=name)
        settle()
        before = applied(name)
        if how == "outright":
            bpy.data.objects.remove(obj)
        else:
            bpy.ops.object.select_all(action="DESELECT")
            obj.select_set(True)
            bpy.context.view_layer.objects.active = obj
            bpy.ops.object.delete()
        settle()
        marks.append((before, applied(name)))
    record("H_a_deleted_object_marks_its_graph", marks == [("APPLIED", "EDITED")] * 2, {"marks": marks})

    afresh()
    bpy.ops.object.effector_add(type="WIND")
    bpy.context.object.name = "Fan"
    graph("F", [node("o", "objects", names="Cloth0"), node("g", "group", name="Sheet"),
                node("t", "force_field_target", source="Fan")],
          [("o.objects", "g.objects"), ("g.group", "Setup.groups"), ("g.group", "t.groups"),
           ("t.scene", "Setup.scene")])
    must("apply_node_graph", name="F")
    store = bpy.context.scene.zozo_contact_solver_nodes
    bpy.data.objects["Fan"].name = "Blower"
    settle()
    renamed = (held("F", "t")["source"], changes("F"))
    # As a record read before targets were filed by UUID.
    by_uuid = store.record
    saved = json.loads(by_uuid)
    filed = [k for k in saved["scene"] if k.startswith("target ")]
    saved.pop("target_keys")
    saved["scene"]["target Blower"] = saved["scene"].pop(filed[0])
    store.record = json.dumps(saved)
    migrated = changes("F")
    store.record = by_uuid
    bpy.data.objects.remove(bpy.data.objects["Blower"])
    settle()
    refused = [e["message"] for e in must("check_node_graph", name="F")["errors"]]
    edit("F", {"op": "remove", "id": "t"})
    cleared = [c["change"] for c in must("apply_node_graph", name="F")["changes"]]
    record("I_force_field_targets_follow_the_field",
           renamed == ("Blower", []) and migrated == [] and len(refused) == 1 and "Blower" in refused[0]
           and cleared == ["clear groups a deleted object acts on"] and changes("F") == [],
           {"renamed": renamed, "filed": filed, "migrated": migrated, "refused": refused, "cleared": cleared})

    graph("A", [node("act", "action", {"tool": "snap_to_vertices"}, object_a="Cloth1", object_b="Cloth2")],
          [("act.then", "Setup.actions")])
    bpy.data.objects["Cloth1"].name = "Moved"
    settle()
    followed = held("A", "act")["object_a"]
    bpy.data.objects.remove(bpy.data.objects["Moved"])
    settle()
    gone = [e["message"] for e in must("check_node_graph", name="A")["errors"]]
    record("J_action_objects_follow", followed == "Moved" and len(gone) == 1 and "Moved" in gone[0],
           {"followed": followed, "errors": gone})

    graph("K", [node("o", "objects", names="Cloth2"), node("g", "group", name="Ref"),
                node("b", "bend_reference", name="Cloth0"), node("m", "material")],
          [("o.objects", "g.objects"), ("m.material", "g.material"), ("b.setting", "g.settings"),
           ("g.group", "Setup.groups")])
    unread = [e["message"] for e in must("check_node_graph", name="K")["errors"]]
    edit("K", {"op": "set", "id": "m", "values": {"bend_rest_angle_source": "FROM_REFERENCE"}})
    read = must("check_node_graph", name="K")["errors"]
    record("K_an_unread_bend_reference_is_refused",
           len(unread) == 1 and "FROM_REFERENCE" in unread[0] and read == [], {"unread": unread, "read": read})

    afresh()
    graph("L", [node("o", "objects", names="Cloth1"), node("d", "distance", object="Cloth1")], [])
    bpy.ops.object.select_all(action="DESELECT")
    bpy.data.objects["Cloth1"].select_set(True)
    bpy.context.view_layer.objects.active = bpy.data.objects["Cloth1"]
    bpy.ops.object.delete()
    settle()
    bpy.ops.mesh.primitive_grid_add()
    bpy.context.object.name = "Cloth1"
    named_now = bpy.context.object.name
    settle()
    tree = tree_mod.find_tree("L")
    row, picker = tree.nodes["o"].object_rows[0], tree.nodes["d"].inputs["object"]
    record("L_a_deleted_name_is_free",
           named_now == "Cloth1" and row.object == bpy.context.object == picker.p_object,
           {"name": named_now, "row": getattr(row.object, "name", None)})

    afresh()
    must("create_node_graph", name="Lib", graph={"nodes": [
        node("m", "material"), node("out", "graph_output", {"name": "material", "kind": "MATERIAL"})],
        "links": [["m.material", "out.value"]]})
    graph("M", [node("s", "subgraph", {"graph": "Lib"}), node("o", "objects", names="Cloth0"),
                node("g", "group", name="Sub")],
          [("o.objects", "g.objects"), ("s.material", "g.material"), ("g.group", "Setup.groups")])
    user = tree_mod.find_tree("M").nodes["s"]
    bpy.data.node_groups["Lib"].name = "Library"  # as the header's name field does
    by_hand = (user.p_graph, changes("M") != [])
    by_tool = must("rename_node_graph", name="Library", new_name="Shelf")["subgraph_users"]
    after = (user.p_graph, by_tool)
    # A file of before the node held its graph.
    with tree_mod.writing():
        user.graph_tree = None
    pickers.load()
    bound = user.graph_tree is not None and user.graph_tree.name == "Shelf"
    bpy.data.node_groups.remove(bpy.data.node_groups["Shelf"])
    lost = [e["message"] for e in must("check_node_graph", name="M")["errors"]]
    record("M_a_renamed_graph_is_followed",
           by_hand == ("Library", True) and after == ("Shelf", ["M"]) and bound
           and len(lost) == 1 and user.p_graph == "Shelf",
           {"by_hand": by_hand, "after": after, "bound": bound, "lost": lost})

    afresh()
    actions, view = mod("nodes.actions"), mod("nodes.map_view")
    collider = mod("nodes.collider_view")
    graph("N", [node("o", "objects", names="Cloth0"), node("h", "vertex_info"), node("sep", "separate_xyz"),
                node("m", "material"), node("g", "group", name="Kept"), node("ball", "sphere", radius=1.0),
                node("w", "wait_action", {"until": "SECONDS"}, seconds=60.0)],
          [("o.objects", "g.objects"), ("h.index", "sep.vector"), ("sep.x", "m.bend"),
           ("m.material", "g.material"), ("g.group", "Setup.groups"), ("ball.scene", "Setup.scene"),
           ("w.then", "Setup.actions")])
    tree = tree_mod.find_tree("N")
    view.show(tree, "bend")
    collider.toggle(tree, tree.nodes["ball"])
    must("run_node_actions", name="N")
    tree.name = "Renamed"  # as the header's name field and the Outliner do
    running = (actions.status()["graph"], actions.running_node("Renamed"), bool(actions.status_lines("Renamed")))
    mapped = (view.showing(tree, "bend"), view.shown_tree() == tree)
    drawn = (collider.showing(tree, tree.nodes["ball"]), len(collider.items(bpy.context.scene)))
    actions.stop()
    view.hide()
    collider.hide()
    record("N_a_rename_keeps_what_is_shown",
           running == ("Renamed", "w", True) and mapped == (True, True) and drawn == (True, 1),
           {"running": running, "mapped": mapped, "drawn": drawn})

    afresh()
    gone = []
    for by_tool in (True, False):
        graph("Part", [], [])
        graph("Whole", [node("s", "subgraph", {"graph": "Part"})], [])
        user = tree_mod.find_tree("Whole").nodes["s"]
        tree_mod.find_tree("Part").name = "Moved"  # as the header's name field does
        if by_tool:
            must("delete_node_graph", name="Moved")
        else:
            settle()
            bpy.data.node_groups.remove(tree_mod.find_tree("Moved"))
        graph("Part", [], [])  # another graph, under the old name
        settle()
        gone.append((user.p_graph, user.graph_tree is None))
        for name in ("Whole", "Part"):
            must("delete_node_graph", name=name)
    record("O_a_renamed_then_deleted_graph_stays_gone", gone == [("Moved", True)] * 2, {"gone": gone})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS)
