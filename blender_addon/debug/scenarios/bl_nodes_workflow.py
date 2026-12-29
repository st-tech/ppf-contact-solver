# File: scenarios/bl_nodes_workflow.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What an artist meets around a graph, in a real window.
#
#   A. starter_nodes: an empty graph gets a wired first setup of the selection,
#      and the header and the sidebar draw it.
#   B. an_edit_outdates_what_was_found: an edit takes the messages of the last
#      Check away, and the status follows Apply and edits.
#   C. a_warning_is_not_an_error.
#   D. another_graph_says_it_takes_over: Check of a second graph warns.
#   E. a_renamed_node_keeps_its_group.
#   F. a_renamed_object_keeps_its_settings: its velocity keys, pin and merge pair
#      are left alone, and are still cleared once their nodes are removed. A
#      record keyed by names, as older files hold, reads the same.
#   G. a_muted_value_node_is_passed_by.
#   H. show_node_and_detach: a message leads to its node, and Detach releases
#      the scene from the graph.
#
# Pure UI scenario: no server, no solver.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)
NEEDS_EVENT_LOOP = True

_CHECKS = (
    "A_starter_nodes",
    "B_an_edit_outdates_what_was_found",
    "C_a_warning_is_not_an_error",
    "D_another_graph_says_it_takes_over",
    "E_a_renamed_node_keeps_its_group",
    "F_a_renamed_object_keeps_its_settings",
    "G_a_muted_value_node_is_passed_by",
    "H_show_node_and_detach",
)

_DRIVER_BODY = r"""
try:
    sheets()
    tree_mod, editor = mod("nodes.tree"), mod("nodes.editor")
    window = bpy.context.window_manager.windows[0]
    area = max(window.screen.areas, key=lambda a: a.width * a.height)
    area.ui_type = tree_mod.TREE_ID
    space = area.spaces.active
    space.show_region_ui = True
    region = next(r for r in area.regions if r.type == "WINDOW")

    def here():
        return bpy.context.temp_override(window=window, area=area, region=region, space_data=space)

    def redraw():
        with here():
            bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=2)

    def said(tree):
        return [text for _, text in editor.status(bpy.context.scene, tree)]

    broken = []

    def counted(inner):
        def draw(self, context):
            try:
                return inner(self, context)
            except Exception as exc:
                broken.append(repr(exc))
                raise
        return draw
    editor.NODES_PT_Setup.draw = counted(editor.NODES_PT_Setup.draw)
    header = counted(editor._draw_header)
    bpy.types.NODE_HT_header.append(header)

    tree = bpy.data.node_groups.new("Start", tree_mod.TREE_ID)
    space.node_tree = tree
    redraw()
    picked = [bpy.data.objects["Cloth0"], bpy.data.objects["Cloth1"]]
    with bpy.context.temp_override(window=window, area=area, region=region, space_data=space,
                                   selected_objects=picked):
        made = bpy.ops.ppf_nodes.add_starter()
        again = bpy.ops.ppf_nodes.add_starter.poll()
    redraw()
    first = changes("Start")
    record("A_starter_nodes",
           made == {"FINISHED"} and not again and len(tree.nodes) == 4 and not broken
           and any("add Cloth0, Cloth1" in c for c in first), {"changes": first, "broken": broken[:4]})

    edit("Start", {"op": "set", "id": "Objects", "values": {"names": "Nobody"}})
    try:
        with here():
            bpy.ops.ppf_nodes.check()
    except RuntimeError:
        pass
    marked = bool(tree_mod.reports.get(tree.session_uid)) and tree.session_uid in editor.checked
    failing = said(tree)
    tree.nodes["Objects"].inputs[0].value = "Cloth0, Cloth1"
    cleared = tree.session_uid not in tree_mod.reports and tree.session_uid not in editor.checked
    before = said(tree)
    with here():
        bpy.ops.ppf_nodes.apply()
    applied = said(tree)
    tree.nodes["Dynamics Group"].inputs[0].value = "Sheets"
    edited = said(tree)
    must("apply_node_graph", name="Start")
    redraw()
    record("B_an_edit_outdates_what_was_found",
           marked and cleared and "Errors" in failing[0] and before == ["Not applied to this scene yet"]
           and applied == ["Applied"] and edited == ["Edited since Apply"] and said(tree) == ["Applied"] and not broken,
           {"failing": failing, "before": before, "applied": applied, "edited": edited, "broken": broken[:4]})

    graph("Empty", [node("g", "group", name="Bare")], [("g.group", "Setup.groups")])
    bare = tree_mod.find_tree("Empty")
    reply = must("check_node_graph", name="Empty")
    record("C_a_warning_is_not_an_error",
           bool(reply["warnings"]) and not tree_mod.reports[bare.session_uid]
           and "g" in tree_mod.cautions[bare.session_uid], {"warnings": reply["warnings"]})
    space.node_tree = bare
    redraw()

    graph("Other", [node("o", "objects", names="Cloth2"), node("g", "group", name="Theirs")],
          [("o.objects", "g.objects"), ("g.group", "Setup.groups")])
    other = must("check_node_graph", name="Other")
    record("D_another_graph_says_it_takes_over",
           "Start" in other["replaces"] and any("Start" in w["message"] for w in other["warnings"])
           and not must("check_node_graph", name="Start")["replaces"]
           and said(tree_mod.find_tree("Other"))[0] == "This scene is set by 'Start'",
           {"replaces": other["replaces"], "said": said(tree_mod.find_tree("Other"))})

    uuid = groups()["Sheets"]["uuid"]
    edit("Start", {"op": "rename", "id": "Dynamics Group", "to": "Cloth group"})
    listed = changes("Start")
    must("apply_node_graph", name="Start")
    record("E_a_renamed_node_keeps_its_group",
           not any("delete" in c or "create" in c for c in listed) and groups()["Sheets"]["uuid"] == uuid,
           {"changes": listed})

    for name in ("Cloth0", "Cloth1"):
        bpy.data.objects[name].vertex_groups.new(name="top").add([0, 1], 1.0, "REPLACE")
    edit("Start",
         {"op": "add", "node": node("v", "velocity", None, frame=1, direction=[0.0, 0.0, 1.0], speed=2.0)},
         {"op": "add", "node": node("p", "pin", None, vertex_group="top", where=True)},
         {"op": "add", "node": node("m", "merge")},
         {"op": "add", "node": node("a", "objects", names="Cloth0")},
         {"op": "add", "node": node("b", "objects", names="Cloth1")},
         link("a.objects", "m.a"), link("b.objects", "m.b"), link("m.scene", "Solver Output.scene"),
         link("v.setting", "Cloth group.settings"), link("p.pin", "Cloth group.pins"))
    must("apply_node_graph", name="Start")
    store = bpy.context.scene.zozo_contact_solver_nodes

    def held():
        group = mod("models.groups").get_active_group_by_uuid(bpy.context.scene, uuid)
        state = mod("models.groups").get_addon_data(bpy.context.scene).state
        keys = sum(len(a.velocity_keyframes) for a in group.assigned_objects)
        return keys, len(group.pin_vertex_groups), len(state.merge_pairs)
    was = held()

    # As a file of before the records were keyed by UUID holds it.
    old = json.loads(store.record)
    names = {o["_solver_uuid"]: o.name for o in bpy.data.objects if "_solver_uuid" in o}
    for row in old["groups"].values():
        book = row["sections"]
        for key in [k for k in book if "|" in k]:
            parts = key.split("|", 2)
            parts[1] = names[parts[1]]
            if parts[0] == "pin":
                parts[1], parts[2] = parts[2], parts[1]
            book["|".join(parts)] = book.pop(key)
    old["merges"] = {"|".join(sorted(names[u] for u in k.split("|"))): v for k, v in old["merges"].items()}
    del old["object_keys"]
    store.record = json.dumps(old)
    from_old = changes("Start")
    must("apply_node_graph", name="Start")

    bpy.data.objects["Cloth0"].name = "Shirt"
    edit("Start", {"op": "set", "id": "Objects", "values": {"names": "Shirt, Cloth1"}},
         {"op": "set", "id": "a", "values": {"names": "Shirt"}})
    renamed = changes("Start")
    must("apply_node_graph", name="Start")
    kept = held()
    edit("Start", {"op": "remove", "id": "v"}, {"op": "remove", "id": "p"}, {"op": "remove", "id": "m"})
    must("apply_node_graph", name="Start")
    record("F_a_renamed_object_keeps_its_settings",
           was[0] > 0 and was[1:] == (2, 1) and from_old == [] and kept == was and held() == (0, 0, 0)
           and not any("velocity" in c or "pin" in c for c in renamed),
           {"was": was, "old_record": from_old, "renamed": renamed, "kept": kept, "left": held()})

    graph("Muted", [node("f", "float", value=0.25), node("x", "math", b=0.5),
                    node("mat", "material"), node("g", "group", name="M"), node("o", "objects", names="Cloth2")],
          [("f.value", "x.a"), ("x.value", "mat.friction"), ("mat.material", "g.material"),
           ("o.objects", "g.objects"), ("g.group", "Setup.groups")])
    muted = tree_mod.find_tree("Muted")

    def friction():
        return mod("nodes.service").evaluated(muted).groups[0]["material"].get("friction")
    both = friction()
    muted.nodes["x"].mute = True
    passed = friction()
    muted.nodes["f"].mute = True
    own = friction()
    record("G_a_muted_value_node_is_passed_by", (both, passed) == (0.75, 0.25) and own != 0.75,
           {"both": both, "passed": passed, "own": own})

    space.node_tree = tree
    with here():
        shown = bpy.ops.ppf_nodes.show_node(node="Cloth group")
    selected = [n.name for n in tree.nodes if n.select]

    class Recorder:
        def __init__(self):
            self.text, self.operators, self.alert = [], [], False

        def box(self):
            return self

        def column(self, **_):
            return self

        def label(self, text="", **_):
            self.text.append(text)

        def operator(self, name, **_):
            self.operators.append(name)

    def notice():
        layout = Recorder()
        area.type = "VIEW_3D"
        side = next(r for r in area.regions if r.type == "WINDOW")
        with bpy.context.temp_override(window=window, area=area, region=side):
            editor.draw_graph_notice(layout, bpy.context)
        area.ui_type = tree_mod.TREE_ID
        return layout
    held_notice = notice()
    detached = must("detach_node_graph")
    record("H_show_node_and_detach",
           shown == {"FINISHED"} and selected == ["Cloth group"] and "ppf_nodes.detach" in held_notice.operators
           and "Start" in " ".join(held_notice.text) and store.tree is None and store.record == "{}"
           and not notice().operators and "Sheets" in groups(),
           {"selected": selected, "notice": held_notice.text, "detached": detached["message"]})
    bpy.types.NODE_HT_header.remove(header)
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS)
