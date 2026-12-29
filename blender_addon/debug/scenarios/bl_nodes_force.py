# File: scenarios/bl_nodes_force.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Forces made of nodes, up to the script Apply writes. That the script computes
# what the graph says is addon_host_tests/_node_force_script_.py's to check,
# and that it moves cloth is bl_nodes_force_solve's.
#
#   A. a_force_becomes_the_script: Apply writes and chooses it, and the
#      Visualize arrows' reading of it gives the graph's own numbers.
#   B. applying_again_changes_nothing, and one changed number is one change.
#   C. a_script_written_by_hand_is_kept: Apply leaves its text alone, and it is
#      chosen again when the force is taken out.
#   D. an_edit_of_the_script_is_put_back by the next Apply.
#   E. force_fields_beside_a_force: its other settings and a target apply, a
#      second script is refused.
#   F. a_mesh_value_is_refused_at_its_node, and a force value in a material is.
#   G. each_recipe_applies_and_draws: the tool's edit wires it in, and the
#      arrows leave nothing out.
#   H. undo_takes_a_force_back.
#
# Pure UI scenario: no server, no solver.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = (
    "A_a_force_becomes_the_script",
    "B_applying_again_changes_nothing",
    "C_a_script_written_by_hand_is_kept",
    "D_an_edit_of_the_script_is_put_back",
    "E_force_fields_beside_a_force",
    "F_a_mesh_value_is_refused_at_its_node",
    "G_each_recipe_applies_and_draws",
    "H_undo_takes_a_force_back",
)

_DRIVER_BODY = r"""
try:
    sheets(1)
    ff = mod("core.force_field")
    preview = mod("ui.dynamics.overlay_geometry.force_field")
    hand = bpy.data.texts.new("mine.py")
    BY_HAND = "def eval(x, y, z, t):\n    return (0.0, 0.0, 1.0)\n"
    hand.from_string(BY_HAND)
    must("set_force_field_settings", script_text="mine.py")

    def settings():
        return must("get_force_field_settings")["settings"]

    def pushed(x, y, z, t):
        return [round(float(v), 5) for v in ff.local_script(settings()["script_source"])[0](x, y, z, t)]

    # 3 m/s^2 along X above z = 1, growing with time.
    graph("F", [
        node("Position", "field_position"), node("Time", "field_time"), node("Axes", "separate_xyz"),
        node("High", "compare", {"operation": "GREATER"}, b=1.0), node("Pick", "switch", off=0.0, on=3.0),
        node("Grow", "math", {"operation": "MULTIPLY"}), node("Push", "combine_xyz"), node("Force", "force_script"),
    ], [("Position.position", "Axes.vector"), ("Axes.z", "High.a"), ("High.result", "Pick.switch"),
        ("Pick.result", "Grow.a"), ("Time.seconds", "Grow.b"), ("Grow.value", "Push.x"),
        ("Push.vector", "Force.acceleration"), ("Force.scene", "Setup.scene")])
    planned = changes("F")
    must("apply_node_graph", name="F")
    held = settings()
    record("A_a_force_becomes_the_script",
           planned == ["set force script"] and held["script_text"] == "Node Force.py"
           and pushed(0.0, 0.0, 2.0, 0.5) == [1.5, 0.0, 0.0] and pushed(0.0, 0.0, 0.5, 0.5) == [0.0, 0.0, 0.0],
           {"planned": planned, "settings": held})

    again = changes("F")
    edit("F", {"op": "set", "id": "Pick", "values": {"on": 4.0}})
    one = changes("F")
    must("apply_node_graph", name="F")
    record("B_applying_again_changes_nothing",
           again == [] and one == ["set force script"] and pushed(0.0, 0.0, 2.0, 0.5) == [2.0, 0.0, 0.0],
           {"again": again, "one": one})

    bpy.data.texts["Node Force.py"].from_string(BY_HAND)
    edited_plan = changes("F")
    must("apply_node_graph", name="F")
    record("D_an_edit_of_the_script_is_put_back",
           edited_plan == ["set force script"] and pushed(0.0, 0.0, 2.0, 0.5) == [2.0, 0.0, 0.0], edited_plan)

    edit("F", {"op": "unlink", "to": "Setup.scene"})
    out_plan = changes("F")
    must("apply_node_graph", name="F")
    record("C_a_script_written_by_hand_is_kept",
           out_plan == ["clear force script"] and settings()["script_text"] == "mine.py"
           and hand.as_string() == BY_HAND and changes("F") == [],
           {"plan": out_plan, "settings": settings()})

    edit("F", link("Force.scene", "Setup.scene"),
         {"op": "add", "node": node("Fields", "force_field", visualize=True)}, link("Fields.scene", "Setup.scene"),
         {"op": "add", "node": node("Cloth", "objects", names="Cloth0")},
         {"op": "add", "node": node("Group", "group")}, link("Cloth.objects", "Group.objects"),
         {"op": "add", "node": node("Only", "force_field_target", source="SCRIPT")},
         link("Group.group", "Only.groups"), link("Group.group", "Setup.groups"), link("Only.scene", "Setup.scene"))
    must("apply_node_graph", name="F")
    beside, settled = must("get_force_field_settings"), changes("F")
    edit("F", {"op": "set", "id": "Grow", "values": {}}, {"op": "set", "id": "Pick", "values": {"on": 5.0}})
    must("apply_node_graph", name="F")
    settled += changes("F")
    edit("F", {"op": "set", "id": "Fields", "values": {"script_text": "mine.py"}})
    second = must("check_node_graph", name="F")["errors"]
    edit("F", {"op": "set", "id": "Fields", "values": {"script_text": None}})
    # Both go at once: the target needs the script it narrows until it is gone.
    edit("F", {"op": "unlink", "to": "Setup.scene"})
    must("apply_node_graph", name="F")
    record("E_force_fields_beside_a_force",
           beside["settings"]["visualize"] and beside["script_groups"] == [groups()["Group"]["uuid"]]
           and settled == [] and [e["node"] for e in second] == ["Force"] and "one force script" in second[0]["message"]
           and settings()["script_text"] == "mine.py" and changes("F") == [],
           {"beside": beside["settings"], "script_groups": beside["script_groups"], "settled": settled, "second": second})

    edit("F", link("Force.scene", "Setup.scene"), {"op": "add", "node": node("Vertex", "vertex_info")},
         link("Vertex.position", "Axes.vector"))
    mesh = must("check_node_graph", name="F")["errors"]
    edit("F", link("Position.position", "Axes.vector"), {"op": "add", "node": node("Cotton", "material")},
         link("Axes.z", "Cotton.friction"), link("Cotton.material", "Group.material"))
    inside = must("check_node_graph", name="F")["errors"]
    before = settings()
    refused = tool("apply_node_graph", name="F")
    record("F_a_mesh_value_is_refused_at_its_node",
           [e["node"] for e in mesh] == ["Vertex"] and "Field Position" in mesh[0]["message"]
           and len(inside) == 1 and "only inside a force" in inside[0]["message"]
           and refused.get("status") == "error" and settings() == before,
           {"mesh": mesh, "inside": inside, "refused": refused})

    drawn = {}
    for recipe in must("list_map_recipes")["forces"]:
        name = "R " + recipe["recipe"]
        graph(name, [node("Fields", "force_field", visualize=True)], [("Fields.scene", "Setup.scene")])
        edit(name, {"op": "recipe", "recipe": recipe["recipe"]})
        must("apply_node_graph", name=name)
        points = [(x, y, 1.0) for x in (-1.5, 0.3, 1.5) for y in (-1.0, 0.4)]
        most = max(abs(v) for p in points for v in pushed(*p, 1.0))
        report = must("get_force_field_settings")
        drawn[recipe["recipe"]] = {"most": most, "unshown": report["preview_errors"], "again": changes(name)}
    record("G_each_recipe_applies_and_draws",
           sorted(drawn) == ["fan", "gust", "tornado"]
           and all(d["most"] > 0.5 and not d["unshown"] and not d["again"] for d in drawn.values()), drawn)

    must("apply_node_graph", name="R fan")
    kept = settings()["script_source"]
    edit("R fan", {"op": "set", "id": "Cone", "values": {"strength": 99.0}})
    must("apply_node_graph", name="R fan")
    changed = settings()["script_source"]
    bpy.ops.ed.undo()
    back = settings()["script_source"]
    record("H_undo_takes_a_force_back", kept != changed and back == kept and len(changes("R fan")) == 1,
           {"changed": kept != changed, "back": back == kept})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS)
