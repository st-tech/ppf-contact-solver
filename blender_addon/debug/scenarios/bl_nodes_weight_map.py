# File: scenarios/bl_nodes_weight_map.py
# Code: Claude Code
# License: GPL-3.0-or-later
#
# A material map of hand-made weights with samples over time is a Weight Map
# node: read from a scene, it sets the same map up again, and one its tools
# would refuse writes nothing. A map with no later sample is one too, and keeps
# the source the mesh holds.
#
# Pure UI scenario: no server, no solver.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = ("A_read_as_a_node", "B_set_up_again", "C_second_apply_is_nothing", "D_removed_with_its_node", "E_refused",
           "F_a_static_map_keeps_its_source")

_DRIVER_BODY = r"""
try:
    sheets(1)
    uuid = must("create_group", name="Cloth", type="SHELL")["group_uuid"]
    must("add_objects_to_group", group_uuid=uuid, object_names=["Cloth0"])
    for name, indices in (("Wet", [0, 1]), ("Dry", [2, 3])):
        must("create_vertex_group", object_name="Cloth0", name=name, indices=indices)
    must("add_material_map", group_uuid=uuid, parameter="young-mod", source_type="VERTEX_GROUP",
         source_name="Wet", target_value=5000.0)
    must("add_material_map_sample", group_uuid=uuid, index=0, frame=24, source_name="Dry")


    def held():
        group = groups().get("Cloth")
        rows = must("list_material_maps", group_uuid=group["uuid"])["maps"] if group else []
        return [(m["parameter"], m["source_type"], m["source_name"], m["target_value"],
                 [(s["frame"], s["source_name"], s["source_type"]) for s in m["samples"]]) for m in rows]


    before = held()
    made = must("node_graph_from_scene", name="Read")
    nodes = [n for n in bpy.data.node_groups["Read"].nodes if getattr(n, "type_id", "") == "weight_map"]
    record("A_read_as_a_node", len(nodes) == 1 and "weight map" not in str(made), {"reply": made})
    must("clear_solver")
    must("apply_node_graph", name="Read")
    record("B_set_up_again", held() == before, {"before": before, "after": held()})
    again = changes("Read")
    record("C_second_apply_is_nothing", not again, {"changes": again})
    keep = nodes[0].name
    tree = bpy.data.node_groups["Read"]
    material = nodes[0].inputs["material"].links[0].from_node.name
    target = nodes[0].outputs[0].links[0].to_node.name
    edit("Read", {"op": "remove", "id": keep}, link(material + ".material", target + ".material"))
    must("apply_node_graph", name="Read")
    record("D_removed_with_its_node", held() == [], {"maps": held()})
    refused = {}
    graph("Bad", [node("o", "objects", names="Cloth0"), node("m", "material"),
                  node("w", "weight_map", parameter="young-mod", source_type="VERTEX_GROUP", source_name="Wet",
                       target_value=5000.0, samples='[[1, "Dry"]]'), node("a", "group", name="Other")],
          [("o.objects", "a.objects"), ("m.material", "w.material"), ("w.material", "a.material"),
           ("a.group", "Setup.groups")])
    must("clear_solver")
    for case, values in (("early", {}), ("source", {"source_name": "", "samples": ""}),
                         ("shape", {"source_name": "Wet", "samples": "24 Dry"}),
                         ("below", {"samples": "", "target_value": -1.0})):
        edit("Bad", {"op": "set", "id": "w", "values": values})
        reply = tool("apply_node_graph", name="Bad")
        refused[case] = (reply.get("status"), reply.get("message"), list(groups()))
    record("E_refused", all(s == "error" and not g for s, _, g in refused.values()), refused)
    must("clear_solver")
    uuid = must("create_group", name="Cloth", type="SHELL")["group_uuid"]
    must("add_objects_to_group", group_uuid=uuid, object_names=["Cloth0"])
    must("add_material_map", group_uuid=uuid, parameter="young-mod", source_type="VERTEX_GROUP",
         source_name="Wet", target_value=5000.0)
    before = held()
    must("node_graph_from_scene", name="Static")
    kinds = sorted(n.type_id for n in bpy.data.node_groups["Static"].nodes)
    must("clear_solver")
    must("apply_node_graph", name="Static")
    attributes = [a.name for a in bpy.data.objects["Cloth0"].data.attributes if a.name.startswith("ppf ")]
    record("F_a_static_map_keeps_its_source", held() == before and "weight_map" in kinds
           and "vertex_attribute" not in kinds and not attributes,
           {"before": before, "after": held(), "kinds": kinds, "attributes": attributes})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS, timeout=240.0)
