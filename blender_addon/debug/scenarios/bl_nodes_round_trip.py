# File: scenarios/bl_nodes_round_trip.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What Graph from Scene and a rebuild must keep or say.
#
#   A. unheld_motion_is_listed: a pin's vertex keyframes, a pin's written
#      animation and a STATIC object's deformation capture have no node and are
#      listed, as Clear All deletes them.
#   B. groups_keep_their_places: after Clear All, Apply makes the groups in the
#      order they were in, also where a pin follows a surface of a group listed
#      after its own, and the pin follows it.
#   C. made_data_goes_with_its_node: the vertex group of a pin selection and
#      the weights of a map leave the mesh with their nodes. A vertex group
#      painted since, and one that was there before the graph, stay.
#      Graph from Scene lists recorded motion, which the examples' graphs
#      leave on the scene.
#
# Pure UI scenario: no server, no solver.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = (
    "A_unheld_motion_is_listed",
    "B_groups_keep_their_places",
    "C_made_data_goes_with_its_node",
)

_DRIVER_BODY = r"""
try:
    import numpy as np
    sheets(3)

    def group(name, kind, *objects):
        uuid = must("create_group", name=name, type=kind)["group_uuid"]
        must("add_objects_to_group", group_uuid=uuid, object_names=list(objects))
        return uuid
    shirt = group("Shirt", "SHELL", "Cloth0", "Cloth1")
    floor = group("Ground", "STATIC", "Floor", "Cloth2")
    for name, vg, obj in (("keyed", "a", "Cloth0"), ("written", "b", "Cloth1"), ("follow", "c", "Cloth1")):
        indices = {"a": [0, 1], "b": [2, 3], "c": [12, 13]}[vg]
        must("create_vertex_group", object_name=obj, name=name, indices=indices)
        must("add_pin_vertex_group", group_uuid=shirt, vertex_group_identifier=obj + "::" + name)
    must("set_pin_settings", group_uuid=shirt, vertex_group_identifier="Cloth1::follow", follow_surface="Floor")
    must("add_pin_keyframe", group_uuid=shirt, vertex_group_identifier="Cloth0::keyed")
    mesh = bpy.data.objects["Cloth1"].data
    rest = [list(v.co) for v in mesh.vertices]
    must("set_pin_animation", group_uuid=shirt, vertex_group_identifier="Cloth1::written",
         positions=[rest, [[x, y, z + 0.1] for x, y, z in rest]])
    pc2 = mod("core.pc2")
    still = bpy.data.objects["Cloth2"]
    frame = np.array([list(still.matrix_world @ v.co) for v in still.data.vertices], dtype=np.float32)
    pc2.write_static_deform_pc2(still, np.stack([frame, frame]), pc2.written_capture_record(still))

    made = must("node_graph_from_scene", name="First")
    listed = made["not_in_graph"]

    def said(*words):
        return any(all(w in line for w in words) for line in listed)
    record("A_unheld_motion_is_listed",
           said("'keyed'", "Cloth0") and said("'written'", "Cloth1") and said("captured", "Cloth2")
           and not said("'follow'"), {"listed": listed})

    def placed():
        return [g["name"] for g in must("get_active_groups")["groups"]]

    def followed():
        rows = must("list_pins", group_uuid=groups()["Shirt"]["uuid"])["pins"]
        return {p["vertex_group_name"]: p["follow_surface"] for p in rows}
    before = [placed(), followed()]
    must("clear_solver")
    must("apply_node_graph", name="First")
    after = [placed(), followed()]
    record("B_groups_keep_their_places", before == after and after[1].get("follow") == "Floor"
           and not changes("First"), {"before": before, "after": after})

    must("clear_solver")
    sheets(1)
    cloth = bpy.data.objects["Cloth0"]
    cloth.vertex_groups.new(name="mine").add([0], 1.0, "REPLACE")
    half = {"source": "SELECTION"}
    graph("Made", [
        node("o", "objects", names=["Cloth0"]), node("g", "group", {"object_type": "SHELL"}),
        node("m", "material", {"object_type": "SHELL"}),
        node("w", "expression", {"expression": "1 + 30 * u"}),
        node("s", "expression", {"expression": "v > 0.9"}), node("t", "expression", {"expression": "v < 0.1"}),
        node("p", "pin", half), node("q", "pin", half),
    ], [("o.objects", "g.objects"), ("g.group", "Setup.groups"), ("m.material", "g.material"),
        ("w.value", "m.bend"), ("s.value", "p.selection"), ("t.value", "q.selection"),
        ("p.pin", "g.pins"), ("q.pin", "g.pins")])
    must("apply_node_graph", name="Made")

    def on_the_mesh():
        return [sorted(v.name for v in cloth.vertex_groups),
                sorted(a.name for a in cloth.data.attributes if a.name.startswith("ppf "))]
    made = on_the_mesh()
    mine, painted = "mine", next(n for n in made[0] if n.endswith(" q"))
    cloth.vertex_groups[painted].add([12], 1.0, "REPLACE")
    edit("Made", *[{"op": "remove", "id": n} for n in ("w", "s", "t", "p", "q")])
    must("apply_node_graph", name="Made")
    left = on_the_mesh()
    record("C_made_data_goes_with_its_node",
           len(made[0]) == 3 and made[1] == ["ppf bend"] and left == [sorted([mine, painted]), []]
           and not changes("Made"), {"made": made, "left": left, "changes": changes("Made")})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS)
