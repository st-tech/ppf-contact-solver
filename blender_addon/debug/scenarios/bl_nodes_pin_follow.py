# File: scenarios/bl_nodes_pin_follow.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Follow Surface as an input of the Pin node.
#
#   A. check_refuses: no Static collider, operations beside it, a rigid group.
#   B. apply_follows: the pin follows a collider of a Static group the same
#      graph makes after the cloth's, and a second Check has nothing to do.
#   C. graph_from_scene_keeps_it.
#   D. leaving_it_out_stops: Apply clears it, and operations take its place.
#
# Pure UI scenario: no server, no solver.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = ("A_check_refuses", "B_apply_follows", "C_graph_from_scene_keeps_it", "D_leaving_it_out_stops")

_DRIVER_BODY = r"""
try:
    sheets()
    bpy.data.objects["Cloth0"].vertex_groups.new(name="band").add([0, 1, 2], 1.0, "REPLACE")

    def built(name, follow, object_type="SHELL", floor=True, spin=False):
        nodes = [node("o", "objects", names="Cloth0"), node("g", "group", {"object_type": object_type}),
                 node("p", "pin", vertex_group="band", **({"follow_surface": follow} if follow else {}))]
        links = [("o.objects", "g.objects"), ("p.pin", "g.pins"), ("g.group", "Setup.groups")]
        if floor:
            nodes += [node("f", "objects", names="Floor"), node("s", "group", {"object_type": "STATIC"})]
            links += [("f.objects", "s.objects"), ("s.group", "Setup.groups")]
        if spin:
            nodes.append(node("op", "pin_operation", {"op_type": "SPIN"}))
            links.append(("op.operation", "p.operations"))
        graph(name, nodes, links)

    def held():
        found = [p for g in must("get_active_groups")["groups"] for p in must("list_pins", group_uuid=g["uuid"])["pins"]]
        return [(p["vertex_group_name"], p["follow_surface"]) for p in found]

    def errors(name):
        return " ".join(e["message"] for e in must("check_node_graph", name=name)["errors"])

    refused = {}
    for name, args in (("NoStatic", {"follow": "Cloth1"}), ("Gone", {"follow": "Nobody"}),
                       ("Both", {"follow": "Floor", "spin": True}), ("Rigid", {"follow": "Floor", "object_type": "PDRD"})):
        built(name, **args)
        refused[name] = errors(name)
    words = {"NoStatic": "Static group", "Gone": "Nobody", "Both": "takes no operation", "Rigid": "PDRD"}
    record("A_check_refuses", all(words[k] in refused[k] for k in words), refused)

    built("G", "Floor")
    must("apply_node_graph", name="G")
    record("B_apply_follows", held() == [("band", "Floor")] and changes("G") == [], {"held": held(), "left": changes("G")})

    must("node_graph_from_scene", name="Copy")
    values = [n["values"] for n in must("get_node_graph", name="Copy")["graph"]["nodes"] if n["type"] == "pin"]
    record("C_graph_from_scene_keeps_it", [v.get("follow_surface") for v in values] == ["Floor"], {"values": values})

    built("H", "", spin=True)
    must("apply_node_graph", name="H")
    record("D_leaving_it_out_stops", ("band", "") in held() and ("band", "Floor") not in held(), {"held": held()})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS)
