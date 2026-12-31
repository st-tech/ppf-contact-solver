# File: scenarios/bl_nodes_hand_work.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Keyframes, operations and collision windows added by hand on what a node graph
# writes. Apply replaces its own entries and leaves the others.
#
#   A. unchanged_graph_changes_nothing -- with hand entries beside the graph's,
#      a second Apply has no step and every entry is there.
#   B. changed_graph_keeps_hand_work -- new values replace the graph's entries,
#      one each, and a hand operation stays where it was, on top.
#   C. dropped_nodes_take_only_their_own -- with the setting nodes gone only the
#      hand entries are left.
#   D. pin_with_hand_work_stays -- removing the pin's node keeps the pin while
#      it holds an operation added by hand.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

CHECKS = ("A_unchanged_graph_changes_nothing", "B_changed_graph_keeps_hand_work",
          "C_dropped_nodes_take_only_their_own", "D_pin_with_hand_work_stays")

_BODY = r"""
try:
    sheets(1)
    bpy.data.objects["Cloth0"].vertex_groups.new(name="pin").add([0, 1], 1.0, "REPLACE")
    graph("H", [node("f", "objects", names="Floor"), node("s", "group", {"object_type": "STATIC"}),
                node("c", "objects", names="Cloth0"),
                node("g", "group", {"object_type": "SHELL"}, collision_windows=True),
                node("so", "static_operation", {"op_type": "MOVE_BY"}, delta=[0, 0, 0.1]),
                node("v", "velocity", frame=5, speed=1.0, direction=[1, 0, 0]),
                node("w", "collision_window", frame_start=10, frame_end=20),
                node("p", "pin", vertex_group="pin"),
                node("po", "pin_operation", {"op_type": "MOVE_BY"}, delta=[0, 0, 0.2])],
          [("f.objects", "s.objects"), ("s.group", "Setup.groups"), ("so.setting", "s.settings"),
           ("c.objects", "g.objects"), ("g.group", "Setup.groups"), ("v.setting", "g.settings"),
           ("w.setting", "g.settings"), ("po.operation", "p.operations"), ("p.pin", "g.pins")])
    must("apply_node_graph", name="H")
    ids = {g["object_type"]: g["uuid"] for g in groups().values()}
    floor = {"group_uuid": ids["STATIC"], "object_name": "Floor"}
    cloth = {"group_uuid": ids["SHELL"], "object_name": "Cloth0"}
    pins = must("list_pins", group_uuid=ids["SHELL"])["pins"]
    pin = {"group_uuid": ids["SHELL"], "vertex_group_identifier": pins[0]["vertex_group_identifier"]}

    def held():
        return {
            "static": [[o["op_type"], round(o.get("delta", [0, 0, 0])[2], 3) if o["op_type"] == "MOVE_BY" else None]
                       for o in must("list_static_ops", **floor)["static_ops"]],
            "velocity": [[k["frame"], round(k["speed"], 3)]
                         for k in must("list_velocity_keyframes", **cloth)["keyframes"]],
            "windows": [[w["frame_start"], w["frame_end"]]
                        for w in must("list_collision_windows", **cloth)["windows"]],
            "pin": [[o["op_type"], round(o.get("delta", [0, 0, 0])[2], 3) if o["op_type"] == "MOVE_BY" else None]
                    for o in must("list_pin_operations", **pin)["operations"]],
        }

    must("add_static_op", **floor, op_type="SPIN")
    must("add_velocity_keyframe", **cloth, frame=30, speed=2.0, direction=[0, 1, 0])
    must("add_collision_window", **cloth, frame_start=40, frame_end=50)
    must("add_pin_operation", **pin, op_type="SPIN")
    before = held()
    again = must("apply_node_graph", name="H")
    record("A_unchanged_graph_changes_nothing", again["change_count"] == 0 and held() == before
           and len(before["static"]) == len(before["velocity"]) == len(before["windows"]) == len(before["pin"]) == 2,
           {"changes": again.get("changes"), "before": before, "after": held()})

    edit("H", {"op": "set", "id": "so", "values": {"delta": [0, 0, 0.3]}},
         {"op": "set", "id": "v", "values": {"speed": 3.0}},
         {"op": "set", "id": "w", "values": {"frame_start": 12}},
         {"op": "set", "id": "po", "values": {"delta": [0, 0, 0.4]}})
    reply = must("apply_node_graph", name="H")
    now = held()
    record("B_changed_graph_keeps_hand_work",
           now["static"] == [["SPIN", None], ["MOVE_BY", 0.3]]
           and now["velocity"] == [[5, 3.0], [30, 2.0]]
           and sorted(now["windows"]) == [[12, 20], [40, 50]]
           and now["pin"] == [["SPIN", None], ["MOVE_BY", 0.4]]
           and "added by hand" in str(reply.get("warnings")),
           {"held": now, "warnings": reply.get("warnings")})

    edit("H", *({"op": "remove", "id": i} for i in ("so", "v", "w", "po")))
    must("apply_node_graph", name="H")
    now = held()
    record("C_dropped_nodes_take_only_their_own",
           now == {"static": [["SPIN", None]], "velocity": [[30, 2.0]], "windows": [[40, 50]],
                   "pin": [["SPIN", None]]}, {"held": now})

    edit("H", {"op": "remove", "id": "p"})
    reply = must("apply_node_graph", name="H")
    left = must("list_pins", group_uuid=ids["SHELL"])["pins"]
    record("D_pin_with_hand_work_stays",
           len(left) == 1 and [o[0] for o in held()["pin"]] == ["SPIN"]
           and "stays" in str(reply.get("warnings")),
           {"pins": left, "warnings": reply.get("warnings")})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, CHECKS)
