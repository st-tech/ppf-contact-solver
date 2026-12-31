# File: scenarios/bl_nodes_pin_lookups.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Apply asks for each pin several times, before it is there and after. Each ask
# goes to Blender's search by name, so the pin names Python reads grow with the
# pins and not with their square. Counted, not timed.

from __future__ import annotations

from . import _nodes_lib as n
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_BODY = r"""
models = mod("models.groups")


def pinned(count):
    '''Pin names read by a first Apply of *count* pins, and by one that turns
    their order round.'''
    sheets(1, cuts=12)
    cloth = bpy.data.objects["Cloth0"]
    for i in range(count):
        cloth.vertex_groups.new(name="p%d" % i).add([i], 1.0, "REPLACE")

    def doc(order):
        return ([node("s", "group", {"object_type": "SHELL"}, name="Pinned %d" % count),
                 node("o", "objects", names=["Cloth0"])]
                + [node("p%d" % i, "pin", vertex_group="p%d" % i) for i in range(count)],
                [["o.objects", "s.objects"], ["s.group", "Setup.groups"]]
                + [["p%d.pin" % i, "s.pins"] for i in order])

    name = "Graph %d" % count
    graph(name, *doc(range(count)))
    held, calls = models.decode_vertex_group_identifier, []
    models.decode_vertex_group_identifier = lambda text: (calls.append(None), held(text))[1]
    try:
        must("apply_node_graph", name=name)
        first = len(calls)
    finally:
        models.decode_vertex_group_identifier = held
    group = groups()["Pinned %d" % count]
    listed = [p["vertex_group_name"] for p in must("list_pins", group_uuid=group["uuid"])["pins"]]
    again = changes(name)
    must("delete_node_graph", name=name)
    must("delete_group", group_uuid=group["uuid"])
    graph(name, *doc(reversed(range(count))))
    must("apply_node_graph", name=name)
    group = groups()["Pinned %d" % count]
    turned = [p["vertex_group_name"] for p in must("list_pins", group_uuid=group["uuid"])["pins"]]
    wanted = ["p%d" % i for i in range(count)]
    must("delete_node_graph", name=name)
    must("delete_group", group_uuid=group["uuid"])
    return first, listed == wanted and not again and turned == wanted[::-1]


try:
    small, small_right = pinned(20)
    large, large_right = pinned(80)
    record("A_pins_are_written_as_asked", small_right and large_right, {})
    record("B_names_read_grow_with_the_pins", large < 6 * max(small, 1) and large < 20 * 80,
           {"20": small, "80": large})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return n.driver(_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return n.verdict(ctx, ["A_pins_are_written_as_asked", "B_names_read_grow_with_the_pins"])
