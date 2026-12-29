# File: scenarios/bl_nodes_lookups.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What the node editor works out once, counted.
#
#   A. sockets_are_built_once: a redraw asks every socket for its catalog row;
#      after the first time no tool schema or material is read again.
#   B. a_subgraph_follows_its_graph: an input added to the graph a Subgraph node
#      uses appears on that node.
#   C. check_looks_no_object_up_by_name: Check of a graph asks the scene for no
#      object by name, and Blender's lookup, which walks the objects, is so not
#      made once per object. The record's UUIDs are found from one walk.
#   D. graph_from_scene_walks_the_file_once: one copy pass and one UUID index,
#      not one for each tool call it reads the scene with.
#   E. apply_grows_with_the_pins: four times the objects and pins brings at most
#      about four times the pin lookups, and no more questions of which objects
#      can be selected, each of which lists the view layer.
#
# Pure UI scenario: no server, no solver.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = (
    "A_sockets_are_built_once",
    "B_a_subgraph_follows_its_graph",
    "C_check_looks_no_object_up_by_name",
    "D_graph_from_scene_walks_the_file_once",
    "E_apply_grows_with_the_pins",
)

_DRIVER_BODY = r"""
import sys as _sys

try:
    tree_mod, catalog_mod, service = mod("nodes.tree"), mod("nodes.catalog"), mod("nodes.service")
    reg = mod("core.uuid_registry")

    def setup(name, count):
        sheets(count)
        names = ["Cloth%d" % i for i in range(count)]
        for obj in [bpy.data.objects[n] for n in names]:
            obj.vertex_groups.new(name="pin").add([0, 1], 1.0, "ADD")
        graph(name, [node("o", "objects", names=names), node("m", "material"), node("g", "group"),
                     node("p", "pin", vertex_group="pin"), node("op", "pin_operation")],
              [("o.objects", "g.objects"), ("m.material", "g.material"), ("g.group", "Setup.groups"),
               ("op.operation", "p.operations"), ("p.pin", "g.pins")])
        must("apply_node_graph", name=name)
        return tree_mod.find_tree(name)

    # -- A ----------------------------------------------------------------
    tree = setup("A", 3)

    def read_every_socket():
        rows = 0
        for n in tree.nodes:
            rows += len(n.addable())
            for s in (*n.inputs, *n.outputs):
                rows += tree_mod.declared(s) is not None
        return rows

    first = read_every_socket()
    calls = []
    real = catalog_mod.socket_from_schema
    catalog_mod.socket_from_schema = lambda *a, **k: calls.append(1) or real(*a, **k)
    try:
        second = read_every_socket()
        service.check(tree)
    finally:
        catalog_mod.socket_from_schema = real
    record("A_sockets_are_built_once", not calls and first == second and first > 50,
           {"rows": [first, second], "schemas_read_again": len(calls)})

    # -- B ----------------------------------------------------------------
    graph("Inner", [node("first", "graph_input", {"name": "First", "kind": "FLOAT"})], [])
    graph("Outer", [node("kit", "subgraph", {"graph": "Inner"})], [])
    outer = tree_mod.find_tree("Outer")
    before = [s.identifier for s in outer.nodes["kit"].inputs]
    edit("Inner", {"op": "add", "node": node("second", "graph_input", {"name": "Second", "kind": "FLOAT"})})
    after = [s.identifier for s in outer.nodes["kit"].inputs]
    declared = [tree_mod.declared(s) is not None for s in outer.nodes["kit"].inputs]
    record("B_a_subgraph_follows_its_graph", before == ["First"] and after == ["First", "Second"] and all(declared),
           {"before": before, "after": after, "declared": declared})

    # -- C ----------------------------------------------------------------
    class Objects:
        def __init__(self, real, asked):
            self.real, self.asked = real, asked

        def get(self, name, default=None):
            self.asked.append(name)
            return self.real.get(name, default)

        def __getitem__(self, name):
            self.asked.append(name)
            return self.real[name]

        def __iter__(self):
            return iter(self.real)

        def __getattr__(self, name):
            return getattr(self.real, name)

    class Scene:
        def __init__(self, real, asked):
            self.real, self.objects = real, Objects(real.objects, asked)

        def __getattr__(self, name):
            return getattr(self.real, name)

    found = {}
    for count in (3, 9):
        tree = setup("C%d" % count, count)
        asked, unindexed = [], []
        real_by_uuid = reg.get_object_by_uuid

        def by_uuid(uid):
            if _sys._getframe(1).f_code.co_name == "_name" and not reg._index.depth:
                unindexed.append(uid)
            return real_by_uuid(uid)

        reg.get_object_by_uuid = by_uuid
        try:
            reply = service.check(tree, Scene(bpy.context.scene, asked))
        finally:
            reg.get_object_by_uuid = real_by_uuid
        found[count] = (len(asked), len(unindexed), reply["valid"], reply["changes"])
        must("delete_node_graph", name="C%d" % count)
        for group in list(groups().values()):
            must("delete_group", group_uuid=group["uuid"])
    record("C_check_looks_no_object_up_by_name",
           all(row == (0, 0, True, []) for row in found.values()), {str(k): v for k, v in found.items()})

    # -- D ----------------------------------------------------------------
    setup("D", 9)
    passes, builds = [], []
    real_split, real_indexed = reg._split_shared_uuids, reg._indexed_objects

    def split():
        passes.append(1)
        return real_split()

    def indexed():
        if reg._index.objects is None:
            builds.append(1)
        return real_indexed()

    reg._split_shared_uuids, reg._indexed_objects = split, indexed
    try:
        made, left = mod("nodes.scene_graph").graph_from_scene("Made")
    finally:
        reg._split_shared_uuids, reg._indexed_objects = real_split, real_indexed
    record("D_graph_from_scene_walks_the_file_once",
           len(passes) == 1 and len(builds) <= 2 and not left and changes("Made") == [],
           {"copy_passes": len(passes), "index_builds": len(builds), "left": left})

    # -- E ----------------------------------------------------------------
    handlers = mod("mcp.handlers.group")
    counted = {}
    for count in (4, 16):
        # Nothing of the graphs before is left for these to be applied over.
        for t in list(tree_mod.trees()):
            bpy.data.node_groups.remove(t)
        for group in list(groups().values()):
            must("delete_group", group_uuid=group["uuid"])
        held = tree_mod.scene_nodes(bpy.context.scene)
        held.tree, held.record = None, "{}"
        resolved, listed = [], []
        real_resolve, real_selectable = reg.resolve_pin, handlers._check_selectable
        reg.resolve_pin = lambda item: resolved.append(1) or real_resolve(item)
        handlers._check_selectable = lambda objects: listed.append(1) or real_selectable(objects)
        try:
            setup("E%d" % count, count)
        finally:
            reg.resolve_pin, handlers._check_selectable = real_resolve, real_selectable
        counted[count] = (len(resolved), len(listed))
    few, many = counted[4], counted[16]
    record("E_apply_grows_with_the_pins", 0 < many[0] <= 5 * few[0] and many[1] == few[1],
           {str(k): v for k, v in counted.items()})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS)
