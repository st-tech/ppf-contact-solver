# File: scenarios/bl_nodes_large_graph.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What a large graph costs to read, write, follow and draw. NodeSocket.links
# walks every link of a tree, so one call per socket took seconds at a few
# hundred nodes, and a Subgraph node, which read its whole graph for each of its
# sockets, took a redraw of 20 of them to 11 seconds. Counted, not timed.

from __future__ import annotations

from . import _nodes_lib as n
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_BODY = r"""
import sys
from contextlib import contextmanager

tree_mod = mod("nodes.tree")
graph_mod = mod("nodes.graph")


@contextmanager
def counting(owner, name, wrap=lambda f: f):
    held, calls = owner.__dict__[name], []
    inner = held.fget if isinstance(held, property) else held

    def counted(*args, **kwargs):
        calls.append(None)
        return inner(*args, **kwargs)

    setattr(owner, name, property(counted) if isinstance(held, property) else counted)
    try:
        yield calls
    finally:
        setattr(owner, name, held)


def chain(count):
    nodes = [node("v%d" % i, "float", value=float(i)) for i in range(count)]
    nodes += [node("m%d" % i, "math") for i in range(count)]
    return nodes, [["v%d.value" % i, "m%d.a" % i] for i in range(count)]


try:
    nodes, links = chain(30)
    graph("Chain", nodes, links)
    tree = bpy.data.node_groups["Chain"]

    # A reroute, a muted link and a muted node read as they always did.
    loose = tree.nodes.new("NodeReroute")
    via = tree.nodes.new("NodeReroute")
    tree.links.new(tree.nodes["v0"].outputs[0], via.inputs[0])
    tree.links.new(via.outputs[0], tree.nodes["m0"].inputs["b"])
    tree.links.new(loose.outputs[0], tree.nodes["m1"].inputs["b"])
    tree.links.new(tree.nodes["v2"].outputs[0], tree.nodes["m2"].inputs["b"]).is_muted = True
    tree.nodes["v3"].mute = True

    with counting(bpy.types.NodeSocket, "links") as asked:
        doc = tree_mod.read_graph(tree)
    values = {row["id"]: row["values"] for row in doc["nodes"]}
    got = {t: s for s, t in doc["links"]}
    record("A_reading_walks_the_links_once", len(asked) <= 2, {"asked": len(asked)})
    record("B_reroutes_and_mutes_read",
           got.get("m0.b") == "v0.value" and "m1.b" not in got and "m2.b" not in got
           and "b" not in values["m0"] and "b" in values["m1"] and "b" in values["m2"]
           and "a" not in values["m0"] and "a" in values["m3"],
           {"links": {k: got[k] for k in ("m0.b", "m3.a") if k in got},
            "values": {k: values[k] for k in ("m0", "m1", "m2", "m3")}})

    doc["links"] = [[s, t] for s, t in doc["links"] if t != "m5.a"] + [["v4.value", "m5.a"]]
    with counting(bpy.types.NodeSocket, "links") as asked:
        tree_mod.write_graph(tree, doc)
    after = {t: s for s, t in tree_mod.read_graph(tree)["links"]}
    record("C_writing_walks_the_links_once",
           len(asked) <= 2 and after.get("m5.a") == "v4.value" and after.get("m0.b") == "v0.value",
           {"asked": len(asked), "m5": after.get("m5.a")})

    # Writing a graph a tree already holds does not set every node's mute,
    # which updates the whole tree each time.
    doc = tree_mod.read_graph(tree)
    with counting(tree_mod.SolverNodeTree, "update") as updated:
        tree_mod.write_graph(tree, doc)
    record("G_writing_the_same_graph_updates_no_node", len(updated) <= 2 and tree.nodes["v3"].mute,
           {"updates": len(updated)})

    # Checking the links costs in proportion to them.
    def resumed(count):
        nodes, links = chain(count)
        doc = {"nodes": nodes, "links": links}
        calls = []

        def seen(frame, event, arg):
            code = frame.f_code
            if event == "call" and code.co_name == "<genexpr>" and code.co_filename == graph_mod.__file__:
                calls.append(None)

        sys.setprofile(seen)
        try:
            graph_mod.normalized(mod("nodes.facts").catalog(), doc)
        finally:
            sys.setprofile(None)
        return len(calls)

    small, large = resumed(50), resumed(200)
    record("D_checking_links_grows_with_them", large < 6 * max(small, 1), {"50": small, "200": large})

    # A Subgraph node reads the inputs and outputs of its graph, not the rest.
    graph("Sub", [node("in", "graph_input", {"name": "Amount"}, value=2.0),
                  node("out", "graph_output", {"name": "Result"})]
          + chain(30)[0], chain(30)[1] + [["in.value", "out.value"]])
    graph("Use", [node("s", "subgraph", {"graph": "Sub"})], [])
    use = bpy.data.node_groups["Use"].nodes["s"]
    with counting(tree_mod, "socket_value") as read:
        names = [spec.name for spec in map(tree_mod.declared, [*use.inputs, *use.outputs])]
    record("E_a_subgraph_reads_its_interface_only",
           names == ["Amount", "Result"] and len(read) <= 2 * len(names),
           {"names": names, "values_read": len(read)})

    # An update of the scene asks nothing of an input that holds no text.
    graph("Empty", [node("t%d" % i, "text") for i in range(30)], [])
    must("delete_node_graph", name="Chain")
    must("delete_node_graph", name="Use")
    must("delete_node_graph", name="Sub")
    with counting(tree_mod, "declared") as asked:
        mod("nodes.pickers").follow()
    record("F_following_skips_empty_inputs", len(asked) == 0, {"asked": len(asked)})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return n.driver(_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return n.verdict(ctx, [
        "A_reading_walks_the_links_once", "B_reroutes_and_mutes_read", "C_writing_walks_the_links_once",
        "D_checking_links_grows_with_them", "E_a_subgraph_reads_its_interface_only",
        "F_following_skips_empty_inputs", "G_writing_the_same_graph_updates_no_node"])
