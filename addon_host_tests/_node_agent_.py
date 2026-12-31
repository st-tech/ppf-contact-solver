# File: _node_agent_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What a graph edit and a check tell an agent, and where the nodes it adds are
# placed. No Blender; the tools themselves are the rig's (bl_nodes_agent).

import ast
import importlib
import sys
import types
from pathlib import Path

import pytest

NODES = Path(__file__).resolve().parents[1] / "blender_addon" / "nodes"


class _Facts:
    def tool(self, name):
        return {"inputSchema": {"type": "object", "properties": {}}}

    def material(self, object_type):
        return {}

    def tool_names(self):
        return []

    connection = scene_defaults = switches = lambda self: {}
    scene_animatable = lockable = lambda self: ()


@pytest.fixture(scope="module")
def nodes():
    package = types.ModuleType("_nodes_agent")
    package.__path__ = [str(NODES)]
    sys.modules["_nodes_agent"] = package
    names = ("catalog", "graph", "evaluate")
    yield types.SimpleNamespace(**{n: importlib.import_module(f"_nodes_agent.{n}") for n in names})
    for name in [n for n in sys.modules if n.partition(".")[0] == "_nodes_agent"]:
        del sys.modules[name]


@pytest.fixture(scope="module")
def catalog(nodes):
    return nodes.catalog.build(_Facts())


def _node(node_id, kind, props=None, **values):
    return {"id": node_id, "type": kind, "props": props or {}, "values": values}


def _graph(nodes, catalog, rows, links=()):
    return nodes.graph.normalized(catalog, {"nodes": rows, "links": [list(k) for k in links]})


def test_a_change_of_properties_names_what_it_took_away(nodes, catalog):
    doc = _graph(nodes, catalog, [_node("v", "float"), _node("m", "math", b=2.0), _node("n", "math")],
                 [("v.value", "n.b")])
    report = {}
    nodes.graph.edited(catalog, doc, [
        {"op": "set", "id": "m", "props": {"operation": "SINE"}},
        {"op": "set", "id": "n", "props": {"operation": "SINE"}}], report)
    assert report["dropped"] == ["m.b = 2.0", "link v.value to n.b"]
    assert report["added"] == []


def test_an_error_of_the_whole_graph_names_its_edit(nodes, catalog):
    doc = _graph(nodes, catalog, [_node("a", "math"), _node("b", "math")])
    with pytest.raises(nodes.graph.GraphError, match=r"edit 1: no input 'bb'; did you mean 'b'\?"):
        nodes.graph.edited(catalog, doc, [
            {"op": "set", "id": "a", "values": {"a": 1.0}},
            {"op": "link", "from": "a.value", "to": "b.bb"}])


def test_a_near_name_is_offered(nodes, catalog):
    with pytest.raises(nodes.graph.GraphError, match="did you mean 'math'"):
        _graph(nodes, catalog, [_node("a", "maths")])


def test_a_weight_map_needs_its_input(nodes, catalog):
    doc = _graph(nodes, catalog, [_node("out", "output")])
    with pytest.raises(nodes.graph.GraphError, match="give to"):
        nodes.graph.edited(catalog, doc, [{"op": "recipe", "recipe": "hem"}])
    report = {}
    nodes.graph.edited(catalog, doc, [{"op": "recipe", "recipe": "fan"}], report)
    assert "Force" in report["added"]


def test_an_added_node_stands_left_of_the_output_and_arrange_follows_the_links(nodes, catalog):
    doc = _graph(nodes, catalog, [_node("out", "output")])
    out = doc["nodes"][0]["location"][0]
    for name in ("a", "b"):
        doc = nodes.graph.edited(catalog, doc, [{"op": "add", "node": _node(name, "math")}])
    assert all(n["location"][0] < out for n in doc["nodes"] if n["id"] != "out")
    doc = nodes.graph.edited(catalog, doc, [
        {"op": "link", "from": "a.value", "to": "b.a"}, {"op": "arrange"}])
    at = {n["id"]: n["location"][0] for n in doc["nodes"]}
    assert at["a"] < at["b"]


def test_a_result_nothing_reads_is_warned_of(nodes, catalog):
    doc = _graph(nodes, catalog, [
        _node("out", "output"), _node("a", "math"), _node("b", "math"),
        dict(_node("off", "math"), mute=True)], [("a.value", "b.a")])
    world = types.SimpleNamespace(frame_range=lambda values: (1, 60, 30.0))
    setup = nodes.evaluate.evaluate(catalog, doc, world)
    assert [w["node"] for w in setup.warnings] == ["b"]


_ARGUMENTS = {
    "group_uuid": {"type": "string", "description": "UUID of the group."},
    "object_names": {"type": "array", "items": {"type": "string"}},
    "frames": {"type": "array", "items": {"type": "integer"}},
}


class _ToolFacts(_Facts):
    def tool(self, name):
        return {"inputSchema": {"type": "object", "properties": _ARGUMENTS, "required": ["group_uuid"]}}

    def argument_error(self, tool, name, value):
        return "Parameter 'frames' must be a list" if name == "frames" and not isinstance(value, list) else ""


def test_an_actions_arguments_are_read_as_the_tool_reads_them(nodes):
    catalog = nodes.catalog.build(_ToolFacts())
    sockets = catalog.inputs("action", {"tool": "t"})
    assert (sockets["object_names"].kind, sockets["object_names"].names) == ("STRING", True)
    assert (sockets["frames"].kind, sockets["frames"].numbers) == ("ANY", "INT")
    assert sockets["group_uuid"].description == "Group name, or its UUID."

    world = types.SimpleNamespace(frame_range=lambda values: (1, 60, 30.0), has_object=lambda name: True)

    def run(**values):
        doc = _graph(nodes, catalog, [_node("out", "output"), _node("a", "action", {"tool": "t"}, **values)],
                     [("a.then", "out.actions")])
        return nodes.evaluate.evaluate(catalog, doc, world)

    typed = run(group_uuid="Cloth", frames="10, 20")
    assert not typed.errors and typed.actions[0]["args"]["frames"] == [10, 20]
    bad = run(group_uuid="Cloth", frames="ten, 20")
    assert [(e["node"], e["socket"]) for e in bad.errors] == [("a", "frames")] and not bad.actions
    good = run(group_uuid="Cloth", object_names="Shirt, Flag")
    assert not good.errors and good.actions[0]["args"]["object_names"] == ["Shirt", "Flag"]


def test_no_graph_tool_runs_as_an_action():
    source = (NODES.parent / "mcp" / "handlers" / "nodes.py").read_text()
    handlers, graph_tools = set(), None
    for item in ast.parse(source).body:
        if isinstance(item, ast.FunctionDef) and any(
                isinstance(d, ast.Name) and d.id == "mcp_handler" for d in item.decorator_list):
            handlers.add(item.name)
        if isinstance(item, ast.Assign) and item.targets[0].id == "GRAPH_TOOLS":
            graph_tools = set(ast.literal_eval(item.value.args[0]))
    assert handlers == graph_tools
