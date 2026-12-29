# File: _node_graph_core_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The parts of the node interface that need no Blender: the formula language,
# graph edits and their checks, name lists, and where nodes are placed. What
# Apply writes is the rig's to check (bl_nodes_*).

import importlib
import sys
import types
from pathlib import Path

import numpy as np
import pytest

NODES = Path(__file__).resolve().parents[1] / "blender_addon" / "nodes"


class _Facts:
    """Stands in for what the add-on declares: tools with no arguments."""

    def tool(self, name):
        return {"inputSchema": {"type": "object", "properties": {}}}

    def material(self, object_type):
        return {}

    def tool_names(self):
        return []

    def argument_error(self, tool, name, value):
        return ""

    connection = scene_defaults = switches = lambda self: {}
    scene_animatable = lockable = lambda self: ()


@pytest.fixture(scope="module")
def nodes():
    # The package's own __init__ registers Blender classes, so it is not run.
    package = types.ModuleType("_nodes_core")
    package.__path__ = [str(NODES)]
    sys.modules["_nodes_core"] = package
    names = ("catalog", "graph", "formula", "layout", "evaluate", "recipes")
    yield types.SimpleNamespace(**{n: importlib.import_module(f"_nodes_core.{n}") for n in names})
    for name in [n for n in sys.modules if n.partition(".")[0] == "_nodes_core"]:
        del sys.modules[name]


@pytest.fixture(scope="module")
def catalog(nodes):
    return nodes.catalog.build(_Facts())


def _value(nodes, text, **env):
    formula = nodes.formula
    tree = formula.parse(text)
    assert formula.names(tree) <= set(env) | set(formula.CONSTANTS)
    return formula.evaluate(tree, env)


def test_a_formula_works_on_numbers_and_on_arrays(nodes):
    assert _value(nodes, "2 * frame + 1", frame=3.0) == 7.0
    x = np.array([0.0, 1.0, 2.0])
    assert _value(nodes, "where(x > 0.5, x ** 2, -1)", x=x).tolist() == [-1.0, 1.0, 4.0]


@pytest.mark.parametrize("text", [
    "__import__('os')", "x.real", "(lambda: 1)()", "[1, 2]", "open('f')", "x if", "'text'"])
def test_a_formula_is_arithmetic_and_nothing_else(nodes, text):
    with pytest.raises(nodes.formula.FormulaError):
        nodes.formula.evaluate(nodes.formula.parse(text), {"x": 1.0})


def test_a_huge_power_is_infinite_at_once_and_no_setting_takes_it(nodes):
    huge = _value(nodes, "9 ** 9 ** 9 ** 9")
    assert np.isinf(huge)
    with pytest.raises(nodes.graph.GraphError, match="finite"):
        nodes.graph.check_value(nodes.catalog.Socket("friction", "FLOAT"), float(huge), "n")


def _row_of_math(nodes, catalog, count):
    rows = [{"id": f"m{i}", "type": "math"} for i in range(count)]
    return nodes.graph.normalized(catalog, {
        "nodes": rows, "links": [[f"m{i}.value", f"m{i + 1}.a"] for i in range(count - 1)]})


def test_a_long_chain_is_ordered_without_recursion(nodes, catalog):
    doc = _row_of_math(nodes, catalog, 3000)
    assert nodes.graph.View(catalog, doc).order() == [f"m{i}" for i in range(3000)]


def test_nodes_without_a_location_run_left_to_right_and_never_overlap(nodes, catalog):
    rows = [{"id": n, "type": "math"} for n in "abcdef"]
    doc = nodes.graph.normalized(catalog, {"nodes": rows, "links": [
        ["a.value", "c.a"], ["b.value", "c.b"], ["c.value", "d.a"], ["e.value", "d.b"]]})
    at = {n["id"]: n["location"] for n in doc["nodes"]}
    for source, target in doc["links"]:
        assert at[source[0]][0] + catalog.get("math").width < at[target[0]][0]
    linked = {tuple(t.split(".")) for _, t in doc["links"]}
    boxes = [(*at[n["id"]], nodes.layout._height(catalog, n, linked)) for n in doc["nodes"]]
    for i, (x, y, height) in enumerate(boxes):
        for other_x, other_y, other_height in boxes[i + 1:]:
            assert x != other_x or y - height >= other_y or other_y - other_height >= y


def test_each_input_has_what_feeds_it_level_and_in_a_band_of_its_own(nodes, catalog):
    # end.a is fed by a chain with two sources of its own, end.b by a third.
    rows = [{"id": n, "type": "math"} for n in ("end", "low", "up", "first", "second", "third")]
    doc = nodes.graph.normalized(catalog, {"nodes": rows, "links": [
        ["low.value", "end.b"], ["up.value", "end.a"], ["second.value", "up.b"], ["first.value", "up.a"],
        ["third.value", "low.a"]]})
    y = {n["id"]: n["location"][1] for n in doc["nodes"]}
    assert y["end"] == y["up"] == y["first"]
    assert y["low"] == y["third"] < y["second"] < y["first"]


def test_an_added_node_leaves_the_others_where_they_are(nodes, catalog):
    doc = _row_of_math(nodes, catalog, 3)
    after = nodes.graph.edited(catalog, doc, [
        {"op": "add", "node": {"id": "new", "type": "float"}}, {"op": "link", "from": "new.value", "to": "m2.b"}])
    at = {n["id"]: n["location"] for n in after["nodes"]}
    assert {k: v for k, v in at.items() if k != "new"} == {n["id"]: n["location"] for n in doc["nodes"]}
    assert at["new"][0] < at["m2"][0] and at["new"][1] < min(n["location"][1] for n in doc["nodes"])


@pytest.mark.parametrize("edits, needle", [
    ([{"op": "link", "from": "m2.value", "to": "m0.a"}], "loop"),
    ([{"op": "remove", "id": "gone"}], "gone"),
    ([{"op": "set", "id": "m0", "values": {"nope": 1.0}}], "nope"),
    ([{"op": "add", "node": {"id": "m0", "type": "math"}}], "two nodes"),
    ([{"op": "sharpen"}], "op is one of"),
    ([{"op": "unlink", "to": "m0.b"}], "no link"),
])
def test_a_wrong_edit_is_refused_and_changes_nothing(nodes, catalog, edits, needle):
    doc = _row_of_math(nodes, catalog, 3)
    before = repr(doc)
    with pytest.raises(nodes.graph.GraphError, match=needle):
        nodes.graph.edited(catalog, doc, [{"op": "set", "id": "m1", "values": {"b": 4.0}}, *edits])
    assert repr(doc) == before


def test_every_new_input_starts_at_a_value_it_accepts(nodes):
    Socket, check = nodes.catalog.Socket, nodes.graph.check_value
    for socket in (Socket("frame", "INT", minimum=1), Socket("low", "FLOAT", maximum=-2.0),
                   Socket("kind", "STRING", choices=("A", "B")), Socket("plain", "FLOAT")):
        assert check(socket, socket.starting, "n") == socket.starting


def test_names_are_a_list_by_commas_or_json(nodes):
    split = nodes.evaluate.split_names
    assert split("Shirt, Pants\nHat,") == ["Shirt", "Pants", "Hat"]
    assert split('["a, b", "c"]') == ["a, b", "c"]
    assert split("[ab]*, c") == ["[ab]*", "c"]
    with pytest.raises(ValueError):
        split('["open')


def test_a_recipe_is_wired_in_with_ids_of_its_own(nodes, catalog):
    doc = nodes.graph.normalized(catalog, {"nodes": [
        {"id": "Range", "type": "math"}, {"id": "Hold", "type": "pin", "props": {"source": "SELECTION"}}], "links": []})
    for recipe in [r for r in nodes.recipes.RECIPES if not r.moves]:
        after = nodes.graph.edited(catalog, doc, [{"op": "recipe", "recipe": recipe.id, "to": "Hold.selection"}])
        ids = [n["id"] for n in after["nodes"]]
        assert len(ids) == len(set(ids)) == 2 + len(recipe.nodes) + 1
        assert ["Above.result", "Hold.selection"] in [list(k) for k in after["links"]]
    with pytest.raises(nodes.graph.GraphError, match="no value per vertex"):
        nodes.graph.edited(catalog, doc, [{"op": "recipe", "recipe": "hem", "to": "Range.a"}])
    with pytest.raises(nodes.graph.GraphError, match="cannot change with time"):
        nodes.graph.edited(catalog, doc, [{"op": "recipe", "recipe": "sweep", "to": "Hold.selection"}])
    with pytest.raises(nodes.graph.GraphError, match="recipe is one of"):
        nodes.graph.edited(catalog, doc, [{"op": "recipe", "recipe": "stripes"}])


def test_a_recipe_starts_from_the_inputs_value_inside_its_limits(nodes):
    Socket, span = nodes.catalog.Socket, nodes.recipes.span
    assert span(Socket("bend", "FLOAT", 10.0), None) == (10.0, 100.0)
    assert span(Socket("bend", "FLOAT", 10.0), 3.0) == (3.0, 30.0)
    assert span(Socket("friction", "FLOAT", 0.0, minimum=0.0, maximum=1.0), 0.5) == (0.5, 1.0)
    low, high = span(Socket("friction", "FLOAT", 0.0, minimum=0.0, maximum=1.0), 1.0)
    assert 0.0 <= low < high == 1.0
    assert span(Socket("plasticity", "FLOAT", 0.0), None) == (0.0, 1.0)


def test_an_image_is_read_between_pixel_centers(nodes):
    values = np.array([[0.0, 1.0]])
    uv = np.array([[0.25, 0.5], [0.5, 0.5], [0.75, 0.5], [1.0, 0.5]])
    assert nodes.formula.sample_image(values, uv, False).tolist() == [0.0, 0.5, 1.0, 1.0]
    assert nodes.formula.sample_image(values, uv, True).tolist() == [0.0, 0.5, 1.0, 0.5]


def test_two_keys_on_one_frame_are_refused(nodes):
    assert nodes.evaluate.parse_keys("1: 0, 60: 5") == [(1.0, 0.0), (60.0, 5.0)]
    with pytest.raises(ValueError, match="two keys"):
        nodes.evaluate.parse_keys("1: 0, 1: 5")
    with pytest.raises(ValueError, match="two keys"):
        nodes.evaluate.parse_vector_keys("1: 0 0 0, 1: 0 0 1")


@pytest.mark.parametrize("values, why", [
    ({"spin_center_mode": "CENTROID", "spin_center": [0, 0, 0]}, "read only while"),
    ({"spin_center": [0, 0, 0], "spin_center_vertex": 1}, "different center modes"),
    ({"frame_start": 50, "frame_end": 50}, "must be after"),
])
def test_an_operation_the_add_on_would_refuse_is_an_error(nodes, values, why):
    with pytest.raises(nodes.graph.GraphError, match=why):
        nodes.evaluate._check_window("op", values)
        nodes.evaluate._check_centers("op", values)


@pytest.mark.parametrize("values", [
    {"spin_center": [0, 0, 0]}, {"spin_center_mode": "VERTEX", "spin_center_vertex": 2}, {"frame_start": 1}])
def test_an_operation_the_add_on_takes_passes(nodes, values):
    nodes.evaluate._check_window("op", values)
    nodes.evaluate._check_centers("op", values)


def test_a_list_of_names_reads_back_as_a_list_from_either_form(nodes, catalog):
    def held(value):
        doc = {"nodes": [{"id": "o", "type": "objects", "values": {"names": value}}], "links": []}
        return nodes.graph.normalized(catalog, doc)["nodes"][0]["values"]["names"]

    assert held("A, B\nC") == ["A", "B", "C"]
    assert held(["A, with a comma", "B"]) == ["A, with a comma", "B"]
    assert held("") == []
    with pytest.raises(nodes.graph.GraphError, match="list of names"):
        held([1])
    for names in (["A", "B"], ["x, y", "[z", " edge "], []):
        assert nodes.graph.split_names(nodes.graph.join_names(names)) == names


class _Scene:
    """Three objects, for the parts of a graph that only list them."""

    def frame_range(self, given):
        return 1, 10, 24.0

    def has_object(self, name):
        return name in ("A", "B", "C")

    def has_field(self, name):
        return name == "Fan"

    def scene_objects(self):
        return ["A", "B", "C"]


def _lists(nodes, catalog, rows, links):
    doc = nodes.graph.normalized(catalog, {"nodes": rows, "links": links})
    return nodes.evaluate, doc


def test_is_in_objects_is_true_for_the_objects_of_the_list(nodes, catalog):
    evaluate, doc = _lists(nodes, catalog, [
        {"id": "some", "type": "objects", "values": {"names": ["A", "C"]}},
        {"id": "in", "type": "in_objects"},
    ], [["some.objects", "in.objects"]])
    ev = evaluate.Evaluator(catalog, doc, _Scene())
    assert [ev.value("in", "result", evaluate.Context(n, i, 3)) for i, n in enumerate("ABC")] == [True, False, True]


def test_the_objects_that_reach_a_node_are_those_its_outputs_act_on(nodes, catalog):
    evaluate, doc = _lists(nodes, catalog, [
        {"id": "some", "type": "objects", "values": {"names": ["B"]}},
        {"id": "pin", "type": "pin"}, {"id": "loose", "type": "pin"},
        {"id": "g", "type": "group"},
    ], [["some.objects", "g.objects"], ["pin.pin", "g.pins"]])
    assert evaluate.reaching(catalog, doc, _Scene(), None, "pin") == ["B"]
    assert evaluate.reaching(catalog, doc, _Scene(), None, "loose") is None


def _past(nodes, catalog, rows, links):
    doc = nodes.graph.normalized(catalog, {"nodes": rows, "links": links})
    return nodes.graph.bypassed(catalog, doc)["links"]


def test_a_muted_value_node_passes_its_input_on(nodes, catalog):
    rows = [{"id": "f", "type": "float"}, {"id": "a", "type": "math", "mute": True},
            {"id": "b", "type": "math", "mute": True}, {"id": "m", "type": "math"}]
    links = [["f.value", "a.b"], ["a.value", "b.a"], ["b.value", "m.a"]]
    assert ["f.value", "m.a"] in _past(nodes, catalog, rows, links)
    # With nothing wired into it the link is gone, and the target keeps its own value.
    assert _past(nodes, catalog, rows, links[1:]) == []


def test_a_muted_node_passes_only_what_the_target_takes(nodes, catalog):
    rows = [{"id": "f", "type": "float"}, {"id": "c", "type": "compare", "mute": True},
            {"id": "s", "type": "separate_xyz", "mute": True}, {"id": "v", "type": "vector"},
            {"id": "m", "type": "math"}]
    # Blender draws no line from a number to a Boolean, so nothing passes.
    assert _past(nodes, catalog, rows, [["f.value", "c.a"], ["c.result", "m.a"]]) == [["f.value", "c.a"]]
    assert _past(nodes, catalog, rows, [["v.value", "s.vector"], ["s.x", "m.a"]]) == [["v.value", "s.vector"]]


def test_a_muted_material_node_passes_the_material_on(nodes, catalog):
    rows = [{"id": "m", "type": "material"}, {"id": "l", "type": "lock_material", "mute": True},
            {"id": "n", "type": "material", "mute": True}, {"id": "g", "type": "group"}]
    links = [["m.material", "l.material"], ["l.material", "n.base"], ["n.material", "g.material"]]
    assert ["m.material", "g.material"] in _past(nodes, catalog, rows, links)
    # With no base wired into it the link is gone.
    assert _past(nodes, catalog, rows, links[1:]) == []


def test_a_muted_filter_node_passes_its_objects_on(nodes, catalog):
    rows = [{"id": "f", "type": "find_objects"}, {"id": "k", "type": "filter_objects", "mute": True},
            {"id": "g", "type": "group"}]
    links = [["f.objects", "k.objects"], ["k.objects", "g.objects"]]
    assert ["f.objects", "g.objects"] in _past(nodes, catalog, rows, links)
    # With no objects wired into it the link is gone.
    assert _past(nodes, catalog, rows, links[1:]) == []


def _errors(nodes, catalog, rows, links):
    doc = nodes.graph.normalized(catalog, {"nodes": [{"id": "out", "type": "output"}, *rows], "links": links})
    return [e["message"] for e in nodes.evaluate.evaluate(catalog, doc, _Scene()).errors]


@pytest.mark.parametrize("source, errors", [
    ("SCRIPT", []), ("Fan", []), ("Fna", ["no force field object 'Fna'; name one, or SCRIPT"])])
def test_a_force_field_target_names_a_field_or_the_script(nodes, catalog, source, errors):
    rows = [{"id": "t", "type": "force_field_target", "values": {"source": source}}]
    assert _errors(nodes, catalog, rows, [["t.scene", "out.scene"]]) == errors


def test_an_object_argument_of_an_action_names_an_object_of_the_scene(nodes):
    class Facts(_Facts):
        def tool(self, name):
            return {"inputSchema": {"type": "object", "properties": {"object_a": {"type": "string"}}}}

    catalog = nodes.catalog.build(Facts())
    assert catalog.inputs("action", {"tool": "snap", "until": ""})["object_a"].picks == "object"

    def act(name):
        rows = [{"id": "a", "type": "action", "props": {"tool": "snap"}, "values": {"object_a": name}}]
        return _errors(nodes, catalog, rows, [["a.then", "out.actions"]])

    assert act("A") == []
    assert act("Gone") == ["the scene has no object 'Gone'"]
