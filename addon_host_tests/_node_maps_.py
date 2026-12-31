# File: _node_maps_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The values of a graph that differ per vertex, and what a graph says when one
# cannot mean what it looks like: a formula's inputs, a vertex group that is not
# there, a map that is the same everywhere. No Blender.

import importlib
import sys
import types
from pathlib import Path

import numpy as np
import pytest

NODES = Path(__file__).resolve().parents[1] / "blender_addon" / "nodes"
POINTS = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 1.0]])


class _Facts:
    def tool(self, name):
        return {"inputSchema": {"type": "object", "properties": {}}}

    def material(self, object_type):
        return {"bend": {"schema": {"type": "number", "minimum": 0}, "default": 1.0,
                         "animatable": True, "map": "bend"}}

    def tool_names(self):
        return []

    connection = scene_defaults = switches = lambda self: {}
    scene_animatable = lockable = lambda self: ()


class _World:
    def frame_range(self, given):
        return 1, 60, 24.0

    def has_object(self, name):
        return True

    def vertex_count(self, name):
        # As the Blender world answers for a Bezier curve.
        if name == "Curve":
            raise sys.modules["_nodes_maps.graph"].GraphError("Curve is a curve, use a mesh or Hair Curves")
        return len(POINTS)

    def object_info(self, name):
        return {"vertex_count": 0 if name == "Curve" else len(POINTS)}

    def is_curve(self, name):
        return False

    def has_vertex_group(self, name, group):
        return False

    def name_seed(self, name):
        return 1

    def vertices(self, name):
        return POINTS, np.zeros_like(POINTS)

    def attribute(self, name, attribute):
        return np.array([0.0, 0.5, 1.0]) if attribute == "Painted" else None


@pytest.fixture(scope="module")
def m():
    # The package's own __init__ registers Blender classes, so it is not run.
    package = types.ModuleType("_nodes_maps")
    package.__path__ = [str(NODES)]
    sys.modules["_nodes_maps"] = package
    out = types.SimpleNamespace(**{
        n: importlib.import_module(f"_nodes_maps.{n}")
        for n in ("catalog", "graph", "formula", "evaluate", "recipes")})
    out.types = out.catalog.build(_Facts())
    yield out
    for name in [n for n in sys.modules if n.partition(".")[0] == "_nodes_maps"]:
        del sys.modules[name]


def _node(id, type, props=None, /, **values):
    return {"id": id, "type": type, "props": props or {}, "values": values}


def _bend(m, source, output="value", name="Cloth"):
    """The setup of one cloth whose bend is *source*'s output."""
    doc = m.graph.normalized(m.types, {
        "nodes": [_node("Out", "output"), _node("O", "objects", names=name), _node("M", "material"),
                  _node("G", "group"), source],
        "links": [["O.objects", "G.objects"], ["M.material", "G.material"], ["G.group", "Out.groups"],
                  [f"{source['id']}.{output}", "M.bend"]]})
    return m.evaluate.evaluate(m.types, doc, _World())


def _formula(expression, variables="", **values):
    return _node("E", "expression", {"expression": expression, "variables": variables}, **values)


def _messages(rows):
    return [r["message"] for r in rows]


def test_a_formulas_inputs_are_the_listed_names_then_the_others_it_reads(m):
    names = m.formula.input_names
    assert names("b * x + amp + sin(a) + amp", "") == ("b", "amp", "a")
    assert names("amp * x", "x, extra") == ("x", "extra", "amp")
    assert names("amp +", "x") == ("x",)
    assert list(m.types.inputs("expression", {"expression": "low + w * high"})) == ["low", "high"]


def test_a_name_the_formula_reads_needs_no_listing(m):
    setup = _bend(m, _formula("base + x", base=2.0))
    assert not setup.errors and not setup.warnings
    assert setup.groups[0]["material"]["bend"] == 2.0 and len(setup.groups[0]["maps"]) == 1


def test_an_input_that_is_zero_because_nothing_is_wired_is_said(m):
    typo = _bend(m, _formula("x + amq"))
    assert not typo.errors and _messages(typo.warnings) == ["the formula reads amq, which is not wired and is 0"]
    hidden = _bend(m, _formula("x + 1", "x"))
    assert any("not the built-in x" in text for text in _messages(hidden.warnings))


@pytest.mark.parametrize("name", ["sin", "a b", "pi", "a-b", "if"])
def test_a_variable_the_formula_could_never_read_is_refused(m, name):
    setup = _bend(m, _formula("1", name))
    assert "cannot be a variable" in setup.errors[0]["message"] and setup.errors[0]["node"] == "E"


def test_a_function_read_as_a_number_is_refused(m):
    assert "min is a function" in _bend(m, _formula("min + 1")).errors[0]["message"]


def test_a_missing_vertex_group_and_a_flat_map_are_said(m):
    setup = _bend(m, _node("A", "vertex_attribute", name="Grup", missing=3.0))
    text = _messages(setup.warnings)
    assert not setup.errors and not setup.groups[0]["maps"]
    assert any("Cloth has no vertex group or float attribute 'Grup'" in t and "reads 3" in t for t in text)
    assert any("Bend is 3 at every vertex of Cloth" in t for t in text)
    assert not _bend(m, _node("A", "vertex_attribute", name="Painted")).warnings


@pytest.mark.parametrize("source", [
    _node("A", "random", {"domain": "VERTEX"}, minimum=10.0, maximum=20.0),
    _node("A", "vertex_attribute", name="Group", missing=3.0),
])
def test_an_object_with_no_vertices_of_its_own_takes_no_map(m, source):
    setup = _bend(m, source, name="Curve")
    assert "use a mesh or Hair Curves" in setup.errors[0]["message"] and setup.errors[0]["node"] == "A"
    assert not setup.groups


def test_an_edit_to_a_formula_that_cannot_be_read_keeps_what_is_wired(m):
    doc = m.graph.normalized(m.types, {
        "nodes": [_formula("amp + 1"), _node("F", "float", value=2.0)], "links": [["F.value", "E.amp"]]})
    with pytest.raises(m.graph.GraphError, match="cannot be read"):
        m.graph.edited(m.types, doc, [{"op": "set", "id": "E", "props": {"expression": "amp +"}}])


def test_recipe_nodes_are_headed_by_what_they_are_for(m):
    doc = m.graph.normalized(m.types, {"nodes": [_node("Out", "output")], "links": []})
    after = m.graph.edited(m.types, doc, [{"op": "recipe", "recipe": "tornado", "location": [0, 0]}])
    nodes = [n for n in after["nodes"] if n["id"] != "Out"]
    unnamed = [n["id"] for n in nodes if n["type"] in ("float", "vector", "expression") and not n.get("label")]
    assert not unnamed
    places = [(n["location"][0], m.types.get(n["type"]).width) for n in nodes]
    assert all(x + width < other for (x, width), (other, _) in zip(places, places[1:]))


def test_every_map_recipe_stands_unwired_where_the_add_menu_puts_it(m):
    doc = m.graph.normalized(m.types, {"nodes": [_node("Out", "output")], "links": []})
    for recipe in m.recipes.RECIPES:
        after = m.graph.edited(m.types, doc, [{"op": "recipe", "recipe": recipe.id, "location": [0.0, 0.0]}])
        assert len(after["nodes"]) == 1 + len(recipe.nodes), recipe.id
        assert len(after["links"]) == len(recipe.links), recipe.id


def test_a_per_vertex_value_in_a_per_object_input_is_said_of_that_input(m):
    """The refusal names the input it was wired into by mistake, and where it goes."""
    doc = m.graph.normalized(m.types, {
        "nodes": [_node("Out", "output"), _node("O", "objects", names="Cloth"), _node("G", "group"),
                  _node("V", "vertex_info"), _node("S", "separate_xyz"), _node("C", "compare"),
                  _node("P", "pin", {"source": "SELECTION"})],
        "links": [["O.objects", "G.objects"], ["G.group", "Out.groups"], ["P.pin", "G.pins"],
                  ["V.bounds", "S.vector"], ["S.x", "C.a"], ["C.result", "P.where"]]})
    error = m.evaluate.evaluate(m.types, doc, _World()).errors[0]
    assert (error["node"], error["socket"]) == ("P", "where")
    assert "goes into 'selection'" in error["message"]
