# File: _node_material_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The material nodes' parts that need no Blender: how a socket is shown comes
# from its schema, and which names a padlock takes. The rest is the rig's
# (bl_nodes_material).

import importlib
import sys
import types
from pathlib import Path

import pytest

NODES = Path(__file__).resolve().parents[1] / "blender_addon" / "nodes"


class _Facts:
    def lockable(self):
        return ("friction", "shell_young_modulus", "sand_friction")

    def material(self, object_type):
        return {name: {"schema": {"ui": {"label": label}}} for name, label in (
            ("friction", "Friction"), ("shell_young_modulus", "Young's Modulus (Pa/\u03c1)"))}


@pytest.fixture(scope="module")
def nodes():
    package = types.ModuleType("_nodes_material")
    package.__path__ = [str(NODES)]
    sys.modules["_nodes_material"] = package
    yield types.SimpleNamespace(**{
        n: importlib.import_module(f"_nodes_material.{n}") for n in ("catalog", "graph", "evaluate")})
    for name in [n for n in sys.modules if n.partition(".")[0] == "_nodes_material"]:
        del sys.modules[name]


def _padlocks(nodes, names, warned=None):
    ev = types.SimpleNamespace(catalog=types.SimpleNamespace(facts=_Facts()),
                               _warn=lambda message, *at: warned.append(message))
    return nodes.evaluate._padlocks(ev, "Lock", "SHELL", names)


def test_a_padlock_takes_a_property_name_or_a_label(nodes):
    assert _padlocks(nodes, ["friction", "Friction", "young's modulus", "Young's Modulus (Pa/\u03c1)"]) == [
        "friction", "friction", "shell_young_modulus", "shell_young_modulus"]


def test_an_unknown_padlock_lists_the_ones_there_are(nodes):
    with pytest.raises(nodes.graph.GraphError, match="no padlock for Stretch; the padlocks are Friction, Young"):
        _padlocks(nodes, ["Stretch"])


def test_a_padlock_of_another_type_is_warned_about(nodes):
    warned = []
    assert _padlocks(nodes, ["friction", "sand_friction"], warned) == ["friction", "sand_friction"]
    assert warned == ["the padlock of sand_friction has no effect on a SHELL material"]


def test_a_pin_value_turns_its_checkbox_on_unless_the_graph_turns_it_off(nodes):
    warned = []
    ev = types.SimpleNamespace(_warn=lambda message, *at: warned.append(message))
    settings = {"pull_strength": 2.0, "pin_duration": 30, "use_pin_duration": False}
    nodes.evaluate._pin_switches(ev, "Pin", settings)
    assert settings == {"pull_strength": 2.0, "use_pull": True, "use_pin_duration": False}
    assert warned == ["pin_duration has no effect while use_pin_duration is off"]


def test_a_socket_is_shown_as_its_schema_says(nodes):
    socket = nodes.catalog.socket_from_schema("angle", {
        "type": "number", "ui": {"label": "Bend Threshold", "subtype": "ANGLE", "unit": "radians", "precision": 5}})
    assert (socket.title, socket.subtype, socket.unit, socket.precision) == ("Bend Threshold", "ANGLE", "radians", 5)
    assert nodes.catalog.socket_from_schema("contact_gap", {"type": "number"}).title == "Contact Gap"
