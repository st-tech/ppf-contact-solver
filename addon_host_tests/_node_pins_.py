# File: _node_pins_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The keys of a Keyframes node and the center of a pin operation: the value a
# curve has at a frame, keys read one at a time, and a vertex center with no
# vertex. No Blender.

import importlib
import sys
import types
from pathlib import Path

import pytest

NODES = Path(__file__).resolve().parents[1] / "blender_addon" / "nodes"


@pytest.fixture(scope="module")
def m():
    # The package's own __init__ registers Blender classes, so it is not run.
    package = types.ModuleType("_nodes_pins")
    package.__path__ = [str(NODES)]
    sys.modules["_nodes_pins"] = package
    out = types.SimpleNamespace(**{
        n: importlib.import_module(f"_nodes_pins.{n}") for n in ("graph", "evaluate")})
    yield out
    for name in [n for n in sys.modules if n.partition(".")[0] == "_nodes_pins"]:
        del sys.modules[name]


def test_a_curves_value_follows_its_interpolation(m):
    keys = [(1.0, 0.0), (61.0, 1.0)]
    value = m.evaluate.keyed_value
    assert value("LINEAR", keys, 31.0) == 0.5
    assert value("HOLD", keys, 31.0) == 0.0 and value("HOLD", keys, 70.0) == 1.0
    assert value("SMOOTH", keys, 16.0) == pytest.approx(0.15625)


def test_keys_are_read_one_at_a_time_with_a_frame_keyed_twice(m):
    read = m.evaluate.parse_each
    assert read(m.evaluate.parse_keys, "60: 2, 1: 0\n1: 3") == [(1.0, 0.0), (1.0, 3.0), (60.0, 2.0)]
    with pytest.raises(ValueError):
        read(m.evaluate.parse_keys, "1: 0, nonsense")


@pytest.mark.parametrize("values", [{"spin_center_mode": "VERTEX"},
                                    {"spin_center_mode": "VERTEX", "spin_center_vertex": -1}])
def test_a_vertex_center_with_no_vertex_is_refused(m, values):
    with pytest.raises(m.graph.GraphError, match="names no vertex"):
        m.evaluate._check_centers("op", values)


def test_a_vertex_center_with_a_vertex_passes(m):
    m.evaluate._check_centers("op", {"spin_center_mode": "VERTEX", "spin_center_vertex": 0})
