# File: _node_force_script_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The script a force graph becomes computes what the graph says. Each graph is
# worked out twice over the same points: by the evaluator's NumPy, with the
# points as an object's vertices, and by the solver's own script compiler and
# its reference interpreter. No Blender and no solver; that the solver moves
# cloth by such a script is the rig's to check (bl_nodes_force_solve).

import importlib
import random
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
RNG = np.random.default_rng(3)
POINTS = np.vstack([RNG.uniform(-3.0, 3.0, (40, 3)), np.zeros((1, 3)), [[0.5, -1.5, 2.5]]])
SECONDS = 1.25


class _Facts:
    def tool(self, name):
        return {"inputSchema": {"type": "object", "properties": {}}}

    def material(self, object_type):
        return {}

    def tool_names(self):
        return []

    connection = scene_defaults = switches = lambda self: {}
    scene_animatable = lockable = lambda self: ()


TIME_SCALE = 0.5


class _World:
    def frame_range(self, given):
        return 1, 60, 24.0

    def time_scale(self, given):
        return given.get("time_scale", TIME_SCALE)

    def transform(self, name):
        return np.array([1.0, 2.0, 3.0]), (np.array([0.0, 1.0, 0.0]), np.array([-1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))

    def vertices(self, name):
        return POINTS, np.zeros_like(POINTS)


def _package(name, folder):
    # Neither package's own __init__ runs: one needs Blender, one the native library.
    package = types.ModuleType(name)
    package.__path__ = [str(folder)]
    sys.modules[name] = package


@pytest.fixture(scope="module")
def m():
    _package("_nodes_force", ROOT / "blender_addon" / "nodes")
    _package("_frontend_force", ROOT / "frontend")
    out = types.SimpleNamespace(**{
        n: importlib.import_module(f"_nodes_force.{n}") for n in ("catalog", "graph", "evaluate", "field", "recipes")})
    out.compiler = importlib.import_module("_frontend_force._force_field_")
    out.noise = importlib.import_module("_frontend_force._noise_")
    out.types = out.catalog.build(_Facts())
    yield out
    for name in [n for n in sys.modules if n.partition(".")[0] in ("_nodes_force", "_frontend_force")]:
        del sys.modules[name]


def _node(id, type, props=None, /, **values):
    return {"id": id, "type": type, "props": props or {}, "values": values}


def _setup(m, nodes, links):
    doc = m.graph.normalized(m.types, {
        "nodes": [_node("Out", "output"), *nodes], "links": [*links, ["F.scene", "Out.scene"]]})
    return m.evaluate.evaluate(m.types, doc, _World())


def _script(m, nodes, links):
    setup = _setup(m, nodes, links)
    assert not setup.errors, setup.errors
    return setup.scene["force_script"]


def _ran(m, source, points=POINTS, seconds=SECONDS):
    compiled = m.compiler.compile_script(source, z_up=True, check=False)
    # The bytecode takes and gives the solver's axes: x, z, -y.
    rows = [m.compiler.run_bytecode(compiled.code, compiled.constants, x, z, -y, seconds) for x, y, z in points]
    return np.array([(a, -c, b) for a, b, c in rows], float)


def _numpy(m, nodes, links):
    """The same graph with the points as vertices and the time as a constant."""
    swap = {"field_position": lambda n: _node(n["id"], "vertex_info"),
            "field_time": lambda n: _node(n["id"], "float", value=SECONDS)}
    timed = {n["id"] for n in nodes if n["type"] == "field_time"}
    nodes = [swap.get(n["type"], lambda n: n)(n) for n in nodes]
    links = [[a.replace(".seconds", ".value") if a.rpartition(".")[0] in timed else a, b] for a, b in links]
    doc = m.graph.normalized(m.types, {"nodes": [_node("Out", "output"), *nodes], "links": links})
    ev = m.evaluate.Evaluator(m.types, doc, _World())
    value = ev.input("F", "acceleration", m.evaluate.Context("Cloth", vertex=True))
    return np.broadcast_to(np.asarray(value, float), POINTS.shape)


def _same_both_ways(m, nodes, links):
    nodes = [*nodes, _node("F", "force_script")]
    want, source = _numpy(m, nodes, links), _script(m, nodes, links)
    got = _ran(m, source)
    # A value that is not finite stops a solve, whichever of inf and nan it is.
    ok = np.isfinite(want)
    assert (np.isfinite(got) == ok).all(), source
    np.testing.assert_allclose(got[ok], want[ok], rtol=1e-5, atol=1e-6, err_msg=source)
    return source


INPUTS = [_node("P", "field_position"), _node("T", "field_time"), _node("A", "separate_xyz")]
WIRED = [["P.position", "A.vector"]]


def test_math(m):
    for operation in m.catalog._BINARY + m.catalog._UNARY:
        links = [*WIRED, ["A.x", "M.a"], ["M.value", "F.acceleration"]]
        if operation in m.catalog._BINARY:
            links.append(["A.y", "M.b"])
        _same_both_ways(m, [*INPUTS, _node("M", "math", {"operation": operation})], links)


def test_vector_math(m):
    for operation in m.catalog._VECTOR_OPS:
        scalar = operation in ("DOT", "LENGTH", "DISTANCE")
        values = {} if operation in ("LENGTH", "NORMALIZE") else {"scale": 0.7} if operation == "SCALE" \
            else {"b": [1.0, -2.0, 0.5]}
        _same_both_ways(m, [*INPUTS, _node("M", "vector_math", {"operation": operation}, **values)],
               [["P.position", "M.a"], ["M.value" if scalar else "M.vector", "F.acceleration"]])


def test_compare_and_switch(m):
    for operation in m.catalog._COMPARE:
        _same_both_ways(m, [*INPUTS, _node("C", "compare", {"operation": operation}, b=0.5),
                   _node("S", "switch", {"kind": "VECTOR"}, on=[1.0, 2.0, 3.0])],
               [*WIRED, ["A.x", "C.a"], ["C.result", "S.switch"], ["P.position", "S.off"], ["S.result", "F.acceleration"]])


@pytest.mark.parametrize("operation", ["AND", "OR", "XOR", "NOT"])
def test_boolean_math(m, operation):
    _same_both_ways(m, [*INPUTS, _node("C", "compare", b=0.0), _node("D", "compare", b=0.0),
               _node("B", "boolean_math", {"operation": operation})],
           [*WIRED, ["A.x", "C.a"], ["A.y", "D.a"], ["C.result", "B.a"],
            *([] if operation == "NOT" else [["D.result", "B.b"]]), ["B.result", "F.acceleration"]])


@pytest.mark.parametrize("smooth", ["LINEAR", "SMOOTH"])
@pytest.mark.parametrize("clamp", [True, False])
def test_map_range(m, smooth, clamp):
    _same_both_ways(m, [*INPUTS, _node("R", "map_range", {"interpolation": smooth, "clamp": clamp},
                              from_min=-1.0, from_max=2.0, to_min=4.0, to_max=-3.0)],
           [*WIRED, ["A.z", "R.value"], ["R.value", "F.acceleration"]])


@pytest.mark.parametrize("text", [
    "x ** 2 + y ** 3 - z / 2", "x // 0.7 + y % 1.3", "where(x > 0 and not y > 1, z, -1)", "x if x < y < z else s",
    "clamp(x)", "clamp(x, -1)", "clamp(x, -1, 2)", "lerp(x, y, s)", "smoothstep(-1, 2, x)", "min(x, y, z, s) + max(x, y)",
    "atan2(y, x) + tanh(z) + sinh(x) + cosh(y)", "asin(x / 4) + acos(y / 4) + atan(z)", "sign(x) + round(2 * y) + floor(z) + ceil(x)",
    "sqrt(x) + log(y)", "exp(-x) * sin(tau * s) + cos(pi * y) + tan(z)", "radians(x) + degrees(y) + abs(z) + e",
    "(x > 0) + (y > 0) * 2", "(x > 0 or y) + (x == 0.5)", "round(x + 0.5) + round(z)", "x != y", "-x + +y", "x / (y * 0)"])
def test_expression(m, text):
    _same_both_ways(m, [*INPUTS, _node("E", "expression", {"expression": text, "variables": "x, y, z, s"})],
           [*WIRED, *([f"A.{c}", f"E.{c}"] for c in "xyz"), ["T.seconds", "E.s"], ["E.value", "F.acceleration"]])


def _random_graph(rng, count, near):
    """*count* math nodes, each reading earlier ones, the last *near* of them if given."""
    nodes, links = list(INPUTS), list(WIRED)
    scalars, vectors = ["A.x", "A.y", "A.z", "T.seconds"], ["P.position"]
    for i in range(count):
        def pick(rows):
            return rng.choice(rows[-near:] if near else rows)
        kind, id = rng.choice(["math", "vector_math", "vector_math", "combine", "separate"]), f"n{i}"
        if kind == "math":
            nodes.append(_node(id, "math", {"operation": rng.choice(["ADD", "SUBTRACT", "MULTIPLY", "MINIMUM", "SINE"])}))
            links.append([pick(scalars), id + ".a"])
            if nodes[-1]["props"]["operation"] != "SINE":
                links.append([pick(scalars), id + ".b"])
            scalars.append(id + ".value")
        elif kind == "vector_math":
            nodes.append(_node(id, "vector_math", {"operation": rng.choice(["ADD", "SUBTRACT", "NORMALIZE"])}))
            links.append([pick(vectors), id + ".a"])
            if nodes[-1]["props"]["operation"] != "NORMALIZE":
                links.append([pick(vectors), id + ".b"])
            vectors.append(id + ".vector")
        elif kind == "combine":
            nodes.append(_node(id, "combine_xyz"))
            links += [[pick(scalars), f"{id}.{c}"] for c in "xyz"]
            vectors.append(id + ".vector")
        else:
            nodes.append(_node(id, "separate_xyz"))
            links.append([pick(vectors), id + ".vector"])
            scalars += [f"{id}.{c}" for c in "xyz"]
    return nodes, [*links, [vectors[-1], "F.acceleration"]]


@pytest.mark.parametrize("seed", range(12))
def test_random_graphs(m, seed):
    # Growing sums make large numbers, so the comparison is relative.
    _same_both_ways(m, *_random_graph(random.Random(seed), 25, 0))


@pytest.mark.parametrize("seed", range(4))
def test_long_graphs_reuse_their_variables(m, seed):
    source = _same_both_ways(m, *_random_graph(random.Random(seed), 250, 5))
    assert source.count("\n") > m.field.MAX_VARIABLES


def test_as_many_variables_as_are_allowed_compile_and_one_more_is_refused(m):
    def fan_in(count):
        # Each sine is read twice, first by a sum in order and then in reverse, so all are held at once.
        nodes = [*INPUTS, *(_node(f"s{i}", "expression", {"expression": f"sin(x + {i})", "variables": "x"}) for i in range(count))]
        links = [*WIRED, *(["A.x", f"s{i}.x"] for i in range(count))]
        for side, ids in (("u", range(count)), ("d", reversed(range(count)))):
            last = "T.seconds"
            for i in ids:
                nodes.append(_node(f"{side}{i}", "math", {"operation": "ADD" if side == "u" else "MULTIPLY"}))
                links += [[last, f"{side}{i}.a"], [f"s{i}.value", f"{side}{i}.b"]]
                last = f"{side}{i}.value"
            nodes.append(_node(f"{side}End", "math"))
            links.append([last, f"{side}End.a"])
        nodes += [_node("C", "combine_xyz"), _node("F", "force_script")]
        return nodes, [*links, ["uEnd.value", "C.x"], ["dEnd.value", "C.y"], ["C.vector", "F.acceleration"]]
    fits = 0
    for count in range(30, 70):
        setup = _setup(m, *fan_in(count))
        if setup.errors:
            assert "numbers at once" in setup.errors[0]["message"]
            break
        m.compiler.compile_script(setup.scene["force_script"], z_up=True, check=False)
        fits = count
    assert 40 <= fits <= m.field.MAX_VARIABLES


def test_noise_is_the_solvers_noise(m):
    nodes = [_node("P", "field_position"), _node("N", "field_curl_noise", scale=2.0, speed=0.5, octaves=3, seed=7), _node("F", "force_script")]
    source = _script(m, nodes, [["N.vector", "F.acceleration"]])
    assert "octaves=3, seed=7" in source
    space: dict = {}
    exec(source, {"curl_noise": m.noise.curl_noise, "noise": m.noise.noise}, space)
    got = _ran(m, source, POINTS[:5])
    assert np.abs(got).max() > 0.01 and np.isfinite(got).all()
    # Given the position it reads anyway, it is the same script.
    assert _script(m, nodes, [["P.position", "N.position"], ["N.vector", "F.acceleration"]]) == source


def test_several_forces_add_up(m):
    nodes = [_node("P", "field_position"), _node("G", "force_script", acceleration=[0.0, 0.0, 2.0]), _node("F", "force_script")]
    got = _ran(m, _script(m, nodes, [["P.position", "F.acceleration"], ["G.scene", "Out.scene"]]))
    np.testing.assert_allclose(got, POINTS + [0.0, 0.0, 2.0], atol=1e-12)


def test_what_does_not_change_is_a_number_in_the_script(m):
    nodes = [_node("P", "field_position"), _node("I", "scene_info"), _node("D", "math", {"operation": "DIVIDE"}, b=2.0),
             _node("S", "vector_math", {"operation": "SCALE"}), _node("F", "force_script")]
    source = _script(m, nodes, [["I.fps", "D.a"], ["D.value", "S.scale"], ["P.position", "S.a"], ["S.vector", "F.acceleration"]])
    assert "return ((x * 12.0), (y * 12.0), (z * 12.0))" in source


@pytest.mark.parametrize("node, output, at, says", [
    (_node("X", "vertex_info"), "position", "X", "use Field Position"),
    (_node("X", "object_info"), "location", "X", "an object"),
    (_node("X", "expression", {"expression": "x"}), "value", "X", "in Variables"),
    (_node("X", "expression", {"expression": "nx"}), "value", "X", "cannot read a mesh"),
    (_node("X", "vertex_attribute", name="g"), "value", "X", "painted or measured on a mesh"),
])
def test_what_a_force_cannot_read_is_refused_at_its_node(m, node, output, at, says):
    nodes = [_node("P", "field_position"), node, _node("S", "vector_math"), _node("F", "force_script")]
    error, = _setup(m, nodes, [["P.position", "S.a"], [f"X.{output}", "S.b"], ["S.vector", "F.acceleration"]]).errors
    assert error["node"] == at and says in error["message"]


def _at(m, nodes, links, seconds):
    """The acceleration along X of a force, at the solver time *seconds*."""
    rows = [*nodes, _node("C", "combine_xyz"), _node("F", "force_script")]
    source = _script(m, rows, [*links, ["C.vector", "F.acceleration"]])
    return _ran(m, source, POINTS[:1], seconds)[0][0]


def _playback(seconds):
    """The frame of the solver time *seconds*, from frame 1 at 24 per second."""
    return 1 + seconds * TIME_SCALE * 24.0


def test_the_frame_and_the_seconds_of_a_force_are_playback_time(m):
    for seconds in (0.0, 0.7, 3.0):
        frame = _playback(seconds)
        for output, want in (("frame", frame), ("seconds", (frame - 1) / 24.0), ("progress", (frame - 1) / 59)):
            assert _at(m, [_node("T", "time")], [[f"T.{output}", "C.x"]], seconds) == pytest.approx(want)
        formula = [_node("E", "expression", {"expression": "frame + 100 * seconds"})]
        assert _at(m, formula, [["E.value", "C.x"]], seconds) == pytest.approx(frame + 100 * (frame - 1) / 24.0)


@pytest.mark.parametrize("interpolation", ["LINEAR", "SMOOTH", "HOLD"])
def test_keyframes_in_a_force_are_the_evaluators(m, interpolation):
    keys = "3: 1, 10: 5, 11: -2, 30: 4"
    nodes = [_node("K", "keyframes", {"interpolation": interpolation}, keys=keys)]
    doc = m.graph.normalized(m.types, {"nodes": nodes, "links": []})
    ev = m.evaluate.Evaluator(m.types, doc, _World())
    for seconds in (0.0, 0.2, 0.5, 0.75, 0.80, 1.7, 2.4167, 9.0):
        want = ev.value("K", "value", m.evaluate.Context(frame=_playback(seconds)))
        assert _at(m, nodes, [["K.value", "C.x"]], seconds) == pytest.approx(want, abs=1e-4)


def test_many_vector_keys_compile(m):
    keys = ", ".join(f"{f}: {f} {-f} 1" for f in range(1, 60, 2))
    nodes = [_node("K", "keyframes", {"kind": "VECTOR", "interpolation": "SMOOTH"}, keys=keys), _node("F", "force_script")]
    source = _script(m, nodes, [["K.value", "F.acceleration"]])
    m.compiler.compile_script(source, z_up=True)


def test_a_named_objects_transform_is_a_number_in_the_script(m):
    nodes = [_node("P", "field_position"), _node("O", "object_transform", object="Empty"),
             _node("S", "vector_math", {"operation": "ADD"}), _node("F", "force_script")]
    source = _script(m, nodes, [["O.location", "S.a"], ["O.x_axis", "S.b"], ["S.vector", "F.acceleration"]])
    assert "return (1.0, 3.0, 3.0)" in source


@pytest.mark.parametrize("text", ["noise(x)", "rand(x)"])
def test_the_formulas_own_noise_is_refused(m, text):
    nodes = [*INPUTS, _node("E", "expression", {"expression": text, "variables": "x"}), _node("F", "force_script")]
    error, = _setup(m, nodes, [*WIRED, ["A.x", "E.x"], ["E.value", "F.acceleration"]]).errors
    assert error["node"] == "E" and "Field Noise" in error["message"]


def test_a_huge_number_is_refused_where_it_is(m):
    nodes = [*INPUTS, _node("E", "expression", {"expression": "x + 1e60", "variables": "x"}), _node("F", "force_script")]
    error, = _setup(m, nodes, [*WIRED, ["A.x", "E.x"], ["E.value", "F.acceleration"]]).errors
    assert error["node"] == "E" and "finite" in error["message"]


@pytest.mark.parametrize("recipe", ["tornado", "gust", "fan"])
def test_each_force_recipe_compiles_and_pushes(m, recipe):
    doc = m.graph.edited(m.types, m.graph.normalized(m.types, {"nodes": [_node("Out", "output")], "links": []}),
                         [{"op": "recipe", "recipe": recipe}])
    setup = m.evaluate.evaluate(m.types, doc, _World())
    assert not setup.errors, setup.errors
    # The solver's own check too: the bytecode against the script run as Python.
    m.compiler.compile_script(setup.scene["force_script"], z_up=True)
    got = _ran(m, setup.scene["force_script"])
    assert np.isfinite(got).all() and np.abs(got).max() > 1.0
    with pytest.raises(m.graph.GraphError, match="is a force"):
        m.graph.edited(m.types, doc, [{"op": "recipe", "recipe": recipe, "low": 1.0}])
