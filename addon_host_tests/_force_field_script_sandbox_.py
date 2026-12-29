# File: _force_field_script_sandbox_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The add-on draws a force field script by running it in Blender, and the
# script comes with a .blend file. So core/script_sandbox.py compiles only a
# tree it builds itself. Here: nothing outside the compiler's subset is run,
# no script can hang or fill memory, and every script the server's compiler
# takes (the shipped ones and the node graphs') draws what the solver computes.

import ast
import importlib
import json
import re
import sys
import time
import types
from pathlib import Path

import numpy as np
import pytest

from _node_force_script_ import _node, _script, m  # noqa: F401  (m is a fixture)

ROOT = Path(__file__).resolve().parents[1]


def _package(name, folder):
    package = types.ModuleType(name)
    package.__path__ = [str(folder)]
    sys.modules[name] = package


@pytest.fixture(scope="module")
def both():
    _package("_sandbox_core", ROOT / "blender_addon" / "core")
    _package("_sandbox_frontend", ROOT / "frontend")
    out = (importlib.import_module("_sandbox_core.script_sandbox"),
           importlib.import_module("_sandbox_frontend._force_field_"))
    yield out
    for name in [n for n in sys.modules if n.partition(".")[0] in ("_sandbox_core", "_sandbox_frontend")]:
        del sys.modules[name]


def _eval(body):
    return f"def eval(x, y, z, t):\n    {body}\n"


_ZERO = "return (0.0, 0.0, 0.0)"

HOSTILE = [
    _eval("return ().__class__.__bases__[0].__subclasses__()"),
    _eval("a = ().__class__\n    " + _ZERO),
    _eval("return (x.__class__, 0, 0)"),
    _eval("return (math.__loader__, 0, 0)"),
    _eval("return (math.sqrt.__self__, 0, 0)"),
    _eval("return (__builtins__, 0, 0)"),
    _eval("return (__import__('os').system('true'), 0, 0)"),
    _eval("import os\n    " + _ZERO),
    _eval("return (open('/etc/passwd'), 0, 0)"),
    _eval("return (getattr(x, 'real'), 0, 0)"),
    _eval("return (abs, 0, 0)"),
    _eval("return (math, 0, 0)"),
    _eval("return (noise.__globals__, 0, 0)"),
    _eval("x.a = 1\n    " + _ZERO),
    _eval("v = [1]\n    " + _ZERO),
    _eval("v = 'a' * 1000000000\n    " + _ZERO),
    _eval("v = (x, x)\n    " + _ZERO),
    _eval("v = [i for i in range(9)]\n    " + _ZERO),
    _eval("v = lambda: 0\n    " + _ZERO),
    _eval("v = f'{x.__class__}'\n    " + _ZERO),
    _eval("v = x[0]\n    " + _ZERO),
    _eval("v = (y := 1)\n    " + _ZERO),
    _eval("while True:\n        pass\n    " + _ZERO),
    _eval("for i in range(10**9):\n        pass\n    " + _ZERO),
    _eval("for i in range(int(x)):\n        pass\n    " + _ZERO),
    _eval("for i in range(5000):\n        pass\n    " + _ZERO),
    _eval("for i in range(4096):\n        for j in range(4096):\n            pass\n    " + _ZERO),
    _eval("for i in x:\n        pass\n    " + _ZERO),
    _eval("return (noise(x, y, z, octaves=1000000000), 0, 0)"),
    _eval("for i in range(4096):\n        x += noise(x, y, z, octaves=8)\n    " + _ZERO),
    _eval("return (" + "-" * 100000 + "x, 0, 0)"),
    _eval("return (" + "(" * 500 + "x" + ")" * 500 + ", 0, 0)"),
    _eval("return (" + "1" + "0" * 500 + ", 0, 0)"),
    _eval("yield 1"),
    _eval("del x\n    " + _ZERO),
    _eval("global math\n    " + _ZERO),
    "def eval(x, y, z, t=open('/etc/passwd')):\n    " + _ZERO,
    "@print\ndef eval(x, y, z, t):\n    " + _ZERO,
    "class A:\n    pass\n" + _eval(_ZERO),
    "import os\n" + _eval(_ZERO),
    "print(1)\n" + _eval(_ZERO),
    "def eval(x, y, z, t):\n    " + _ZERO + "\n" + "#" * (1 << 20),
]


@pytest.mark.parametrize("source", HOSTILE, ids=range(len(HOSTILE)))
def test_nothing_outside_the_subset_is_run(both, source):
    sandbox, _ = both
    started = time.perf_counter()
    with pytest.raises(sandbox.ScriptRefused):
        sandbox.build(source)
    assert time.perf_counter() - started < 5.0


def test_what_runs_at_definition_is_dropped(both):
    sandbox, _ = both
    source = ("def other(a=open('/nonexistent')):\n    pass\n"
              "def eval(x: open('/nonexistent'), y, z, t) -> open('/nonexistent'):\n    " + _ZERO)
    assert sandbox.build(source)[0](0, 0, 0, 0) == (0.0, 0.0, 0.0)


def test_numbers_are_floats_so_none_grows_without_bound(both):
    sandbox, _ = both
    fn, _weight = sandbox.build(_eval(
        "a = 10\n    for i in range(4096):\n        a = a * a\n"
        "    b = math.floor(1e308)\n    b = b * b\n    return (a, b, 0)"))
    assert fn(0.0, 0.0, 0.0, 0.0) == (float("inf"), float("inf"), 0.0)
    with pytest.raises(OverflowError):
        sandbox.build(_eval("a = 10\n    return (a ** a ** a, 0, 0)"))[0](0.0, 0.0, 0.0, 0.0)


def test_a_script_named_like_the_builtins_still_draws(both):
    sandbox, _ = both
    fn, _weight = sandbox.build(_eval("min = 2.0\n    math = 3.0\n    return (min(min, math), math.pi, _third)")
                                .replace("_third", "math"))
    assert fn(0.0, 0.0, 0.0, 0.0) == (2.0, pytest.approx(np.pi), 3.0)


def _shipped() -> list:
    """Every script the repository ships that defines eval."""
    found = []
    for path, constant in (("blender_addon/ui/dynamics/force_field_ops.py", "SCRIPT_TEMPLATE"),
                           ("frontend/tests/_force_field_compiler_.py", "SWIRL")):
        for node in ast.parse((ROOT / path).read_text()).body:
            if isinstance(node, ast.Assign) and node.targets[0].id == constant:
                found.append(node.value.value)
    for path in ("docs/blender_addon/workflow/params/force_fields.md",
                 "docs/blender_addon/integrations/python_api.md"):
        for block in re.findall(r"```python\n(.*?)```", (ROOT / path).read_text(), re.S):
            found += [block] if block.lstrip().startswith(("import math", "def eval")) else []
    for cell in json.loads((ROOT / "examples" / "force-field.ipynb").read_text())["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] != "code":
            continue
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.FunctionDef) and node.name == "eval":
                found.append(ast.unparse(node))
    return found


def _same_as_the_solver(both, source):
    sandbox, compiler = both
    compiled = compiler.compile_script(source, check=False)
    fn, _weight = sandbox.build(source)
    rng = np.random.default_rng(5)
    compared = 0
    for _ in range(20):
        point = [float(v) for v in rng.uniform(-2.0, 2.0, 3)] + [float(rng.uniform(0.0, 3.0))]
        try:
            drawn = fn(*point)
        except (ArithmeticError, ValueError, TypeError):
            continue  # a point with no value is left undrawn
        solved = compiler.run_bytecode(compiled.code, compiled.constants, *point)
        assert np.allclose(drawn, solved, rtol=1e-9, atol=1e-9, equal_nan=True), source
        compared += 1
    return compared


def test_every_shipped_script_draws_what_the_solver_computes(both):
    scripts = _shipped()
    assert len(scripts) >= 4
    for source in scripts:
        assert _same_as_the_solver(both, source), source


def test_every_listed_builtin_draws(both):
    api = importlib.import_module("_sandbox_core.script_api")
    for name, signature, _ in api.MATH:
        arguments = ", ".join(["0.5"] * (signature.count(",") + 1))
        assert _same_as_the_solver(both, "import math\n" + _eval(f"return (math.{name}({arguments}), 0, 0)"))
    assert _same_as_the_solver(both, _eval(
        "s = 0.0\n    for i in range(1, 7, 2):\n        s += i // 2 + i % 3 + (i and 2) + (not i) + (0 < x < i)\n"
        "    a, b, c = curl_noise(x, y, z, octaves=2, seed=3, time=t, frequency=0.5, decay=0.1)\n"
        "    n: float = noise(x, y, z, 2, 1)\n"
        "    return (abs(-s) + a, max(b, c, float(1)), min(n, x ** 2, +y ** -1))"))
    assert _same_as_the_solver(both, _eval("return curl_noise(x, y, z) if x > 0 else (-t, math.tau, math.e)"))


@pytest.mark.parametrize("recipe", ["tornado", "gust", "fan"])
def test_the_node_graphs_force_scripts_draw(both, m, recipe):
    nodes, links, result = m.recipes.expanded(m.recipes.named(recipe), ["Out", "F"], 1.0, 10.0)
    assert result.endswith(".scene")
    force = result.partition(".")[0]
    doc = m.graph.normalized(m.types, {"nodes": [_node("Out", "output"), *nodes],
                                       "links": [*links, [f"{force}.scene", "Out.scene"]]})
    setup = m.evaluate.evaluate(m.types, doc, __import__("_node_force_script_")._World())
    assert not setup.errors, setup.errors
    assert _same_as_the_solver(both, setup.scene["force_script"])


def test_a_long_graph_script_draws(both, m):
    nodes = [_node("Position", "field_position"), _node("Axes", "separate_xyz")]
    links, last = [["Position.position", "Axes.vector"]], "Axes.x"
    for i in range(300):
        nodes.append(_node(f"M{i}", "math", {"operation": "SINE" if i % 3 == 0 else "ADD"}))
        links.append([last, f"M{i}.a"])
        last = f"M{i}.value"
    nodes += [_node("C", "combine_xyz"), _node("F", "force_script")]
    links += [[last, "C.x"], ["C.vector", "F.acceleration"]]
    assert _same_as_the_solver(both, _script(m, nodes, links))


def test_the_compiler_runs_nothing_it_has_not_validated(both, tmp_path):
    _, compiler = both
    mark = tmp_path / "ran"
    write = f"open({str(mark)!r}, 'w').write('ran')"
    zero = _eval(_ZERO)
    for source in (f"def helper(a={write}):\n    pass\n\n" + zero,
                   f"@print({write})\ndef helper():\n    pass\n\n" + zero,
                   f"x = {write}\n" + zero,
                   f"def eval(x, y, z, t, a={write}):\n    {_ZERO}\n",
                   f"@print({write})\n" + zero):
        with pytest.raises(compiler.ForceFieldScriptError):
            compiler.compile_script(source)
        assert not mark.exists(), source
    assert compiler.compile_script("import math\n\n\n" + zero)
