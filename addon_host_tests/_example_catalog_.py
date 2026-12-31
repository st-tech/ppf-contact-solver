# File: addon_host_tests/_example_catalog_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The Examples panel's catalog (`blender_addon/core/example_catalog.py`)
# reads every script in `examples/blender/` the panel can offer.
#
# The panel builds one field per `build()` keyword from the script's signature
# and docstring, read with `ast`. A new example whose `build()` the catalog
# cannot express (a parameter with no default, a default it has no field for)
# would show in the panel as an error rather than as a scene; this catches it
# here, without Blender. The Blender-side half, populating each example, is
# the `bl_examples_populate` rig scenario.

from __future__ import annotations

import ast
import importlib.util
import os
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = REPO_ROOT / "examples" / "blender"

_spec = importlib.util.spec_from_file_location(
    "ppf_example_catalog", REPO_ROOT / "blender_addon" / "core" / "example_catalog.py")
catalog = importlib.util.module_from_spec(_spec)
# Registered first: `dataclass` resolves the module's annotations through it.
sys.modules[_spec.name] = catalog
_spec.loader.exec_module(catalog)


def _opted_out(path: Path) -> bool:
    return not catalog._offered(ast.parse(path.read_text(encoding="utf-8")))


def test_every_example_script_is_listed_and_populatable():
    examples = catalog.read_catalog(str(EXAMPLES))
    scripts = sorted(p.stem for p in EXAMPLES.glob("*.py") if not _opted_out(p))
    assert sorted(e.key for e in examples) == scripts
    for e in examples:
        assert not e.error, f"{e.key}: {e.error}"
        assert e.params, f"{e.key}: build() has no parameter the panel can show"
        assert not e.skipped, f"{e.key}: no field for {e.skipped}"
        # The title is the first docstring line, not the file-name fallback.
        assert e.title != e.key.replace("-", " ").replace("_", " ").title(), (
            f"{e.key}: build() has no docstring title")
        assert e.description, f"{e.key}: build() docstring has no description"


def _names_itself(name: str, text: str) -> list[str]:
    """What is wrong with the names in the comment a script opens with: its `File:` line and the script its run line starts."""
    opening = []
    for line in text.splitlines():
        if not line.startswith("#"):
            break
        opening.append(line[1:].strip())
    wrong = []
    if opening[:1] != [f"File: {name}"]:
        wrong.append(f"line 1 is not `File: {name}`")
    # Joined, since a run line may be broken after `--python`.
    started = re.findall(r"--python\s+(\S+?\.py)\b", " ".join(opening))
    if not started:
        wrong.append("no line says how to run it")
    return wrong + [f"the run line starts {path}" for path in started if path.rsplit("/", 1)[-1] != name]


def test_every_example_script_names_itself():
    # A new example often begins as a copy of another, whose names then stay in it.
    wrong = {p.name: _names_itself(p.name, p.read_text(encoding="utf-8")) for p in sorted(EXAMPLES.glob("*.py"))}
    assert wrong and not any(wrong.values()), {k: v for k, v in wrong.items() if v}


def test_a_script_with_the_names_of_another_is_caught():
    copied = "# File: a.py\n#\n# Launch it (`blender --python\n# examples/blender/a.py`).\n\nimport bpy\n"
    assert _names_itself("a.py", copied) == []
    assert len(_names_itself("b.py", copied)) == 2
    assert _names_itself("a.py", "# File: a.py\n\nimport bpy\n") == ["no line says how to run it"]


def test_character_anim_is_not_offered():
    # Its OBJ sequence does not ship with the add-on.
    assert _opted_out(EXAMPLES / "character-anim.py")
    assert "character-anim" not in {e.key for e in catalog.read_catalog(str(EXAMPLES))}


def test_defaults_are_typed_for_their_fields():
    for e in catalog.read_catalog(str(EXAMPLES)):
        for p in e.params:
            if p.default is None:
                assert p.optional, f"{e.key}.{p.name}"
                continue
            expected = {
                catalog.INT: int, catalog.FLOAT: float, catalog.BOOL: bool,
                catalog.STR: str, catalog.VEC3: tuple,
            }[p.kind]
            assert type(p.default) is expected, f"{e.key}.{p.name}: {p.default!r}"
            if p.kind == catalog.VEC3:
                assert len(p.default) == 3 and all(type(v) is float for v in p.default)


def test_signature_kinds(tmp_path):
    # The annotation forms the scripts use, and the ones the catalog refuses.
    (tmp_path / "probe.py").write_text(
        "def build(a: int = 1, b: float = 2, c: bool = True, d: str = 'x',\n"
        "          e: tuple = (0, 1.5, 2), f: str | None = None,\n"
        "          g: 'Optional[int]' = None, h=3.0, i: list = [1], *, j: int = 4):\n"
        "    '''Probe.\n\n    A probe script.\n    '''\n"
    )
    (tmp_path / "nodefault.py").write_text("def build(a, b=1):\n    pass\n")
    (tmp_path / "nobuild.py").write_text("x = 1\n")
    (tmp_path / "broken.py").write_text("def build(:\n")
    (tmp_path / "optout.py").write_text("PANEL = False\n\ndef build(a=1):\n    pass\n")
    found = {e.key: e for e in catalog.read_catalog(str(tmp_path))}
    probe = found["probe"]
    assert probe.title == "Probe" and probe.description == "A probe script."
    kinds = {p.name: (p.kind, p.default, p.optional) for p in probe.params}
    assert kinds["a"] == (catalog.INT, 1, False)
    assert kinds["b"] == (catalog.FLOAT, 2.0, False)
    assert kinds["c"] == (catalog.BOOL, True, False)
    assert kinds["d"] == (catalog.STR, "x", False)
    assert kinds["e"] == (catalog.VEC3, (0.0, 1.5, 2.0), False)
    assert kinds["f"] == (catalog.STR, None, True)
    assert kinds["h"] == (catalog.FLOAT, 3.0, False)
    assert kinds["j"] == (catalog.INT, 4, False)
    # A string annotation names nothing the catalog reads, and a list has no field.
    assert set(probe.skipped) == {"g", "i"}
    assert "no default" in found["nodefault"].error
    assert "no build()" in found["nobuild"].error
    assert found["broken"].error.startswith("SyntaxError")
    assert "optout" not in found
    assert os.path.basename(found["probe"].path) == "probe.py"


# ---------------------------------------------------------------------------
# LIMITS and BUDGET: what an example may be asked to build.
#
# A parameter's own range cannot bound the build: sizes multiply, so every
# parameter at its highest asks for far more than any one does (yarn at
# res 8 held 18 GB of curve points and still growing), and a size parameter
# left out of LIMITS (woven's scale, five-twist's cylinder_radius) bounds
# nothing at all. These checks read the scripts' own numbers.

import types

import pytest

_BUILDERS = {}


def _script(key):
    """The example script as a module, with `bpy` stubbed: its pure builders
    (`make_strands`, `make_woven_cylinder`, `_cylinder_mesh_arrays`) need
    only numpy."""
    if key not in _BUILDERS:
        sys.modules.setdefault("bpy", types.ModuleType("bpy"))
        sys.modules.setdefault("mathutils", types.ModuleType("mathutils"))
        spec = importlib.util.spec_from_file_location(
            "ppf_ex_" + key.replace("-", "_"), EXAMPLES / f"{key}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _BUILDERS[key] = module
    return _BUILDERS[key]


def _by_key():
    return {e.key: e for e in catalog.read_catalog(str(EXAMPLES))}


def _defaults(example):
    return {p.name: p.default for p in example.params}


def test_every_budget_parameter_has_limits_and_every_limit_names_a_parameter():
    for key, e in _by_key().items():
        names = {p.name for p in e.params}
        bounded = {n for n, _, _ in e.limits}
        assert bounded <= names, f"{key}: LIMITS names {bounded - names}"
        if e.budget is not None:
            assert set(e.budget.names) <= bounded, (
                f"{key}: BUDGET reads {set(e.budget.names) - bounded} with no LIMITS")


def test_every_parameter_that_sizes_a_build_is_bounded_and_budgeted():
    # What each script's build() lets size the scene. A new size parameter has
    # to be added here, and so to LIMITS and the BUDGET.
    sizing = {
        "cards": {"mesh_res", "n_stack", "sphere_subdiv"},
        "fluid-fan": {"res"},
        "fluid-flag": {"res"},
        "fluid-papers": {"res", "sheets"},
        "five-twist": {"n", "n_cylinders", "cylinder_radius", "half_length"},
        "noodle": {"n_grid", "n_segments"},
        "pdrd_chain": {"n_links"},
        "tailor-closed-tube": {"n"},
        "tailor-side-seam": {"n"},
        "tailor-trousers": {"n"},
        "tailor-overalls": {"n"},
        "tailor-jeans": {"n"},
        "tailor-sleeve-cap": {"n"},
        "tailor-jacket": {"n"},
        "tailor-vest": {"n"},
        "tailor-shirt": {"n"},
        "tailor-skirt": {"n"},
        "tailor-pencil-skirt": {"n"},
        "tailor-circle-skirt": {"n"},
        "tailor-pleated-skirt": {"n", "pleats"},
        "tailor-dress": {"n"},
        "tailor-apron": {"n"},
        "tailor-umbrella": {"n"},
        "tailor-tote": {"n"},
        "tailor-bucket-bag": {"n"},
        "weight-maps": {"n"},
        "woven": {"n", "scale"},
        "yarn": {"offset", "res", "width"},
    }
    found = _by_key()
    assert set(found) == set(sizing)
    for key, names in sizing.items():
        assert {n for n, _, _ in found[key].limits} == names, key
        if key not in ("pdrd_chain", "weight-maps", "fluid-fan", "fluid-flag") and not key.startswith("tailor-"):
            assert found[key].budget is not None and set(found[key].budget.names) == names, key


def test_each_parameter_at_its_lowest_and_highest_is_taken_beside_the_defaults():
    for key, e in _by_key().items():
        for name, lowest, highest in e.limits:
            for value in (lowest, highest):
                values = _defaults(e) | {name: value}
                assert catalog.limit_refusal(e, values) is None, (key, name, value)
            for value in (type(lowest)(lowest - 1) if isinstance(lowest, int) else lowest * 0.5,
                          highest + 1 if isinstance(highest, int) else highest * 2):
                assert "must be from" in catalog.limit_refusal(e, _defaults(e) | {name: value})


def test_some_corner_of_the_box_is_refused_by_the_budget():
    # The sizes multiply: a corner of the box asks for what no single extreme
    # does, and the budget is what refuses it.
    import itertools

    for key, e in _by_key().items():
        if e.budget is None:
            continue
        limits = [(n, lo, hi) for n, lo, hi in e.limits]
        refused = []
        for pick in itertools.product((1, 2), repeat=len(limits)):
            corner = _defaults(e) | {n: (lo, hi)[i - 1] for (n, lo, hi), i in zip(limits, pick)}
            refusal = catalog.limit_refusal(e, corner)
            if refusal:
                assert "more than the" in refusal and e.budget.names[0] in refusal, refusal
                refused.append(pick)
        assert refused, f"{key}: no corner of the box reaches the budget, which then bounds nothing"
        # And the budget is not so low that a single extreme is refused: that
        # is test_each_parameter_at_its_lowest_and_highest_is_taken above.


def test_a_budget_expression_reads_only_arithmetic_and_parameters():
    for text in ("__import__('os')", "a.b", "[1][0]", "open('x')", "a if b else c"):
        budget = catalog.Budget("things", text, 1.0)
        with pytest.raises(ValueError):
            catalog.budget_cost(budget, {"a": 1, "b": 2, "c": 3})
    assert catalog.budget_cost(catalog.Budget("t", "int(pi*a)*max(b, 2)**2", 1), {"a": 2, "b": 1}) == 24


def test_a_budget_that_cannot_be_evaluated_is_a_refusal_not_a_crash():
    e = catalog.Example("x", "x.py", "X", "", (), budget=catalog.Budget("t", "1/a", 10.0))
    assert "cannot be sized" in catalog.limit_refusal(e, {"a": 0})


def test_the_budget_counts_what_the_builders_make():
    yarn, woven, twist = _script("yarn"), _script("woven"), _script("five-twist")
    found = _by_key()
    for offset, res, width in ((4e-3, 1.0, 0.5), (1e-3, 1.0, 0.5), (0.1, 1.0, 0.5), (0.02, 0.2, 0.5),
                               (4e-3, 4.0, 0.5), (0.02, 2.0, 2.0)):
        points = sum(len(v) for v, _ in yarn.make_strands(offset, width, res))
        cost = catalog.budget_cost(found["yarn"].budget,
                                   {"offset": offset, "res": res, "width": width})
        # The budget leaves out the selvedge loops of the two long edges.
        assert cost <= points <= 1.3 * cost + 100, (offset, res, width)
    for n, scale in ((256, 2.0), (4, 0.1), (1024, 8.0), (100, 2.02), (50, 0.37)):
        points = sum(len(v) for v, _ in woven.make_woven_cylinder(n, 4e-3, scale))
        assert points == catalog.budget_cost(found["woven"].budget, {"n": n, "scale": scale})
    for n, cylinders, radius, half in ((180, 5, 0.55, 2.6), (8, 1, 0.55, 2.6),
                                       (720, 5, 0.55, 2.6), (30, 3, 10.0, 0.2)):
        verts = twist._cylinder_mesh_arrays(radius, -half, half, n)[0]
        cost = catalog.budget_cost(found["five-twist"].budget, {
            "n": n, "n_cylinders": 1, "cylinder_radius": radius, "half_length": half})
        assert len(verts) == cost, (n, radius, half)


def test_the_builders_make_something_at_the_lowest_of_every_limit():
    yarn, woven, twist = _script("yarn"), _script("woven"), _script("five-twist")
    found = _by_key()
    d = _defaults(found["yarn"])
    for name in ("offset", "res", "width"):
        for value in {n: (lo, hi) for n, lo, hi in found["yarn"].limits}[name]:
            strands = yarn.make_strands(**{k: d[k] for k in ("offset", "width", "res")} | {name: value})
            assert strands and all(len(v) >= 2 for v, _ in strands), (name, value)
    # The corner of the lowest values, where a count could reach zero.
    low = {n: lo for n, lo, hi in found["yarn"].limits}
    with pytest.raises(ValueError, match="lower offset"):
        yarn.make_strands(low["offset"] * 100, low["width"], low["res"])
    for scale in (0.1, 0.37, 2.02, 8.0):
        strands = woven.make_woven_cylinder(4, 4e-3, scale)
        assert strands and all(len(v) >= 2 for v, _ in strands)
    for n, radius, half in ((8, 0.55, 2.6), (180, 0.1, 2.6), (180, 10.0, 0.2), (8, 0.1, 0.2)):
        try:
            verts, faces, ny, per_ring = twist._cylinder_mesh_arrays(radius, -half, half, n)
        except ValueError as exc:
            assert "sides" in str(exc)
        else:
            assert ny >= 3 and len(faces) == ny * n


def _sized(expression, most, limits=(), title="X"):
    return catalog.Example("x", "x.py", title, "", (), limits=limits,
                           budget=catalog.Budget("things", expression, most))


def test_a_cost_exactly_at_the_budget_is_taken_and_one_more_is_refused():
    e = _sized("a", 10.0)
    assert catalog.limit_refusal(e, {"a": 9}) is None
    assert catalog.limit_refusal(e, {"a": 10}) is None
    assert catalog.limit_refusal(e, {"a": 10.0}) is None
    refusal = catalog.limit_refusal(e, {"a": 11})
    assert refusal and "would build about 11 things" in refusal
    assert "more than the 10 it allows; lower a" in refusal
    assert catalog.limit_refusal(e, {"a": 10.001})
    assert catalog.limit_refusal(e, {"a": 0}) is None
    assert catalog.limit_refusal(e, {"a": -5}) is None


def test_a_limit_is_not_read_on_a_switch_or_an_absent_value():
    e = _sized("1", 10.0, limits=(("n", 5, 10),))
    assert catalog.limit_refusal(e, {"n": True}) is None
    assert catalog.limit_refusal(e, {"n": False}) is None
    assert catalog.limit_refusal(e, {"n": None}) is None
    assert catalog.limit_refusal(e, {}) is None
    assert catalog.limit_refusal(e, {"n": 5}) is None
    assert catalog.limit_refusal(e, {"n": 10}) is None
    assert "must be from 5 to 10, got 4" in catalog.limit_refusal(e, {"n": 4})
    assert "must be from 5 to 10, got 11" in catalog.limit_refusal(e, {"n": 11})
    assert catalog.limit_refusal(e, {"n": 0})


def test_an_expression_that_fails_to_compute_is_a_refusal_of_either_kind():
    for expression, values in (("1/a", {"a": 0}), ("a//b", {"a": 1, "b": 0}),
                               ("a**b", {"a": 10.0, "b": 10000}),
                               ("abs()", {}), ("a*b", {"a": 1, "b": None})):
        refusal = catalog.limit_refusal(_sized(expression, 10.0), values)
        assert refusal and "cannot be sized" in refusal, expression
    refusal = catalog.limit_refusal(_sized("abs()", 10.0), {})
    assert "TypeError" in refusal
    assert "ZeroDivisionError" in catalog.limit_refusal(
        _sized("1/a", 10.0), {"a": 0})


def test_the_budget_evaluator_computes_each_operator_as_written():
    cost = lambda text, **v: catalog.budget_cost(catalog.Budget("t", text, 1), v)
    assert cost("7/2") == 3.5
    assert cost("7//2") == 3
    assert cost("7-2") == 5
    assert cost("2**10") == 1024
    assert cost("-a", a=3) == -3
    assert cost("--a", a=3) == 3
    assert cost("pi") == __import__("math").pi
    assert cost("abs(a)", a=-4) == 4
    assert cost("min(a, 2)", a=5) == 2
    assert cost("int(a)", a=2.9) == 2
    assert isinstance(cost("2"), float)


def test_the_budget_evaluator_reads_nothing_beyond_its_grammar():
    for text in ("+a", "~a", "not a", "'x'", "None", "1j", "max", "int",
                 "max(a, key=1)", "a % 2", "a << 1", "a < 2", "(a, b)",
                 "a and b", "pi()", "z"):
        budget = catalog.Budget("t", text, 1.0)
        with pytest.raises(ValueError):
            catalog.budget_cost(budget, {"a": 1, "b": 2})


def test_a_budget_names_each_parameter_once_in_order_and_not_the_constants():
    budget = catalog.Budget("t", "b * a + max(b, pi) * int(c) + abs(a)", 1.0)
    assert budget.names == ("b", "a", "c")
    assert catalog.Budget("t", "2", 1.0).names == ()


# What each script's own check() turns down, found by populating every example
# with each parameter at 0, -1, 1e9 and a blank name (the build stopped part
# way, after the scene's solver setup was cleared, with the first three of
# these as its error). Each row is (example, values that replace the defaults).
_CHECK_REFUSES = (
    ("cards", {"sphere_velocity": -1.0}),
    ("five-twist", {"density": 0.0}),
    ("five-twist", {"group_name": " "}),
    ("five-twist", {"rng_seed": -1}),
    ("five-twist", {"t_wait": 1e9}),
    ("five-twist", {"t_move_end": 1e9}),
    ("five-twist", {"t_spin2_end": 1e9}),
    ("five-twist", {"fps": 2 ** 31 - 1}),
    ("noodle", {"bowl_radius": 0.0}),
    ("noodle", {"bowl_radius": -1.0}),
    ("noodle", {"group_name": " "}),
    ("noodle", {"rng_seed": -1}),
    ("woven", {"group_name": " "}),
    ("woven", {"motion_frame_start": 5, "motion_frame_end": 5}),
    ("woven", {"motion_frame_start": 100000}),
    ("woven", {"motion_frame_end": 0}),
    ("woven", {"motion_frame_start": 0, "motion_frame_end": 1}),
    ("yarn", {"group_name": " "}),
    ("yarn", {"motion_frame_start": 100000}),
    ("yarn", {"motion_frame_end": -1}),
)

# What the same check() takes: the edge beside each refusal, and the values a
# switch turns off (no pins, no motion) so that they are never read.
_CHECK_ACCEPTS = (
    ("cards", {"sphere_velocity": 0.0}),
    ("five-twist", {"density": 1e-9}),
    ("five-twist", {"rng_seed": 0, "t_wait": 0.0, "t_move_end": 0.0, "t_spin2_end": 0.0}),
    ("five-twist", {"t_wait": 1e7, "t_move_end": 1e7, "t_spin2_end": 1e7}),
    ("noodle", {"bowl_radius": 1e-9}),
    ("woven", {"motion_frame_start": 1, "motion_frame_end": 2}),
    ("woven", {"motion_frame_start": -5, "motion_frame_end": 2}),
    ("woven", {"motion_frame_start": 5, "motion_frame_end": 6}),
    ("woven", {"pin": False, "group_name": " ", "motion_frame_end": 0}),
    ("woven", {"motion": False, "motion_frame_end": 0}),
    ("yarn", {"pin": False, "group_name": " ", "motion_frame_end": 0}),
    ("yarn", {"motion": False, "motion_frame_start": 9, "motion_frame_end": 9}),
)


def test_each_scripts_check_takes_the_defaults_and_refuses_what_stops_the_build():
    found = _by_key()
    for key, values in _CHECK_REFUSES:
        module = _script(key)
        with pytest.raises(ValueError):
            module.check(**{**_defaults(found[key]), **values})
    for key, values in _CHECK_ACCEPTS:
        _script(key).check(**{**_defaults(found[key]), **values})
    for example in found.values():
        check = getattr(_script(example.key), "check", None)
        if check is not None:
            check(**_defaults(example))


# ---------------------------------------------------------------------------
# The rig builds each example at a size of its own, written down in three
# scenarios. An example whose lowest size is raised refuses the old one, and
# only a full rig run would say so.

_SIZE_TABLES = {
    "bl_blender_examples": "ARGS",
    "bl_nodes_examples": "ARGS",
    "bl_mcp_examples_bounded": "small",
}


def _size_table(scenario, name):
    """The dict literal *name* of the code *scenario* runs in Blender."""
    path = REPO_ROOT / "blender_addon" / "debug" / "scenarios" / f"{scenario}.py"
    bodies = [n.value for n in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
              if isinstance(n, ast.Constant) and isinstance(n.value, str) and f"{name} = {{" in n.value]
    assert len(bodies) == 1, f"{scenario}: {name} found {len(bodies)} times"
    found = [n.value for n in ast.walk(ast.parse(re.sub(r"<<(\w+)>>", r"\1", bodies[0])))
             if isinstance(n, ast.Assign) and [getattr(t, "id", "") for t in n.targets] == [name]]
    assert len(found) == 1 and isinstance(found[0], ast.Dict), f"{scenario}: {name}"
    # Only the numbers matter here; a value the script computes has no limit.
    return {key.value: {k.value: v.value for k, v in zip(row.keys, row.values) if isinstance(v, ast.Constant)}
            for key, row in zip(found[0].keys, found[0].values)}


def test_the_sizes_the_rig_builds_are_sizes_the_examples_take():
    examples = _by_key()
    refused = []
    for scenario, name in _SIZE_TABLES.items():
        table = _size_table(scenario, name)
        assert any(key.startswith("tailor-") for key in table), scenario
        for key, sizes in table.items():
            if key not in examples:
                assert _opted_out(EXAMPLES / f"{key}.py"), f"{scenario}: no example {key}"
                continue
            defaults = _defaults(examples[key])
            assert set(sizes) <= set(defaults), f"{scenario}: {key} has no {set(sizes) - set(defaults)}"
            refusal = catalog.limit_refusal(examples[key], defaults | sizes)
            if refusal:
                refused.append(f"{scenario}: {key}: {refusal}")
    assert not refused, "\n".join(refused)


def test_an_unchanged_script_is_parsed_once_and_an_edited_one_again(tmp_path, monkeypatch):
    # list_examples and populate_example read the catalog on every call, on
    # Blender's main thread, and parsing the shipped scripts takes most of a
    # second.
    script = tmp_path / "one.py"
    script.write_bytes(b"def build(a: int = 1):\n    pass\n")
    parsed = []
    real = ast.parse

    def counting(source, *args, **kwargs):
        parsed.append(kwargs.get("filename"))
        return real(source, *args, **kwargs)

    monkeypatch.setattr(catalog.ast, "parse", counting)

    def defaults():
        return [p.default for e in catalog.read_catalog(str(tmp_path)) for p in e.params]

    assert defaults() == [1] and defaults() == [1]
    assert parsed.count(str(script)) == 1

    # Same size and time: the bytes decide, not the file's stamp.
    stamp = os.stat(script)
    script.write_bytes(b"def build(a: int = 2):\n    pass\n")
    os.utime(script, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    assert defaults() == [2]
    assert parsed.count(str(script)) == 2

    script.write_bytes(b"def build(:\n")
    assert catalog.read_catalog(str(tmp_path))[0].error.startswith("SyntaxError")
    script.unlink()
    assert catalog.read_catalog(str(tmp_path)) == []
