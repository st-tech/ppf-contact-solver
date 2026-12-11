# File: _display_names_are_readable_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A name the user reads and picks by (a group, collider, pin, vertex group,
# profile entry, object or material) is held to one rule,
# core/display_names.py: not blank, and no line break, control character or
# bidirectional control. The panel's single-line fields cannot type the
# first two, and a bidirectional control reverses how the rest of the label
# is drawn. Found by pass 24 of /debug-mcp: create_group and rename_group
# took "", "   ", "a\nb" and "a‮b", which the panel's field shows as a
# broken or reordered label, and the panel's profile Save stored an entry
# named "" or "NONE" that its own dropdown could never select.
#
# The checks below also catch a new route that names something without
# asking the rule:
#   - an MCP handler that writes ``<x>.name = <argument>`` or calls
#     refuse_long_name on a name, and does not call refuse_unreadable_name
#     on that argument first;
#   - a panel operator that saves a profile entry under a typed name without
#     asking profile_entry_refusal first.

from __future__ import annotations

import ast
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1] / "blender_addon"


@pytest.fixture(scope="module")
def rule():
    from conftest import load_addon_module  # noqa: PLC0415

    return load_addon_module("core.display_names").name_text_refusal


@pytest.mark.parametrize("value", [
    "   ", "\t", "a\nb", "a\rb", "a\tb", "a\0b", "a\x7fb", "a b", "a b",
    "a‮b", "a‪b", "a⁦b", "a⁩b", "a‎b", "a‏b",
    "a؜b", "", "a\x85b"])
def test_an_unreadable_name_is_refused(rule, value):
    assert rule("The name", value), repr(value)


@pytest.mark.parametrize("value", [
    "Cloth", " padded ", "Group 1", "日本語の名前", "مثال",
    "a‍b", "a‌b", "é", "名前 2", "x" * 300])
def test_a_readable_name_is_accepted(rule, value):
    assert rule("The name", value) == "", repr(value)


def test_empty_is_accepted_only_where_it_means_unnamed(rule):
    assert rule("The group name", "", allow_empty=True) == ""
    assert rule("The group name", "   ", allow_empty=True)
    assert rule("The group name", "a\nb", allow_empty=True)


def _functions(path: pathlib.Path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield node


def _called(func, name: str) -> list[ast.Call]:
    return [
        node for node in ast.walk(func)
        if isinstance(node, ast.Call) and (
            (isinstance(node.func, ast.Name) and node.func.id == name)
            or (isinstance(node.func, ast.Attribute) and node.func.attr == name))
    ]


def _arg_names(call: ast.Call) -> set[str]:
    return {arg.id for arg in call.args if isinstance(arg, ast.Name)}


def _mcp_sources():
    for path in sorted((ROOT / "mcp").rglob("*.py")):
        if "proofs" not in path.parts:
            yield path


def test_every_mcp_name_write_asks_the_rule_first():
    """``x.name = arg`` and ``refuse_long_name(label, arg, ...)`` on an
    argument of the handler, without ``refuse_unreadable_name(label, arg)``
    in the same function, name something the panel could not show."""
    missing = []
    for path in _mcp_sources():
        for func in _functions(path):
            params = {a.arg for a in func.args.args + func.args.kwonlyargs}
            named = set()
            for node in ast.walk(func):
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if (isinstance(target, ast.Attribute) and target.attr == "name"
                                and isinstance(node.value, ast.Name)):
                            named.add(node.value.id)
            for call in _called(func, "refuse_long_name"):
                named |= _arg_names(call)
            asked = set()
            for call in _called(func, "refuse_unreadable_name"):
                asked |= _arg_names(call)
            # A name that is not an argument as given (vg_name = name.strip())
            # is followed to the argument it came from.
            derived = {}
            for node in ast.walk(func):
                if (isinstance(node, ast.Assign) and len(node.targets) == 1
                        and isinstance(node.targets[0], ast.Name)):
                    sources = {n.id for n in ast.walk(node.value) if isinstance(n, ast.Name)}
                    derived[node.targets[0].id] = sources
            for name in sorted(named):
                roots = {name} | derived.get(name, set())
                if not roots & params:
                    continue
                if not roots & asked and name not in asked:
                    missing.append(f"{path.relative_to(ROOT)}:{func.lineno} {func.name}: {name}")
    assert not missing, (
        "These name writes do not ask refuse_unreadable_name first:\n  "
        + "\n  ".join(missing))


def test_every_panel_profile_save_asks_the_entry_rule():
    """A panel Save writing a typed entry name asks profile_entry_refusal."""
    missing = []
    seen = 0
    for path in sorted((ROOT / "ui").rglob("*.py")):
        for func in _functions(path):
            # write_profile_entry (ui/dynamics/profile_ops.py) is the
            # buttons' way to save_profile_entry, which reports a refused
            # write; it passes the name it is given through, so the name is
            # judged where a button calls it.
            if func.name == "write_profile_entry":
                continue
            calls = [(c, c.args[1:2]) for c in _called(func, "save_profile_entry")]
            calls += [(c, c.args[2:3]) for c in _called(func, "write_profile_entry")]
            for call, named in calls:
                typed = [a for a in named
                         if not (isinstance(a, ast.Attribute) and a.attr.endswith("_selection"))]
                if not typed:
                    continue
                seen += 1
                if not _called(func, "profile_entry_refusal"):
                    missing.append(f"{path.relative_to(ROOT)}:{call.lineno} {func.name}")
    assert seen >= 4, seen
    assert not missing, missing
