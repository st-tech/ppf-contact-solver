# File: _untangle_outcomes_are_catalog_text_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# The shell untangle (core/shell_untangle.py) runs where nothing translates,
# a child process or a test, so it reports its outcome in English and names
# the SAY_ templates it filled. The Resolve operator shows that outcome in the
# user's language through _UNTANGLE_TEXT in mesh_ops/shell_intersection_ops.py,
# one catalog literal per template. This holds the two together: every SAY_
# template has an entry, every entry is keyed by a SAY_ name and gives that
# template's own text, and every template is a key of every catalog.
#
# The example catalog (core/example_catalog.py) is held the same way: it reads
# scripts where nothing translates and names its ERROR_ templates, which the
# Examples panel shows through _EXAMPLE_ERROR_TEXT in ui/examples.py.
#
# Read from the source, so it needs neither numpy nor Blender.

from __future__ import annotations

import ast
import json
from pathlib import Path

ADDON = Path(__file__).resolve().parents[1] / "blender_addon"
UNTANGLE = ADDON / "core" / "shell_untangle.py"
OPS = ADDON / "mesh_ops" / "shell_intersection_ops.py"
EXAMPLES = ADDON / "core" / "example_catalog.py"
EXAMPLES_UI = ADDON / "ui" / "examples.py"
LOCALES = ("en", "ja_JP", "ko_KR", "zh_HANS")
PAIRS = (
    (UNTANGLE, "SAY_", OPS, "_UNTANGLE_TEXT"),
    (EXAMPLES, "ERROR_", EXAMPLES_UI, "_EXAMPLE_ERROR_TEXT"),
)


def _templates(path: Path = UNTANGLE, prefix: str = "SAY_") -> dict[str, str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id.startswith(prefix):
                out[target.id] = ast.literal_eval(node.value)
    return out


def _table(path: Path = OPS, name: str = "_UNTANGLE_TEXT",
           prefix: str = "SAY_") -> dict[str, str]:
    """Template name -> the literal its entry hands to iface_."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == name):
            out = {}
            for key, value in zip(node.value.keys, node.value.values, strict=True):
                assert isinstance(key, ast.Attribute) and key.attr.startswith(prefix), (
                    f"{name} is keyed by {ast.unparse(key)}, not a {prefix} name")
                assert isinstance(value, ast.Lambda), ast.unparse(value)
                call = value.body
                assert (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                        and call.func.id == "iface_" and len(call.args) == 1), (
                    f"{key.attr}: {ast.unparse(value)} is not iface_(<literal>)")
                out[key.attr] = ast.literal_eval(call.args[0])
            return out
    raise AssertionError(f"{path.relative_to(ADDON)} has no {name}")


def _mismatches(templates, table):
    missing = sorted(set(templates) - set(table))
    unknown = sorted(set(table) - set(templates))
    differ = sorted(n for n in set(templates) & set(table) if templates[n] != table[n])
    return missing, unknown, differ


def test_every_outcome_is_shown_as_its_own_catalog_text():
    for source, prefix, shown, name in PAIRS:
        templates, table = _templates(source, prefix), _table(shown, name, prefix)
        assert templates, f"{source.relative_to(ADDON)} defines no {prefix} template"
        missing, unknown, differ = _mismatches(templates, table)
        assert not (missing or unknown or differ), (
            f"{name} lacks {missing}, names {unknown} that "
            f"{source.relative_to(ADDON)} does not define, and spells {differ} "
            "differently from it")


def test_every_outcome_is_a_key_of_every_catalog():
    templates = set()
    for source, prefix, _, _ in PAIRS:
        templates |= set(_templates(source, prefix).values())
    for locale in LOCALES:
        catalog = json.loads((ADDON / "i18n" / f"{locale}.json").read_text(encoding="utf-8"))
        absent = sorted(templates - set(catalog))
        assert not absent, f"i18n/{locale}.json lacks {absent}"


def test_the_check_sees_a_drift(tmp_path):
    untangle = tmp_path / "u.py"
    ops = tmp_path / "o.py"
    untangle.write_text('SAY_A = "a"\nSAY_B = "b {n}"\n', encoding="utf-8")
    ops.write_text(
        '_UNTANGLE_TEXT = {\n'
        '    su.SAY_A: lambda: iface_("a"),\n'
        '    su.SAY_B: lambda: iface_("b {count}"),\n'
        '    su.SAY_C: lambda: iface_("c"),\n'
        '}\n', encoding="utf-8")
    assert _mismatches(_templates(untangle), _table(ops)) == ([], ["SAY_C"], ["SAY_B"])
    ops.write_text('_UNTANGLE_TEXT = {su.SAY_A: lambda: iface_("a")}\n', encoding="utf-8")
    assert _mismatches(_templates(untangle), _table(ops)) == (["SAY_B"], [], [])
