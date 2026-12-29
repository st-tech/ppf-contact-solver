# File: addon_host_tests/_accept_allowances_are_exact_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The allow lists of the accepted-call sweep (bl_mcp_accepted_effects): each
# entry is matched against a whole changed path, and no entry reaches further
# than a field. A list wide enough to hold a sibling row, another group or a
# whole section of the snapshot passes a call that wrote there by mistake.

from __future__ import annotations

import ast
import re

from pathlib import Path

SCENARIOS = Path(__file__).resolve().parents[1] / "blender_addon" / "debug" / "scenarios"
ADDON = "/scenes/Scene/addon/"


def _inner(module: str, name: str) -> str:
    for node in ast.parse((SCENARIOS / module).read_text()).body:
        if isinstance(node, ast.Assign) and node.targets[0].id == name:
            return node.value.value
    raise AssertionError(f"{module} has no {name}")


def _allowance():
    tree = ast.parse(_inner("_fuzz_lib.py", "FUZZ_LIB"))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "allowance")
    scope = {"re": re}
    exec(compile(ast.Module([node], []), "allowance", "exec"), scope)
    return scope["allowance"]


def _entries():
    """Every entry of every case's allow list, with the prefix written out."""
    for node in ast.walk(ast.parse(_inner("_accept_cases.py", "ACCEPT_CASES_SRC"))):
        if not (isinstance(node, ast.Call) and getattr(node.func, "id", None) == "case"):
            continue
        allow = node.args[3] if len(node.args) > 3 else next(
            (k.value for k in node.keywords if k.arg == "allow"), None)
        if allow is None:
            continue
        assert isinstance(allow, ast.List), f"line {node.lineno}: allow is not a literal list"
        for entry in allow.elts:
            yield node.lineno, eval(compile(ast.Expression(entry), "allow", "eval"), {"A": ADDON})


def test_an_entry_matches_the_whole_path_and_nothing_beside_it():
    allowance = _allowance()
    one = allowance(ADDON + "state/invisible_colliders[0]/{friction,name}")
    assert one.fullmatch(ADDON + "state/invisible_colliders[0]/friction")
    assert one.fullmatch(ADDON + "state/invisible_colliders[0]/name")
    for other in ("state/invisible_colliders[1]/name", "state/invisible_colliders[0]/radius",
                  "state/invisible_colliders[0]/name_2", "state/invisible_colliders"):
        assert not one.fullmatch(ADDON + other), other
    field = allowance(ADDON + "object_group_0/assigned_objects{,/**,[**}")
    for under in ("", "[0]/name", "/x"):
        assert field.fullmatch(ADDON + "object_group_0/assigned_objects" + under), under
    assert not field.fullmatch(ADDON + "object_group_0/assigned_objects_index")
    assert allowance("/files/*.pc2").fullmatch("/files/a.pc2")
    assert not allowance("/files/*.pc2").fullmatch("/files/a/b.pc2")


def test_no_entry_allows_a_section():
    entries = list(_entries())
    assert len(entries) > 100
    for line, entry in entries:
        # A whole path from the root of the snapshot, down to a field at least:
        # no bare section ("/", "/mesh"), group or state record.
        assert entry.startswith("/"), (line, entry)
        parts = entry.split("{,/**")[0].split("/")[1:]
        assert not entry.startswith("**"), (line, entry)
        if entry.startswith(ADDON):
            below = entry[len(ADDON):].split("/", 1)
            assert len(below) == 2 and below[1] and not below[1].startswith("*"), (line, entry)
        elif len(parts) < 2:
            # The selection and the active object are values of their own.
            assert re.fullmatch(r"/(\{active,sel\{,\[\*\]\}\}|active|sel(\{,\[\*\]\})?)", entry), (line, entry)
        else:
            assert "**" not in parts[0], (line, entry)
