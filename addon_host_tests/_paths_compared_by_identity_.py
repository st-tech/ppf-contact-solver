# File: _paths_compared_by_identity_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Whether two paths name one file, or one lies in a folder, is asked through
# core/file_identity.py (same_file, is_within), never by comparing spellings.
#
# Background: a spelling comparison is right on one system and wrong on
# another. normcase folds case on Windows only, while macOS's default volume
# ignores case too; realpath answers with the case on disk on Windows and
# keeps the given case on macOS; commonpath and relpath raise ValueError for
# two Windows drives. Found that way:
#   - Mesh caches heal (_binds_file) rebound a modifier naming data/Case/ to
#     data/case/ on macOS after a rename to case.blend, so the folder kept its
#     old case there, while Windows left it to Migrate PC2 Cache.
#   - delete_log_file refused, on macOS, the log file the Console Log field
#     names when spelled in another case.
#   - A Fluid force field's Volume reading //cache/data/ of a domain whose
#     cache is //Cache was not refused on macOS, and the field read Mantaflow's
#     grid units as meters.
#
# The check follows names within one function as the realpath check does: a
# name assigned from an expression that calls realpath or normcase is a
# normalized spelling. It reports a ==, !=, in or not in with a side that is
# one, a .startswith() on one, and any commonpath / commonprefix call.

from __future__ import annotations

import ast
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1] / "blender_addon"
SKIP = ("debug", "tests", "proofs")
HELPER = "core/file_identity.py"
SPELLERS = {"realpath", "normcase"}
PREFIXERS = {"commonpath", "commonprefix"}


def _call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Call):
        called = node.func
        if isinstance(called, ast.Attribute):
            return called.attr
        if isinstance(called, ast.Name):
            return called.id
    return ""


# Path functions whose result is still the spelling of a path they were given.
CARRIERS = {"abspath", "dirname", "join", "normpath", "expanduser", "fspath", "str"}


def _spelled(node: ast.AST, names: set[str]) -> bool:
    """Whether *node* is a path spelled through realpath or normcase: such a
    call, a name assigned one, or a path function or ``+`` over one. A call
    of anything else (``mkdtemp(dir=...)``, ``listdir``) makes a new value."""
    if isinstance(node, ast.Name):
        return node.id in names
    if isinstance(node, ast.BinOp):
        return _spelled(node.left, names) or _spelled(node.right, names)
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return any(_spelled(e, names) for e in node.elts)
    name = _call_name(node)
    if name in SPELLERS:
        return True
    if name in CARRIERS:
        return any(_spelled(a, names) for a in node.args)
    return False


def findings_in(source: str, label: str) -> list[str]:
    tree = ast.parse(source)
    out = set()
    for node in ast.walk(tree):
        if _call_name(node) in PREFIXERS:
            out.add(f"{label}:{node.lineno}")
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        spelled: set[str] = set()
        body = sorted(
            (n for n in ast.walk(fn)
             if isinstance(n, (ast.Assign, ast.Compare, ast.Call))),
            key=lambda n: (n.lineno, n.col_offset))
        for node in body:
            if isinstance(node, ast.Assign):
                if _spelled(node.value, spelled):
                    spelled.update(
                        t.id for t in node.targets if isinstance(t, ast.Name))
                continue
            if isinstance(node, ast.Call):
                method = node.func
                if (isinstance(method, ast.Attribute) and method.attr == "startswith"
                        and _spelled(method.value, spelled)):
                    out.add(f"{label}:{node.lineno}")
                continue
            paths = [node.left, *node.comparators]
            if any(isinstance(op, (ast.Eq, ast.NotEq, ast.In, ast.NotIn))
                   for op in node.ops) and any(
                       _spelled(side, spelled) for side in paths):
                out.add(f"{label}:{node.lineno}")
    return sorted(out, key=lambda s: int(s.rsplit(":", 1)[1]))


def test_paths_are_compared_by_identity():
    found = []
    for path in sorted(ROOT.rglob("*.py")):
        rel = path.relative_to(ROOT)
        if rel.parts[0] in SKIP or "proofs" in rel.parts:
            continue
        if rel.as_posix() == HELPER:
            continue
        found += findings_in(path.read_text(encoding="utf-8"), rel.as_posix())
    assert not found, (
        "a path compared by its spelling after realpath()/normcase() is "
        "wrong on a system that folds case differently, and commonpath() "
        "raises across Windows drives; use core.file_identity.same_file or "
        "is_within: " + ", ".join(found))


def test_the_check_catches_each_shape():
    caught = '''
def f(a, b, root):
    if os.path.normcase(os.path.abspath(a)) == os.path.normcase(b):
        return 1
    real = os.path.realpath(a)
    if real.startswith(root + os.sep):
        return 2
    if os.path.commonpath([a, root]) == root:
        return 3
    return real in {b}
'''
    clean = '''
def f(a, b, root):
    if same_file(a, b) or is_within(a, root):
        return 1
    name = os.path.basename(os.path.normpath(a))
    return name == b
'''
    assert findings_in(caught, "x") == ["x:3", "x:6", "x:8", "x:10"]
    assert findings_in(clean, "x") == []


def _fold_case(monkeypatch, base):
    """Make the folder *base* behave like macOS's default volume: a path under
    it is found and compared without regard to case, while normcase and
    realpath keep the case they are given, as they do on macOS. Everything
    below *base* is created in lower case."""
    base = os.fspath(base)
    real_exists, real_stat = os.path.exists, os.stat

    def on_disk(p):
        p = os.path.abspath(os.fspath(p))
        if p.startswith(base + os.sep):
            return base + p[len(base):].lower()
        return p

    monkeypatch.setattr(os.path, "exists", lambda p: real_exists(on_disk(p)))
    monkeypatch.setattr(
        os.path, "samefile",
        lambda a, b: os.path.samestat(real_stat(on_disk(a)), real_stat(on_disk(b))))


def _helpers():
    from conftest import load_addon_module

    return load_addon_module("mcp.handlers._helpers")


def _force_field():
    from conftest import load_addon_module

    return load_addon_module("core.force_field")


def test_same_file_sees_a_volume_that_ignores_case(tmp_path, monkeypatch):
    from conftest import load_addon_module

    identity = load_addon_module("core.file_identity")
    (tmp_path / "case").mkdir()
    (tmp_path / "case" / "x.pc2").write_bytes(b"")
    _fold_case(monkeypatch, tmp_path)
    upper = str(tmp_path / "Case" / "x.pc2")
    lower = str(tmp_path / "case" / "x.pc2")
    assert identity.same_file(upper, lower)
    assert identity.is_within(upper, str(tmp_path / "case"))
    assert identity.is_within(lower, str(tmp_path / "CASE"))


def test_same_file_keeps_distinct_files_apart(tmp_path):
    from conftest import load_addon_module

    identity = load_addon_module("core.file_identity")
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "a" / "x").write_bytes(b"")
    (tmp_path / "b" / "x").write_bytes(b"")
    a, b = str(tmp_path / "a" / "x"), str(tmp_path / "b" / "x")
    assert not identity.same_file(a, b)
    assert identity.same_file(a, str(tmp_path / "a" / "." / "x"))
    assert not identity.is_within(a, str(tmp_path / "b"))
    assert identity.is_within(a, str(tmp_path))
    assert identity.is_within(str(tmp_path / "a"), str(tmp_path / "a"))
    # Neither exists: compared by spelling, as normalized here.
    ghost = str(tmp_path / "ghost" / "y")
    assert identity.same_file(ghost, str(tmp_path / "ghost" / ".." / "ghost" / "y"))
    assert not identity.is_within(ghost, str(tmp_path / "b"))


def test_delete_log_takes_the_field_file_in_another_case(tmp_path, monkeypatch):
    """delete_log_file's guard: the Console Log field's file, spelled in
    another case on a volume that ignores case, is that file."""
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "console.txt").write_text("x", encoding="utf-8")
    _fold_case(monkeypatch, tmp_path)
    helpers = _helpers()
    held = str(tmp_path / "logs" / "console.txt")
    assert helpers.same_path(str(tmp_path / "Logs" / "Console.txt"), held)
    assert not helpers.same_path(str(tmp_path / "logs" / "other.txt"), held)


def test_fluid_volume_in_another_case_is_the_domain_cache(tmp_path, monkeypatch):
    """A Volume reading a domain's Mantaflow grids through another case of the
    cache folder is refused as reading that cache."""
    import types

    import bpy

    grids = tmp_path / "cache" / "data"
    grids.mkdir(parents=True)
    (grids / "fluid_data_0001.vdb").write_bytes(b"")
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "smoke.vdb").write_bytes(b"")
    _fold_case(monkeypatch, tmp_path)
    ff = _force_field()
    domain = types.SimpleNamespace(cache_directory=str(tmp_path / "Cache"))
    ob = types.SimpleNamespace(name="Domain")
    monkeypatch.setattr(ff, "_fluid_domain", lambda o: domain if o is ob else None)
    monkeypatch.setattr(bpy, "data", types.SimpleNamespace(filepath="", objects=[ob]),
                        raising=False)
    monkeypatch.setattr(bpy, "path", types.SimpleNamespace(abspath=lambda p: p),
                        raising=False)
    assert ff._fluid_cache_owner(str(grids / "fluid_data_0001.vdb")) == "Domain"
    assert ff._fluid_cache_owner(str(tmp_path / "other" / "smoke.vdb")) is None


def test_cache_modifier_in_another_case_binds_its_file(tmp_path, monkeypatch):
    """Mesh caches heal: a modifier naming data/Case/ binds the file in
    data/case/ on a volume that ignores case, so it is left for Migrate PC2
    Cache (as on Windows) rather than rebound to the new spelling."""
    import types

    import bpy
    from conftest import load_addon_module

    (tmp_path / "data" / "case").mkdir(parents=True)
    (tmp_path / "data" / "case" / "u.pc2").write_bytes(b"")
    (tmp_path / "data" / "case" / "v.pc2").write_bytes(b"")
    _fold_case(monkeypatch, tmp_path)
    client = load_addon_module("core.client")
    monkeypatch.setattr(bpy, "path", types.SimpleNamespace(abspath=lambda p: p),
                        raising=False)
    mod = types.SimpleNamespace(filepath=str(tmp_path / "data" / "Case" / "u.pc2"))
    assert client._binds_file(mod, str(tmp_path / "data" / "case" / "u.pc2"))
    assert not client._binds_file(mod, str(tmp_path / "data" / "case" / "v.pc2"))
