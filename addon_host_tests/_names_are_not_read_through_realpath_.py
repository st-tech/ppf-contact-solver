# File: _names_are_not_read_through_realpath_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A folder or file NAME the add-on compares is never read through
# os.path.realpath.
#
# Background: Migrate PC2 Cache found the old folder by comparing the
# basename of a modifier's resolved path with the folder name to move. On
# Windows realpath answers with the case on disk, so after "Case" became
# "case" the comparison missed, the modifier kept naming data\Case\ while the
# reply said the paths were rewritten, and the panel's detection no longer saw
# the stale path. macOS realpath keeps the given case, so only Windows showed
# it. A name is taken from the path as written; realpath belongs on a root
# compared as a whole.
#
# The check follows names within one function: a name assigned from an
# expression that calls realpath is resolved, and so is one assigned from
# dirname() of a resolved one. A ==, != or in whose side is basename() of a
# resolved expression is a finding.

from __future__ import annotations

import ast
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1] / "blender_addon"
SKIP = ("debug", "tests")


def _call_name(node: ast.AST) -> str:
    """The called function's own name ("realpath" for os.path.realpath(x)),
    or "" when *node* is not a call."""
    callee = node.func if isinstance(node, ast.Call) else None
    return getattr(callee, "attr", None) or getattr(callee, "id", None) or ""


def _resolved(node: ast.AST, names: set[str]) -> bool:
    for sub in ast.walk(node):
        if _call_name(sub) == "realpath":
            return True
        if isinstance(sub, ast.Name) and sub.id in names:
            return True
    return False


def findings_in(source: str, label: str) -> list[str]:
    tree = ast.parse(source)
    out = []
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        resolved: set[str] = set()
        body = sorted(
            (n for n in ast.walk(fn) if isinstance(n, (ast.Assign, ast.Compare))),
            key=lambda n: (n.lineno, n.col_offset))
        for node in body:
            if isinstance(node, ast.Assign):
                if _resolved(node.value, resolved):
                    resolved.update(t.id for t in node.targets if isinstance(t, ast.Name))
                continue
            for side in [node.left, *node.comparators]:
                if (_call_name(side) == "basename" and side.args
                        and _resolved(side.args[0], resolved)):
                    out.append(f"{label}:{node.lineno}")
    return out


def test_no_name_is_compared_through_realpath():
    found = []
    for path in sorted(ROOT.rglob("*.py")):
        rel = path.relative_to(ROOT)
        if rel.parts[0] in SKIP:
            continue
        found += findings_in(path.read_text(encoding="utf-8"), str(rel))
    assert not found, (
        "a name compared after realpath() takes the case on disk on Windows, "
        "so a rename only in case is missed; read the name from the path as "
        "written: " + ", ".join(found))


def test_the_check_catches_the_migrate_shape():
    caught = '''
def f(fp, old):
    abs_path = os.path.realpath(bpy.path.abspath(fp))
    parent = os.path.dirname(abs_path)
    if os.path.basename(parent) != old:
        return 1
    return os.path.basename(os.path.dirname(os.path.realpath(fp))) == old
'''
    clean = '''
def f(fp, old, root):
    parent = os.path.dirname(os.path.normpath(fp))
    if os.path.realpath(os.path.dirname(parent)) != root:
        return 0
    return os.path.basename(parent) == old
'''
    assert findings_in(caught, "x") == ["x:5", "x:7"]
    assert findings_in(clean, "x") == []
