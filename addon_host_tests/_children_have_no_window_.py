# File: addon_host_tests/_children_have_no_window_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Every child process the add-on starts passes creationflags, so that on
# Windows a console program (netstat, taskkill, Blender's Python, git, the
# solver's probe) runs with no window. Blender there has no console of its
# own, so a console child without CREATE_NO_WINDOW opens a new console window
# over Blender, which also takes the keyboard focus, for as long as it runs:
# every Stop and every port check flashed one for netstat and taskkill.
#
# The rule is per call rather than per platform branch: a call that runs only
# on Linux or macOS passes creationflags too (0 there), so no reading of which
# branch a call is on can let one through. A call that forwards **options
# passes when its function sets options["creationflags"].
#
#   python -m pytest addon_host_tests/_children_have_no_window_.py

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "blender_addon"

# The rig's own scenarios and Blender-run tests drive Blender from outside
# and never run in an artist's Blender.
_SKIPPED_DIRS = ("debug", "tests", "wheels")
_SPAWNS = ("run", "Popen", "check_output", "check_call", "call")


def _is_spawn(call: ast.Call) -> bool:
    func = call.func
    return (isinstance(func, ast.Attribute) and func.attr in _SPAWNS
            and isinstance(func.value, ast.Name) and func.value.id == "subprocess")


def _sets_creationflags(scope: ast.AST, name: str) -> bool:
    for node in ast.walk(scope):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name)
                        and target.value.id == name
                        and isinstance(target.slice, ast.Constant)
                        and target.slice.value == "creationflags"):
                    return True
    return False


def windowed_children(source: str, label: str) -> list[str]:
    """``label:line`` for every subprocess call that passes no creationflags."""
    tree = ast.parse(source)
    scopes = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for inner in ast.walk(node):
                scopes.setdefault(id(inner), node)
    found = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and _is_spawn(node)):
            continue
        if any(k.arg == "creationflags" for k in node.keywords):
            continue
        forwarded = [k.value.id for k in node.keywords
                     if k.arg is None and isinstance(k.value, ast.Name)]
        scope = scopes.get(id(node), tree)
        if any(_sets_creationflags(scope, name) for name in forwarded):
            continue
        found.append(f"{label}:{node.lineno} subprocess.{node.func.attr}")
    return found


def _addon_sources():
    for path in sorted(ROOT.rglob("*.py")):
        if set(path.relative_to(ROOT).parts[:-1]) & set(_SKIPPED_DIRS):
            continue
        yield path


def test_every_child_process_passes_creationflags():
    found = []
    for path in _addon_sources():
        found += windowed_children(path.read_text(encoding="utf-8"),
                                   str(path.relative_to(ROOT)))
    assert not found, (
        "subprocess calls without creationflags (a console window on Windows; "
        "pass creationflags=NO_WINDOW from core/child_process.py):\n" + "\n".join(found))


def test_the_check_sees_a_missing_flag():
    """It finds each way a call can leave the flag out, and passes the ways
    one passes it."""
    source = '''
import subprocess
def a():
    subprocess.run(["netstat", "-ano"], capture_output=True)
def b():
    subprocess.Popen(["git"], creationflags=NO_WINDOW)
def c():
    options = {}
    subprocess.Popen(["x"], **options)
def d():
    options = {}
    options["creationflags"] = 8
    subprocess.Popen(["x"], **options)
def e():
    subprocess.check_output(["taskkill"])
'''
    assert [f.split()[0] for f in windowed_children(source, "s")] == ["s:4", "s:9", "s:15"]


def test_no_window_is_the_windows_flag_and_zero_elsewhere():
    import os  # noqa: PLC0415
    import subprocess  # noqa: PLC0415

    from conftest import load_addon_module  # noqa: PLC0415

    module = load_addon_module("core.child_process")
    expected = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    assert module.NO_WINDOW == expected
