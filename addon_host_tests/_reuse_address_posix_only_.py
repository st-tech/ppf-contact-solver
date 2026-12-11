# File: addon_host_tests/_reuse_address_posix_only_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# SO_REUSEADDR is set on POSIX only. There it lets a bind past connections
# left in TIME_WAIT and still fails on a port something listens on. On
# Windows it means binding beside a socket already bound, which is not what a
# probe asking "is this port in use" or a listener wants, and a plain bind
# passes TIME_WAIT there already (the split ``socket.create_server`` makes).
# So every ``setsockopt(..., SO_REUSEADDR, ...)`` in the add-on sits under an
# ``if`` that tests the platform (``sys.platform`` or ``os.name``), and every
# ``allow_reuse_address`` is assigned from a call rather than a constant.
#
#   python -m pytest addon_host_tests/_reuse_address_posix_only_.py

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "blender_addon"
_SKIPPED_DIRS = ("debug", "tests")


def _names_platform(test: ast.expr) -> bool:
    for node in ast.walk(test):
        if isinstance(node, ast.Attribute) and node.attr in ("platform", "name"):
            base = node.value
            if isinstance(base, ast.Name) and base.id.lstrip("_") in ("sys", "os"):
                return True
    return False


def unguarded_reuse(source: str, label: str) -> list[str]:
    """``label:line`` for every SO_REUSEADDR use no platform test guards."""
    tree = ast.parse(source)
    parents: dict[ast.AST, ast.AST] = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    def guarded(node) -> bool:
        while node in parents:
            parent = parents[node]
            if isinstance(parent, ast.If) and node is not parent.test and _names_platform(parent.test):
                return True
            node = parent
        return False

    found = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "setsockopt"
                and any(isinstance(a, ast.Attribute) and a.attr == "SO_REUSEADDR"
                        for a in node.args)
                and not guarded(node)):
            found.append(f"{label}:{node.lineno}")
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Attribute) and t.attr == "allow_reuse_address"
            for t in node.targets
        ) and isinstance(node.value, ast.Constant) and node.value.value:
            found.append(f"{label}:{node.lineno}")
    return found


def _sources():
    for path in sorted(ROOT.rglob("*.py")):
        rel = path.relative_to(ROOT)
        if rel.parts[0] in _SKIPPED_DIRS:
            continue
        yield str(rel), path.read_text(encoding="utf-8")


def test_reuse_address_is_set_on_posix_only():
    found = [hit for label, source in _sources() for hit in unguarded_reuse(source, label)]
    assert not found, found


def test_the_check_sees_what_it_refuses():
    bare = (
        "import socket\n"
        "s = socket.socket()\n"
        "s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n"
    )
    guarded = (
        "import socket, sys\n"
        "s = socket.socket()\n"
        "if sys.platform != 'win32':\n"
        "    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n"
    )
    else_branch = (
        "import socket, os as _os\n"
        "s = socket.socket()\n"
        "if _os.name != 'nt':\n"
        "    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n"
    )
    constant = "class S:\n    def bind(self):\n        self.allow_reuse_address = True\n"
    assert unguarded_reuse(bare, "bare") == ["bare:3"]
    assert unguarded_reuse(guarded, "g") == []
    assert unguarded_reuse(else_branch, "e") == []
    assert unguarded_reuse(constant, "c") == ["c:3"]
