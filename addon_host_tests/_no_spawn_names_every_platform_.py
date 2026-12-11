# File: addon_host_tests/_no_spawn_names_every_platform_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The rig owns each worker's solver server and tells the add-on so with
# PPF_<PLATFORM>_NATIVE_NO_SPAWN. A scenario that restarts the server through
# the add-on clears those names first, so that the add-on spawns it. Two
# scenarios cleared the Linux and macOS names only: on Windows the add-on
# still believed the rig owned the server, spawned nothing, and every restart
# failed with "did not become ready within 16 seconds". A literal that names
# more than one of these variables must name all three.
#
#   python -m pytest addon_host_tests/_no_spawn_names_every_platform_.py

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "blender_addon"
NAMES = {"PPF_LINUX_NATIVE_NO_SPAWN", "PPF_MAC_NATIVE_NO_SPAWN",
         "PPF_WIN_NATIVE_NO_SPAWN"}


def _literals(tree):
    for node in ast.walk(tree):
        if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
            named = {e.value for e in node.elts
                     if isinstance(e, ast.Constant) and e.value in NAMES}
            yield node, named


def _strings_inside(tree):
    """A scenario's driver is source text assigned to a name with DRIVER or
    BODY in it; parse those too."""
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)):
            continue
        if not any(isinstance(t, ast.Name) and ("DRIVER" in t.id or "BODY" in t.id)
                   for t in node.targets):
            continue
        # Placeholders such as <<SERVER_PORT>> are filled in at run time. A
        # body that does not parse fails here rather than going unread.
        yield ast.parse(re.sub(r"<<[A-Za-z0-9_]+>>", "0", node.value.value))


def test_every_no_spawn_list_names_all_three():
    partial = []
    for path in sorted(ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for t in [tree, *_strings_inside(tree)]:
            for node, named in _literals(t):
                if len(named) > 1 and named != NAMES:
                    partial.append(f"{path.relative_to(ROOT)}:{node.lineno}: "
                                   f"{sorted(named)}")
    assert not partial, "\n".join(partial)


def test_the_check_sees_a_partial_list():
    tree = ast.parse('x = ("PPF_LINUX_NATIVE_NO_SPAWN", "PPF_MAC_NATIVE_NO_SPAWN")')
    assert [named for _, named in _literals(tree) if len(named) > 1] == [
        {"PPF_LINUX_NATIVE_NO_SPAWN", "PPF_MAC_NATIVE_NO_SPAWN"}]
    body = '_DRIVER_BODY = r"""\nfor n in ("PPF_LINUX_NATIVE_NO_SPAWN", "PPF_MAC_NATIVE_NO_SPAWN"):\n    pass\n"""'
    inner = list(_strings_inside(ast.parse(body)))
    assert inner and any(len(n) == 2 for t in inner for _, n in _literals(t))
