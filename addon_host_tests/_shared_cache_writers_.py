# File: addon_host_tests/_shared_cache_writers_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Every module that deletes an object's solver or capture cache says what it
# does about a group of another scene that still holds the object.
#
# A cache belongs to the object, not to a group, and a Linked Copy of a scene
# shares its objects. A deleter that follows only the shown scene's group takes
# the cache another scene still plays. A new module that calls one of these
# deleters has to ask which groups hold the object (or be listed here with the
# reason the cache is the object's to remove).

from __future__ import annotations

import ast
import re
from pathlib import Path

ADDON = Path(__file__).resolve().parents[1] / "blender_addon"

DELETERS = re.compile(
    r"\b(?:cleanup_mesh_cache|remove_pin_anim_pc2|remove_static_deform_pc2"
    r"|remove_pc2_file)\("
)

GUARDS = ("held_outside", "pin_capture_held_elsewhere",
          "deform_files_of_other_groups")

# Module -> why it needs no guard of its own.
ELSEWHERE = {
    "core/pc2.py": "defines the deleters, and cleanup_mesh_cache calls "
                   "remove_pc2_file for the object it was handed",
    "ui/dynamics/bake_ops.py": "a bake replaces the object's own playback "
                               "with keyframes, for every scene that shows it",
    "mesh_ops/cleaning_ops.py": "cleaning changes the vertex count, which "
                                "invalidates every cache of the mesh",
    "ui/dynamics/static_deform_ops.py": "the per-object Clear button names "
                                        "the object whose capture it removes",
}


def test_cache_deleters_ask_which_groups_hold_the_object():
    unguarded = []
    for path in sorted(ADDON.rglob("*.py")):
        name = path.relative_to(ADDON).as_posix()
        if name.startswith(("debug/", "tests/", "wheels/")):
            continue
        source = path.read_text(encoding="utf-8")
        if not DELETERS.search(source) or name in ELSEWHERE:
            continue
        if not any(guard in source for guard in GUARDS):
            unguarded.append(name)
    assert not unguarded, (
        f"{unguarded} delete an object's cache without asking whether a group "
        "of another scene holds it (core.pc2.held_outside)"
    )


def _called_names(node):
    names = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Call):
            f = n.func
            names.add(f.id if isinstance(f, ast.Name) else getattr(f, "attr", ""))
    return names


def test_each_deleting_function_itself_calls_a_guard():
    # A module that imports a guard for one function would pass the check
    # above while another of its functions deletes without asking. The guard
    # has to be CALLED in the function that calls the deleter.
    deleters = {"cleanup_mesh_cache", "remove_pin_anim_pc2",
                "remove_static_deform_pc2", "remove_pc2_file"}
    guards = set(GUARDS)
    bare = []
    for path in sorted(ADDON.rglob("*.py")):
        name = path.relative_to(ADDON).as_posix()
        if name.startswith(("debug/", "tests/", "wheels/")) or name in ELSEWHERE:
            continue
        source = path.read_text(encoding="utf-8")
        for fn in ast.walk(ast.parse(source)):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            # Only the function's own statements, not those of a function nested in it.
            called = _called_names(fn)
            if called & deleters and not called & guards:
                bare.append(f"{name}:{fn.name}")
    assert not bare, (
        f"{bare} call a cache deleter without calling a guard ({sorted(guards)}) "
        "in the same function"
    )
