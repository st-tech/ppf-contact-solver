# File: addon_host_tests/_cache_file_records_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What an undo can bring back is checked against the cache files, and no
# bake writes into a mesh another object shares.
#
# A cache file is outside the .blend. Whatever deletes or renames one has to
# say so (core.pc2.delete_cache_file, move_pin_anim_pc2), because the step
# after an undo or a redo reads that note to take a restored modifier or pin
# flag off a file that is not coming back. A new deleter that calls os.remove
# on a cache file by itself leaves the record dangling.

from __future__ import annotations

import ast
import re
from pathlib import Path

ADDON = Path(__file__).resolve().parents[1] / "blender_addon"

# File -> why its removal or move (os.remove, os.unlink, os.rename, os.replace,
# shutil.rmtree, shutil.move, Path.unlink) is not a cache file's.
OTHER_FILES = {
    "core/manifest.py": "a temporary file of the manifest write",
    "core/statistics_cache.py": "statistics files, not PC2 caches",
    "core/fluid_cache.py": "the Fluid Simulator's frames, not PC2 caches",
    "core/backends.py": "a temporary file of an atomic write",
    "core/services.py": "a server log",
    "core/client.py": "replaces a PC2 whose vertex count no longer fits; the "
                      "file is written again at once",
    "ui/capture.py": "the screenshot file",
    "ui/dynamics/flow_picture.py": "pictures of the flow in a temporary folder",
    "ui/debug_ops.py": "debug render output and log files",
    "core/replace_file.py": "stages a file the user named (a profile, a USD "
                            "export); rename_without_replacing is a primitive "
                            "like os.rename, checked where it is called",
    "core/shell_untangle.py": "the untangler's own scratch folder",
}

# (file, function) -> why. Narrower than a whole module: ui/solver.py hosts
# Migrate PC2 Cache, which must move cache files through core.pc2 only.
OTHER_FUNCTIONS = {
    ("ui/solver.py", "_remove_made"): "removes the copies a failed migration made",
    ("core/encoder/mesh.py", "_evaluated_objects"): "unlinks an object from "
                                                    "a collection, not a file",
}

# Functions of core/pc2.py that remove or move a file, and why each is
# covered: they note the change themselves, or they restore a noted one.
PC2_FUNCTIONS = {
    "delete_cache_file": "the deleter that notes the deletion",
    "_copy_captures": "removes only its own partial file",
    "move_cache_file": "notes the move",
    "move_cache_folder": "the caller notes every file in the folder",
    "move_pin_anim_pc2": "notes the move",
    "reconcile_caches_after_step": "moves a pin capture back after a noted move",
    "migrate_pc2_on_save": "the first Save notes the mesh modifier's file; "
                           "captures are found by key, never by path",
    "commit": "puts a staged capture in the place of the earlier one, under "
              "the same name",
    "discard": "removes a staged capture that never became the cache",
    "migrate_pin_deform": "captures are found by key, never by path",
}


_OS_CALLS = ("remove", "unlink", "rename", "replace")
# The add-on's own rename, which moves cache files as os.rename did.
_RENAMERS = ("rename_without_replacing",)


def _calls(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for node in ast.walk(fn):
            if isinstance(node, ast.Call) and (
                    (isinstance(node.func, ast.Name) and node.func.id in _RENAMERS)
                    or (isinstance(node.func, ast.Attribute)
                        and node.func.attr in _RENAMERS)):
                yield fn.name, node
            elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "os"
                    and node.func.attr in _OS_CALLS):
                yield fn.name, node
            elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "shutil"
                    and node.func.attr in ("rmtree", "move")):
                yield fn.name, node
            elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "unlink"
                    and not (isinstance(node.func.value, ast.Name)
                             and node.func.value.id == "os")):
                yield fn.name, node


def test_cache_file_deleters_note_the_deletion():
    stray = []
    for path in sorted(ADDON.rglob("*.py")):
        name = path.relative_to(ADDON).as_posix()
        if name.startswith(("debug/", "tests/", "wheels/")) or name in OTHER_FILES:
            continue
        for fn, node in _calls(path):
            if name == "core/pc2.py" and fn in PC2_FUNCTIONS:
                continue
            if (name, fn) in OTHER_FUNCTIONS:
                continue
            stray.append(f"{name}:{node.lineno} in {fn}")
    assert not stray, (
        f"{stray} delete a file without core.pc2.delete_cache_file; if it is "
        "not a cache file, list its module in OTHER_FILES with the reason"
    )


def test_pc2_copy_removes_only_its_partial_file():
    source = (ADDON / "core/pc2.py").read_text(encoding="utf-8")
    body = source[source.index("def _copy_captures"):]
    removes = re.findall(r"os\.remove\(([^)]*)\)", body.split("\n# ---", 1)[0])
    assert removes == ["partial"], removes


def test_listed_modules_still_delete():
    for name in OTHER_FILES:
        assert list(_calls(ADDON / name)), name
    for name, fn in OTHER_FUNCTIONS:
        assert fn in {f for f, _ in _calls(ADDON / name)}, (name, fn)
    seen = {fn for fn, _ in _calls(ADDON / "core/pc2.py")}
    assert set(PC2_FUNCTIONS) <= seen, set(PC2_FUNCTIONS) - seen


def test_the_step_after_undo_and_redo_is_registered():
    source = (ADDON / "core/pc2.py").read_text(encoding="utf-8")
    for event in ("undo_post", "redo_post"):
        assert re.search(
            rf"_ensure_named_handler\(\s*bpy\.app\.handlers\.{event}, "
            r"reconcile_caches_after_step\)", source), event
        assert re.search(
            rf"_remove_named_handler\(\s*bpy\.app\.handlers\.{event}, "
            r'"reconcile_caches_after_step"\)', source), event


def test_every_bake_write_refuses_a_shared_mesh():
    source = (ADDON / "ui/dynamics/bake_ops.py").read_text(encoding="utf-8")
    linked = len(re.findall(r"linked_data_refusal\(", source))
    shared = len(re.findall(r"shared_data_refusal\(", source))
    assert linked and linked == shared, (linked, shared)
