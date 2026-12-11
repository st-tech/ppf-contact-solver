# File: addon_host_tests/_stored_cache_paths_follow_moves_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A job that keeps a cache file's path across timer ticks reads it through
# ``current_cache_path``.
#
# The first save of an unsaved file moves every cache out of the temporary
# folder, and a save can land between two ticks of a job. The bake queued
# each object's PC2 path when it started and read one frame per tick from it,
# so a first save in the middle aborted the bake with "No such file". Every
# call to a PC2 reader whose path is a stored value (a subscript, such as
# ``entry["path"]``) is in a function that also calls ``current_cache_path``;
# a new one that does not fails here.

import ast
import pathlib

ADDON = pathlib.Path(__file__).resolve().parents[1] / "blender_addon"
SKIP = {"debug", "tests", "proofs", "__pycache__"}
READERS = ("read_pc2", "load_pc2", "_reading")


def stale_reads(source: str) -> list:
    """Functions of *source* reading a PC2 file at a stored path without
    following a move first."""
    out = []
    functions = [n for n in ast.walk(ast.parse(source))
                 if isinstance(n, ast.FunctionDef)]
    for fn in functions:
        follows = False
        stored = False
        calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call)]
        for node in calls:
            callee = node.func
            name = (callee.id if isinstance(callee, ast.Name)
                    else getattr(callee, "attr", ""))
            if name == "current_cache_path":
                follows = True
            elif (name.startswith(READERS) and node.args
                  and isinstance(node.args[0], ast.Subscript)):
                stored = True
        if stored and not follows:
            out.append(fn.name)
    return sorted(out)


def test_the_check_sees_a_stored_path_read():
    bare = "def step(entry):\n    return read_pc2_frame(entry['path'], 0, 3)\n"
    assert stale_reads(bare) == ["step"]
    followed = (
        "def step(entry):\n"
        "    entry['path'] = current_cache_path(entry['path'])\n"
        "    return read_pc2_frame(entry['path'], 0, 3)\n"
    )
    assert stale_reads(followed) == []
    fresh = "def read(obj):\n    return read_pc2_frame(get_pc2_path(key(obj)), 0, 3)\n"
    assert stale_reads(fresh) == []


def test_every_stored_cache_path_follows_a_move():
    bad = {}
    for path in sorted(ADDON.rglob("*.py")):
        if SKIP & set(path.relative_to(ADDON).parts):
            continue
        names = stale_reads(path.read_text(encoding="utf-8"))
        if names:
            bad[path.relative_to(ADDON).as_posix()] = names
    assert bad == {}
