# File: addon_host_tests/_frame_count_is_of_the_scenes_project_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The server's frame count is of the connection's project. A function that
# compares it with a scene's fetched frames asks the scene first whether the
# count is its own (core.pc2.answer_counts_for_record): compared on another
# project's scene, frames read as missing that are not.

from __future__ import annotations

import ast
from pathlib import Path

ADDON = Path(__file__).resolve().parents[1] / "blender_addon"


def _comparing_functions():
    for path in sorted(ADDON.rglob("*.py")):
        if "debug" in path.relative_to(ADDON).parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            calls = [
                (getattr(call.func, "attr", getattr(call.func, "id", "")),
                 call.args)
                for call in ast.walk(node)
                if isinstance(call, ast.Call)
            ]
            reads_count = any(
                name == "get" and args
                and isinstance(args[0], ast.Constant) and args[0].value == "frame"
                for name, args in calls
            )
            names = {name for name, _ in calls}
            if reads_count and "convert_fetched_frames_to_list" in names:
                yield f"{path.relative_to(ADDON).as_posix()}:{node.name}", names


def test_frame_count_is_compared_only_with_its_own_projects_record():
    found = dict(_comparing_functions())
    assert found, "no function compares the frame count with the record"
    unasked = [k for k, names in found.items()
               if "answer_counts_for_record" not in names]
    assert not unasked, unasked
