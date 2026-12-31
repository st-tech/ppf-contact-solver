# File: addon_host_tests/_panel_writers_push_undo_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A panel button that writes the file leaves an undo step.
#
# An operator leaves one only when it declares UNDO. One that writes the scene
# or an object without it is in no step, so the next Ctrl+Z takes back the
# user's previous edit and keeps the button's: Pick from Selection, Pick and
# Clear Reference Object, Use Filename and the log path buttons did that.
# Every operator whose execute, invoke or modal assigns to anything but the
# operator itself, or adds to, removes from or clears a collection, either
# declares UNDO or is listed here with why it needs no step.

from __future__ import annotations

import ast
from pathlib import Path

ADDON = Path(__file__).resolve().parents[1] / "blender_addon"

# bl_idname -> why the write is no part of an undo step.
NO_STEP = {
    "flow.look_at_slice": "turns the 3D view, as orbiting it does",
    "flow.save_pictures": "writes files; the frame it moves is put back",
    "solver.check_start_pose":
        "writes the last report and the viewport marks, module values outside the file",
    "object.stitch_line_cut": "Draw Stitch Line, which presses it, records the step when the run has ended",
    "ppf.tool_steps": "the tool it runs for records its own step when the run has ended",
    "ppf_nodes.check": "writes the list of changes the panel shows, a module dict",
    "ppf_nodes.copy_results": "writes the clipboard, which is outside the file",
    "ppf_nodes.show_node": "selects a node and scrolls to it, as a click does; nothing of the setup changes",
    "object.scan_mesh_defects":
        "writes the scan report cache, a module dict outside the file",
    "ssh.start_server":
        "records the chosen GPU by the index and UUID the probed device now "
        "has, the same choice; the server it starts is outside the file",
    "debug.data_receive": "writes the debug results, a module dict",
    "debug.delete_log": "deletes the log file on disk",
    "debug.git_pull_local": "a process and its output, outside the file",
    "debug.render_animation": "the render job's module state",
    "debug.stop_render_animation": "the render job's module state",
    "solver.bake_abort": "the bake job's module state",
    "solver.pin_capture_abort": "the capture job's module state",
    "solver.capture_abort": "the capture job's module state",
    "object.copy_material_params": "the clipboard, on the window manager",
    "object.copy_pin_ops": "the clipboard, on the window manager",
    "object.copy_velocity_keyframes": "the clipboard, on the window manager",
    "scene.select_statistics_object":
        "which object the statistics panel shows, a selection",
    "examples.refresh": "the example browser, on the window manager",
    "solver.resume_from":
        "fills the dialog's list of the server's checkpoints before it opens",
}

_COLLECTION_CALLS = ("add", "remove", "clear", "new", "move")


def _constant(node, name):
    for statement in node.body:
        if isinstance(statement, (ast.Assign, ast.AnnAssign)):
            target = (statement.targets[0] if isinstance(statement, ast.Assign)
                      else statement.target)
            if isinstance(target, ast.Name) and target.id == name:
                return statement.value
    return None


def _root(node):
    while isinstance(node, (ast.Attribute, ast.Subscript)):
        node = node.value
    return node


def _own(node) -> bool:
    root = _root(node)
    return isinstance(root, ast.Name) and root.id in ("self", "cls")


def _writes(cls) -> list:
    found = []
    for method in cls.body:
        if not (isinstance(method, ast.FunctionDef)
                and method.name in ("execute", "invoke", "modal", "steps")):
            continue
        for node in ast.walk(method):
            targets = []
            if isinstance(node, ast.Assign):
                targets = node.targets
            elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
                targets = [node.target]
            for target in targets:
                if isinstance(target, (ast.Attribute, ast.Subscript)) \
                        and not _own(target):
                    found.append(f"{method.name}:{node.lineno}")
            if isinstance(node, ast.Call) \
                    and isinstance(node.func, ast.Attribute) \
                    and node.func.attr in _COLLECTION_CALLS \
                    and not _own(node.func):
                found.append(f"{method.name}:{node.lineno}")
    return found


def _operators(root: Path = ADDON):
    """``(file, bl_idname, declares UNDO, writes)`` of every operator."""
    out = []
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        if rel.startswith(("debug/", "tests/")):
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.ClassDef):
                continue
            idname = _constant(node, "bl_idname")
            if not (isinstance(idname, ast.Constant)
                    and isinstance(idname.value, str) and "." in idname.value):
                continue
            options = _constant(node, "bl_options")
            undo = options is not None and any(
                isinstance(c, ast.Constant) and c.value == "UNDO"
                for c in ast.walk(options))
            out.append((rel, idname.value, undo, _writes(node)))
    return out


def test_writers_declare_undo_or_say_why():
    silent = [
        (rel, idname, writes[:3])
        for rel, idname, undo, writes in _operators()
        if writes and not undo and idname not in NO_STEP
    ]
    assert not silent, (
        "operators that write without declaring UNDO; add it to bl_options, "
        f"or list them in NO_STEP with why: {silent}")


def test_listed_operators_still_write_without_undo():
    current = {
        idname for _rel, idname, undo, writes in _operators()
        if writes and not undo
    }
    stale = sorted(set(NO_STEP) - current)
    assert not stale, f"NO_STEP lists operators that no longer need it: {stale}"


def test_the_scan_sees_the_pick_buttons():
    # The buttons this check was written for, by what their execute writes.
    by_name = {idname: writes for _rel, idname, _undo, writes in _operators()}
    for idname in ("object.pick_snap_object", "object.pick_bend_reference",
                   "object.clear_bend_reference", "main.project_name_from_file",
                   "debug.browse_log_path", "debug.clear_log_path"):
        assert by_name.get(idname), idname
