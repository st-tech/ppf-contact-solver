# File: addon_host_tests/_selection_without_a_window_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# ``core.selection.selected_objects``: a headless Blender that has opened a
# file has no window, so ``bpy.context.selected_objects`` raises
# AttributeError and every poll that read it answered false (the mesh
# cleaning buttons and their MCP tools all refused). The view layer answers
# the same question.

from __future__ import annotations

import pathlib
import types

from conftest import load_addon_module

ADDON_DIR = pathlib.Path(__file__).resolve().parents[1] / "blender_addon"


class _Obj:
    def __init__(self, name, selected, visible):
        self.name, self._sel, self._vis = name, selected, visible

    def select_get(self, view_layer=None):
        return self._sel

    def visible_get(self, view_layer=None):
        return self._vis


def _windowless(objects):
    layer = types.SimpleNamespace(objects=objects)
    return types.SimpleNamespace(view_layer=layer)


def test_a_context_with_no_window_reads_the_view_layer():
    sel = load_addon_module("core.selection").selected_objects
    objs = [_Obj("a", True, True), _Obj("b", False, True), _Obj("hidden", True, False)]
    assert [o.name for o in sel(_windowless(objs))] == ["a"]
    assert sel(_windowless([])) == []


def test_a_window_context_keeps_its_own_answer():
    sel = load_addon_module("core.selection").selected_objects
    ctx = types.SimpleNamespace(selected_objects=["x", "y"], view_layer=None)
    assert sel(ctx) == ["x", "y"]


def test_no_add_on_code_reads_the_window_selection_directly():
    offenders = []
    for path in pathlib.Path(ADDON_DIR).rglob("*.py"):
        rel = path.relative_to(ADDON_DIR).as_posix()
        if rel.startswith(("debug/", "tests/")) or rel == "core/selection.py":
            continue
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            code = line.split("#")[0]
            if (".selected_objects" in code or "context.active_object" in code or "context.object" in code
                    or "context.edit_object" in code or "context.mode" in code
                    or "bpy.ops.object.mode_set(" in code) and "temp_override" not in code and "``" not in line:
                offenders.append(f"{rel}:{n}")
    assert not offenders, offenders


def test_the_active_object_reads_the_view_layer_with_no_window():
    mod = load_addon_module("core.selection")
    layer = types.SimpleNamespace(objects=types.SimpleNamespace(active="Cloth"))
    assert mod.active_object(types.SimpleNamespace(view_layer=layer)) == "Cloth"
    assert mod.active_object(types.SimpleNamespace(active_object=None, view_layer=layer)) is None


class _Active:
    def __init__(self, type_, mode):
        self.type, self.mode = type_, mode


def _layer_with(active):
    return types.SimpleNamespace(objects=types.SimpleNamespace(active=active))


def test_the_mode_with_no_window_is_the_active_objects_own():
    # context.mode answers OBJECT with no window whatever the object is in,
    # so a poll that wanted Object Mode passed for a mesh in Edit Mode.
    mod = load_addon_module("core.selection")
    no_window = lambda active: types.SimpleNamespace(view_layer=_layer_with(active))
    assert mod.mode(no_window(None)) == "OBJECT"
    assert mod.mode(no_window(_Active("MESH", "OBJECT"))) == "OBJECT"
    assert mod.mode(no_window(_Active("MESH", "EDIT"))) == "EDIT_MESH"
    assert mod.mode(no_window(_Active("CURVES", "EDIT"))) == "EDIT_CURVES"
    assert mod.mode(no_window(_Active("CURVE", "EDIT"))) == "EDIT_CURVE"
    assert mod.mode(no_window(_Active("MESH", "WEIGHT_PAINT"))) == "PAINT_WEIGHT"
    # An object type or mode Blender adds is refused, never read as Object Mode.
    for bad in (_Active("NEW_TYPE", "EDIT"), _Active("MESH", "NEW_MODE")):
        try:
            mod.mode(no_window(bad))
        except KeyError:
            continue
        raise AssertionError("an unknown mode was answered")


def test_the_edit_object_with_no_window_is_the_active_one_in_edit_mode():
    mod = load_addon_module("core.selection")
    edited = _Active("MESH", "EDIT")
    assert mod.edit_object(types.SimpleNamespace(view_layer=_layer_with(edited))) is edited
    assert mod.edit_object(types.SimpleNamespace(view_layer=_layer_with(_Active("MESH", "OBJECT")))) is None
    assert mod.edit_object(types.SimpleNamespace(view_layer=_layer_with(None))) is None


def test_a_window_context_keeps_its_own_mode_and_edit_object():
    mod = load_addon_module("core.selection")
    ctx = types.SimpleNamespace(mode="EDIT_MESH", edit_object="obj", view_layer=_layer_with(None))
    assert mod.mode(ctx) == "EDIT_MESH"
    assert mod.edit_object(ctx) == "obj"


def test_no_add_on_code_reads_the_current_screen_without_a_guard():
    # bpy.context.screen is None with no window.
    offenders = []
    for path in pathlib.Path(ADDON_DIR).rglob("*.py"):
        rel = path.relative_to(ADDON_DIR).as_posix()
        if rel.startswith(("debug/", "tests/")):
            continue
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if "bpy.context.screen." in line.split("#")[0]:
                offenders.append(f"{rel}:{n}")
    assert not offenders, offenders
