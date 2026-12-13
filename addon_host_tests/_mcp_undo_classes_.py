# File: addon_host_tests/_mcp_undo_classes_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Every MCP tool says whether it leaves an undo step: the classes of
# mcp/undo_steps.py name each registered tool exactly once and nothing else.
# A new tool fails here until it is classed, and is refused at call time too.
#
# A tool that edits is refused while the user holds an operator of their own,
# whichever of Blender's flags that operator declares.
#
#   python -m pytest addon_host_tests/_mcp_undo_classes_.py

from __future__ import annotations

import ast
import importlib.util
import sys
import types
from pathlib import Path

import pytest

MCP = Path(__file__).resolve().parents[1] / "blender_addon" / "mcp"


def _undo_steps():
    spec = importlib.util.spec_from_file_location("undo_steps", MCP / "undo_steps.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tools() -> list[str]:
    names = []
    for path in sorted(MCP.rglob("*.py")):
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if not isinstance(node, ast.FunctionDef):
                continue
            for decorator in node.decorator_list:
                called = decorator.func if isinstance(decorator, ast.Call) else decorator
                if getattr(called, "id", "").endswith("_handler"):
                    names.append(node.name)
    return names


def test_every_tool_is_in_exactly_one_class():
    undo_steps = _undo_steps()
    tools = _tools()
    classed = [name for names in undo_steps.classes() for name in names]
    assert len(tools) > 200, "the tool reader found too few tools to mean anything"
    assert sorted(set(tools) - set(classed)) == [], "unclassed tools"
    assert sorted(set(classed) - set(tools)) == [], "classes naming no tool"
    assert sorted({n for n in classed if classed.count(n) > 1}) == [], "classed twice"


def test_every_no_step_tool_says_whether_it_waits():
    # A tool that leaves no step still has to say whether it may run while the
    # user is half way through an interaction.
    undo_steps = _undo_steps()
    waits, anytime = undo_steps.NO_STEP_WAITS, undo_steps.NO_STEP_ANYTIME
    assert sorted(waits & anytime) == [], "in both"
    assert sorted(set(undo_steps.NO_STEP) - waits - anytime) == [], "in neither"
    assert sorted((waits | anytime) - set(undo_steps.NO_STEP)) == [], "not NO_STEP"


def test_a_tool_annotated_read_only_is_classed_as_reading():
    # tools/list tells a client these are read-only (the name prefixes of
    # decorators.derive_annotations), and bl_mcp_undo holds READS to that.
    undo_steps = _undo_steps()
    annotated = [t for t in _tools() if t.startswith(("get_", "list_"))]
    assert sorted(set(annotated) - undo_steps.READS) == []


def test_an_unclassed_tool_is_refused_and_not_run():
    undo_steps = _undo_steps()
    ran = []
    reply = undo_steps.run_recorded("no_such_tool", lambda args: ran.append(1), {})
    assert reply["status"] == "error" and not ran


# What each of Blender's operators that holds the input declares, read off the
# running operator, and the add-on's and a navigation operator, which are not
# an unfinished interaction.
@pytest.mark.parametrize("idname, options, module, held", [
    ("SCULPT_OT_brush_stroke", {"BLOCKING"}, "bpy.types", "sculpt.brush_stroke"),
    ("WM_OT_radial_control", {"REGISTER", "BLOCKING"}, "bpy.types", "wm.radial_control"),
    ("MESH_OT_knife_tool", {"UNDO", "BLOCKING"}, "bpy.types", "mesh.knife_tool"),
    ("MESH_OT_loopcut_slide", {"MACRO"}, "bpy.types", "mesh.loopcut_slide"),
    ("ANIM_OT_change_frame", {"UNDO_GROUPED"}, "bpy.types", "anim.change_frame"),
    ("VIEW3D_OT_select_box", {"UNDO"}, "bpy.types", "view3d.select_box"),
    ("VIEW3D_OT_rotate", {"BLOCKING"}, "bpy.types", None),
    ("SCREEN_OT_area_move", {"BLOCKING"}, "bpy.types", None),
    ("WM_OT_other_watcher", set(), "other_addon", None),
    ("SOLVER_OT_bake_all_animation", {"UNDO"}, "blender_addon.ui.bake", None),
])
def test_an_unfinished_interaction_of_the_user(monkeypatch, idname, options, module, held):
    undo_steps = _undo_steps()
    undo_steps.__package__ = "blender_addon.mcp"
    operator = _operator(idname, options, module, 1)
    _stub_windows(monkeypatch, [operator], [])
    assert undo_steps.user_operator_running() == held


# An operator waiting for a path is listed as modal like a drag, and is told
# apart by the File Browser that is choosing for it, not by its flags.
@pytest.mark.parametrize("choosing_for, held", [(1, None), (2, "wm.obj_import")])
def test_an_operator_waiting_for_a_file_browser(monkeypatch, choosing_for, held):
    undo_steps = _undo_steps()
    undo_steps.__package__ = "blender_addon.mcp"
    operator = _operator("WM_OT_obj_import", {"UNDO"}, "bpy.types", 1)
    other = _operator("WM_OT_obj_import", {"UNDO"}, "bpy.types", choosing_for)
    _stub_windows(monkeypatch, [operator], [other])
    assert undo_steps.user_operator_running() == held


def _operator(idname, options, module, address):
    operator = type(idname, (), {"__module__": module})()
    operator.bl_idname, operator.bl_options = idname, options
    operator.as_pointer = lambda: address
    return operator


def _stub_windows(monkeypatch, running, browsed_for):
    areas = [types.SimpleNamespace(
        type="FILE_BROWSER",
        spaces=types.SimpleNamespace(
            active=types.SimpleNamespace(active_operator=operator)))
        for operator in browsed_for]
    window = types.SimpleNamespace(
        modal_operators=running, screen=types.SimpleNamespace(areas=areas))
    bpy = types.ModuleType("bpy")
    bpy.context = types.SimpleNamespace(
        window_manager=types.SimpleNamespace(windows=[window]))
    monkeypatch.setitem(sys.modules, "bpy", bpy)

if __name__ == "__main__":
    test_every_tool_is_in_exactly_one_class()
    test_every_no_step_tool_says_whether_it_waits()
    test_a_tool_annotated_read_only_is_classed_as_reading()
    test_an_unclassed_tool_is_refused_and_not_run()
    print("OK")


def _edit_tool(undo_steps) -> str:
    return sorted(undo_steps.EDITS - undo_steps.FIELDS_THEN_ACTS
                  - undo_steps.NEW_CURVE - undo_steps.SCRIPT)[0]


def _failing_push(monkeypatch, undo_steps):
    def push(tool):
        raise RuntimeError("Operator bpy.ops.ed.undo_push.poll() failed")
    monkeypatch.setattr(undo_steps, "_record_undo_step", push)
    monkeypatch.setattr(undo_steps, "user_operator_running", lambda: None)
    monkeypatch.setattr(undo_steps, "operator_pushes_undo", lambda tool: False)
    monkeypatch.setattr(undo_steps, "_identifiers", lambda tool: None)
    monkeypatch.setattr(undo_steps, "scene_not_editable", lambda tool, args=None: None)


def test_a_step_that_cannot_be_recorded_keeps_the_answer(monkeypatch):
    """A failed undo push leaves the call's answer and says no step was made."""
    undo_steps = _undo_steps()
    _failing_push(monkeypatch, undo_steps)
    tool = _edit_tool(undo_steps)
    reply = undo_steps.run_recorded(tool, lambda args: {"status": "success", "x": 1}, {})
    assert reply["status"] == "success" and reply["x"] == 1
    assert "no undo step was recorded" in reply["undo_step_error"]
    assert "undo_push.poll() failed" in reply["undo_step_error"]


def test_a_recorded_step_adds_nothing(monkeypatch):
    undo_steps = _undo_steps()
    pushed = []
    monkeypatch.setattr(undo_steps, "_record_undo_step", pushed.append)
    monkeypatch.setattr(undo_steps, "user_operator_running", lambda: None)
    monkeypatch.setattr(undo_steps, "scene_not_editable", lambda tool, args=None: None)
    monkeypatch.setattr(undo_steps, "operator_pushes_undo", lambda tool: False)
    monkeypatch.setattr(undo_steps, "_identifiers", lambda tool: None)
    tool = _edit_tool(undo_steps)
    reply = undo_steps.run_recorded(tool, lambda args: {"status": "success"}, {})
    assert reply == {"status": "success"} and pushed == [tool]


def test_a_failed_call_whose_step_failed_reports_both(monkeypatch):
    undo_steps = _undo_steps()
    _failing_push(monkeypatch, undo_steps)
    tool = _edit_tool(undo_steps)

    def handler(args):
        undo_steps.mark_written()
        raise ValueError("half done")
    with pytest.raises(RuntimeError, match="half done.*no undo step was recorded"):
        undo_steps.run_recorded(tool, handler, {})


def test_a_refused_edit_gives_back_the_identifiers_it_stamped(monkeypatch):
    """A refused edit leaves no step, so the identifiers it gave objects while
    checking them are put back; an accepted one, or one that failed after
    writing, keeps them, as its step does."""
    undo_steps = _undo_steps()
    monkeypatch.setattr(undo_steps, "_record_undo_step", lambda tool: None)
    monkeypatch.setattr(undo_steps, "user_operator_running", lambda: None)
    monkeypatch.setattr(undo_steps, "scene_not_editable", lambda tool, args=None: None)
    monkeypatch.setattr(undo_steps, "operator_pushes_undo", lambda tool: False)
    read, restored = [], []
    monkeypatch.setattr(
        undo_steps, "_identifiers",
        lambda tool: (read.append(tool) or {"stamps": tool})
        if tool in undo_steps.EDITS else None)
    monkeypatch.setattr(undo_steps, "_restore_identifiers", restored.append)
    tool = _edit_tool(undo_steps)

    undo_steps.run_recorded(tool, lambda args: {"status": "error"}, {})
    assert restored == [{"stamps": tool}]
    with pytest.raises(ValueError):
        undo_steps.run_recorded(tool, lambda args: (_ for _ in ()).throw(ValueError("x")), {})
    assert len(restored) == 2
    undo_steps.run_recorded(tool, lambda args: {"status": "success"}, {})

    def wrote_then_failed(args):
        undo_steps.mark_written()
        return {"status": "error"}
    undo_steps.run_recorded(tool, wrote_then_failed, {})
    assert len(restored) == 2
    reads = sorted(undo_steps.READS)[0]
    undo_steps.run_recorded(reads, lambda args: {"status": "error"}, {})
    assert len(restored) == 2 and read == [tool] * 4


def test_a_scene_that_cannot_be_edited_refuses_the_edits_and_not_the_rest(monkeypatch):
    undo_steps = _undo_steps()
    bpy = types.ModuleType("bpy")
    library = types.SimpleNamespace(filepath="//lib.blend")
    scene = types.SimpleNamespace(name="LS", is_editable=False, library=library)
    bpy.context = types.SimpleNamespace(scene=scene)
    monkeypatch.setitem(sys.modules, "bpy", bpy)
    refused = undo_steps.scene_not_editable("create_group")
    assert refused and "'LS'" in refused and "//lib.blend" in refused
    for tool in ("transfer_data", "bake_all_animation", "create_curve",
                 "connect_ssh"):
        assert undo_steps.scene_not_editable(tool), tool
    for tool in ("get_active_groups", "run_python_script", "abort_bake",
                 "disconnect"):
        assert undo_steps.scene_not_editable(tool) is None, tool
    # A populate into a new scene writes nothing to the scene shown; into this
    # one (or with a target that is no text) it does.
    for args in ({}, {"target": "NEW"}, {"target": " new "}):
        assert undo_steps.scene_not_editable("populate_example", args) is None, args
    assert undo_steps.scene_not_editable("populate_example", None)
    assert undo_steps.scene_not_editable("populate_example", {"target": "CURRENT"})
    assert undo_steps.scene_not_editable("populate_example", {"target": None})
    assert undo_steps.scene_not_editable("populate_example", {"target": 1})
    scene.is_editable = True
    assert undo_steps.scene_not_editable("create_group") is None


_KEPT_ON_SCENE = (
    "clear_local_animation", "debug_transfer_without_build",
    "delete_jupyter_notebook", "export_jupyter_notebook", "fetch_animation",
    "resume_simulation", "resume_simulation_from", "run_simulation",
    "save_profile", "transfer_data", "update_params",
)


def test_every_tool_that_keeps_state_on_the_scene_is_refused_on_a_locked_one(monkeypatch):
    undo_steps = _undo_steps()
    # A new member must be listed here, with its refusal tested.
    assert set(_KEPT_ON_SCENE) == set(undo_steps._RECORDS_ON_SCENE)
    bpy = types.ModuleType("bpy")
    scene = types.SimpleNamespace(
        name="LS", is_editable=False,
        library=types.SimpleNamespace(filepath="//lib.blend"))
    bpy.context = types.SimpleNamespace(scene=scene)
    monkeypatch.setitem(sys.modules, "bpy", bpy)
    for tool in _KEPT_ON_SCENE:
        assert undo_steps.scene_not_editable(tool), tool
    scene.is_editable = True
    for tool in _KEPT_ON_SCENE:
        assert undo_steps.scene_not_editable(tool) is None, tool


def test_a_locked_scene_that_is_not_linked_says_so_and_no_scene_is_not_locked(monkeypatch):
    undo_steps = _undo_steps()
    bpy = types.ModuleType("bpy")
    scene = types.SimpleNamespace(name="OS", is_editable=False, library=None)
    bpy.context = types.SimpleNamespace(scene=scene)
    monkeypatch.setitem(sys.modules, "bpy", bpy)
    refused = undo_steps.scene_not_editable("create_group")
    assert refused and "'OS', is not editable" in refused and "linked from" not in refused
    scene.library = types.SimpleNamespace(filepath="")
    assert "is not editable" in undo_steps.scene_not_editable("create_group")
    bpy.context = types.SimpleNamespace(scene=None)
    assert undo_steps.scene_not_editable("create_group") is None
