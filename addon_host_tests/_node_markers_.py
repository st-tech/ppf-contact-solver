# File: addon_host_tests/_node_markers_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The panels and the node editor stay in step: each setting and button of the
# panels names its node in a `# [node]` comment, and a node the panels have no
# part of says so in a `# [panel] none:` comment. Every MCP tool is read by a
# setup node, offered in the Add menu as an action, or marked the same way
# (blender_addon/debug/node_markers.py explains both). The real tree must have
# no gap, and each kind of gap must be reported: the cases below change a copy
# of the add-on one way at a time.
#
#   python -m pytest addon_host_tests/_node_markers_.py

from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path

import pytest

ADDON = Path(__file__).resolve().parents[1] / "blender_addon"


_parsed = None  # shared by every copy: all but the changed file parse alike


def _tool(addon: Path):
    global _parsed
    spec = importlib.util.spec_from_file_location("node_markers", addon / "debug" / "node_markers.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module._parsed = _parsed = _parsed or module._parsed
    return module


def test_the_panels_and_the_node_editor_are_in_step():
    problems = _tool(ADDON).check()
    assert not problems, "\n".join(problems[:40]) + (
        f"\n... {len(problems)} gaps. Run python3 blender_addon/debug/node_markers.py fill, then check. "
        "The head of that file says what each marker means.")


@pytest.fixture
def copy(tmp_path):
    """A copy of the add-on's code, and a way to change one text of it."""
    addon = tmp_path / "blender_addon"
    shutil.copytree(ADDON, addon, ignore=lambda folder, names: [
        n for n in names if n in ("scenarios", "wheels", "i18n", "__pycache__", "blender-user")
        or Path(folder, n).is_file() and not n.endswith(".py")])

    def change(file, old, new):
        path = addon / file
        text = path.read_text(encoding="utf-8")
        assert text.count(old) == 1, (file, old, text.count(old))
        path.write_text(text.replace(old, new), encoding="utf-8")

    return addon, change


_PULL = "    # [node] pin.pull_strength\n"
_NEW = '    drag: FloatProperty(name="Drag", default=0.0)  # pyright: ignore\n'


def test_a_new_setting_has_to_say_where_its_node_is(copy):
    addon, change = copy
    change("ui/state_types.py", _PULL, _NEW + _PULL)
    problem, = _tool(addon).check()
    assert problem.startswith("no [node] marker: prop:PinVertexGroupItem.drag") and "none: <why>" in problem


def test_a_setting_its_tool_writes_is_an_input_by_itself_and_fill_marks_it(copy):
    addon, change = copy
    change("ui/state_types.py", _PULL, _NEW + _PULL)
    handler = next(p for p in (addon / "mcp" / "handlers").glob("*.py") if "\ndef set_pin_settings(\n" in p.read_text())
    change(f"mcp/handlers/{handler.name}", "\ndef set_pin_settings(\n", "\ndef set_pin_settings(\n    drag,\n")
    problems = _tool(addon).check()
    assert any("prop:PinVertexGroupItem.drag" in p and "the code implies: pin.drag" in p for p in problems)
    assert any(p.startswith("no panel setting names pin.drag") for p in problems)
    assert _tool(addon).fill() == (1, [])
    assert "    # [node] pin.drag\n" + _NEW in (addon / "ui" / "state_types.py").read_text()
    assert _tool(addon).check() == []


def test_a_new_node_or_choice_needs_a_panel_setting_or_a_reason(copy):
    addon, change = copy
    node = 'NodeType("drag", "Drag", "Scene", "New.", inputs=(Socket("amount", "FLOAT", 0.0),)),\n        '
    first = 'NodeType("checkpoints", '
    change("nodes/catalog.py", first, node + first)
    problem, = _tool(addon).check()
    assert problem.startswith("no panel setting or button names node drag")
    change("nodes/catalog.py", node, "# [panel] none: only a graph can say it\n        " + node)
    assert _tool(addon).check() == []


@pytest.mark.parametrize("old, new, expected", [
    (_PULL, "    # [node] pin.pull\n", "pin has no input or choice pull"),
    (_PULL, "    # [node] pins.pull_strength\n", "no node type pins"),
    (_PULL, "    # [node] action.pull\n", "no MCP tool pull"),
    (_PULL, "    # [node] pin.use_pull\n", "leaves out pin.pull_strength"),
    (_PULL, "    # [node] none: later\n", "none gives no reason"),
    (_PULL, _PULL + _PULL, "two [node] markers"),
    (_PULL, _PULL + "\n", "above no setting, operator or tool"),
])
def test_a_marker_that_is_wrong_is_reported(copy, old, new, expected):
    addon, change = copy
    change("ui/state_types.py", old, new)
    assert any(expected in p for p in _tool(addon).check())


def test_a_reason_that_no_longer_holds_is_reported(copy):
    addon, change = copy
    pin = '        NodeType(\n            "pin", "Pin", "Pins",'
    change("nodes/catalog.py", pin, "        # [panel] none: pull_strength, gone: only a graph can say it\n" + pin)
    problems = _tool(addon).check()
    assert any("on pin.pull_strength, but a panel setting names it" in p for p in problems)
    assert any("names no input of pin: gone" in p for p in problems)


_TOOL = "\n\n@mcp_handler\ndef shake_the_cloth(amount: float = 0.0):\n    \"\"\"Shake.\"\"\"\n"


@pytest.mark.parametrize("marker, expected", [
    ("", "no node covers MCP tool shake_the_cloth"),
    ("# [node] none: nobody wants it\n", "which changes something"),
    ("# [node] action.shake_the_cloth\n", "does not offer shake_the_cloth"),
])
def test_a_new_tool_has_to_be_usable_from_the_node_editor(copy, marker, expected):
    addon, _ = copy
    path = addon / "mcp" / "handlers" / "seam.py"
    path.write_text(path.read_text() + _TOOL.replace("\n@", "\n" + marker + "@"), encoding="utf-8")
    assert any(expected in p for p in _tool(addon).check())


def test_a_tool_the_add_menu_offers_is_covered(copy):
    addon, change = copy
    path = addon / "mcp" / "handlers" / "seam.py"
    path.write_text(path.read_text() + _TOOL, encoding="utf-8")
    change("nodes/catalog.py", '"run_python_script", ', '"run_python_script", "shake_the_cloth", ')
    assert _tool(addon).check() == []


def test_a_button_a_tool_presses_cannot_say_none(copy):
    addon, change = copy
    change("mesh_ops/seam_ops.py", "# [node] action.bring_pieces_together", "# [node] none: drawn on the mesh")
    assert any("op:object.tailor_bring_together" in p and "which an MCP tool does" in p
               for p in _tool(addon).check())


def test_the_add_menu_offers_only_tools_an_action_can_run(copy):
    addon, change = copy
    change("nodes/catalog.py", '"run_python_script", ', '"run_python_script", "set_node_graph", "no_such", ')
    problems = _tool(addon).check()
    assert "the Add menu offers set_node_graph, which an Action node cannot run" in problems
    assert "the Add menu offers no_such, which an Action node cannot run" in problems
