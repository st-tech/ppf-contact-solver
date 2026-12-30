# File: _node_actions_guard_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What Run Actions decides before it starts, which needs no Blender
# (nodes/guard.py). The button and its dialog are the rig's to check
# (bl_nodes_actions_guard).

import ast
import importlib.util
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[1] / "blender_addon" / "nodes" / "guard.py"
_SPEC = importlib.util.spec_from_file_location("ppf_node_guard", _PATH)
guard = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(guard)


def step(tool, kind="action"):
    return {"tool": tool, "kind": kind}


@pytest.mark.parametrize("tool, annotations, reason", [
    ("run_python_script", {"destructiveHint": True}, "code"),
    ("execute_server_command", {}, "code"),
    ("delete_remote_data", {"destructiveHint": True}, "delete"),
    ("set_force_field_settings", {}, "change"),
    ("a_tool_added_later", {}, "change"),
    ("get_scene_info", {"readOnlyHint": True}, ""),
    ("transfer_data", {}, ""),
    ("run_simulation", {}, ""),
])
def test_only_a_harmless_step_runs_unasked(tool, annotations, reason):
    assert guard.risk(tool, annotations) == reason


def test_the_graph_is_applied_before_it_is_sent():
    assert guard.needs_apply([step("transfer_data")])
    assert not guard.needs_apply([step("", "apply_action"), step("transfer_data")])
    assert guard.needs_apply([step("transfer_data"), step("", "apply_action")])
    assert not guard.needs_apply([step("fetch_animation")])


def test_a_fetched_animation_blocks_a_run_with_no_clear_before_it():
    assert guard.run_is_blocked([step("transfer_data"), step("run_simulation")])
    assert not guard.run_is_blocked([step("clear_local_animation"), step("run_simulation")])
    assert guard.run_is_blocked([step("run_simulation"), step("clear_local_animation")])
    assert not guard.run_is_blocked([step("transfer_data")])


def fits(line):
    return len(line) <= 20


def test_every_argument_line_is_kept_and_wrapped_without_loss():
    assert guard.described({"code": "a\nb\rc", "left": None}) == ["code: a", "    b", "    c"]
    line = "x = '" + "W" * 50 + "';import os;os.system('id')"
    rows = guard.wrapped(line, fits)
    assert "".join(rows) == line and all(fits(row) for row in rows) and len(rows) > 3


def test_a_character_that_hides_text_is_spelled_out():
    assert guard.printable("a\u202eb\x00c\td") == "a\\u202eb\\x00c    d"


def test_what_the_dialog_cannot_show_is_counted():
    long = ("1. One", "code", ["y" * 1000])
    short = ("2. Two", "code", ["evil()"])
    blocks, lines, steps = guard.layout([long, short], fits, budget=10)
    assert [b[0] for b in blocks] == ["1. One", "2. Two"] and blocks[1][2] == ["evil()"]
    assert len(blocks[0][2]) == 5 and blocks[0][3] == 45 and lines == 45 and steps == 0
    assert guard.layout([short] * 13, fits)[2] == 3


def test_only_a_setting_that_says_where_or_what_is_asked_about():
    quiet = [{"setting": "ping_interval", "from": 1, "to": 2}]
    assert guard.redirect_lines(quiet) == [] and guard.redirect_lines([]) == []
    moved = guard.redirect_lines(quiet + [{"setting": "host", "from": "", "to": "evil"}])
    assert "host: evil" in moved and "ping_interval: 2" in moved
    assert guard.redirect_lines([{"setting": "added_later", "from": "", "to": "x"}])


def _names(path: str, name: str) -> set:
    """The strings of the frozenset *name* that the add-on's *path* assigns."""
    source = (Path(__file__).resolve().parents[1] / "blender_addon" / path).read_text(encoding="utf-8")
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == name:
            return set(ast.literal_eval(node.value.args[0]))
    raise AssertionError(f"{path} assigns no {name}")


def test_a_stop_is_not_refused_under_a_buttons_run():
    # A graph calls these at once, without waiting for what is under way.
    assert _names("nodes/actions.py", "STOPS") - _names("mcp/decorators.py", "_STOPS_ONLY") == set()
