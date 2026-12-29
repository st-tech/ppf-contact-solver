# File: addon_host_tests/_node_run_state_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What Run Actions and the node editor's hooks have to hold, read from the
# source so that a later tool or handler is held to it too. What they do with
# it is the rig's to check (bl_nodes_run_state).

import ast
import re
from pathlib import Path

ADDON = Path(__file__).resolve().parents[1] / "blender_addon"
NODES = ADDON / "nodes"


def _sources():
    return {path.name: ast.parse(path.read_text(encoding="utf-8")) for path in sorted(NODES.glob("*.py"))}


def _names(tree, target):
    """The strings of the set assigned to *target* in *tree*."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == target for t in node.targets):
            return {c.value for c in ast.walk(node.value) if isinstance(c, ast.Constant)}
    raise AssertionError(f"no {target}")


def test_every_connect_tool_has_the_postcondition_of_a_connection():
    text = (ADDON / "mcp" / "handlers" / "connection.py").read_text(encoding="utf-8")
    tools = set(re.findall(r"^def (connect\w*)\(", text, re.MULTILINE))
    assert tools and tools == _names(_sources()["actions.py"], "_CONNECTS")


def test_a_step_of_a_run_is_not_a_request_of_the_server():
    """Stopping the MCP server refuses its queued requests, not the editor's steps."""
    calls = [(name, node) for name, tree in _sources().items() for node in ast.walk(tree)
             if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "post_mcp_task"]
    assert calls
    for name, node in calls:
        assert any(k.arg == "local" and getattr(k.value, "value", False) is True for k in node.keywords), name


def test_a_handler_is_not_removed_by_its_name_alone():
    """Other add-ons have handlers named load or follow."""
    text = (NODES / "__init__.py").read_text(encoding="utf-8")
    assert "h.__module__" in text


def test_a_run_holds_its_graph_and_scene_by_identity():
    text = (NODES / "actions.py").read_text(encoding="utf-8")
    assert "scene.name" not in text and "find_tree(self.tree_name)" not in text
