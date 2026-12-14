# File: addon_host_tests/_group_param_covers_material_tool_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The scripting API's `group.param.<name> = v` and the MCP tool
# set_group_material_properties write the same group properties, so a
# parameter the tool offers for any group type is one the API's whitelist
# (ops/api/group.py _PARAM_PROPS) names too. Pass 47 found fifteen the tool
# took and the API refused as "Unknown material parameter": the damping and
# warp/weft bend fields, the four intersection allowances with their
# switches, and the static soft constraint. A parameter added to the tool's
# per-type table without the API fails here.
#
#   python -m pytest addon_host_tests/_group_param_covers_material_tool_.py

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _tool_parameters() -> set[str]:
    tree = ast.parse((ROOT / "blender_addon/mcp/handlers/group.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if (isinstance(node, ast.AnnAssign)
                and getattr(node.target, "id", "") == "_MATERIAL_PROPERTIES_BY_TYPE"):
            names: set[str] = set()
            for value in node.value.values:
                names |= {e.value for e in value.elts}
            return names
    raise AssertionError("_MATERIAL_PROPERTIES_BY_TYPE not found")


def _api_parameters() -> set[str]:
    tree = ast.parse((ROOT / "blender_addon/ops/api/group.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "_PARAM_PROPS":
            return {e.value for e in node.value.elts}
    raise AssertionError("_PARAM_PROPS not found")


def test_every_parameter_the_tool_offers_is_one_the_api_takes():
    missing = sorted(_tool_parameters() - _api_parameters())
    assert not missing, (
        f"set_group_material_properties offers {missing}, which group.param "
        "refuses as unknown: add them to _PARAM_PROPS in ops/api/group.py")


def test_the_api_names_no_parameter_the_tool_lacks():
    extra = sorted(_api_parameters() - _tool_parameters())
    assert not extra, f"group.param names {extra}, which no tool offers"
