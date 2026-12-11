# File: addon_host_tests/_tetgen_point_limit_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The TetGen point bound is stated where an artist and an MCP client read it.
#
# The frontend bounds the interior points TetGen may add to one mesh
# (``MAX_TETGEN_STEINER_POINTS`` in ``frontend/_mesh_.py``) and refuses a
# build that reaches it. The add-on keeps a copy in ``core/limits.py`` and
# states the number in the two TetGen field descriptions and the
# set_object_tet_settings tool text. This reads the frontend value from the
# source, so no build is needed, and holds every statement of it equal.

from __future__ import annotations

import ast
import json

from conftest import REPO_ROOT, load_addon_module


def _frontend_limit() -> int:
    tree = ast.parse((REPO_ROOT / "frontend" / "_mesh_.py").read_text(encoding="utf-8"))
    found = [
        node.value.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and [getattr(t, "id", None) for t in node.targets] == ["MAX_TETGEN_STEINER_POINTS"]
        and isinstance(node.value, ast.Constant)
    ]
    assert len(found) == 1, f"_mesh_.py declares MAX_TETGEN_STEINER_POINTS {len(found)} times"
    return int(found[0])


def _descriptions() -> dict:
    """The description of each TetGen field, read from the property
    declarations in ``ui/state_types.py``."""
    source = (REPO_ROOT / "blender_addon" / "ui" / "state_types.py").read_text(encoding="utf-8")
    out = {}
    for node in ast.walk(ast.parse(source)):
        if (isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
                and node.target.id in ("tetgen_min_ratio", "tetgen_max_volume")
                and isinstance(node.annotation, ast.Call)):
            for kw in node.annotation.keywords:
                if kw.arg == "description":
                    out[node.target.id] = ast.literal_eval(kw.value)
    return out


def test_the_addon_copy_is_the_frontend_limit():
    assert load_addon_module("core.limits").MAX_TETGEN_STEINER_POINTS == _frontend_limit()


def test_every_statement_names_the_limit():
    limit = str(_frontend_limit())
    descriptions = _descriptions()
    assert sorted(descriptions) == ["tetgen_max_volume", "tetgen_min_ratio"], descriptions
    for name, text in descriptions.items():
        assert limit in text, f"{name}'s description does not state {limit}: {text!r}"
        for locale in ("en", "ja_JP", "ko_KR", "zh_HANS"):
            catalog = json.loads(
                (REPO_ROOT / "blender_addon" / "i18n" / f"{locale}.json").read_text(encoding="utf-8")
            )
            assert limit in catalog.get(text, ""), f"{locale} does not state {limit} for {name}"
    tool_source = (REPO_ROOT / "blender_addon" / "mcp" / "handlers" / "object_ops.py").read_text(
        encoding="utf-8")
    tree = ast.parse(tool_source)
    doc = next(ast.get_docstring(n) for n in ast.walk(tree)
               if isinstance(n, ast.FunctionDef) and n.name == "set_object_tet_settings")
    assert limit in doc, "set_object_tet_settings does not state the TetGen point limit"
