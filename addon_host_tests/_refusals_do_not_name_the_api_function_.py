# File: addon_host_tests/_refusals_do_not_name_the_api_function_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A refusal that the Python API raises is read by an MCP client too, through
# the tool that wraps the call. A message that names the API method it was
# raised in ("add_spline requires at least 2 points") names something that is
# no tool there: the client is told to fix a call it never made. The wrapping
# tool states its own refusal (naming its own arguments and the value it got)
# before the API runs, and the API's message names no function of its own.
#
#   python -m pytest addon_host_tests/_refusals_do_not_name_the_api_function_.py

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API = ROOT / "blender_addon" / "ops" / "api"


def _text_constants(node: ast.AST):
    for part in ast.walk(node):
        if isinstance(part, ast.Constant) and isinstance(part.value, str):
            yield part.value


def test_an_api_refusal_does_not_name_its_own_method():
    wrong = []
    for path in sorted(API.glob("*.py")):
        for func in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(func, ast.FunctionDef) or "_" not in func.name.strip("_"):
                continue
            for raised in ast.walk(func):
                if not isinstance(raised, ast.Raise) or raised.exc is None:
                    continue
                for text in _text_constants(raised.exc):
                    if re.search(rf"\b{re.escape(func.name)}\b", text):
                        wrong.append((path.name, func.name, text))
    assert wrong == []


def test_add_curve_spline_states_its_own_minimum():
    source = (ROOT / "blender_addon" / "mcp" / "blender_handlers.py").read_text(encoding="utf-8")
    body = source[source.index("def add_curve_spline"):source.index("def set_curve_material")]
    assert "add_curve_spline needs at least 2 control points" in body
    assert "got {len(coerced_points)}" in body


def test_the_cli_tool_list_shows_whole_sentences_not_a_first_line():
    import importlib.util
    import sys

    debug = ROOT / "blender_addon" / "debug"
    sys.path.insert(0, str(debug))
    try:
        spec = importlib.util.spec_from_file_location("ppf_debug_main", debug / "main.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(debug))
    wrapped = "Add a spatial material map, varying one parameter across the\nsurface by a weight.\n\nMore."
    assert module.summary_line(wrapped) == (
        "Add a spatial material map, varying one parameter across the surface by a weight.")
    assert module.summary_line("A. B") == "A."
    long = "word " * 40 + "end. Next."
    shown = module.summary_line(long)
    assert shown.endswith("...") and len(shown) <= 103 and "  " not in shown
    assert module.summary_line("") == ""
    # a full stop inside a number or a name is not the end of the sentence
    assert module.summary_line("Takes 1.5 seconds. More text.") == "Takes 1.5 seconds."
    assert module.summary_line("Reads a.b without a space") == "Reads a.b without a space"
    # exactly the limit is whole, one more is cut at a word
    exact = ("x" * 9 + " ") * 9 + "y" * 10
    assert len(exact) == 100 and module.summary_line(exact) == exact
    over = exact + " zz"
    assert module.summary_line(over) == ("x" * 9 + " ") * 8 + "x" * 9 + "..."
    # the cut word's trailing punctuation goes before the dots
    punctuated = "alpha beta, " + "g" * 100
    assert module.summary_line(punctuated) == "alpha beta..."
    assert module.summary_line("   ") == ""
