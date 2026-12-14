# File: addon_host_tests/_script_output_is_capped_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What run_python_script captures of a script's standard output is bounded: a
# loop that prints without end must not fill the memory of the Blender process,
# and the reply says what was dropped. Any other place in mcp/ that swaps
# sys.stdout for a capture must use the same bounded writer.
#
#   python -m pytest addon_host_tests/_script_output_is_capped_.py

from __future__ import annotations

import ast
import io
from pathlib import Path

MCP = Path(__file__).resolve().parents[1] / "blender_addon" / "mcp"


def _capped_class():
    source = (MCP / "blender_handlers.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    scope = {"io": io}
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            getattr(t, "id", "") == "MAX_SCRIPT_OUTPUT_CHARS" for t in node.targets
        ):
            exec(compile(ast.Module([node], []), "limit", "exec"), scope)
        if isinstance(node, ast.ClassDef) and node.name == "_CappedOutput":
            exec(compile(ast.Module([node], []), "capped", "exec"), scope)
    return scope["_CappedOutput"], scope["MAX_SCRIPT_OUTPUT_CHARS"]


def test_the_capture_keeps_the_limit_and_counts_the_rest():
    capped, limit = _capped_class()
    assert limit == 1_000_000
    out = capped(10)
    print("abcdef", file=out, end="")
    assert out.getvalue() == "abcdef" and out.dropped == 0
    print("ghijklmnop", file=out, end="")
    assert out.dropped == 6
    text = out.getvalue()
    assert text.startswith("abcdefghij\n[output truncated: the first 10 characters")
    assert "6 more were dropped" in text
    out.write("x" * 5000)
    assert out.dropped == 5006 and len("".join(out._parts)) == 10
    out.writelines(["a", "b"])
    assert out.dropped == 5008


def test_exactly_the_limit_is_not_truncated_and_one_more_is():
    capped, _ = _capped_class()
    out = capped(5)
    out.write("12345")
    assert out.dropped == 0 and out.getvalue() == "12345"
    out.write("6")
    assert out.dropped == 1 and "[output truncated" in out.getvalue()
    empty = capped(5)
    assert empty.getvalue() == "" and empty.dropped == 0


def test_every_stdout_swap_in_the_server_uses_the_capped_writer():
    for path in sorted(MCP.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and any(
                ast.unparse(t) == "sys.stdout" for t in node.targets
            ):
                assert ast.unparse(node.value) in {"old_stdout", "captured_output"}, (
                    f"{path.name}:{node.lineno} swaps sys.stdout for "
                    f"{ast.unparse(node.value)}"
                )
            if isinstance(node, ast.Assign) and any(
                ast.unparse(t) == "captured_output" for t in node.targets
            ):
                assert ast.unparse(node.value).startswith("_CappedOutput("), (
                    f"{path.name}:{node.lineno} captures output without a bound"
                )
            if isinstance(node, ast.Call) and ast.unparse(node.func).endswith(
                "redirect_stdout"
            ):
                raise AssertionError(f"{path.name}:{node.lineno} redirects stdout unbounded")
