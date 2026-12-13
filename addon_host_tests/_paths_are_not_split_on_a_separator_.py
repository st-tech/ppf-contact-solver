# File: addon_host_tests/_paths_are_not_split_on_a_separator_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A path is never cut into parts by splitting its text on one separator.
#
# Background: "/" is the separator on POSIX, and Windows takes both "/" and
# "\", so text.split("/")[-1] gave a file name on the machine the author tried
# and the whole path on the other. The notebook project name did exactly that
# (blender-export\tree.ipynb typed on Windows was taken for a name with no
# folder). The parts of a path are read with os.path (or ntpath/posixpath when
# the text is known to come from one system), which knows every separator the
# system does.
#
# The check reports split, rsplit, partition and rpartition whose separator is
# the text "/" or "\\" (or os.sep, os.altsep), unless the function is on
# ALLOWED with the reason its text is not a path of this machine. A new site
# either uses os.path or is added there with its reason.
#
#   python -m pytest addon_host_tests/_paths_are_not_split_on_a_separator_.py

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "blender_addon"
SKIP = ("debug", "tests", "proofs")
_CUTTERS = {"split", "rsplit", "partition", "rpartition"}

# (file relative to ROOT, function): why the text is not a local path.
ALLOWED = {
    ("core/ssh_command.py", "_set_destination"):
        "the path part of an ssh:// URI, which is always written with '/'",
    ("core/backends.py", "_require_published_port"):
        "a Docker port key such as '8080/tcp'",
    ("core/effect_runner.py", "_count_remote_frames"):
        "a listing printed by the remote POSIX shell",
    ("mcp/http_handler.py", "_quality"):
        "a media type, 'application/json'",
}


def _is_separator(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return node.value in ("/", "\\")
    return ast.unparse(node) in ("os.sep", "os.altsep")


def findings_in(source: str) -> list[tuple[int, str]]:
    """``(line, function)`` of each path-like cut in *source*."""
    tree = ast.parse(source)
    found: list[tuple[int, str]] = []

    def visit(node: ast.AST, function: str) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            function = node.name
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr in _CUTTERS and node.args
                and _is_separator(node.args[0])):
            found.append((node.lineno, function))
        for child in ast.iter_child_nodes(node):
            visit(child, function)

    visit(tree, "<module>")
    return found


def _tree_findings() -> list[tuple[str, int, str]]:
    out = []
    for path in sorted(ROOT.rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        if "__pycache__" in path.parts or rel.split("/")[0] in SKIP:
            continue
        for line, function in findings_in(path.read_text(encoding="utf-8")):
            out.append((rel, line, function))
    return out


def test_no_path_is_cut_on_one_separator():
    unlisted = [f"{rel}:{line} in {fn}" for rel, line, fn in _tree_findings()
                if (rel, fn) not in ALLOWED]
    assert not unlisted, (
        "a path cut on one separator (use os.path, or list the function in "
        "ALLOWED with the reason its text is no local path):\n  " + "\n  ".join(unlisted))


def test_every_allowed_site_still_cuts_something():
    live = {(rel, fn) for rel, _, fn in _tree_findings()}
    stale = sorted(set(ALLOWED) - live)
    assert not stale, f"ALLOWED names sites that no longer cut: {stale}"


def test_the_check_sees_what_it_names():
    for text in ('p.split("/")[-1]', 'p.rsplit("/", 1)', 'p.partition("/")',
                 'p.rpartition("\\\\")', 'p.split(os.sep)', 'p.split(os.altsep)',
                 'name.rsplit("/", 1)[-1]'):
        assert findings_in(f"def f(p):\n    return {text}\n") == [(2, "f")], text
    # the accepted side: os.path, another separator, a call that is no cut
    for text in ('os.path.basename(p)', 'p.split(".")', 'p.split()',
                 'p.split(",", 1)', 'p.replace("/", "-")', 'p.strip("/")',
                 'p.split(sep)', 'p.split("")', 'os.path.split(p)', 'p.split(None, 1)'):
        assert findings_in(f"def f(p, sep):\n    return {text}\n") == [], text
    assert findings_in('x = a.split("/")\n') == [(1, "<module>")]
