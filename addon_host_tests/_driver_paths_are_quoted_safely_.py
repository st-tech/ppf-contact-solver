# File: addon_host_tests/_driver_paths_are_quoted_safely_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A scenario's driver is Python source with placeholders such as
# DATA_ROOT = "<<DATA_ROOT>>", filled in by str.replace before Blender runs
# it. A Windows path pasted into that string literal is read with Python's
# escapes: in C:\ppf-debug\20261210T...\worker-29\project the "\2" became an
# octal character, and bl_mcp_server_killed_mid_job restarted the solver
# server on a data root that did not exist (the restart answered NO_DATA on
# Windows only). A placeholder that stands for a path and sits inside quotes
# is filled with a form whose text has no backslash: REPO_ROOT_POSIX (or a
# local name bound to it), repr() or json.dumps(), .as_posix(), or
# .replace("\\", "/").
#
#   python -m pytest addon_host_tests/_driver_paths_are_quoted_safely_.py

from __future__ import annotations

import ast
from pathlib import Path

SCENARIOS = (Path(__file__).resolve().parents[1] / "blender_addon" / "debug"
             / "scenarios")
PATHLIKE = ("PATH", "ROOT", "DIR", "PYTHON", "FILE", "EXE", "HOME")


def _posix_aliases(tree) -> set[str]:
    return {t.id for n in ast.walk(tree) if isinstance(n, ast.Assign)
            and isinstance(n.value, ast.Name) and n.value.id == "REPO_ROOT_POSIX"
            for t in n.targets if isinstance(t, ast.Name)}


def _safe(arg, aliases) -> bool:
    if isinstance(arg, ast.Name):
        return arg.id == "REPO_ROOT_POSIX" or arg.id in aliases
    if isinstance(arg, ast.Constant):
        return not (isinstance(arg.value, str) and "\\" in arg.value)
    if isinstance(arg, ast.Call):
        f = arg.func
        if isinstance(f, ast.Name) and f.id == "repr":
            return True
        if isinstance(f, ast.Attribute):
            if f.attr in ("dumps", "as_posix"):
                return True
            if (f.attr == "replace" and len(arg.args) == 2
                    and all(isinstance(a, ast.Constant) for a in arg.args)
                    and arg.args[0].value == "\\" and arg.args[1].value == "/"):
                return True
    return False


def unsafe_fills(path: Path) -> list[str]:
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    aliases = _posix_aliases(tree)
    found = []
    for n in ast.walk(tree):
        if not (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                and n.func.attr == "replace" and len(n.args) == 2
                and isinstance(n.args[0], ast.Constant)
                and isinstance(n.args[0].value, str)
                and n.args[0].value.startswith("<<")):
            continue
        ph = n.args[0].value
        quoted = f'"{ph}"' in src or f"'{ph}'" in src
        if quoted and any(w in ph for w in PATHLIKE) and not _safe(n.args[1], aliases):
            found.append(f"{path.name}:{n.lineno}: {ph} <- {ast.unparse(n.args[1])}")
    return found


def test_quoted_path_placeholders_carry_no_backslash():
    bad = [line for p in sorted(SCENARIOS.glob("*.py")) for line in unsafe_fills(p)]
    assert not bad, "\n".join(bad)


def test_the_check_sees_a_native_path(tmp_path):
    p = tmp_path / "bl_x.py"
    p.write_text('B = r"""\nD = "<<DATA_ROOT>>"\n"""\n'
                 'def f(ctx):\n    return B.replace("<<DATA_ROOT>>", ctx.root)\n',
                 encoding="utf-8")
    assert unsafe_fills(p)
    p.write_text('B = r"""\nD = "<<DATA_ROOT>>"\n"""\n'
                 'def f(ctx):\n    return B.replace("<<DATA_ROOT>>", ctx.root.replace("\\\\", "/"))\n',
                 encoding="utf-8")
    assert not unsafe_fills(p)
