# File: addon_host_tests/_local_commands_and_renames_are_portable_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Two Windows rules held across the add-on, which no other check states:
#
#  * A command run on this machine is an argument list, never a shell string:
#    a constant ``shell=True`` subprocess call (a ``shell=`` variable is a backend passing its caller's choice on), ``os.system`` and ``os.popen`` hand the
#    text to cmd.exe on Windows (quotes, spaces and ``&`` in a path or a name
#    become syntax). A command for a REMOTE shell goes through the backend's
#    ``exec_command(..., shell=True)``, which is not a local call and is not
#    checked here.
#  * ``os.rename`` and ``Path.rename`` fail on Windows when the target exists,
#    where POSIX replaces it. The one place that decides what a rename may do
#    is core/replace_file.py; every other site goes through it.
#
#   python -m pytest addon_host_tests/_local_commands_and_renames_are_portable_.py

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "blender_addon"
SKIPPED_DIRS = ("debug", "tests")
RENAMES_HERE = "core/replace_file.py"
_SUBPROCESS = {"run", "Popen", "call", "check_call", "check_output", "getoutput",
               "getstatusoutput"}


def shell_findings(source: str) -> list[int]:
    """Line numbers of local shell-string commands in *source*."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        owner = ast.unparse(node.func.value)
        attr = node.func.attr
        if owner == "os" and attr in ("system", "popen"):
            found.append(node.lineno)
        elif owner == "subprocess" and attr in _SUBPROCESS:
            if attr in ("getoutput", "getstatusoutput") or any(
                    kw.arg == "shell" and isinstance(kw.value, ast.Constant)
                    and bool(kw.value.value) for kw in node.keywords):
                found.append(node.lineno)
    return found


def rename_findings(source: str) -> list[int]:
    """Line numbers of renames that fail over an existing target on Windows."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr in ("rename", "renames")
                and ast.unparse(node.func.value) in ("os", "self", "path", "target", "p")
                or isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "rename"):
            found.append(node.lineno)
    return found


def _sources():
    for path in sorted(ROOT.rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        if "__pycache__" in path.parts or rel.startswith(tuple(d + "/" for d in SKIPPED_DIRS)):
            continue
        yield rel, path.read_text(encoding="utf-8")


def test_no_local_command_is_a_shell_string():
    found = [f"{rel}:{line}" for rel, text in _sources() for line in shell_findings(text)]
    assert not found, "local shell-string commands (use an argument list):\n  " + "\n  ".join(found)


def test_only_the_replacing_helper_renames():
    found = [f"{rel}:{line}" for rel, text in _sources()
             if rel != RENAMES_HERE for line in rename_findings(text)]
    assert not found, (
        "renames outside core/replace_file.py (they fail over an existing "
        "target on Windows):\n  " + "\n  ".join(found))


def test_the_shell_check_sees_what_it_names():
    assert shell_findings("import subprocess\nsubprocess.run('x', shell=True)\n") == [2]
    assert shell_findings("import os\nos.system('x')\n") == [2]
    assert shell_findings("import os\nos.popen('x')\n") == [2]
    assert shell_findings("import subprocess\nsubprocess.getoutput('x')\n") == [2]
    # the accepted side: an argument list, an explicit False, a remote shell
    assert shell_findings("import subprocess\nsubprocess.run(['a'], shell=False)\n") == []
    assert shell_findings("import subprocess\nsubprocess.run(['a'])\n") == []
    # a backend's exec_command passes the caller's choice on; the caller is what is checked
    assert shell_findings("import subprocess\nsubprocess.Popen(c, shell=shell)\n") == []
    assert shell_findings("backend.exec_command(script, shell=True)\n") == []
    assert shell_findings("x.run('a', shell=True)\n") == []


def test_the_rename_check_sees_what_it_names():
    assert rename_findings("import os\nos.rename(a, b)\n") == [2]
    assert rename_findings("from pathlib import Path\nPath(a).rename(b)\n") == [2]
    assert rename_findings("p.rename(q)\n") == [1]
    assert rename_findings("os.replace(a, b)\n") == []
    assert rename_findings("name = 'x'.replace('a', 'b')\n") == []
    assert rename_findings("obj.name = 'x'\n") == []
