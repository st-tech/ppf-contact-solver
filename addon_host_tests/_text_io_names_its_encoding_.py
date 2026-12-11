# File: addon_host_tests/_text_io_names_its_encoding_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Every text the add-on reads or writes names its encoding. Left unnamed, the
# encoding is whatever the interpreter defaults to: UTF-8 inside Blender, the
# locale's code page (cp1252, cp932) in a plain Python on Windows, and in a
# child process whatever that child was given. The add-on decoded the output
# of netstat and taskkill, which a localized Windows writes in its OEM code
# page, and of a Python child, which writes in its ANSI code page, as UTF-8;
# the first non-ASCII byte raised UnicodeDecodeError, out of a kill that is
# meant never to raise and out of a pip install that had worked. So an
# ``open`` in text mode, ``Path.read_text``/``write_text``, a text-mode
# ``subprocess`` call and a text-mode temporary file must each name the
# encoding they mean. Binary I/O is not text and is not checked.
#
#   python -m pytest addon_host_tests/_text_io_names_its_encoding_.py

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "blender_addon"

# The rig's own scenarios and Blender-run tests run only inside Blender, whose
# Python is in UTF-8 mode on every system; what ships to an artist is checked.
_SKIPPED_DIRS = ("debug", "tests")

_SUBPROCESS_CALLS = ("run", "Popen", "check_output", "check_call", "call")
_TEMPFILES = ("NamedTemporaryFile", "TemporaryFile", "SpooledTemporaryFile")


def _call_name(call: ast.Call) -> str | None:
    func = call.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _is_constant_false(node) -> bool:
    return isinstance(node, ast.Constant) and node.value in (False, None)


def _open_mode(call: ast.Call, *, path_method: bool):
    """The mode an ``open`` call names: its node, or None when it names none."""
    for keyword in call.keywords:
        if keyword.arg == "mode":
            return keyword.value
    # open(file, mode) and os.fdopen(fd, mode); Path.open(mode).
    index = 0 if path_method else 1
    return call.args[index] if len(call.args) > index else None


def unnamed_encodings(source: str, label: str) -> list[str]:
    """``label:line`` and the call for every text I/O that names no encoding."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        name = _call_name(node)
        keywords = {k.arg: k.value for k in node.keywords}
        if "encoding" in keywords:
            continue
        text_io = False
        if name in ("open", "fdopen"):
            func = node.func
            owner = func.value if isinstance(func, ast.Attribute) else None
            root = owner
            while isinstance(root, (ast.Attribute, ast.Call, ast.Subscript)):
                root = root.func if isinstance(root, ast.Call) else root.value
            root_name = root.id if isinstance(root, ast.Name) else None
            # webbrowser.open, bpy.ops.*.open and PIL's Image.open read no text.
            if root_name in ("webbrowser", "bpy", "Image"):
                continue
            # open(), os.fdopen(), io.open() take (file, mode); any other
            # owner is a Path, whose open takes (mode).
            path_method = owner is not None and root_name not in ("os", "io", "codecs")
            mode = _open_mode(node, path_method=path_method)
            if mode is None:
                text_io = True
            elif isinstance(mode, ast.Constant) and isinstance(mode.value, str):
                text_io = "b" not in mode.value
            else:
                # A mode computed at run time: the reader cannot tell, so the
                # call must say what it means.
                text_io = True
        elif name in ("read_text", "write_text"):
            text_io = True
        elif name in _SUBPROCESS_CALLS:
            text_io = any(
                k in keywords and not _is_constant_false(keywords[k])
                for k in ("text", "universal_newlines", "errors")
            )
        elif name in _TEMPFILES:
            mode = keywords.get("mode")
            text_io = (
                isinstance(mode, ast.Constant)
                and isinstance(mode.value, str)
                and "b" not in mode.value
            )
        elif name == "TextIOWrapper":
            text_io = True
        if text_io:
            found.append(f"{label}:{node.lineno}: {ast.unparse(node)[:120]}")
    return found


def _shipped_sources():
    for path in sorted(ROOT.rglob("*.py")):
        relative = path.relative_to(ROOT)
        if relative.parts[0] in _SKIPPED_DIRS:
            continue
        yield relative, path.read_text(encoding="utf-8")


def test_every_text_io_names_its_encoding():
    offenders = []
    for relative, source in _shipped_sources():
        offenders += unnamed_encodings(source, str(relative))
    assert not offenders, (
        "Text I/O without an encoding (name encoding=, e.g. \"utf-8\", or "
        "\"oem\" for a Windows console tool's output):\n" + "\n".join(offenders)
    )


def test_the_check_sees_each_kind():
    """Each form the check exists for is caught, and binary I/O is not."""
    caught = unnamed_encodings(
        "open(p)\n"
        "open(p, 'w')\n"
        "open(p, mode='a')\n"
        "open(p, m)\n"
        "os.fdopen(fd, 'w')\n"
        "path.open()\n"
        "path.open('r')\n"
        "path.read_text()\n"
        "path.write_text(s)\n"
        "subprocess.run(a, text=True)\n"
        "subprocess.Popen(a, universal_newlines=True)\n"
        "subprocess.check_output(a, errors='replace')\n"
        "tempfile.NamedTemporaryFile(mode='w')\n"
        "io.TextIOWrapper(raw)\n",
        "probe",
    )
    assert len(caught) == 14, caught
    clean = unnamed_encodings(
        "open(p, 'rb')\n"
        "open(p, encoding='utf-8')\n"
        "open(p, 'w', encoding='utf-8')\n"
        "path.open('rb')\n"
        "path.read_bytes()\n"
        "path.read_text(encoding='utf-8')\n"
        "subprocess.run(a, capture_output=True)\n"
        "subprocess.run(a, text=False)\n"
        "subprocess.run(a, capture_output=True, encoding='oem')\n"
        "tempfile.NamedTemporaryFile()\n"
        "webbrowser.open(url)\n"
        "bpy.ops.wm.open(filepath=p)\n"
        "Image.open(p)\n",
        "probe",
    )
    assert clean == [], clean
