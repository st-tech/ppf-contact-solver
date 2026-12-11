# File: addon_host_tests/_kept_text_keeps_template_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Every translated text keeps its catalog template, so it can be read in
# English over MCP.
#
# A message the add-on makes outside a tool call is made in the artist's
# language and is often kept: the connection's error line, a job's outcome, a
# probe's failure, a console line. Status, list and get tools read it back
# later, and an MCP reply is English. ``i18n.text`` answers that: its
# ``iface_`` and ``tip_`` return a ``Message``, the translated text that also
# keeps its template and values, and every tool reply is rendered from it in
# English (``mcp.decorators.mcp_handler``).
#
# Two ways lose the template, and this test refuses both:
#
#   * translating through Blender directly (``bpy.app.translations``'s
#     ``pgettext_*``), which answers plain text in the artist's language. Only
#     ``i18n/text.py`` may;
#   * composing a translated text into plain text: an f-string or ``%`` that
#     interpolates an ``iface_``/``tip_`` result, ``+`` or ``+=`` on one
#     (directly, or on a name the same function assigned one to), or
#     ``str.join`` over such results (directly, or over a list the same
#     function filled with them). ``iface_(...).format(...)``,
#     ``iface_(...) % values`` and ``i18n.text.join`` keep it.

from __future__ import annotations

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ADDON_ROOT = REPO_ROOT / "blender_addon"
_TRANSLATORS = {"iface_", "tip_"}
_OWNER = ADDON_ROOT / "i18n" / "text.py"


def _addon_files():
    for path in sorted(ADDON_ROOT.rglob("*.py")):
        rel = path.relative_to(ADDON_ROOT)
        if rel.parts[0] in ("debug", "tests"):
            continue
        yield path


def _translates(node) -> bool:
    return any(
        isinstance(c, ast.Call)
        and isinstance(c.func, ast.Name)
        and c.func.id in _TRANSLATORS
        for c in ast.walk(node)
    )


def _blender_translators(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "bpy.app.translations":
            yield node.lineno, "imports " + ", ".join(a.name for a in node.names)
        elif (
            isinstance(node, ast.Attribute)
            and node.attr.startswith("pgettext")
        ):
            yield node.lineno, "calls " + node.attr


def _lossy_compositions(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            for value in node.values:
                if isinstance(value, ast.FormattedValue) and _translates(value.value):
                    yield node.lineno, "an f-string interpolates a translated text"
                    break
        elif (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Mod)
            and _translates(node.right)
        ):
            yield node.lineno, "% interpolates a translated text"
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "join"
            and node.args
            and _translates(node.args[0])
        ):
            yield node.lineno, "str.join over translated texts"
        elif (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Add)
            and (_translates(node.left) or _translates(node.right))
        ):
            yield node.lineno, "+ on a translated text"
        elif (
            isinstance(node, ast.AugAssign)
            and isinstance(node.op, ast.Add)
            and _translates(node.value)
        ):
            yield node.lineno, "+= of a translated text"
    for func in ast.walk(tree):
        if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        held = set()
        for node in ast.walk(func):
            if isinstance(node, ast.Assign) and _translates(node.value):
                held.update(t.id for t in node.targets if isinstance(t, ast.Name))
        for node in ast.walk(func):
            if (
                isinstance(node, ast.BinOp)
                and isinstance(node.op, ast.Add)
                and not (_translates(node.left) or _translates(node.right))
                and any(isinstance(side, ast.Name) and side.id in held
                        for side in (node.left, node.right))
            ):
                yield node.lineno, "+ on a name holding a translated text"
            elif (
                isinstance(node, ast.AugAssign)
                and isinstance(node.op, ast.Add)
                and isinstance(node.target, ast.Name)
                and node.target.id in held
                and not _translates(node.value)
            ):
                yield node.lineno, "+= on a name holding a translated text"
    for func in ast.walk(tree):
        if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        filled = set()
        for node in ast.walk(func):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in ("append", "extend", "insert")
                and isinstance(node.func.value, ast.Name)
                and any(_translates(a) for a in node.args)
            ):
                filled.add(node.func.value.id)
            elif (
                isinstance(node, ast.Assign)
                and isinstance(node.value, (ast.List, ast.ListComp, ast.Tuple))
                and _translates(node.value)
            ):
                filled.update(t.id for t in node.targets if isinstance(t, ast.Name))
        for node in ast.walk(func):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "join"
                and node.args
            ):
                names = {n.id for n in ast.walk(node.args[0]) if isinstance(n, ast.Name)}
                if names & filled:
                    yield node.lineno, (
                        "str.join over %s, which holds translated texts"
                        % ", ".join(sorted(names & filled))
                    )


def test_only_i18n_text_translates_through_blender():
    hits = []
    for path in _addon_files():
        if path == _OWNER:
            continue
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        for line, what in _blender_translators(tree):
            hits.append(f"{path.relative_to(REPO_ROOT)}:{line}: {what}")
    assert not hits, (
        "translate through i18n.text's iface_/tip_, which keep the template "
        "an MCP reply is rendered from:\n" + "\n".join(hits)
    )


def test_no_translated_text_is_composed_into_plain_text():
    hits = []
    for path in _addon_files():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for line, what in _lossy_compositions(tree):
            hits.append(f"{path.relative_to(REPO_ROOT)}:{line}: {what}")
    assert not hits, (
        "compose translated texts with iface_(...).format(...) or "
        "i18n.text.join, which keep their English:\n" + "\n".join(hits)
    )


def test_the_checks_see_what_they_refuse():
    # The rules read a direct import, an f-string, a % and both joins.
    source = (
        "from bpy.app.translations import pgettext_iface as iface_\n"
        "a = f'{iface_(\"x\")}'\n"
        "b = '%s' % iface_('y')\n"
        "c = ', '.join([iface_('z')])\n"
        "def f():\n"
        "    parts = []\n"
        "    parts.append(iface_('w'))\n"
        "    return '; '.join(parts)\n"
        "d = iface_('x') + ': ' + str(e)\n"
        "def g(e):\n"
        "    text = iface_('{n} kept').format(n=3)\n"
        "    text += ' ' + str(e)\n"
        "    return text + '.'\n"
    )
    tree = ast.parse(source)
    assert [line for line, _ in _blender_translators(tree)] == [1]
    assert sorted(line for line, _ in _lossy_compositions(tree)) == [
        2, 3, 4, 8, 9, 9, 12, 13]
    kept = ast.parse(
        "a = join(': ', [iface_('x'), str(e)])\n"
        "b = iface_('{n} kept').format(n=3)\n"
        "c = iface_('%d kept') % 3\n"
        "d = join(', ', [iface_('z')])\n"
    )
    assert list(_lossy_compositions(kept)) == []


def _load_text(name):
    # i18n/text.py as a module of its own, as each generation of the add-on
    # loads it; it needs Blender only to translate, which a tool call skips.
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, _OWNER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_message_of_an_earlier_generation_keeps_its_english():
    # An add-on reload loads i18n.text again, and a message carried across it
    # (a job's outcome, in bpy.app.driver_namespace) is of the earlier
    # class. It was answered as the text it was made in.
    before = _load_text("ppf_old.i18n.text")
    after = _load_text("ppf_new.i18n.text")
    with before.english_mode():
        made = before.iface_("Pin '{name}' failed").format(name="X")
    # The characters as a Japanese panel would have made them.
    carried = before._rebuild(made._template, made._args, made._kwargs,
                              made._kind, made._literal, made._percent,
                              "ピン 'X' が失敗しました")
    assert after.english({"message": carried}) == {"message": "Pin 'X' failed"}
    assert after.english(ValueError(carried)) == "Pin 'X' failed"
    assert after.iface_(carried).english == "Pin 'X' failed"
    joined = after.join(": ", [carried, "detail"])
    assert joined.english == "Pin 'X' failed: detail"


def test_named_percent_fields_are_kept():
    text = _load_text("ppf_pct.i18n.text")
    with text.english_mode():
        made = text.iface_("%(count)d frame(s) of %(name)s") % {
            "count": 3, "name": "Cloth"}
        single = text.iface_("%d%%") % 5
    assert made == "3 frame(s) of Cloth" and made.english == "3 frame(s) of Cloth"
    assert single.english == "5%"
