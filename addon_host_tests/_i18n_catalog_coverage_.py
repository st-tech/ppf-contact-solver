# File: addon_host_tests/_i18n_catalog_coverage_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Every English string the add-on shows is a key of ``i18n/en.json``, and
# every locale catalog carries every key.
#
# Blender translates a string only when the registered catalog holds it
# verbatim, so a string missing from ``en.json`` stays English in every
# language with nothing to say so. The Blender-side test
# (``blender_addon/tests/test_i18n.py``) checks the catalogs against each
# other and a few enum lists; it cannot see a panel label or a tooltip that
# never reached the master. This test reads the add-on source instead, the
# same places Blender reads text from:
#
#   * the first argument of ``iface_`` / ``tip_`` / ``pgettext_*`` calls;
#   * ``text=`` on layout calls (``label``, ``operator``, ``prop``, ...),
#     which Blender translates on its own;
#   * ``name=`` and ``description=`` of ``bpy.props`` properties, except
#     hidden ones, and the name and description of static enum items,
#     whether written inline or given through a module-level list (in the
#     same module or imported from another), a function that returns one,
#     or a comprehension that passes one through unchanged;
#   * ``bl_label`` / ``bl_description`` and, for a registered operator with
#     no ``bl_description``, its docstring, which Blender uses as the
#     tooltip;
#   * ``title=`` / ``confirm_text=`` of a dialog and ``placeholder=`` of a
#     field;
#   * what the node editor builds from its catalog of node types, which no
#     literal above reaches: titles, menu categories, inputs, choices and
#     recipes. The catalog is loaded without Blender for these. An Action
#     node's inputs and the material and connection settings come from the
#     running add-on, and the rig scenario ``bl_nodes_i18n`` reads those.
#
# Otherwise only literal strings are read. A string built at run time cannot be a
# catalog key anyway, and the call that shows it is where it gets wrapped.
#
# An empty locale value is allowed and means "not translated yet" (see
# ``blender_addon/i18n/README.md``); a MISSING key is not, because a
# translator works from the locale file and cannot see it.

from __future__ import annotations

import ast
import importlib
import itertools
import json
import re
import sys
import types
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
ADDON_ROOT = REPO_ROOT / "blender_addon"
I18N_DIR = ADDON_ROOT / "i18n"

# Directories that hold no user-facing text: the rig and its driver, the
# Blender-side tests, the catalogs themselves, and the MCP server, whose
# strings go to a client program rather than to the artist.
_SKIP_DIRS = {"debug", "tests", "i18n", "mcp"}

_TRANSLATE_CALLS = {
    "iface_", "tip_", "pgettext", "pgettext_iface", "pgettext_tip",
    "pgettext_rpt", "rpt_",
}
_LAYOUT_CALLS = {
    "label", "operator", "prop", "prop_enum", "menu", "popover",
    "operator_menu_enum", "template_list",
}

# Literal text that reaches a layout but is not language: a shell command
# the artist copies, and a pure format template with no words in it.
_NOT_LANGUAGE = {
    "CARGO_TARGET_DIR=target/cpu cargo build --release --features cpu",
    "{label} ({unit})",
}

# Registered operators that no button, menu or search ever shows: their
# docstrings describe mechanism for a reader of the source.
_NEVER_SHOWN_OPERATORS = {
    "PPF_OT_FramePump",
}


def _literal(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _literal(node.left), _literal(node.right)
        if left is not None and right is not None:
            return left + right
    return None


def _call_name(call):
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return ""


def _is_hidden(call):
    for kw in call.keywords:
        if kw.arg == "options":
            text = ast.unparse(kw.value)
            if "HIDDEN" in text:
                return True
    return False


def _class_assign(cls, name):
    for stmt in cls.body:
        if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and stmt.targets[0].id == name):
            return stmt.value
    return None


def _module_path(path, node):
    """The source file an ``ImportFrom`` inside ``path`` reads, or None."""
    if node.level == 0:
        return None
    base = path.parent
    for _ in range(node.level - 1):
        base = base.parent
    target = base.joinpath(*node.module.split(".")) if node.module else base
    for candidate in (target.with_suffix(".py"), target / "__init__.py"):
        if candidate.is_file():
            return candidate
    return None


_TREES = {}


def _tree(path):
    if path not in _TREES:
        _TREES[path] = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return _TREES[path]


def _module_binding(path, name):
    """(path, node) of the module-level binding of ``name``: its assigned
    value, its function definition, or where it was imported from."""
    for stmt in _tree(path).body:
        if (isinstance(stmt, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == name for t in stmt.targets)):
            return path, stmt.value
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) \
                and stmt.target.id == name and stmt.value is not None:
            return path, stmt.value
        if isinstance(stmt, ast.FunctionDef) and stmt.name == name:
            return path, stmt
        if isinstance(stmt, ast.ImportFrom):
            for alias in stmt.names:
                if (alias.asname or alias.name) == name:
                    source = _module_path(path, stmt)
                    if source is not None:
                        return _module_binding(source, alias.name)
    return None


def _static_enum_items(path, node, depth=0):
    """[(path, item node)] for the items an ``items=`` value always gives,
    or [] when they are decided at run time (a callback taking arguments)."""
    if depth > 8:
        return []
    if isinstance(node, (ast.List, ast.Tuple)):
        return [(path, item) for item in node.elts]
    if isinstance(node, ast.Name):
        bound = _module_binding(path, node.id)
        if bound is None or isinstance(bound[1], ast.FunctionDef):
            return []
        return _static_enum_items(*bound, depth + 1)
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and not node.args and not node.keywords):
        bound = _module_binding(path, node.func.id)
        if bound is None or not isinstance(bound[1], ast.FunctionDef):
            return []
        fpath, func = bound
        if func.args.args or func.args.vararg or func.args.kwonlyargs:
            return []
        # A function whose body imports a name reads it like the module does.
        imported_here = {}
        for stmt in func.body:
            if isinstance(stmt, ast.ImportFrom):
                for alias in stmt.names:
                    imported_here[alias.asname or alias.name] = (stmt, alias.name)
        returns = [s for s in func.body if isinstance(s, ast.Return) and s.value]
        if len(returns) != 1:
            return []
        value = returns[0].value
        if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) \
                and value.func.id in imported_here and not value.args:
            stmt, original = imported_here[value.func.id]
            source = _module_path(fpath, stmt)
            if source is None:
                return []
            return _static_enum_items(
                source, ast.Call(func=ast.Name(id=original), args=[], keywords=[]),
                depth + 1)
        return _static_enum_items(fpath, value, depth + 1)
    if isinstance(node, ast.ListComp) and len(node.generators) == 1:
        gen = node.generators[0]
        # Only a comprehension that rebuilds each item unchanged.
        if (not gen.ifs and isinstance(gen.target, ast.Tuple)
                and isinstance(node.elt, ast.Tuple)
                and all(isinstance(e, ast.Name) for e in gen.target.elts)
                and [ast.unparse(e) for e in gen.target.elts]
                == [ast.unparse(e) for e in node.elt.elts]):
            return _static_enum_items(path, gen.iter, depth + 1)
    return []


def _shown_strings():
    """{string: "path:line"} for every literal the add-on shows."""
    found = {}

    def add(text, path, node):
        if text is None or not text.strip() or text in _NOT_LANGUAGE:
            return
        found.setdefault(
            text, f"{path.relative_to(REPO_ROOT)}:{getattr(node, 'lineno', 0)}")

    for path in sorted(ADDON_ROOT.rglob("*.py")):
        rel = path.relative_to(ADDON_ROOT)
        if rel.parts[0] in _SKIP_DIRS:
            continue
        for node in ast.walk(_tree(path)):
            if isinstance(node, ast.Call):
                name = _call_name(node)
                if name in _TRANSLATE_CALLS and node.args:
                    add(_literal(node.args[0]), path, node)
                for kw in node.keywords:
                    if kw.arg in ("title", "confirm_text", "placeholder"):
                        add(_literal(kw.value), path, node)
                if name in _LAYOUT_CALLS:
                    for kw in node.keywords:
                        if kw.arg == "text":
                            add(_literal(kw.value), path, node)
                if name.endswith("Property") and not _is_hidden(node):
                    for kw in node.keywords:
                        if kw.arg in ("name", "description"):
                            add(_literal(kw.value), path, node)
                        if kw.arg == "items" and name == "EnumProperty":
                            for where, item in _static_enum_items(path, kw.value):
                                if isinstance(item, ast.Tuple) and len(item.elts) >= 3:
                                    add(_literal(item.elts[1]), where, item)
                                    add(_literal(item.elts[2]), where, item)
            elif isinstance(node, ast.ClassDef):
                for attr in ("bl_label", "bl_description"):
                    value = _class_assign(node, attr)
                    if value is not None:
                        add(_literal(value), path, value)
                registered = _class_assign(node, "bl_idname") is not None
                is_operator = any(
                    ast.unparse(b).split(".")[-1].endswith("Operator")
                    or ast.unparse(b).startswith("_")
                    or ast.unparse(b).endswith("Base")
                    for b in node.bases
                )
                if (registered and is_operator
                        and node.name not in _NEVER_SHOWN_OPERATORS
                        and _class_assign(node, "bl_description") is None):
                    doc = ast.get_docstring(node, clean=True)
                    if doc:
                        # Blender shows the docstring with its line breaks
                        # joined, which is the key it looks up.
                        add(" ".join(doc.split()), path, node)
    return found


class _NoFacts:
    """What the node catalog asks of the running add-on, answering nothing."""

    def tool(self, name):
        return {"inputSchema": {"properties": {}}}

    def material(self, object_type):
        return {}

    def connection(self):
        return {}

    def scene_animatable(self):
        return frozenset()

    def scene_defaults(self):
        return {}

    def subgraph(self, name):
        return {"inputs": [], "outputs": []}


def _definitions(path, *names):
    """The module-level *names* of *path*, run alone: the module needs Blender."""
    held = {}
    body = [stmt for stmt in _tree(path).body
            if (isinstance(stmt, ast.FunctionDef) and stmt.name in names)
            or (isinstance(stmt, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id in names for t in stmt.targets))]
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), held)
    return held


def _node_words():
    """{string: where} of what the node editor builds from its catalog."""
    package = types.ModuleType("_ppf_nodes_words")
    package.__path__ = [str(ADDON_ROOT / "nodes")]
    sys.modules[package.__name__] = package
    catalog_mod = importlib.import_module(package.__name__ + ".catalog")
    recipes = importlib.import_module(package.__name__ + ".recipes")
    tree = _definitions(ADDON_ROOT / "nodes" / "tree.py", "_WORDS", "_choice_label", "_prop_label")
    editor = _definitions(ADDON_ROOT / "nodes" / "editor.py", "_CATEGORY_ORDER", "_REASONS")
    found = {}

    def add(text, where):
        if text and any(c.isalpha() for c in text):
            found.setdefault(text, where)

    for text in (*editor["_CATEGORY_ORDER"], *editor["_REASONS"].values()):
        add(text, "nodes/editor.py")
    for category, tools in catalog_mod.ACTION_MENU:
        add(category, "ACTION_MENU")
        for tool in tools:
            add(tool.replace("_", " ").title(), "ACTION_MENU " + tool)
    for recipe in recipes.ALL_RECIPES:
        add(recipe.label, "recipe " + recipe.id)
        add(recipe.description, "recipe " + recipe.id)
    catalog = catalog_mod.build(_NoFacts())
    for type_id, node_type in catalog.types.items():
        for text in (node_type.label, node_type.category, node_type.description):
            add(text, "node " + type_id)
        for prop in node_type.props:
            add(tree["_prop_label"](prop.name), "node " + type_id)
            add(prop.description, "node " + type_id)
            for choice in prop.choices:
                add(tree["_prop_label"](choice), "node " + type_id)
        keys = [p.name for p in node_type.props if p.choices]
        for values in itertools.product(*(p.choices for p in node_type.props if p.choices)):
            props = dict(zip(keys, values))
            for side in (catalog.inputs, catalog.outputs):
                for spec in side(type_id, props).values():
                    where = f"node {type_id}.{spec.name}"
                    for text in (spec.title, spec.section, spec.description, *spec.labels):
                        add(text, where)
                    named = dict(spec.choice_names)
                    for choice in spec.choices:
                        add(named.get(choice) or tree["_choice_label"](choice), where)
    return found


def _messages(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    return {k: v for k, v in data.items() if k != "_meta" and isinstance(v, str)}


def test_every_shown_string_is_a_catalog_key():
    master = _messages(I18N_DIR / "en.json")
    missing = {s: where for s, where in _shown_strings().items() if s not in master}
    assert not missing, (
        f"{len(missing)} string(s) the add-on shows are not keys of "
        "i18n/en.json, so no language can translate them. Add each to en.json "
        "and to every locale catalog:\n"
        + "\n".join(f"  {where}: {s!r}" for s, where in sorted(
            missing.items(), key=lambda kv: kv[1]))
    )


def test_every_word_the_node_editor_builds_is_a_catalog_key():
    master = _messages(I18N_DIR / "en.json")
    words = _node_words()
    assert len(words) > 300, f"only {len(words)} words were read from the node catalog"
    missing = {s: where for s, where in words.items() if s not in master}
    assert not missing, (
        f"{len(missing)} string(s) the node editor shows are not keys of "
        "i18n/en.json. Add each to en.json and translate it in every locale "
        "catalog:\n" + "\n".join(f"  {where}: {s!r}" for s, where in sorted(
            missing.items(), key=lambda kv: kv[1])[:80]))


def test_every_word_the_node_editor_builds_is_translated():
    """A locale may leave a bare word to Blender, but not one of the node
    editor's: Blender has no translation for most of them."""
    same = {"A", "B", "U", "V", "X", "Y", "Z", "UV", "3D", "2D", "PC1", "PC2", "PC3"}
    words = set(_node_words()) - same
    for path in sorted(I18N_DIR.glob("*.json")):
        if path.name == "en.json":
            continue
        messages = _messages(path)
        left = sorted(s for s in words if not messages.get(s))
        assert not left, f"{path.name} leaves {len(left)} word(s) of the node editor in English: {left[:20]!r}"


def test_every_locale_carries_every_key():
    master = set(_messages(I18N_DIR / "en.json"))
    for path in sorted(I18N_DIR.glob("*.json")):
        if path.name == "en.json":
            continue
        keys = set(_messages(path))
        absent = sorted(master - keys)
        assert not absent, (
            f"{path.name} lacks {len(absent)} key(s) of en.json, so a "
            f"translator working from it cannot see them: {absent[:10]!r}"
        )


# A sentence built at run time is not in any catalog: Blender looks the whole
# text up, and ``f"Frame {n}"`` is a different text for every n. The template
# is what the catalog holds, so the text is written as
# ``iface_("Frame {frame}").format(frame=n)``.

_BUILT_TEXT_CALLS = {"label", "operator", "prop", "menu", "separator"}


def _words_outside_translators(node):
    """The English words a built text spells itself, not through ``iface_``."""
    pieces = []

    def walk(n):
        if isinstance(n, ast.Call):
            if _call_name(n) in _TRANSLATE_CALLS:
                return
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            pieces.append(n.value)
        if isinstance(n, ast.Subscript):
            # report["iterations"] is a key, not text.
            walk(n.value)
            return
        for child in ast.iter_child_nodes(n):
            walk(child)

    walk(node)
    text = " ".join(pieces)
    return text if re.search(r"[A-Za-z]{3,}", text) else None


def _built_texts():
    found = []
    for path in sorted(ADDON_ROOT.rglob("*.py")):
        rel = path.relative_to(ADDON_ROOT)
        if rel.parts[0] in _SKIP_DIRS:
            continue
        tree = _tree(path)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = _call_name(node)
            shown = []
            if name == "report" and len(node.args) >= 2:
                shown.append(node.args[1])
            if name in _BUILT_TEXT_CALLS:
                shown += [kw.value for kw in node.keywords if kw.arg == "text"]
            for arg in shown:
                built = isinstance(arg, (ast.JoinedStr, ast.BinOp)) or (
                    isinstance(arg, ast.Call)
                    and isinstance(arg.func, ast.Attribute)
                    and arg.func.attr == "format"
                    and isinstance(arg.func.value, ast.Constant)
                )
                words = _words_outside_translators(arg) if built else None
                if words:
                    found.append(f"{rel}:{node.lineno}: {words[:60]!r}")
    return found


def test_a_text_built_at_run_time_goes_through_a_catalog_template():
    built = _built_texts()
    assert not built, (
        "These texts are assembled from words at run time, so no catalog can "
        "hold them. Write the sentence as a template, "
        'iface_("... {name} ...").format(name=...), and add it to every catalog:\n'
        + "\n".join("  " + b for b in built)
    )


def test_no_sentence_is_left_untranslated_and_placeholders_agree():
    """A locale value is either filled in or empty for a bare word Blender
    translates itself; a sentence has no such fallback, and a translation
    whose placeholders differ from its key is ignored at run time."""
    import re

    placeholder = re.compile(r"\{[^{}]*\}")
    master = _messages(I18N_DIR / "en.json")
    for path in sorted(I18N_DIR.glob("*.json")):
        if path.name == "en.json":
            continue
        messages = _messages(path)
        bare = [k for k in master if messages.get(k) == "" and len(k.split()) > 2]
        assert not bare, f"{path.name} leaves sentences untranslated: {bare[:5]!r}"
        wrong = [k for k, v in messages.items()
                 if v and sorted(placeholder.findall(k)) != sorted(placeholder.findall(v))]
        assert not wrong, f"{path.name}: placeholders differ from the key in {wrong[:5]!r}"
