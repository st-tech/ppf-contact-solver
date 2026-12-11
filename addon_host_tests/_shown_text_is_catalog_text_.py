# File: addon_host_tests/_shown_text_is_catalog_text_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# English that reaches the panel without passing a catalog.
#
# ``_i18n_catalog_coverage_`` reads the literals handed straight to a
# translator, a layout's ``text=`` and a property's name; it cannot see a
# sentence written somewhere else and carried to the panel in a variable: a
# refusal a core helper returns, a summary kept on a property, a reason held in
# a report object, an exception's text. Such a sentence is shown as written,
# so the panel reads English in every language.
#
# This test follows what the panel shows back to where it was written. Its
# sinks are an operator's ``report(levels, text)`` and a layout call's
# ``text=``. From a sink it follows, within the add-on (``mcp/``, ``debug/``,
# ``tests/`` and ``i18n/`` excluded, as in the catalog test):
#
#   * a local name to every value the function assigns it;
#   * a parameter to the argument every caller in the add-on passes;
#   * a call of an add-on function to every value it returns;
#   * an attribute to every value assigned to an attribute of that name, when
#     only one module assigns one (a name several modules assign is too
#     ambiguous to follow);
#   * ``iface_(...).format(...)`` and ``%`` into the values filled in, since a
#     translated template holding an English value still shows English.
#
# Where that ends at a literal that is not a catalog key, or at an f-string
# spelling words of its own, the text is English on the panel. Names, numbers,
# paths, identifiers and product names are not language and pass. Where it
# ends at something it cannot follow (an exception's text, a loop variable, a
# value unpacked from a tuple) nothing is claimed; ``unfollowed_sites()``
# lists those for a reader.
#

from __future__ import annotations

import ast
import collections
import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ADDON_ROOT = REPO_ROOT / "blender_addon"
_SKIP_DIRS = {"debug", "tests", "i18n", "mcp"}
_TRANSLATORS = {"iface_", "tip_"}
_LAYOUT_CALLS = {
    "label", "operator", "prop", "prop_enum", "menu", "popover", "operator_menu_enum",
}
# Calls whose result is a number or a name, never a sentence.
_DATA_CALLS = {"float", "int", "len", "round", "abs", "repr", "format_size"}
# Attributes that hold a name or a path, never a sentence.
_DATA_ATTRS = {"name", "name_full", "filepath", "traffic"}
_WORD = re.compile(r"[A-Za-z]{3,}")


def _is_language(text: str) -> bool:
    """Whether a literal is a phrase a reader would want translated.

    Not language: no letters, no lowercase letter (an enum identifier such as
    ``BAKE``), one token naming a program, package or placeholder
    (``Paramiko``, ``ppf-cts-server``, ``cbor2``, ``<unknown>``), a shell
    command, or a URL.
    """
    if not _WORD.search(text) or not re.search(r"[a-z]", text):
        return False
    if "://" in text or "=" in text.split(" ", 1)[0]:
        return False
    token = text.strip()
    if " " not in token and not re.fullmatch(r"[a-z]+", token):
        return False
    return True


class _Scan:
    def __init__(self, root: Path, catalog: set[str]):
        self.root = root
        self.catalog = catalog
        self.trees = {}
        for path in sorted(root.rglob("*.py")):
            if path.relative_to(root).parts[0] in _SKIP_DIRS:
                continue
            self.trees[path] = ast.parse(path.read_text(encoding="utf-8"))
        self.parents = {}
        self.funcs = collections.defaultdict(list)
        self.calls = collections.defaultdict(list)
        self.attrs = collections.defaultdict(list)
        self.handed = collections.defaultdict(list)
        self.made = collections.defaultdict(list)
        self.walks = {}
        for path, tree in self.trees.items():
            for node in ast.walk(tree):
                for child in ast.iter_child_nodes(node):
                    self.parents[child] = node
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    self.funcs[node.name].append((path, node))
                elif isinstance(node, ast.Call):
                    self.calls[_call_name(node)].append((path, node))
                    # A function handed on with its arguments after it,
                    # ``run(callback, a, b)``: callback is called with a, b.
                    for at, arg in enumerate(node.args):
                        if isinstance(arg, ast.Name):
                            self.handed[arg.id].append((path, node.args[at + 1:]))
                        elif isinstance(arg, ast.Attribute):
                            self.handed[arg.attr].append((path, node.args[at + 1:]))
                elif isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Attribute):
                            self.attrs[target.attr].append((path, node.value))
        # A record class's field, filled by keyword where it is made:
        # Example(..., error=...).
        fields = collections.defaultdict(set)
        for path, tree in self.trees.items():
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef):
                    for stmt in node.body:
                        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                            fields[node.name].add(stmt.target.id)
        for name, names in fields.items():
            for where, call in self.calls.get(name, []):
                for kw in call.keywords:
                    if kw.arg in names:
                        self.made[kw.arg].append((where, kw.value))
        self.memo = {}
        self.active = set()

    def where(self, path, node):
        return f"{path.relative_to(self.root).as_posix()}:{node.lineno}"

    def _walk(self, func):
        if func not in self.walks:
            self.walks[func] = list(ast.walk(func))
        return self.walks[func]

    def _enclosing(self, node):
        while node in self.parents:
            node = self.parents[node]
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                return node
        return None

    def verdicts(self, node, path):
        """Set of ("english", text, where) and ("unfollowed", why) found."""
        key = id(node)
        if key in self.memo:
            return self.memo[key]
        if key in self.active:
            return set()
        self.active.add(key)
        try:
            found = self._verdicts(node, path)
        finally:
            self.active.discard(key)
        self.memo[key] = found
        return found

    def _all(self, nodes, path):
        found = set()
        for node in nodes:
            found |= self.verdicts(node, path)
        return found

    def _verdicts(self, e, path):
        if isinstance(e, ast.Constant):
            if (isinstance(e.value, str) and e.value not in self.catalog
                    and _is_language(e.value)):
                return {("english", e.value, self.where(path, e))}
            return set()
        if isinstance(e, ast.JoinedStr):
            spelled = " ".join(v.value for v in e.values if isinstance(v, ast.Constant))
            if _is_language(spelled):
                return {("english", ast.unparse(e), self.where(path, e))}
            return self._all(
                [v.value for v in e.values if isinstance(v, ast.FormattedValue)], path)
        if isinstance(e, ast.IfExp):
            return self._all([e.body, e.orelse], path)
        if isinstance(e, ast.BoolOp):
            return self._all(e.values, path)
        if isinstance(e, ast.BinOp) and isinstance(e.op, ast.Mod):
            right = e.right.elts if isinstance(e.right, ast.Tuple) else [e.right]
            return self._all([e.left, *right], path)
        if isinstance(e, ast.Call):
            return self._call(e, path)
        if isinstance(e, ast.Name):
            return self._name(e, path)
        if isinstance(e, ast.Attribute):
            if e.attr in _DATA_ATTRS or e.attr.endswith(("_name", "_path")):
                return set()
            assigned = self.attrs.get(e.attr, [])
            here = [(p, v) for p, v in assigned if p == path]
            if here:
                assigned = here
            for held in (assigned, self.made.get(e.attr, [])):
                if held and len({p for p, _ in held}) == 1:
                    found = set()
                    for where, value in held:
                        found |= self.verdicts(value, where)
                    return found
            return {("unfollowed", "attribute " + ast.unparse(e))}
        if (isinstance(e, ast.Subscript) and isinstance(e.slice, ast.Constant)
                and isinstance(e.slice.value, str)):
            # rec["error"]: what this module stores under that key.
            stored = self._stored_under(e, path)
            if stored:
                return self._all(stored, path)
        return {("unfollowed", type(e).__name__ + " " + ast.unparse(e)[:60])}

    def _stored_under(self, sub, path):
        """What this module stores under ``base[key]``, read as ``sub``: an
        assignment to the same base and key, or that key of a dict literal
        bound to the same base name. A key read off another base is another
        record, however alike the key."""
        key = sub.slice.value
        base = ast.unparse(sub.value)
        values = []
        for node in ast.walk(self.trees[path]):
            if not isinstance(node, ast.Assign):
                continue
            for target in node.targets:
                if (isinstance(target, ast.Subscript)
                        and isinstance(target.slice, ast.Constant)
                        and target.slice.value == key
                        and ast.unparse(target.value) == base):
                    values.append(node.value)
                elif (isinstance(target, ast.Name) and target.id == base
                      and isinstance(node.value, ast.Dict)):
                    values += [v for k, v in zip(node.value.keys, node.value.values)
                               if isinstance(k, ast.Constant) and k.value == key]
        return values

    def _call(self, e, path):
        name = _call_name(e)
        if name in _TRANSLATORS or (name == "join" and isinstance(e.func, ast.Name)):
            # A translated template, or i18n.text.join of parts: the parts
            # themselves are followed where they were made.
            return self._all(e.args[1:] if name == "join" else [], path)
        if name in _DATA_CALLS:
            return set()
        if name == "format" and isinstance(e.func, ast.Attribute):
            return self._all(
                [e.func.value, *e.args, *(kw.value for kw in e.keywords)], path)
        if name == "shown" and e.args:
            return self.verdicts(e.args[0], path)
        if name == "str" and e.args:
            inner = e.args[0]
            if isinstance(inner, (ast.Name, ast.Attribute)):
                return self.verdicts(inner, path) or set()
            return set()
        # A function of the add-on, or a method of the caller's own module
        # called on self.
        targets = []
        if isinstance(e.func, ast.Name):
            targets = self.funcs.get(e.func.id, [])
        elif (isinstance(e.func, ast.Attribute) and isinstance(e.func.value, ast.Name)
              and e.func.value.id == "self"):
            targets = [(p, f) for p, f in self.funcs.get(e.func.attr, []) if p == path]
        elif isinstance(e.func, ast.Attribute) and isinstance(e.func.value, ast.Name):
            # module.function(): followed when one module defines the name.
            defined = self.funcs.get(e.func.attr, [])
            if len({p for p, _ in defined}) == 1:
                targets = defined
        if targets:
            found = set()
            for where, func in targets:
                returns = [
                    r.value for r in self._walk(func)
                    if isinstance(r, ast.Return) and r.value is not None
                    and self._enclosing(r) is func
                ]
                found |= self._all(returns, where)
            return found
        return {("unfollowed", "call " + ast.unparse(e)[:60])}

    def _module_global(self, name, path):
        """Every value the module *path* binds to its global *name*: at
        module level, and in a function that declares it ``global``."""
        values = []
        tree = self.trees[path]
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == name for t in node.targets):
                func = self._enclosing(node)
                if func is None or any(
                        isinstance(g, ast.Global) and name in g.names
                        for g in self._walk(func)):
                    values.append(node.value)
        return values

    def _name(self, e, path):
        func = self._enclosing(e)
        if func is None or any(
                isinstance(g, ast.Global) and e.id in g.names for g in self._walk(func)):
            values = self._module_global(e.id, path)
            if not values:
                return {("unfollowed", "module name " + e.id)}
            return self._all(values, path)
        values = []
        for node in self._walk(func):
            if isinstance(node, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == e.id for t in node.targets):
                values.append(node.value)
            elif (isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
                  and node.target.id == e.id and node.value is not None):
                values.append(node.value)
            elif (isinstance(node, (ast.For, ast.comprehension))
                  and isinstance(node.target, ast.Name) and node.target.id == e.id):
                return {("unfollowed", "loop variable " + e.id)}
            elif isinstance(node, ast.ExceptHandler) and node.name == e.id:
                return {("unfollowed", "exception " + e.id)}
        found = self._all(values, path)
        params = [a.arg for a in func.args.args + func.args.kwonlyargs]
        if e.id in params:
            index = params.index(e.id)
            method = bool(params) and params[0] in ("self", "cls")
            callers = 0
            for where, call in self.calls.get(func.name, []):
                arg = next((kw.value for kw in call.keywords if kw.arg == e.id), None)
                position = index - (1 if method and isinstance(call.func, ast.Attribute) else 0)
                if (arg is None and 0 <= position < len(call.args)
                        and not any(isinstance(a, ast.Starred) for a in call.args[:position + 1])):
                    arg = call.args[position]
                if arg is not None:
                    callers += 1
                    found |= self.verdicts(arg, where)
            for where, rest in self.handed.get(func.name, []):
                position = index - (1 if method else 0)
                if rest and 0 <= position < len(rest) and not any(
                        isinstance(a, ast.Starred) for a in rest[:position + 1]):
                    callers += 1
                    found |= self.verdicts(rest[position], where)
            if not callers:
                found.add(("unfollowed", f"parameter {e.id} of {func.name}"))
        elif not values:
            # Read, never bound here: the module's global of that name.
            held = self._module_global(e.id, path)
            if held:
                found |= self._all(held, path)
            else:
                found.add(("unfollowed", "unbound " + e.id))
        return found

    def sinks(self):
        """(where, what) for every report text and layout text."""
        for path, tree in self.trees.items():
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                name = _call_name(node)
                if name == "report" and len(node.args) >= 2:
                    yield path, node, node.args[1]
                if name in _LAYOUT_CALLS:
                    for kw in node.keywords:
                        if kw.arg == "text":
                            yield path, node, kw.value


def _call_name(call) -> str:
    func = call.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _catalog() -> set[str]:
    data = json.loads((ADDON_ROOT / "i18n" / "en.json").read_text(encoding="utf-8"))
    return {k for k in data if k != "_meta"}


def english_on_the_panel(root: Path = ADDON_ROOT, catalog=None):
    """{(module, text): sorted sinks} for English that reaches the panel."""
    scan = _Scan(root, _catalog() if catalog is None else catalog)
    found = collections.defaultdict(set)
    for path, node, shown in scan.sinks():
        for verdict in scan.verdicts(shown, path):
            if verdict[0] == "english":
                module = verdict[2].rsplit(":", 1)[0]
                found[(module, verdict[1])].add(scan.where(path, node))
    return {key: sorted(sinks) for key, sinks in found.items()}


def unfollowed_sites(root: Path = ADDON_ROOT):
    """[(sink, why)] where the trace stopped without an answer."""
    scan = _Scan(root, _catalog())
    out = []
    for path, node, shown in scan.sinks():
        for verdict in scan.verdicts(shown, path):
            if verdict[0] == "unfollowed":
                out.append((scan.where(path, node), verdict[1]))
    return sorted(set(out))


# (module, text as written): English found on the panel by this test, left
# for the owner to decide the scope of. The text is the source spelling of
# the literal or f-string.
def _found():
    # The literal's source spelling, so a list entry is what a reader greps.
    out = {}
    for (module, text), sinks in english_on_the_panel().items():
        spelled = text if text.startswith(("f'", 'f"')) else repr(text)
        out[(module, spelled)] = sinks
    return out


def _render(found):
    return "\n".join(
        f"  {module}: {text}\n      shown at {', '.join(sinks[:4])}"
        for (module, text), sinks in sorted(found.items())
    )


def test_every_shown_text_is_catalog_text():
    found = _found()
    assert not found, (
        f"{len(found)} English text(s) reach the panel untranslated:\n" + _render(found)
    )


def test_the_trace_sees_what_it_refuses(tmp_path):
    root = tmp_path / "addon"
    (root / "core").mkdir(parents=True)
    (root / "ui").mkdir()
    (root / "core" / "why.py").write_text(
        "def refusal(label):\n"
        "    if not label:\n"
        "        return f'{label} is blank and cannot be used'\n"
        "    return ''\n"
        "class Rep:\n"
        "    pass\n"
        "def run(rep):\n"
        "    rep.outcome_text = 'iteration budget spent'\n",
        encoding="utf-8",
    )
    (root / "ui" / "ops.py").write_text(
        "from ..i18n.text import iface_\n"
        "from ..core.why import refusal\n"
        "class Op:\n"
        "    def execute(self, context):\n"
        "        why = refusal(self.name)\n"
        "        self.report({'ERROR'}, why)\n"
        "        self.report({'INFO'}, iface_('Done: {m}').format(m=context.rep.outcome_text))\n"
        "        self.report({'INFO'}, iface_('Kept'))\n"
        "        self.report({'INFO'}, 'Known key')\n"
        "        self.report({'INFO'}, 'BAKE')\n"
        "        self.report({'INFO'}, f'{context.object.name}: {3}')\n"
        "        self.layout.label(text=self.show('nothing to show here'))\n"
        "    def show(self, text):\n"
        "        return text\n",
        encoding="utf-8",
    )
    found = english_on_the_panel(root, catalog={"Kept", "Known key", "Done: {m}"})
    assert {(m, t) for m, t in found} == {
        ("core/why.py", "f'{label} is blank and cannot be used'"),
        ("core/why.py", "iteration budget spent"),
        ("ui/ops.py", "nothing to show here"),
    }, found
