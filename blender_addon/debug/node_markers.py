#!/usr/bin/env python3
# File: blender_addon/debug/node_markers.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""Keep the panels, the MCP tools and the node editor in step.

Every setting and button of the panels says in the code where the node editor
has it, in a comment above it::

    # [node] material.bend                    an input, or a choice, of a node
    # [node] wall.position, sphere.position   more than one node has it
    # [node] group                            the node as a whole does it
    # [node] action.run_simulation            an Action node runs this tool
    # [node] none: which box is folded open   only the interface has it

``none`` is for what is only interface: which box is open, a selection, a form
field, a record the add-on keeps. A button that does something is an input of a
node or an ``action.<tool>``.

It goes above a ``# [feature]`` marker when there is one. The node editor says
the reverse in ``nodes/catalog.py``, above a node or an input no panel has::

    # [panel] none: <input or choice>, <another>: <why>
    # [panel] none: <why>                     for the whole node

Every MCP tool is usable from the node editor too: a setup node reads its
arguments, or ``catalog.ACTION_MENU`` offers it in the Add menu as an Action
node. A tool that is neither carries the same ``[node]`` marker above its
handler, naming the node that does the job. There ``none:`` is only for a tool
that changes nothing (``undo_steps.READS``) or is the node editor's own.

    python3 blender_addon/debug/node_markers.py check   # list every gap
    python3 blender_addon/debug/node_markers.py fill    # write what can be derived

``check`` needs no Blender and is what addon_host_tests/_node_markers_.py runs.
It fails on

- a panel setting or button with no marker, or a marker above neither;
- a marker that names a node, input or tool that does not exist;
- a marker that disagrees with the code: when the MCP tool that writes the
  setting feeds a node's input, the marker has to name that input;
- an input or choice of a setup node that no panel marker names and that
  ``[panel] none`` does not explain, or explains although one does;
- an MCP tool that no setup node, menu entry or marker covers;
- an ``action.<tool>`` the Add menu does not offer;
- ``none`` on a button an MCP tool presses or a setting one writes.

A new setting usually needs nothing in ``nodes/``: an argument added to the MCP
tool of a node is an input of that node by itself. ``fill`` then writes its
marker. What ``fill`` cannot derive it lists, and that is a decision to make.
"""

from __future__ import annotations

import ast
import importlib.util
import itertools
import re
import sys
import types
from dataclasses import dataclass
from functools import cache
from pathlib import Path

ADDON = Path(__file__).resolve().parents[1]
ROOT = ADDON.parent
CATALOG = ADDON / "nodes" / "catalog.py"

# The node editor's own code is not a panel to be mirrored.
SKIP_DIRS = {"debug", "tests", "wheels", "nodes", "__pycache__"}

# Nodes that compute, choose or arrange. No panel setting is one of these.
GRAPH_CATEGORIES = frozenset({"Output", "Objects", "Value", "Input", "Maps", "Math", "Graph", "Actions", "Force"})
# Inputs every graph has for wiring: which objects a setting goes to, and a
# material another is based on.
WIRING = frozenset({"where", "base"})
NODE_MARK = re.compile(r"^\s*#\s*\[node\]\s+(.+?)\s*$")
FEATURE_MARK = re.compile(r"^\s*#\s*\[feature\]\s")
PANEL_MARK = re.compile(r"^\s*#\s*\[panel\]\s+none:\s*(.+?)\s*$")


@dataclass(frozen=True)
class Control:
    """A setting or a button of the panels, or the handler of an MCP tool."""

    id: str      # prop:ObjectGroup.bend, op:solver.run, tool:run_simulation
    path: Path
    line: int    # 1-based, of the first decorator or of the statement
    indent: str
    named: bool = True   # it has a name in the interface

    @property
    def where(self) -> str:
        return f"{self.path.relative_to(ROOT)}:{self.line}"


@cache
def _parsed(text: str) -> tuple:
    """A file's tree, and every node of it."""
    tree = ast.parse(text)
    return tree, tuple(ast.walk(tree))


@cache
def _tree(path: Path) -> ast.Module:
    return _parsed(path.read_text(encoding="utf-8"))[0]


@cache
def _walk(path: Path) -> tuple:
    return _parsed(path.read_text(encoding="utf-8"))[1]


@cache
def _files() -> tuple:
    return tuple(p for p in sorted(ADDON.rglob("*.py")) if not SKIP_DIRS & set(p.relative_to(ADDON).parts))


def _literal(path: Path, name: str):
    """The value of a module-level constant, read without running the module."""
    for node in _tree(path).body:
        target = node.target if isinstance(node, ast.AnnAssign) else (
            node.targets[0] if isinstance(node, ast.Assign) else None)
        if getattr(target, "id", "") == name:
            value = node.value
            if isinstance(value, ast.Call) and getattr(value.func, "id", "") == "frozenset":
                value = value.args[0]
            return ast.literal_eval(value)
    raise LookupError(f"{path.relative_to(ROOT)} has no {name}")


# ---------------------------------------------------------------------------
# The panels
# ---------------------------------------------------------------------------


def _keyword(call: ast.Call, name: str):
    return next((k.value for k in call.keywords if k.arg == name), None)


@cache
def controls() -> tuple:
    """Every registered setting, operator and MCP tool. A setting with no name in the
    interface is mostly a record of the add-on's own, so it may carry a marker,
    and has to only when the code implies one."""
    classes = [(p, n) for p in _files() for n in _walk(p) if isinstance(n, ast.ClassDef)]
    bases = {n.name: {ast.unparse(b).rsplit(".", 1)[-1] for b in n.bases} for _, n in classes}

    def is_a(name: str, kind: str) -> bool:
        return kind in bases.get(name, ()) or any(is_a(b, kind) for b in bases.get(name, ()) if b != name)

    found = []

    def add(id, path, node, named=True):
        first = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
        found.append(Control(id, path, first, " " * node.col_offset, named))

    for path, node in classes:
        if is_a(node.name, "Operator"):
            for member in node.body:
                if isinstance(member, ast.Assign) and getattr(member.targets[0], "id", "") == "bl_idname" \
                        and isinstance(member.value, ast.Constant):
                    add(f"op:{member.value.value}", path, node)
        elif is_a(node.name, "PropertyGroup"):
            for member in node.body:
                if isinstance(member, ast.AnnAssign) and isinstance(member.annotation, ast.Call):
                    add(f"prop:{node.name}.{member.target.id}", path, member,
                        _keyword(member.annotation, "name") is not None)
    # A family of settings made in a loop: ``Class.__annotations__[key] = ...Property(``.
    for path in _files():
        for node in _walk(path):
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Subscript) \
                    and ast.unparse(node.targets[0].value).endswith(".__annotations__"):
                add(f"prop:{ast.unparse(node.targets[0].value).split('.')[0]}[{ast.unparse(node.targets[0].slice)}]",
                    path, node)
    for path, node in _handlers():
        add(f"tool:{node.name}", path, node, named=False)  # check() says when one needs a marker
    return tuple(found)


def _block_above(lines: list, line: int) -> list:
    """The marker comments directly above a 1-based line, as (number, text)."""
    out, at = [], line - 1
    while at >= 1 and (NODE_MARK.match(lines[at - 1]) or FEATURE_MARK.match(lines[at - 1])):
        out.append((at, lines[at - 1]))
        at -= 1
    return out


def markers() -> tuple:
    """``({control id: marker text}, problems)``."""
    said, problems = {}, []
    for path in _files():
        lines = path.read_text(encoding="utf-8").split("\n")
        everywhere = {i for i, text in enumerate(lines, 1) if NODE_MARK.match(text)}
        for control in (c for c in controls() if c.path == path):
            mine = [(n, NODE_MARK.match(t).group(1)) for n, t in _block_above(lines, control.line) if NODE_MARK.match(t)]
            everywhere -= {n for n, _ in mine}
            if len(mine) > 1:
                problems.append(f"two [node] markers: {control.id} ({control.where})")
            if mine:
                said[control.id] = mine[0][1]
        problems += [f"[node] marker above no setting, operator or tool: {path.relative_to(ROOT)}:{n}"
                     for n in sorted(everywhere)]
    return said, problems


# ---------------------------------------------------------------------------
# The node editor
# ---------------------------------------------------------------------------


@cache
def _handlers() -> tuple:
    """``(path, function)`` of each MCP tool."""
    out = []
    for path in _files():
        if path.relative_to(ADDON).parts[0] != "mcp":
            continue
        for node in _walk(path):
            if isinstance(node, ast.FunctionDef) and any(
                    getattr(d.func if isinstance(d, ast.Call) else d, "id", "").endswith("_handler")
                    for d in node.decorator_list):
                out.append((path, node))
    return tuple(out)


@cache
def tools() -> dict:
    """``{MCP tool: its arguments}``, read from the handlers."""
    return {node.name: [a.arg for a in (*node.args.args, *node.args.kwonlyargs)] for _, node in _handlers()}


def menu() -> list:
    """The tools the Add menu offers as an Action node."""
    return [tool for _, rows in _literal(CATALOG, "ACTION_MENU") for tool in rows]


@cache
def _pressed() -> frozenset:
    """The operators the MCP code runs, so a tool does what their button does.
    Not the one that runs a tool's own work, which has no button."""
    return frozenset(f"op:{name}" for path in _files() if path.relative_to(ADDON).parts[0] == "mcp"
                     for name in re.findall(r"\bbpy\.ops\.(\w+\.\w+)", path.read_text(encoding="utf-8"))) - {"op:ppf.tool_steps"}


def _graph_tools() -> frozenset:
    return frozenset(_literal(ADDON / "mcp" / "handlers" / "nodes.py", "GRAPH_TOOLS"))


def _material_properties() -> dict:
    return _literal(ADDON / "mcp" / "handlers" / "group.py", "_MATERIAL_PROPERTIES_BY_TYPE")


def _connection_properties() -> set:
    elsewhere = _literal(ADDON / "mcp" / "handlers" / "connection.py", "_CONNECTION_SETTINGS_ELSEWHERE")
    owned = {c.id.rpartition(".")[2] for c in controls() if c.id.startswith("prop:SSHState.")}
    return owned - set(elsewhere)


class _Facts:
    """What the catalog asks of the add-on, by name only. It notes which tools
    were asked for, which is what a node's inputs are read from."""

    def __init__(self):
        self.asked: set = set()

    def tool_names(self):
        return sorted(tools())

    def tool(self, name):
        self.asked.add(name)
        return {"inputSchema": {"properties": {a: {} for a in tools()[name]}}}

    def material(self, object_type):
        names = _material_properties()[object_type]
        return {n: {"schema": {}, "default": None, "animatable": False, "map": ""} for n in sorted(names)}

    def connection(self):
        return {n: {"schema": {}, "default": None} for n in sorted(_connection_properties())}

    def subgraph(self, name):
        return {"inputs": [], "outputs": []}

    scene_defaults = switches = staticmethod(dict)
    scene_animatable = lockable = staticmethod(tuple)


@dataclass(frozen=True)
class NodeInputs:
    category: str
    inputs: frozenset      # inputs that hold a setting
    wired: frozenset       # inputs that take a part of the setup
    choices: frozenset     # choices kept on the node itself
    tools: frozenset       # tools its inputs are arguments of


@cache
def nodes() -> dict:
    """``{node type: NodeInputs}``, every choice of a node tried."""
    # The catalog imports its neighbours, so it is loaded in a package of its
    # folder, whose own __init__ (which registers Blender classes) is not run.
    package = types.ModuleType("_node_markers_nodes")
    package.__path__ = [str(CATALOG.parent)]
    sys.modules[package.__name__] = package
    spec = importlib.util.spec_from_file_location(package.__name__ + ".catalog", CATALOG)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    facts = _Facts()
    catalog = module.build(facts)
    out = {}
    for id, kind in catalog.types.items():
        facts.asked = set()
        values, wired = set(), set()
        for picked in itertools.product(*[p.choices or (p.default,) for p in kind.props]):
            props = dict(zip((p.name for p in kind.props), picked))
            for name, socket in catalog.inputs(id, props).items():
                (wired if socket.kind in module.STRUCTURE_KINDS else values).add(name)
        out[id] = NodeInputs(kind.category, frozenset(values), frozenset(wired),
                       frozenset(p.name for p in kind.props), frozenset(facts.asked))
    return out


def _panel_marks() -> tuple:
    """``({node type: {name or "": why}}, problems)`` from the comments of the catalog."""
    lines = CATALOG.read_text(encoding="utf-8").split("\n")
    said, problems, used = {}, [], set()
    for node in _walk(CATALOG):
        if not (isinstance(node, ast.Call) and getattr(node.func, "id", "") in ("NodeType", "_setting") and node.args):
            continue
        # The id is the first argument of the call.
        id = node.args[0].value if isinstance(node.args[0], ast.Constant) else None
        at = node.lineno - 1
        while id and at >= 1 and PANEL_MARK.match(lines[at - 1]):
            text = PANEL_MARK.match(lines[at - 1]).group(1)
            names, colon, why = text.partition(": ")
            known = nodes()[id].inputs | nodes()[id].wired | nodes()[id].choices
            listed = [n.strip() for n in names.split(",")] if colon else []
            if colon and all(re.fullmatch(r"[a-z_0-9]+", n) for n in listed):
                for name in listed:
                    if name not in known:
                        problems.append(f"[panel] none names no input of {id}: {name}")
                    said.setdefault(id, {})[name] = why
            else:
                said.setdefault(id, {})[""] = text
            used.add(at)
            at -= 1
    problems += [f"[panel] marker above no node: {CATALOG.relative_to(ROOT)}:{n}"
                 for n, text in enumerate(lines, 1) if PANEL_MARK.match(text) and n not in used]
    return said, problems


# ---------------------------------------------------------------------------
# What the code says by itself
# ---------------------------------------------------------------------------


def _setup() -> dict:
    return {id: n for id, n in nodes().items() if n.category not in GRAPH_CATEGORIES}


def _inputs_fed_by(tool: str, argument: str) -> set:
    return {f"{id}.{argument}" for id, n in _setup().items() if tool in n.tools and argument in n.inputs | n.choices}


@cache
def derived() -> dict:
    """``{control id: targets}`` for each setting a tool of a setup node writes."""
    out: dict = {}
    known = {c.id for c in controls()}
    bindings = _literal(ADDON / "mcp" / "rna_bindings.py", "TOOL_PROPERTY_BINDINGS")
    for tool, (struct, renamed) in bindings.items():
        for argument in tools().get(tool, ()):
            name = renamed.get(argument, argument)
            if name is not None and f"prop:{struct}.{name}" in known:
                out.setdefault(f"prop:{struct}.{name}", set()).update(_inputs_fed_by(tool, argument))
    for (struct, name), route in _literal(ADDON / "mcp" / "rna_bindings.py", "PROPERTY_ROUTES").items():
        tool, _, argument = route.partition(".")
        out.setdefault(f"prop:{struct}.{name}", set()).update(_inputs_fed_by(tool, argument))
    for name in set().union(*_material_properties().values()):
        out.setdefault(f"prop:ObjectGroup.{name}", set()).add(f"material.{name}")
    for name in _connection_properties():
        out.setdefault(f"prop:SSHState.{name}", set()).add(f"connection.{name}")
    return {id: targets for id, targets in out.items() if targets and id in known}


@cache
def _operator_tools() -> dict:
    """``{operator: tools}``, from the table that says which operator a tool stands for."""
    out: dict = {}
    for node in _walk(ADDON / "mcp" / "undo_steps.py"):
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if all(isinstance(n, ast.Constant) and isinstance(n.value, str) for n in (key, value)) \
                        and key.value in tools() and value.value:
                    out.setdefault(f"op:{value.value}", set()).add(key.value)
    return out


def suggestion(id: str) -> str:
    """The marker the code implies for a control, or "" when it implies none."""
    targets = derived().get(id, set())
    for tool in _operator_tools().get(id, ()):
        owners = {n for n, node in _setup().items() if tool in node.tools}
        targets = targets | (owners or {f"action.{tool}"})
    return ", ".join(sorted(targets))


# ---------------------------------------------------------------------------
# The commands
# ---------------------------------------------------------------------------


def _wrong_target(target: str) -> str:
    id, dot, name = target.partition(".")
    if id == "action" and dot:
        if name not in tools():
            return f"no MCP tool {name}"
        return "" if name in menu() else f"the Add menu (catalog.ACTION_MENU) does not offer {name}"
    if id not in nodes():
        return f"no node type {id}"
    node = nodes()[id]
    if dot and name not in node.inputs | node.wired | node.choices:
        return f"{id} has no input or choice {name}"
    return ""


def check() -> list:
    said, problems = markers()
    named: set = set()
    reads = _literal(ADDON / "mcp" / "undo_steps.py", "READS") | _graph_tools()
    for control in controls():
        text = said.get(control.id)
        if text is None:
            hint = suggestion(control.id)
            if not control.named and not hint:
                continue
            problems.append(f"no [node] marker: {control.id} ({control.where})" + (
                f"; the code implies: {hint}" if hint else
                "; name the node that has it, or give it one, or say 'none: <why>'"))
            continue
        if text.startswith("none:"):
            targets = set()
            if len(text.removeprefix("none:").split()) < 2:
                problems.append(f"[node] none gives no reason: {control.id} ({control.where})")
            kind, _, name = control.id.partition(":")
            if kind == "tool" and name not in reads:
                problems.append(f"[node] none on {control.id} ({control.where}), which changes something: "
                                "name its node, or offer it in the Add menu")
            elif control.id in _pressed() or suggestion(control.id):
                problems.append(f"[node] none on {control.id} ({control.where}), which an MCP tool does: "
                                + (suggestion(control.id) or "name its node or action"))
        else:
            targets = {t.strip() for t in text.split(",")}
        for target in sorted(targets):
            wrong = _wrong_target(target)
            if wrong:
                problems.append(f"[node] {target} of {control.id} ({control.where}): {wrong}")
        missing = derived().get(control.id, set()) - targets
        if missing:
            problems.append(f"[node] marker of {control.id} ({control.where}) leaves out {', '.join(sorted(missing))}, "
                            "which the MCP tool that writes it feeds")
        if not control.id.startswith("tool:"):  # Only the panels explain a node's inputs.
            named |= targets
    offered = menu()
    problems += [f"the Add menu offers {tool}, which an Action node cannot run"
                 for tool in offered if tool not in tools() or tool in _graph_tools()]
    covered = set(offered) | set().union(*(n.tools for n in _setup().values()))
    problems += [f"no node covers MCP tool {c.id[5:]} ({c.where}): add it to catalog.ACTION_MENU, "
                 "or mark the node that does its job"
                 for c in controls() if c.id.startswith("tool:") and c.id not in said and c.id[5:] not in covered]
    excused, more = _panel_marks()
    problems += more
    for id, node in _setup().items():
        whole = "" in excused.get(id, {})
        mine = {t.partition(".")[2] for t in named if t.partition(".")[0] == id}
        if whole and mine:
            problems.append(f"[panel] none on node {id}, but the panels name it")
        if whole:
            continue
        if not mine:
            problems.append(f"no panel setting or button names node {id}: mark it, or say '# [panel] none: <why>' above it")
            continue
        for name in sorted((node.inputs | node.choices) - WIRING):
            if name in mine and name in excused.get(id, {}):
                problems.append(f"[panel] none on {id}.{name}, but a panel setting names it")
            elif name not in mine and name not in excused.get(id, {}):
                problems.append(f"no panel setting names {id}.{name}: mark it, or say '# [panel] none: {name}: <why>' above {id}")
    return problems


def fill(also: dict | None = None) -> tuple:
    """Write the marker of each unmarked control the code implies one for.
    ``also`` gives markers for others. Returns what was written, and what is left."""
    said, _ = markers()
    todo: dict = {}
    left = []
    for control in controls():
        if control.id in said:
            continue
        text = suggestion(control.id) or (also or {}).get(control.id, "")
        if text:
            todo.setdefault(control.path, []).append((control, text))
        elif control.named:
            left.append(control)
    for path, rows in todo.items():
        lines = path.read_text(encoding="utf-8").split("\n")
        for control, text in sorted(rows, key=lambda r: -r[0].line):
            above = _block_above(lines, control.line)
            lines.insert((above[-1][0] if above else control.line) - 1, f"{control.indent}# [node] {text}")
        path.write_text("\n".join(lines), encoding="utf-8")
    return sum(map(len, todo.values())), left


def main(argv: list) -> int:
    if argv == ["check"]:
        problems = check()
        print("\n".join(problems) or f"{len(markers()[0])} settings, buttons and tools marked, "
              f"{len(tools())} MCP tools, {len(_setup())} setup nodes: in step")
        return 1 if problems else 0
    if argv == ["fill"]:
        count, left = fill()
        print(f"{count} markers written")
        for control in left:
            print(f"decide: {control.id} ({control.where})")
        return 1 if left else 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
