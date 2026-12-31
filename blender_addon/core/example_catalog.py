# File: example_catalog.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The Blender example scripts (`examples/blender/*.py`), as the Examples panel
# lists them: one entry per script with a `build()`, its title and description
# from that function's docstring, and one field per keyword parameter that a
# panel can edit.
#
# READ AS STRUCTURE, NEVER EXECUTED. Listing parses each script with `ast` and
# reads the signature and docstring off the tree; nothing runs until the artist
# presses Populate. A script that fails to parse is listed with the reason, so
# a broken example shows up in the panel rather than disappearing from it.
#
# A script opts out with a top-level `PANEL = False`, for one that needs files
# the add-on does not ship (`character-anim.py` plays back an OBJ sequence).
# It stays a script to run by hand.
#
# No `bpy` here, so the host tests can read the real catalog without Blender.

from __future__ import annotations

import ast
import hashlib
import io
import math
import os
from dataclasses import dataclass


# The parameter kinds a panel field can hold.
INT, FLOAT, BOOL, STR, VEC3 = "INT", "FLOAT", "BOOL", "STR", "VEC3"

_SCALARS = {"int": INT, "float": FLOAT, "bool": BOOL, "str": STR}


@dataclass(frozen=True)
class Param:
    """One keyword parameter of an example's `build()`.

    ``default`` is the script's own default, already in the field's type (an
    int default of a float parameter is a float). ``optional`` marks a
    parameter whose default is ``None``: the panel shows it with a switch, and
    a switched-off field passes ``None`` so the script picks its own value.
    """

    name: str
    kind: str
    default: object
    optional: bool

    @property
    def label(self) -> str:
        return self.name.replace("_", " ").capitalize()


# Why a script cannot be populated, as templates. This module reads scripts
# where nothing translates (a test, a tool's thread), so it keeps the English
# in Example.error and the template and its values in Example.error_said; the
# panel shows the error in the user's language from those (ui/examples.py).
# An unreadable script is named by its exception, which is no sentence to translate.
_UNREADABLE = "{kind}: {detail}"
ERROR_NO_BUILD = "the script defines no build()"
ERROR_NO_DEFAULT = "build() parameter '{name}' has no default"


@dataclass(frozen=True)
class _Said:
    template: str
    values: tuple[tuple[str, str], ...] = ()


def _error(template: str, **values) -> dict:
    """``error`` and ``error_said`` of an Example that cannot be populated."""
    return {"error": template.format(**values),
            "error_said": _Said(template, tuple(values.items()))}


@dataclass(frozen=True)
class Example:
    """One script. ``error`` is set, and ``params`` empty, when it cannot be
    populated from the panel (a parse failure, no `build()`, or a parameter
    without a default)."""

    key: str
    path: str
    title: str
    description: str
    params: tuple[Param, ...]
    skipped: tuple[str, ...] = ()
    error: str = ""
    error_said: "_Said | None" = None
    # (name, lowest, highest) of each size-driving parameter the script bounds
    # with a top-level ``LIMITS = {name: (lowest, highest)}``.
    limits: tuple[tuple[str, float, float], ...] = ()
    # What the whole build may cost, as the script's top-level
    # ``BUDGET = (what, expression, most)``: *expression* counts *what* (vertices,
    # curve points) from the parameters, and a build asking for more than
    # *most* is refused. Each parameter's own LIMITS cannot say this: the
    # sizes multiply, so every parameter at its highest asks for far more than
    # any one of them does.
    budget: "Budget | None" = None


@dataclass(frozen=True)
class Budget:
    what: str
    expression: str
    most: float

    @property
    def names(self) -> tuple[str, ...]:
        """The parameters the expression reads, in the order it names them."""
        found: list[str] = []
        # ast.walk goes level by level, so a name inside a call can come
        # before one that is written first: sort by where each is written.
        names = sorted(
            (node for node in ast.walk(ast.parse(self.expression, mode="eval"))
             if isinstance(node, ast.Name)),
            key=lambda node: (node.lineno, node.col_offset))
        for node in names:
            if node.id not in _BUDGET_NAMES and node.id not in found:
                found.append(node.id)
        return tuple(found)


_BUDGET_NAMES = {"pi": math.pi, "int": int, "max": max, "min": min, "abs": abs}
_BUDGET_OPERATORS = {
    ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: a // b, ast.Pow: lambda a, b: a ** b,
}


def _budget_value(node: ast.AST, values: dict):
    """*node* of a budget expression: numbers, the parameters, arithmetic and
    ``int``, ``max``, ``min`` and ``abs``. Nothing else is read."""
    if isinstance(node, ast.Expression):
        return _budget_value(node.body, values)
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
        return node.value
    if isinstance(node, ast.Name):
        if node.id in values:
            return values[node.id]
        if node.id in _BUDGET_NAMES and not callable(_BUDGET_NAMES[node.id]):
            return _BUDGET_NAMES[node.id]
        raise ValueError(f"budget expression names '{node.id}', which is no parameter")
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_budget_value(node.operand, values)
    if isinstance(node, ast.BinOp) and type(node.op) in _BUDGET_OPERATORS:
        return _BUDGET_OPERATORS[type(node.op)](
            _budget_value(node.left, values), _budget_value(node.right, values))
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and callable(_BUDGET_NAMES.get(node.func.id)) and not node.keywords):
        return _BUDGET_NAMES[node.func.id](*[_budget_value(a, values) for a in node.args])
    raise ValueError(f"budget expression has a {type(node).__name__}, which it may not")


def budget_cost(budget: Budget, values: dict) -> float:
    """What *budget*'s expression counts for *values* (parameter name -> value)."""
    return float(_budget_value(ast.parse(budget.expression, mode="eval"), values))


def limit_refusal(example: "Example", values: dict) -> str | None:
    """Why *values* (parameter name -> value, as ``build()`` takes them) ask
    for more than the script allows, or None. Run before anything is built:
    a mesh size read from a parameter is otherwise whatever a typed number
    makes it."""
    for name, lowest, highest in example.limits:
        value = values.get(name)
        if value is None or isinstance(value, bool):
            continue
        if not lowest <= value <= highest:
            return (
                f"parameter '{name}' of {example.title} must be from "
                f"{lowest:g} to {highest:g}, got {value:g}"
            )
    budget = example.budget
    if budget is not None:
        try:
            cost = budget_cost(budget, values)
        except (ArithmeticError, TypeError) as exc:
            return (
                f"{example.title} cannot be sized from these parameters "
                f"({type(exc).__name__}: {exc}); check {', '.join(budget.names)}"
            )
        if cost > budget.most:
            return (
                f"{example.title} would build about {cost:,.0f} {budget.what}, "
                f"more than the {budget.most:,.0f} it allows; lower "
                f"{', '.join(budget.names)}"
            )
    return None


def addon_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.realpath(__file__)))


def examples_dir() -> str | None:
    """Where the example scripts are.

    A released extension carries them in its own `examples/` folder, which the
    release workflow fills from the repository's `examples/blender/`. An add-on
    installed from a checkout (the extension directory symlinked to
    `blender_addon/`) reads them from that checkout instead; `realpath` above is
    what resolves the symlink back to it.
    """
    root = addon_root()
    for candidate in (
        os.path.join(root, "examples"),
        os.path.join(os.path.dirname(root), "examples", "blender"),
    ):
        if os.path.isdir(candidate):
            return candidate
    return None


def _annotation_kind(node: ast.expr | None) -> tuple[str | None, bool]:
    """The scalar kind an annotation names, and whether it admits ``None``."""
    if node is None:
        return None, False
    if isinstance(node, ast.Name):
        if node.id == "tuple":
            return VEC3, False
        return _SCALARS.get(node.id), False
    if isinstance(node, ast.Constant) and node.value is None:
        return None, True
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        left, left_none = _annotation_kind(node.left)
        right, right_none = _annotation_kind(node.right)
        return left or right, left_none or right_none
    if isinstance(node, ast.Subscript):
        head = node.value
        name = head.id if isinstance(head, ast.Name) else getattr(head, "attr", "")
        if name == "Optional":
            kind, _ = _annotation_kind(node.slice)
            return kind, True
        if name == "tuple":
            return VEC3, False
    return None, False


def _default_kind(value: object) -> str | None:
    # `bool` first: it is a subclass of `int`.
    if isinstance(value, bool):
        return BOOL
    if isinstance(value, int):
        return INT
    if isinstance(value, float):
        return FLOAT
    if isinstance(value, str):
        return STR
    if (
        isinstance(value, tuple)
        and len(value) == 3
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value)
    ):
        return VEC3
    return None


def _param(arg: ast.arg, default: ast.expr) -> Param | None:
    try:
        value = ast.literal_eval(default)
    except (ValueError, SyntaxError):
        return None
    kind, optional = _annotation_kind(arg.annotation)
    if value is None:
        if kind is None or kind == VEC3:
            return None
        optional = True
    else:
        if kind is None:
            kind = _default_kind(value)
        elif _default_kind(value) == INT and kind == FLOAT:
            value = float(value)
        if kind is None or _default_kind(value) != kind:
            return None
        if kind == VEC3:
            value = tuple(float(v) for v in value)
    return Param(arg.arg, kind, value, optional)


def _offered(tree: ast.Module) -> bool:
    """False when the script sets a top-level `PANEL = False`."""
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "PANEL" for t in node.targets)
            and isinstance(node.value, ast.Constant)
            and node.value.value is False
        ):
            return False
    return True


def _limits(tree: ast.Module) -> tuple:
    """The script's top-level ``LIMITS`` dict as ``(name, lowest, highest)``."""
    for node in tree.body:
        if (isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "LIMITS"
                        for t in node.targets)):
            table = ast.literal_eval(node.value)
            return tuple((k, v[0], v[1]) for k, v in table.items())
    return ()


def _budget(tree: ast.Module) -> Budget | None:
    """The script's top-level ``BUDGET = (what, expression, most)``."""
    for node in tree.body:
        if (isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "BUDGET"
                        for t in node.targets)):
            what, expression, most = ast.literal_eval(node.value)
            return Budget(what, expression, float(most))
    return None


# What each script was last read as, by path: (digest of its bytes, entry).
# Parsing the shipped scripts takes most of a second, which list_examples and
# populate_example would hold the UI for on every call. The entry is a function
# of the path and the bytes alone, so the bytes are read each time.
_parsed: dict = {}


def read_example(path: str) -> Example | None:
    """The script's entry, or None when it opts out of the panel."""
    try:
        with open(path, "rb") as handle:
            data = handle.read()
    except OSError as exc:
        return _unreadable(path, exc)
    digest = hashlib.blake2b(data).digest()
    held = _parsed.get(path)
    if held is None or held[0] != digest:
        held = _parsed[path] = (digest, _parse_example(path, data))
    return held[1]


def _unreadable(path: str, exc: Exception) -> Example:
    key = os.path.splitext(os.path.basename(path))[0]
    return Example(key, path, key.replace("-", " ").replace("_", " ").title(), "", (),
                   **_error(_UNREADABLE, kind=type(exc).__name__, detail=str(exc)))


def _parse_example(path: str, data: bytes) -> Example | None:
    key = os.path.splitext(os.path.basename(path))[0]
    fallback = key.replace("-", " ").replace("_", " ").title()
    try:
        # Decoded as a text file is read, with its newlines.
        tree = ast.parse(io.TextIOWrapper(io.BytesIO(data), encoding="utf-8").read(), filename=path)
    except (SyntaxError, UnicodeDecodeError) as exc:
        return _unreadable(path, exc)
    if not _offered(tree):
        return None
    build = next(
        (n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "build"),
        None,
    )
    if build is None:
        return Example(key, path, fallback, "", (), **_error(ERROR_NO_BUILD))
    limits = _limits(tree)
    budget = _budget(tree)
    doc = ast.get_docstring(build) or ""
    paragraphs = [" ".join(p.split()) for p in doc.split("\n\n") if p.strip()]
    title = paragraphs[0].rstrip(".") if paragraphs else fallback
    description = paragraphs[1] if len(paragraphs) > 1 else ""

    args = build.args
    positional = args.posonlyargs + args.args
    defaults = [None] * (len(positional) - len(args.defaults)) + list(args.defaults)
    pairs = list(zip(positional, defaults)) + list(zip(args.kwonlyargs, args.kw_defaults))
    params: list[Param] = []
    skipped: list[str] = []
    for arg, default in pairs:
        if default is None:
            return Example(
                key, path, title, description, (),
                **_error(ERROR_NO_DEFAULT, name=arg.arg),
            )
        param = _param(arg, default)
        if param is None:
            # Left at the script's own default: the panel has no field for it.
            skipped.append(arg.arg)
        else:
            params.append(param)
    return Example(key, path, title, description, tuple(params), tuple(skipped),
                   limits=limits, budget=budget)


def script_paths(directory: str | None = None) -> list[str]:
    """Every `*.py` in the examples directory, sorted by file name."""
    directory = directory or examples_dir()
    if not directory or not os.path.isdir(directory):
        return []
    names = sorted(n for n in os.listdir(directory) if n.endswith(".py") and not n.startswith("_"))
    return [os.path.join(directory, n) for n in names]


def read_catalog(directory: str | None = None) -> list[Example]:
    """The scripts of the examples directory that the panel offers, sorted by
    file name."""
    found = (read_example(path) for path in script_paths(directory))
    return [e for e in found if e is not None]


def read_catalog_steps(directory: str | None = None):
    """:func:`read_catalog` with a step for each script (``core.stepped``)."""
    found = []
    for path in script_paths(directory):
        found.append(read_example(path))
        yield
    return [e for e in found if e is not None]
