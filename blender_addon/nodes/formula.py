# File: nodes/formula.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The formula language of the Expression node: Python arithmetic, read from its
# syntax tree and never handed to eval(). Every value is a number or a NumPy
# array with one entry per vertex, so one formula serves both.

from __future__ import annotations

import ast
import functools
import math

import numpy as np


class FormulaError(ValueError):
    """A formula that cannot be read, in words for the node that holds it."""


FRAME_NAMES = frozenset({"frame", "seconds"})
VERTEX_NAMES = frozenset({"x", "y", "z", "u", "v", "w", "nx", "ny", "nz", "i"})
OBJECT_NAMES = frozenset({"index", "count"})
CONSTANTS = {"pi": math.pi, "tau": math.tau, "e": math.e, "True": 1.0, "False": 0.0}


def _hash01(*cells) -> np.ndarray:
    """A repeatable number in [0, 1) for integer cells."""
    h = np.uint64(0x9E3779B97F4A7C15)
    with np.errstate(over="ignore"):
        for cell in cells:
            h = h ^ np.asarray(cell, dtype=np.int64).astype(np.uint64)
            h = (h ^ (h >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            h = (h ^ (h >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            h = h ^ (h >> np.uint64(31))
    return (h >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def rand(value, seed=0.0):
    return _hash01(np.floor(value), np.floor(seed))


def noise(x, y=0.0, z=0.0):
    """Smooth value noise in [-1, 1] with features about one unit across."""
    p = [np.asarray(c, dtype=np.float64) for c in (x, y, z)]
    cell = [np.floor(c) for c in p]
    t = [c - f for c, f in zip(p, cell)]
    t = [c * c * (3.0 - 2.0 * c) for c in t]
    total = 0.0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                weight = 1.0
                for d, c in zip((dx, dy, dz), t):
                    weight = weight * (c if d else 1.0 - c)
                total = total + weight * _hash01(cell[0] + dx, cell[1] + dy, cell[2] + dz)
    return total * 2.0 - 1.0


def sample_image(values, uv, repeat) -> np.ndarray:
    """*values*, rows from the bottom up, read at *uv* between pixel centers."""
    height, width = values.shape
    total = 0.0
    spots = [np.asarray(uv[:, axis], float) * size - 0.5 for axis, size in enumerate((width, height))]
    cells = [np.floor(s) for s in spots]
    for dx in (0, 1):
        for dy in (0, 1):
            at, weight = [], 1.0
            for step, spot, cell, size in zip((dx, dy), spots, cells, (width, height)):
                pixel = (cell + step).astype(np.int64)
                at.append(pixel % size if repeat else np.clip(pixel, 0, size - 1))
                weight = weight * (spot - cell if step else 1.0 - (spot - cell))
            total = total + weight * values[at[1], at[0]]
    return total


def smoothstep(low, high, value):
    t = np.clip((value - low) / (high - low), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _over_all(ufunc):
    def call(first, *rest):
        for value in rest:
            first = ufunc(first, value)
        return first
    return call


# name: (function, fewest arguments, most arguments)
FUNCTIONS = {
    **{n: (getattr(np, n), 1, 1) for n in
       ("sin", "cos", "tan", "sinh", "cosh", "tanh", "sqrt", "exp", "floor", "ceil", "sign")},
    "asin": (np.arcsin, 1, 1), "acos": (np.arccos, 1, 1), "atan": (np.arctan, 1, 1),
    "atan2": (np.arctan2, 2, 2), "log": (np.log, 1, 1), "abs": (np.abs, 1, 1),
    "round": (np.round, 1, 1), "radians": (np.radians, 1, 1), "degrees": (np.degrees, 1, 1),
    "min": (_over_all(np.minimum), 1, 8), "max": (_over_all(np.maximum), 1, 8),
    "clamp": (lambda v, lo=0.0, hi=1.0: np.clip(v, lo, hi), 1, 3),
    "lerp": (lambda a, b, t: a + (b - a) * t, 3, 3),
    "smoothstep": (smoothstep, 3, 3),
    "where": (lambda c, a, b: np.where(np.asarray(c) != 0, a, b), 3, 3),
    "noise": (noise, 1, 3), "rand": (rand, 1, 2),
}

_BINARY = {
    ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide,
    ast.Mod: np.mod, ast.Pow: np.power, ast.FloorDiv: np.floor_divide,
}
_COMPARE = {
    ast.Lt: np.less, ast.LtE: np.less_equal, ast.Gt: np.greater,
    ast.GtE: np.greater_equal, ast.Eq: np.equal, ast.NotEq: np.not_equal,
}
_MAX_LENGTH = 4000


def parse(text: str) -> ast.expr:
    if len(text) > _MAX_LENGTH:
        raise FormulaError(f"the formula is longer than {_MAX_LENGTH} characters")
    try:
        tree = ast.parse(text.strip(), mode="eval").body
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        raise FormulaError(f"the formula cannot be read: {getattr(exc, 'msg', exc)}") from None
    try:
        _check(tree)
    except RecursionError:
        raise FormulaError("the formula is nested too deeply") from None
    return tree


def _check(node) -> None:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or isinstance(node.value, (int, float)):
            return
        raise FormulaError(f"{node.value!r} is not a number")
    if isinstance(node, ast.Name):
        return
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        children = (node.left, node.right)
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd, ast.Not)):
        children = (node.operand,)
    elif isinstance(node, ast.BoolOp):
        children = node.values
    elif isinstance(node, ast.Compare) and all(type(op) in _COMPARE for op in node.ops):
        children = (node.left, *node.comparators)
    elif isinstance(node, ast.IfExp):
        children = (node.test, node.body, node.orelse)
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        name = node.func.id
        if name not in FUNCTIONS:
            raise FormulaError(f"there is no function '{name}'; the functions are {', '.join(sorted(FUNCTIONS))}")
        _, low, high = FUNCTIONS[name]
        if not low <= len(node.args) <= high:
            wanted = str(low) if low == high else f"{low} to {high}"
            raise FormulaError(f"{name}() takes {wanted} arguments, got {len(node.args)}")
        children = node.args
    else:
        raise FormulaError(f"'{ast.unparse(node)}' is not arithmetic this formula language has")
    for child in children:
        _check(child)


def names(tree) -> set:
    """The variables a formula reads."""
    called = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    return {n.id for n in ast.walk(tree)
            if isinstance(n, ast.Name) and id(n) not in called} - set(CONSTANTS)


def listed_names(variables: str) -> list:
    """The names of a comma-separated list of variables."""
    return [n.strip() for n in variables.split(",") if n.strip()]


@functools.lru_cache(maxsize=512)
def input_names(expression: str, variables: str) -> tuple:
    """The inputs of a formula's node: the listed variables, then the names the
    formula reads that are not built in, in the order it reads them. A formula
    that cannot be read gives the listed ones alone."""
    found = dict.fromkeys(listed_names(variables))
    try:
        tree = parse(expression)
    except FormulaError:
        return tuple(found)
    read = names(tree) - FRAME_NAMES - VERTEX_NAMES - OBJECT_NAMES - set(FUNCTIONS)
    places = sorted((n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id in read),
                    key=lambda n: (n.lineno, n.col_offset))
    found.update(dict.fromkeys(n.id for n in places))
    return tuple(found)


def evaluate(tree, variables: dict):
    with np.errstate(all="ignore"):
        return _run(tree, variables)


def _run(node, env):
    if isinstance(node, ast.Constant):
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id in CONSTANTS:
            return CONSTANTS[node.id]
        return env[node.id]
    if isinstance(node, ast.BinOp):
        return _BINARY[type(node.op)](
            np.asarray(_run(node.left, env), float), np.asarray(_run(node.right, env), float))
    if isinstance(node, ast.UnaryOp):
        value = np.asarray(_run(node.operand, env), float)
        if isinstance(node.op, ast.Not):
            return (value == 0).astype(float)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BoolOp):
        join = np.logical_and if isinstance(node.op, ast.And) else np.logical_or
        result = np.asarray(_run(node.values[0], env)) != 0
        for value in node.values[1:]:
            result = join(result, np.asarray(_run(value, env)) != 0)
        return result.astype(float)
    if isinstance(node, ast.Compare):
        left, result = _run(node.left, env), True
        for op, right in zip(node.ops, node.comparators):
            right = _run(right, env)
            result = np.logical_and(result, _COMPARE[type(op)](left, right))
            left = right
        return np.asarray(result).astype(float)
    if isinstance(node, ast.IfExp):
        return np.where(np.asarray(_run(node.test, env)) != 0, _run(node.body, env), _run(node.orelse, env))
    return FUNCTIONS[node.func.id][0](*(_run(arg, env) for arg in node.args))
