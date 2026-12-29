# File: script_sandbox.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A force field script turned into a function the add-on can call to draw it.
#
# The script is a Text in a .blend file, which may come from anyone, so it is
# never handed to compile() as it is. Restricted builtins do not restrict
# Python: from any value, `().__class__` reaches every class. Instead the
# syntax tree is read, and a NEW tree is built holding only what the server's
# compiler (frontend/_force_field_.py) has: arithmetic on numbers, the listed
# math functions and builtins, local variables, `if`, and loops of a constant
# length. Only that new tree is compiled. Anything else is refused by line.
#
# Every number is a float, as on the solver, so no script can build a huge
# integer; loops are counted, so none can run for long.

from __future__ import annotations

import ast
import math
import sys

from . import noise as _noise
from . import script_api as _script_api

# The arguments of each math function, from the signature the panel shows.
_MATH = {name: signature.count(",") + 1 for name, signature, _ in _script_api.MATH}
_CONSTANTS = {name: getattr(math, name) for name, _, _ in _script_api.MATH_CONSTANTS}
_NOISE_PARAMS = ("x", "y", "z", "octaves", "seed", "time", "frequency", "decay")
_MAX_OCTAVES = 8
_MAX_UNROLL = 4096  # iterations of one loop, as the compiler has it
_MAX_SOURCE = 1 << 20
# Syntax nodes a call runs, loops counted in full. Above anything the
# compiler's 65536 instructions can hold.
_MAX_STEPS = 1 << 18
# Microseconds one call may take, by the estimate below.
MAX_WEIGHT = 250_000.0
# Measured costs of one call, in microseconds, per octave.
_WEIGHT_STEP, _WEIGHT_NOISE, _WEIGHT_CURL = 0.1, 500.0, 1500.0

_ARITHMETIC = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Mod, ast.FloorDiv, ast.Pow)
_COMPARE = (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)


class ScriptRefused(ValueError):
    """A script that is not drawn, and why."""

    def __init__(self, message: str, lineno: int | None = None):
        super().__init__(message)
        self.lineno = lineno


# What the built function may call. Each returns floats.
def _floated(function):
    def call(*args):
        return float(function(*args))
    return call


_NAMESPACE = {
    "__builtins__": {},
    "_rt_range": range,
    "_rt_float": float,
    "_rt_abs": _floated(abs),
    "_rt_min": _floated(min),
    "_rt_max": _floated(max),
    "_rt_pow": math.pow,
    "_rt_noise": _noise.noise,
    "_rt_curl": _noise.curl_noise,
    # math.floor and math.ceil give integers, which are turned back to floats.
    **{f"_math_{name}": _floated(getattr(math, name)) for name in _MATH},
}


def _load(name: str) -> ast.Name:
    return ast.Name(name, ast.Load())


def _call(name: str, args, keywords=()) -> ast.Call:
    return ast.Call(_load(name), list(args), list(keywords))


def _literal(value: float) -> ast.Constant:
    return ast.Constant(float(value))


def _truth(test: ast.expr) -> ast.IfExp:
    return ast.IfExp(test, _literal(1.0), _literal(0.0))


def _constant_int(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        value = node.value
        return int(value) if isinstance(value, int) or value.is_integer() else None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        value = _constant_int(node.operand)
        return None if value is None else -value
    return None


class _Builder:
    """Reads a script's tree and returns the new one. ``steps`` and ``weight``
    add up what a call would run."""

    def __init__(self, names: set):
        self.names = names  # the script's own variables
        self.steps = 0
        self.weight = 0.0

    def count(self, node, weight: float = _WEIGHT_STEP) -> None:
        self.steps += 1
        self.weight += weight
        if self.steps > _MAX_STEPS:
            raise ScriptRefused("the script runs too many operations; loops are the usual cause",
                                getattr(node, "lineno", None))

    def refuse(self, node, message: str = ""):
        raise ScriptRefused(message or f"'{type(node).__name__}' is not part of the force field script subset",
                            getattr(node, "lineno", None))

    # A variable is renamed, so it can never stand for a function above.
    def store(self, node) -> ast.Name:
        if not isinstance(node, ast.Name):
            self.refuse(node, "only a plain name can be assigned")
        return ast.Name(f"v_{node.id}", ast.Store())

    # -- Statements --------------------------------------------------------

    def block(self, statements) -> list:
        out = []
        for statement in statements:
            out += self.statement(statement)
        return out or [ast.Pass()]

    def statement(self, node) -> list:
        if isinstance(node, ast.Pass) or isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            return []
        if isinstance(node, ast.Return):
            self.count(node)
            return [ast.Return(self.vector(node.value, node))]
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            return [self.assign(node.targets[0], node.value, node)]
        if isinstance(node, ast.AnnAssign) and node.value is not None:
            return [self.assign(node.target, node.value, node)]
        if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            value = self.binary(ast.BinOp(ast.Name(node.target.id, ast.Load()), node.op, node.value,
                                          lineno=node.lineno))
            return [ast.Assign([self.store(node.target)], value)]
        if isinstance(node, ast.If):
            self.count(node)
            test = self.value(node.test)
            body = self.block(node.body)
            return [ast.If(test, body, self.block(node.orelse) if node.orelse else [])]
        if isinstance(node, ast.For):
            return self.loop(node)
        self.refuse(node)

    def assign(self, target, value, node) -> ast.Assign:
        self.count(node)
        if isinstance(target, ast.Name):
            return ast.Assign([self.store(target)], self.value(value))
        if isinstance(target, (ast.Tuple, ast.List)):
            names = ast.Tuple([self.store(t) for t in target.elts], ast.Store())
            if isinstance(value, (ast.Tuple, ast.List)) and len(value.elts) == len(target.elts):
                return ast.Assign([names], ast.Tuple([self.value(v) for v in value.elts], ast.Load()))
            if self.is_curl(value) and len(target.elts) == 3:
                return ast.Assign([names], self.noise(value, "_rt_curl", _WEIGHT_CURL))
        self.refuse(node, "assign a number to a name, or unpack three numbers into three names")

    def loop(self, node) -> list:
        call = node.iter
        if node.orelse or not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                               and call.func.id == "range" and not call.keywords and 1 <= len(call.args) <= 3):
            self.refuse(node, "only 'for i in range(<constant>)' loops are supported")
        bounds = [_constant_int(a) for a in call.args]
        if None in bounds or len(bounds) == 3 and bounds[2] == 0:
            self.refuse(node, "range() takes whole numbers written in the script, with a step that is not 0")
        if any(abs(b) > 1 << 53 for b in bounds) or len(range(*bounds)) > _MAX_UNROLL:
            self.refuse(node, f"a loop may run at most {_MAX_UNROLL} times")
        times = len(range(*bounds))
        if not times:
            return []  # as the compiler, which unrolls it to nothing
        counter = self.store(node.target)
        steps, weight = self.steps, self.weight
        self.count(node)
        body = self.block(node.body)
        self.steps = steps + times * (self.steps - steps)
        self.weight = weight + times * (self.weight - weight)
        if self.steps > _MAX_STEPS:
            self.refuse(node, "the script runs too many operations; loops are the usual cause")
        turn = ast.Assign([counter], _call("_rt_float", [_load("_i")]))
        arguments = [ast.Constant(b) for b in bounds]
        return [ast.For(ast.Name("_i", ast.Store()), _call("_rt_range", arguments), [turn, *body], [])]

    # -- Expressions ---------------------------------------------------------

    def vector(self, node, at) -> ast.expr:
        """What a return gives: three numbers, or a choice between two such."""
        if isinstance(node, ast.IfExp):
            return ast.IfExp(self.value(node.test), self.vector(node.body, at), self.vector(node.orelse, at))
        if self.is_curl(node):
            return self.noise(node, "_rt_curl", _WEIGHT_CURL)
        if isinstance(node, (ast.Tuple, ast.List)) and len(node.elts) == 3:
            return ast.Tuple([self.value(v) for v in node.elts], ast.Load())
        self.refuse(at, "return a tuple of three numbers, (ax, ay, az)")

    @staticmethod
    def is_curl(node) -> bool:
        return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "curl_noise"

    def binary(self, node) -> ast.expr:
        if not isinstance(node.op, _ARITHMETIC):
            self.refuse(node, f"the operator '{type(node.op).__name__}' is not supported")
        self.count(node)
        left, right = self.value(node.left), self.value(node.right)
        if isinstance(node.op, ast.Pow):
            return _call("_rt_pow", [left, right])
        return ast.BinOp(left, type(node.op)(), right)

    def value(self, node) -> ast.expr:
        """One number."""
        if isinstance(node, ast.Constant):
            self.count(node)
            # A whole number too large for a float fails this too.
            if type(node.value) not in (bool, int, float) or not abs(node.value) <= sys.float_info.max:
                self.refuse(node, "a constant must be a finite number")
            return _literal(node.value)
        if isinstance(node, ast.Name):
            self.count(node)
            if node.id not in self.names:
                self.refuse(node, f"unknown name '{node.id}'")
            return _load(f"v_{node.id}")
        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and node.value.id == "math" and node.attr in _CONSTANTS:
                self.count(node)
                return _literal(_CONSTANTS[node.attr])
            self.refuse(node, "only math.pi, math.e and math.tau can be read with a dot")
        if isinstance(node, ast.BinOp):
            return self.binary(node)
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.UAdd):
                return self.value(node.operand)
            self.count(node)
            if isinstance(node.op, ast.USub):
                return ast.UnaryOp(ast.USub(), self.value(node.operand))
            if isinstance(node.op, ast.Not):
                return ast.IfExp(self.value(node.operand), _literal(0.0), _literal(1.0))
            self.refuse(node, "bitwise operators are not supported")
        if isinstance(node, ast.BoolOp):
            self.count(node)
            return _truth(ast.BoolOp(type(node.op)(), [self.value(v) for v in node.values]))
        if isinstance(node, ast.Compare):
            if not all(isinstance(op, _COMPARE) for op in node.ops):
                self.refuse(node, "this comparison is not supported")
            self.count(node)
            return _truth(ast.Compare(self.value(node.left), [type(op)() for op in node.ops],
                                      [self.value(v) for v in node.comparators]))
        if isinstance(node, ast.IfExp):
            self.count(node)
            return ast.IfExp(self.value(node.test), self.value(node.body), self.value(node.orelse))
        if isinstance(node, ast.Call):
            return self.call(node)
        self.refuse(node)

    def call(self, node) -> ast.Call:
        func, args = node.func, node.args
        if isinstance(func, ast.Name) and func.id == "noise":
            return self.noise(node, "_rt_noise", _WEIGHT_NOISE)
        if not node.keywords:
            self.count(node)
            if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "math":
                if _MATH.get(func.attr) == len(args):
                    return _call(f"_math_{func.attr}", [self.value(a) for a in args])
            elif isinstance(func, ast.Name):
                if func.id in ("abs", "float") and len(args) == 1:
                    return _call(f"_rt_{func.id}", [self.value(args[0])])
                if func.id in ("min", "max") and len(args) >= 2:
                    return _call(f"_rt_{func.id}", [self.value(a) for a in args])
        self.refuse(node, "this call is not one a force field script may make; "
                          "the Built-in Functions button lists them")

    def noise(self, node, function: str, weight: float) -> ast.Call:
        if len(node.args) > len(_NOISE_PARAMS):
            self.refuse(node, "too many arguments for a noise function")
        bound = dict(zip(_NOISE_PARAMS, node.args))
        for keyword in node.keywords:
            if keyword.arg not in _NOISE_PARAMS or keyword.arg in bound:
                self.refuse(node, "a noise function has no such argument, or it is given twice")
            bound[keyword.arg] = keyword.value
        if not {"x", "y", "z"} <= set(bound):
            self.refuse(node, "a noise function needs x, y and z")
        octaves = 1
        if "octaves" in bound:
            octaves = _constant_int(bound.pop("octaves"))
            if octaves is None or not 1 <= octaves <= _MAX_OCTAVES:
                self.refuse(node, f"octaves is a whole number from 1 to {_MAX_OCTAVES} written in the script")
        self.count(node, weight * octaves)
        keywords = [ast.keyword(name, self.value(value)) for name, value in bound.items()]
        return _call(function, [], [*keywords, ast.keyword("octaves", ast.Constant(octaves))])


def _script_function(tree: ast.Module) -> ast.FunctionDef:
    """The function the compiler would compile."""
    functions = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            functions.append(node)
        elif isinstance(node, ast.Import) and [a.name for a in node.names] == ["math"]:
            continue
        elif not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)):
            raise ScriptRefused("the script holds one function and, optionally, 'import math'", node.lineno)
    named = [f for f in functions if f.name == "eval"]
    if len(named) == 1:
        return named[0]
    if len(functions) == 1:
        return functions[0]
    raise ScriptRefused("define exactly one function, def eval(x, y, z, t)")


def build(source: str):
    """``(function(x, y, z, t), weight)`` of *source*, or raise ScriptRefused.
    *weight* estimates the microseconds one call takes."""
    if len(source) > _MAX_SOURCE:
        raise ScriptRefused("the script is too long to draw")
    try:
        function = _script_function(ast.parse(source))
        given = function.args
        if (given.posonlyargs or given.vararg or given.kwonlyargs or given.kwarg or given.defaults
                or len(given.args) != 4 or len({a.arg for a in given.args}) != 4 or function.decorator_list):
            raise ScriptRefused("the function takes exactly four plain arguments, (x, y, z, t)", function.lineno)
        names = {a.arg for a in given.args} | {
            n.id for n in ast.walk(function) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        builder = _Builder(names)
        body = builder.block(function.body)
        if builder.weight > MAX_WEIGHT:
            raise ScriptRefused("the script is too costly to draw; it calls the noise functions too often")
        arguments = ast.arguments(
            posonlyargs=[], args=[ast.arg(f"v_{a.arg}") for a in given.args], vararg=None,
            kwonlyargs=[], kw_defaults=[], kwarg=None, defaults=[])
        built = ast.Module([ast.FunctionDef("_script", arguments, body, decorator_list=[])], type_ignores=[])
        code = compile(ast.fix_missing_locations(built), "<force field script>", "exec")
    except ScriptRefused:
        raise
    except SyntaxError as exc:
        raise ScriptRefused(f"syntax error: {exc.msg}", exc.lineno) from None
    except (RecursionError, MemoryError, ValueError):
        raise ScriptRefused("the script cannot be read; it may be nested too deeply") from None
    namespace = dict(_NAMESPACE)
    exec(code, namespace)  # defines _script, from the tree built above
    return namespace["_script"], builder.weight
