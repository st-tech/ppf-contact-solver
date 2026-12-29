# File: nodes/field.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Writes the forces of a graph as one force field script. No bpy here.
#
# A force is a formula of a point and a time, and the solver runs it at every
# vertex as the solve goes. So a value that reads Field Position, Field Time or
# the frame is not computed on Apply: it becomes a line of
# ``def eval(x, y, z, t)``, the script the Force Fields box takes. All else a
# force reads is computed on Apply and written into the script as a number.
#
# The script language has a fixed number of variables and a fixed depth of
# expression (frontend/_force_field_.py). So each number is one operation in a
# list, one used once is written inside its user, and a variable is used again
# once nothing below reads it.

from __future__ import annotations

import ast
import math
import operator

import numpy as np

from . import formula
from .catalog import FIELD, FRAME, OBJECT, VERTEX
from .graph import GraphError

# Of the script's 64 variables, 8 are its arguments and 3 its result.
MAX_VARIABLES = 50
_MAX_NESTING, _MAX_STACK = 10, 12
_MAX_SOURCE_BYTES = 200_000
_FLOAT_MAX = 3.4e38

_CALLS = {n: f"math.{n}({{0}})" for n in (
    "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "exp", "log", "sqrt", "floor", "ceil")}
_CALLS["abs"] = "abs({0})"
_MATH = {
    "SINE": "sin", "COSINE": "cos", "TANGENT": "tan", "SQRT": "sqrt", "EXP": "exp", "LOG": "log",
    "ABSOLUTE": "abs", "FLOOR": "floor", "CEIL": "ceil", "ROUND": "round", "SIGN": "sign",
    "NEGATE": "negate", "RADIANS": "radians", "DEGREES": "degrees", "ADD": "add", "SUBTRACT": "sub",
    "MULTIPLY": "mul", "DIVIDE": "div", "POWER": "pow", "MODULO": "mod", "MINIMUM": "min",
    "MAXIMUM": "max", "ATAN2": "atan2",
}
_BINARY = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul", ast.Div: "div", ast.Mod: "mod",
           ast.Pow: "pow", ast.FloorDiv: "floordiv"}
_PLAIN = {"add": operator.add, "sub": operator.sub, "mul": operator.mul, "div": operator.truediv}
_COMPARE = {"LESS": "<", "LESS_EQUAL": "<=", "GREATER": ">", "GREATER_EQUAL": ">="}
_COMPARE_AST = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "==", ast.NotEq: "!="}


class Program:
    """The operations of a script. A value is its place in the list; an equal
    operation is the same value."""

    def __init__(self):
        self.ops: list = []      # (text with {0}, {1}, ...; the values it reads)
        self.truth: set = set()  # the ones that are true or false
        self._numbers: dict = {}  # the ones known now
        self._seen: dict = {}

    def op(self, text: str, *args, truth=False) -> int:
        key = (text, args)
        if key not in self._seen:
            self._seen[key] = len(self.ops)
            self.ops.append(key)
            if truth:
                self.truth.add(self._seen[key])
        return self._seen[key]

    def const(self, value) -> int:
        value = float(value)
        if not math.isfinite(value) or abs(value) > _FLOAT_MAX:
            raise GraphError(f"a force needs finite numbers, and this is {value!r}")
        out = self.op(repr(value) if value >= 0 else f"({value!r})")
        self._numbers[out] = value
        return out

    def number(self, a: int) -> int:
        return self.op("(1.0 if {0} else 0.0)", a) if a in self.truth else a

    def true(self, a: int) -> int:
        return a if a in self.truth else self.op("({0} != 0.0)", a, truth=True)

    def compare(self, sign: str, a, b) -> int:
        return self.op(f"({{0}} {sign} {{1}})", self.number(a), self.number(b), truth=True)

    def join(self, word: str, a, b) -> int:
        return self.op(f"({{0}} {word} {{1}})", self.true(a), self.true(b), truth=True)

    def negated(self, a) -> int:
        return self.op("(not {0})", self.true(a), truth=True)

    def pick(self, test, a, b) -> int:
        return self.op("({1} if {0} else {2})", self.true(test), self.number(a), self.number(b))

    def f(self, name: str, *args) -> int:
        """A function of the graph's math, equal to NumPy's of the same name."""
        a = [self.number(v) for v in args]
        op, f, c = self.op, self.f, self.const
        if name in _CALLS:
            return op(_CALLS[name], *a)
        if name in _PLAIN:
            known = [self._numbers.get(v) for v in a]
            if None not in known and not (name == "div" and known[1] == 0.0):
                value = _PLAIN[name](*known)
                if math.isfinite(value) and abs(value) <= _FLOAT_MAX:
                    return c(value)
            if known[1] == {"mul": 1.0, "div": 1.0, "add": 0.0, "sub": 0.0}[name]:
                return a[0]
            if name in ("add", "mul") and known[0] == {"mul": 1.0, "add": 0.0}[name]:
                return a[1]
        if name in ("add", "sub", "mul", "div", "mod"):
            return op({"add": "({0} + {1})", "sub": "({0} - {1})", "mul": "({0} * {1})",
                       "div": "({0} / {1})", "mod": "({0} % {1})"}[name], *a)
        if name == "pow":
            return op("({0} * {0})", a[0]) if a[1] == c(2.0) else op("math.pow({0}, {1})", *a)
        if name == "floordiv":
            return f("floor", f("div", *a))
        if name in ("min", "max"):
            out = a[0]
            for b in a[1:]:
                out = op(f"{name}({{0}}, {{1}})", out, b)
            return out
        if name == "atan2":
            return op("math.atan2({0}, {1})", *a)
        if name == "negate":
            return op("(-{0})", *a)
        if name == "radians":
            return f("mul", a[0], c(math.pi / 180.0))
        if name == "degrees":
            return f("mul", a[0], c(180.0 / math.pi))
        if name == "sign":
            return op("((1.0 if {0} > 0.0 else 0.0) - (1.0 if {0} < 0.0 else 0.0))", a[0])
        if name == "round":  # a half goes to the even number
            up = f("floor", f("add", a[0], c(0.5)))
            tie = self.join("and", self.compare("==", f("sub", up, a[0]), c(0.5)),
                            self.compare("!=", f("mod", up, c(2.0)), c(0.0)))
            return self.pick(tie, f("sub", up, c(1.0)), up)
        if name == "clamp":
            low, high = (a + [c(0.0), c(1.0)][len(a) - 1:])[1:3]
            return f("min", f("max", a[0], low), high)
        if name == "lerp":
            return f("add", a[0], f("mul", f("sub", a[1], a[0]), a[2]))
        if name == "smooth":
            return f("mul", f("mul", a[0], a[0]), f("sub", c(3.0), f("mul", c(2.0), a[0])))
        if name == "smoothstep":
            t = f("div", f("sub", a[2], a[0]), f("sub", a[1], a[0]))
            return f("smooth", f("clamp", t))
        raise GraphError(f"{name}() cannot be used in a force")

    # -- Writing it -----------------------------------------------------------

    def source(self, results, title: str) -> str:
        """The script that returns the three values *results*."""
        results = [self.number(r) for r in results]
        order, uses = self._order(results)
        nesting, stack, lines = {}, {}, []
        reads: dict = {}   # the variables a value's text reads
        held: dict = {}    # value -> variable
        # A variable is freed after the last line that reads it, so the lines
        # are found first and named after.
        for v in order:
            text, args = self.ops[v]
            nesting[v] = 1 + max((nesting[a] for a in args), default=-1)
            stack[v] = max([1, *(at + stack[a] for at, a in enumerate(args))])
            reads[v] = [r for a in args for r in reads[a]]
            many = text.startswith(_VECTOR_CALL)
            if not args or text in _PART:
                continue
            if many or uses[v] > 1 or nesting[v] >= _MAX_NESTING or stack[v] >= _MAX_STACK:
                lines.append((v, reads[v]))
                nesting[v], stack[v] = 0, 1
                reads[v] = [v]
        last = {}
        for at, (_, read) in enumerate(lines):
            last.update(dict.fromkeys(read, at))
        last.update(dict.fromkeys((r for v in results for r in reads[v]), len(lines)))
        free = [f"v{i}" for i in range(MAX_VARIABLES)][::-1]

        def shown(v):
            if v in held:
                return held[v]
            text, args = self.ops[v]
            if text in _PART:
                return held[args[0]][_PART.index(text)]
            return text.format(*(shown(a) for a in args))

        body = []
        for at, (v, read) in enumerate(lines):
            text, args = self.ops[v]
            line = text.format(*(shown(a) for a in args))
            for r in set(read):
                if last[r] == at:
                    free += held[r] if isinstance(held[r], tuple) else [held[r]]
            needed = 3 if text.startswith(_VECTOR_CALL) else 1
            if len(free) < needed:
                raise GraphError(
                    f"this force keeps more than {MAX_VARIABLES} numbers at once, the most a script holds; "
                    "use fewer nodes, or reuse results less")
            names = tuple(free.pop() for _ in range(needed))
            held[v] = names if needed == 3 else names[0]
            body.append(f"    {', '.join(names)} = {line}")
        result = ", ".join(shown(r) for r in results)
        text = "\n".join([
            f"# {title}", "import math", "", "", "def eval(x, y, z, t):", *body, f"    return ({result})", ""])
        if len(text.encode()) > _MAX_SOURCE_BYTES:
            raise GraphError("this force is too long for a script; use fewer nodes")
        return text

    def _order(self, results) -> tuple:
        """What *results* need, each after what it reads, and how often each is read."""
        order, uses, done = [], {}, set()
        for root in results:
            uses[root] = uses.get(root, 0) + 1
            todo = [(root, False)]
            while todo:
                v, ready = todo.pop()
                if ready:
                    order.append(v)
                    continue
                if v in done:
                    continue
                done.add(v)
                text, args = self.ops[v]
                todo.append((v, True))
                for at, a in enumerate(args):
                    uses[a] = uses.get(a, 0) + text.count(f"{{{at}}}")
                todo += [(a, False) for a in reversed(args)]
        return order, uses


_VECTOR_CALL = "curl_noise("
_PART = ("{0}.x", "{0}.y", "{0}.z")


class _Writer:
    """Turns the nodes a force reads into a program."""

    def __init__(self, ev):
        self.ev, self.program = ev, Program()
        self.values: dict = {}   # (node, output) -> a value, or three for a vector
        self._time: dict = {}

    def compile(self, node_id: str, name: str):
        """The value at an input that a force reads."""
        todo = [s for s, _ in self.ev.view.sources.get((node_id, name), ()) if self._runs_later(s)]
        while todo:  # without recursion, as a graph may be a long chain
            at = todo[-1]
            if at in self.values:
                todo.pop()
                continue
            wanted = [s for i in self.ev.view.inputs(at) for s, _ in self.ev.view.sources.get((at, i), ())
                      if s not in self.values and self._runs_later(s)]
            if wanted:
                todo += wanted
                continue
            todo.pop()
            try:
                self.values[at] = self._node(at)
            except GraphError as exc:
                raise GraphError(exc.message, exc.node or at, exc.socket) from None
        return self.read(node_id, name)

    def _runs_later(self, node_id) -> bool:
        varies = self.ev.varies(node_id, "")
        # A value per vertex is also one per object, so the mesh is named first.
        for what in (VERTEX, OBJECT):
            if what in varies:
                self._refuse(node_id, what)
        return FIELD in varies or FRAME in varies

    def _refuse(self, node_id, what):
        """Say which node reads what a force has none of."""
        while True:
            deeper = [s for name in self.ev.view.inputs(node_id)
                      for s, _ in self.ev.view.sources.get((node_id, name), ()) if what in self.ev.varies(s, "")]
            if not deeper:
                break
            node_id = deeper[0]
        kind = self.ev.view.nodes[node_id]["type"]
        if kind == "expression":
            hint = "list x, y or z in Variables and wire Field Position in"
        elif what == VERTEX:
            hint = "use Field Position" if kind == "vertex_info" else (
                f"{self.ev.catalog.get(kind).label} is painted or measured on a mesh; "
                "use Field Position, or Field Noise for a pattern")
        else:
            hint = "use Object Transform to read where a named object is"
        raise GraphError(
            "a force acts at a point in space, so it cannot read "
            + {OBJECT: "an object", VERTEX: "a mesh"}[what] + f"; {hint}", node_id)

    def read(self, node_id, name):
        from .evaluate import Context

        view = self.ev.view
        socket = view.inputs(node_id)[name]
        sources = view.sources.get((node_id, name))
        if not sources or not self._runs_later(sources[0][0]):
            value = self.ev.input(node_id, name, Context())
            try:
                if socket.kind == "VECTOR":
                    return tuple(self.program.const(v) for v in np.asarray(value, float).reshape(3))
                return self.program.const(float(value))
            except GraphError as exc:
                raise GraphError(exc.message, node_id, name) from None
        source, output = sources[0]
        value = self.values[source][output]
        if socket.kind == "VECTOR":
            return value if isinstance(value, tuple) else (self.program.number(value),) * 3
        if isinstance(value, tuple):
            raise GraphError("a force cannot turn a vector into text or a number here", node_id, name)
        return self.program.true(value) if socket.kind == "BOOL" else value

    def _node(self, node_id) -> dict:
        view, p = self.ev.view, self.program
        kind, props = view.nodes[node_id]["type"], view.props(node_id)

        def read(name):
            return self.read(node_id, name)

        def each(name, *vectors):
            return tuple(p.f(name, *row) for row in zip(*vectors))

        if kind == "field_position":
            return {"position": tuple(p.op(axis) for axis in "xyz")}
        if kind == "field_time":
            return {"seconds": p.op("t")}
        if kind in ("float", "integer", "boolean", "vector", "graph_input", "graph_output"):
            return {"value": read("value")}
        if kind == "time":
            return self._clock()
        if kind == "keyframes":
            return {"value": self._keyframes(node_id, props)}
        if kind == "math":
            return {"value": p.f(_MATH[props["operation"]], *(read(n) for n in view.inputs(node_id)))}
        if kind == "expression":
            return {"value": self._formula(self.ev._formula(node_id), {n: read(n) for n in view.inputs(node_id)})}
        if kind == "combine_xyz":
            return {"vector": tuple(p.number(read(c)) for c in "xyz")}
        if kind == "separate_xyz":
            return dict(zip("xyz", read("vector")))
        if kind == "map_range":
            low = read("from_min")
            t = p.f("div", p.f("sub", read("value"), low), p.f("sub", read("from_max"), low))
            if props["clamp"]:
                t = p.f("clamp", t)
            if props["interpolation"] == "SMOOTH":
                t = p.f("smooth", t)
            return {"value": p.f("lerp", read("to_min"), read("to_max"), t)}
        if kind == "compare":
            a, b, op = read("a"), read("b"), props["operation"]
            if op in _COMPARE:
                return {"result": p.compare(_COMPARE[op], a, b)}
            # As numpy.isclose tells them apart.
            slack = p.f("add", p.const(1e-8), p.f("mul", p.const(1e-5), p.f("abs", b)))
            near = p.compare("<=", p.f("abs", p.f("sub", a, b)), slack)
            return {"result": near if op == "EQUAL" else p.negated(near)}
        if kind == "boolean_math":
            a = read("a")
            if props["operation"] == "NOT":
                return {"result": p.negated(a)}
            b = read("b")
            if props["operation"] == "XOR":
                return {"result": p.compare("!=", a, b)}
            return {"result": p.join(props["operation"].lower(), a, b)}
        if kind == "switch" and props["kind"] in ("FLOAT", "INT", "BOOL", "VECTOR"):
            test, on, off = read("switch"), read("on"), read("off")
            if props["kind"] == "VECTOR":
                return {"result": tuple(p.pick(test, a, b) for a, b in zip(on, off))}
            return {"result": p.pick(test, on, off)}
        if kind == "vector_math":
            return self._vector_math(props["operation"], read, each)
        if kind in ("field_noise", "field_curl_noise"):
            return self._noise(node_id, kind, read)
        label = self.ev.catalog.get(kind).label
        raise GraphError(f"{label} cannot be worked out inside a force", node_id)

    def _clock(self) -> dict:
        """The frame, the seconds and the progress that Time gives, from the
        solver's time: Time Scale sets how much playback a solver second is."""
        if not self._time:
            ev, p = self.ev, self.program
            scale = ev.world.time_scale(ev.setup.scene.get("parameters", {}))
            seconds = p.f("mul", p.op("t"), p.const(scale))
            passed = p.f("mul", seconds, p.const(ev.fps))
            self._time = {
                "seconds": seconds, "frame": p.f("add", p.const(ev.frame_start), passed),
                "progress": p.f("div", passed, p.const(max(1, ev.frame_count - 1)))}
        return self._time

    def _keyframes(self, node_id, props):
        from .evaluate import Context, parse_keys, parse_vector_keys

        text = self.ev.setting(node_id, "keys", Context())
        try:
            if props["kind"] == "FLOAT":
                return self._track(parse_keys(text), props["interpolation"])
            keys = parse_vector_keys(text)
        except ValueError as exc:
            raise GraphError(str(exc), node_id, "keys") from None
        return tuple(self._track([(f, v[axis]) for f, v in keys], props["interpolation"]) for axis in range(3))

    def _track(self, keys, interpolation) -> int:
        """One keyed number at the frame of the solve, as Evaluator._keyed reads
        it: the two keys around the frame are picked first and read between, so
        the script holds a few numbers however many keys there are."""
        p, frame = self.program, self._clock()["frame"]
        frames, values = [f for f, _ in keys], [v for _, v in keys]

        def of_segment(numbers, after=None) -> int:
            """``numbers[i]`` while the frame is before key i + 1, else *after*."""
            out = p.const(numbers[-1] if after is None else after)
            last = len(numbers) - (2 if after is None else 1)
            for i in range(last, -1, -1):
                # The comparison is written into the pick, not shared as a value.
                out = p.op(f"({{1}} if {{2}} < ({float(frames[i + 1])!r}) else {{0}})", out, p.const(numbers[i]), frame)
            return out

        if len(keys) == 1:
            return p.const(values[0])
        if interpolation == "HOLD":
            return of_segment(values[:-1], values[-1])
        first = of_segment(frames[:-1])
        span = of_segment([b - a for a, b in zip(frames, frames[1:])])
        t = p.f("clamp", p.f("div", p.f("sub", frame, first), span))
        if interpolation == "SMOOTH":
            t = p.f("smooth", t)
        return p.f("lerp", of_segment(values[:-1]), of_segment(values[1:]), t)

    def _vector_math(self, op, read, each) -> dict:
        p, a = self.program, read("a")

        def total(row):
            return p.f("add", p.f("add", row[0], row[1]), row[2])

        def length(v):
            return p.f("sqrt", total(each("mul", v, v)))

        if op == "SCALE":
            return {"vector": each("mul", a, (read("scale"),) * 3)}
        if op == "LENGTH":
            return {"value": length(a)}
        if op == "NORMALIZE":
            size = length(a)
            return {"vector": tuple(p.op("({0} / {1} if {1} > 0.0 else 0.0)", v, size) for v in a)}
        b = read("b")
        if op == "DOT":
            return {"value": total(each("mul", a, b))}
        if op == "DISTANCE":
            return {"value": length(each("sub", a, b))}
        if op == "CROSS":
            return {"vector": tuple(
                p.f("sub", p.f("mul", a[i], b[j]), p.f("mul", a[j], b[i])) for i, j in ((1, 2), (2, 0), (0, 1)))}
        return {"vector": each(_MATH[op], a, b)}

    def _noise(self, node_id, kind, read) -> dict:
        from .evaluate import Context

        p, view = self.program, self.ev.view
        at = read("position") if view.is_set(node_id, "position") else tuple(p.op(axis) for axis in "xyz")
        scale = read("scale")
        at = [p.f("mul", v, scale) for v in at]
        # The script takes octaves only as a number written in it.
        octaves, seed = (self.ev.setting(node_id, n, Context()) for n in ("octaves", "seed"))
        more = f"octaves={octaves}, seed={seed}"
        args = [*at]
        if view.sources.get((node_id, "speed")) or self.ev.setting(node_id, "speed", Context()):
            more += ", time={3}, frequency={4}"
            args += [p.op("t"), p.number(read("speed"))]
        if kind == "field_noise":
            return {"value": p.op(f"noise({{0}}, {{1}}, {{2}}, {more})", *args)}
        whole = p.op(f"{_VECTOR_CALL}{{0}}, {{1}}, {{2}}, {more})", *args)
        return {"vector": tuple(p.op(part, whole) for part in _PART)}

    def _formula(self, node, env) -> int:
        """A formula's syntax tree as operations, as formula._run computes it."""
        p = self.program
        if isinstance(node, ast.Constant):
            return p.const(node.value)
        if isinstance(node, ast.Name):
            if node.id in formula.CONSTANTS:
                return p.const(formula.CONSTANTS[node.id])
            return p.number(env[node.id] if node.id in env else self._clock()[node.id])
        if isinstance(node, ast.BinOp):
            return p.f(_BINARY[type(node.op)], self._formula(node.left, env), self._formula(node.right, env))
        if isinstance(node, ast.UnaryOp):
            value = self._formula(node.operand, env)
            if isinstance(node.op, ast.Not):
                return p.negated(value)
            return p.f("negate", value) if isinstance(node.op, ast.USub) else p.number(value)
        if isinstance(node, ast.BoolOp):
            word = "and" if isinstance(node.op, ast.And) else "or"
            out = self._formula(node.values[0], env)
            for value in node.values[1:]:
                out = p.join(word, out, self._formula(value, env))
            return p.true(out)
        if isinstance(node, ast.Compare):
            values = [self._formula(v, env) for v in (node.left, *node.comparators)]
            out = None
            for op, a, b in zip(node.ops, values, values[1:]):
                row = p.compare(_COMPARE_AST[type(op)], a, b)
                out = row if out is None else p.join("and", out, row)
            return out
        if isinstance(node, ast.IfExp):
            return p.pick(*(self._formula(v, env) for v in (node.test, node.body, node.orelse)))
        name = node.func.id
        if name in ("noise", "rand"):
            raise GraphError(f"{name}() cannot be used in a force; use the Field Noise node")
        args = [self._formula(a, env) for a in node.args]
        return p.pick(*args) if name == "where" else p.f(name, *args)


def script(ev, node_ids, title: str = "Made by the node graph. Apply writes it again.") -> str:
    """One script whose acceleration is the sum of these Force Script nodes'."""
    writer = _Writer(ev)
    total = None
    for node_id in node_ids:
        push = writer.compile(node_id, "acceleration")
        total = push if total is None else tuple(writer.program.f("add", a, b) for a, b in zip(total, push))
    try:
        return writer.program.source(total, title)
    except GraphError as exc:
        raise GraphError(exc.message, exc.node or node_ids[0], exc.socket) from None
