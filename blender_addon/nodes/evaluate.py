# File: nodes/evaluate.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Turns a node graph into a plain description of the setup. No bpy here: what
# the graph reads of the scene comes through a ``world`` object.
#
# A value is evaluated for one object at a time, so a value that reads the
# object gives each its own. Two objects of a group node whose settings come
# out alike share a dynamics group and two that differ get one each. A value
# that reads the frame becomes keyframes, and one that reads the vertex
# becomes a weight map: these are the forms in which the solver takes them. A
# force reads a point the solver chooses, so it becomes a script (nodes/field.py).

from __future__ import annotations

import fnmatch
import json
import keyword
from dataclasses import dataclass, field, replace
from functools import lru_cache

import numpy as np

from . import formula
from .catalog import CENTER_MODES, FIELD, FRAME, OBJECT, VERTEX, VALUE_KINDS, Catalog
from .graph import GraphError, View, bypassed, check_value, flattened, near, split_names

MAX_KEY_FRAMES = 20000


@dataclass(frozen=True)
class Context:
    """What a value is evaluated for."""

    object: str = ""
    index: int = 0
    count: int = 1
    frame: float | None = None
    vertex: bool = False


@dataclass
class Setup:
    """What a graph asks for. Everything is plain data, but for the vertex
    weights and pin indices, which are NumPy arrays."""

    groups: list = field(default_factory=list)
    scene: dict = field(default_factory=dict)
    actions: list = field(default_factory=list)
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    # (starting frame, object) once a read needed the timeline moved there.
    parked: tuple = ()
    # Names of the vertex groups and attributes the graph reads off meshes.
    read: set = field(default_factory=set)


@dataclass(frozen=True)
class Ref:
    """A material value not evaluated yet: a node's input, or a constant."""

    node: str
    socket: str
    value: object = None
    constant: bool = False


def simplified(keys: list, tolerance: float = 1e-6) -> list:
    """*keys* less those a straight line through the kept ones passes through."""
    if len(keys) < 3:
        return keys
    frames = np.array([k[0] for k in keys], float)
    values = np.array([np.atleast_1d(k[1]) for k in keys], float)
    slack = tolerance * max(1e-12, float(np.abs(values).max()))
    keep, spans = {0, len(keys) - 1}, [(0, len(keys) - 1)]
    while spans:
        a, b = spans.pop()
        if b - a < 2:
            continue
        t = ((frames[a + 1:b] - frames[a]) / (frames[b] - frames[a]))[:, None]
        off = np.abs(values[a] + (values[b] - values[a]) * t - values[a + 1:b]).max(axis=1)
        worst = int(off.argmax())
        if off[worst] > slack:
            middle = a + 1 + worst
            keep.add(middle)
            spans += [(a, middle), (middle, b)]
    return [keys[i] for i in sorted(keep)]


def parse_frames(text: str) -> list:
    """The frames of "30, 60-120:10"."""
    frames = set()
    for part in text.replace("\n", ",").split(","):
        part = part.strip()
        if not part:
            continue
        span, _, step = part.partition(":")
        first, dash, last = span.strip().partition("-")
        try:
            low, high = int(first), int(last) if dash else int(first)
            stride = int(step) if step else 1
        except ValueError:
            raise ValueError(f"'{part}' is not a frame or a range such as 60-120:10") from None
        if stride < 1 or high < low or (high - low) // stride > MAX_KEY_FRAMES:
            raise ValueError(f"'{part}' is not a usable range of frames")
        frames.update(range(low, high + 1, stride))
    return sorted(frames)


def parse_keys(text: str) -> list:
    """The ``(frame, value)`` pairs of "1: 0, 60: 1"."""
    return list(_read_keys(text))


# A schedule is evaluated once for each of its keys, and read whole each time.
@lru_cache(maxsize=32)
def _read_keys(text: str) -> tuple:
    keys = {}
    for part in text.replace("\n", ",").split(","):
        if not part.strip():
            continue
        frame, colon, value = part.partition(":")
        try:
            if not colon:
                raise ValueError
            at, number = float(frame), float(value)
        except ValueError:
            raise ValueError(f"'{part.strip()}' is not a frame and a value such as 60: 1") from None
        if at in keys:
            raise ValueError(f"frame {at:g} has two keys")
        keys[at] = number
    if not keys or not np.isfinite([*keys, *keys.values()]).all():
        raise ValueError("name at least one key, such as 1: 0, with finite numbers")
    return tuple(sorted(keys.items()))


def parse_vector_keys(text: str) -> list:
    """The ``(frame, (x, y, z))`` pairs of "1: 0 0 1, 60: 0 0 2"."""
    return list(_read_vector_keys(text))


@lru_cache(maxsize=32)
def _read_vector_keys(text: str) -> tuple:
    axes: list = [[], [], []]
    for part in text.replace("\n", ",").split(","):
        if not part.strip():
            continue
        frame, _, value = part.partition(":")
        numbers = value.split()
        if len(numbers) != 3:
            raise ValueError(f"'{part.strip()}' is not a frame and three numbers such as 60: 0 0 1")
        for axis, number in zip(axes, numbers):
            axis.append(f"{frame}:{number}")
    tracks = [parse_keys(",".join(axis)) for axis in axes]
    return tuple((f, tuple(track[at][1] for track in tracks)) for at, (f, _) in enumerate(tracks[0]))


def parse_each(parser, text: str) -> list:
    """The keys of *text* read one at a time by *parser*, so a frame keyed twice
    is read as two, which the key rows then take off. In frame order."""
    parts = text.replace("\n", ",").split(",")
    return sorted((parser(part)[0] for part in parts if part.strip()), key=lambda key: key[0])


def keyed_value(interpolation: str, keys: list, frame: float) -> float:
    """The value the ``(frame, number)`` *keys*, in frame order, have at *frame*."""
    frames, values = zip(*keys)
    if interpolation == "LINEAR":
        return float(np.interp(frame, frames, values))
    at = int(np.searchsorted(frames, frame, side="right")) - 1
    if at < 0:
        return values[0]
    if at >= len(keys) - 1 or interpolation == "HOLD":
        return values[at]
    t = (frame - frames[at]) / (frames[at + 1] - frames[at])
    return values[at] + (values[at + 1] - values[at]) * t * t * (3.0 - 2.0 * t)


_MATH = {
    "ADD": np.add, "SUBTRACT": np.subtract, "MULTIPLY": np.multiply, "DIVIDE": np.divide,
    "POWER": np.power, "MODULO": np.mod, "MINIMUM": np.minimum, "MAXIMUM": np.maximum,
    "ATAN2": np.arctan2, "SINE": np.sin, "COSINE": np.cos, "TANGENT": np.tan, "SQRT": np.sqrt,
    "EXP": np.exp, "LOG": np.log, "ABSOLUTE": np.abs, "FLOOR": np.floor, "CEIL": np.ceil,
    "ROUND": np.round, "SIGN": np.sign, "NEGATE": np.negative, "RADIANS": np.radians,
    "DEGREES": np.degrees,
}
_COMPARE = {
    "LESS": np.less, "LESS_EQUAL": np.less_equal, "GREATER": np.greater,
    "GREATER_EQUAL": np.greater_equal, "EQUAL": np.isclose,
    "NOT_EQUAL": lambda a, b: ~np.isclose(a, b),
}
_BOOLEAN = {"AND": np.logical_and, "OR": np.logical_or, "XOR": np.logical_xor}


def _column(vector, axis):
    return np.asarray(vector, float)[..., axis]


def _widen(vector, scalar):
    """*scalar* shaped to scale *vector*: one number per row, or one for all."""
    scalar = np.asarray(scalar, float)
    return scalar[..., None] if scalar.ndim else scalar


def convert(value, source: str, target: str):
    if source == target or target == "ANY" or source == "ANY" or value is None:
        return value
    if target == "STRING":
        if source == "VECTOR":
            return ", ".join(f"{v:g}" for v in value)
        return f"{float(value):g}" if source != "BOOL" else str(bool(value))
    if target == "VECTOR":
        value = np.asarray(value, float)
        return np.stack([value] * 3, axis=-1)
    if target == "BOOL":
        return np.asarray(value) != 0
    return np.asarray(value, float)


class Evaluator:
    def __init__(self, catalog: Catalog, doc: dict, world, library=None):
        self.catalog, self.world = catalog, world
        self.view = View(catalog, bypassed(catalog, flattened(catalog, doc, library or _no_library)))
        self.view.order()
        self.setup = Setup()
        self._varies: dict = {}
        self._cache: dict = {}
        self._formulas: dict = {}
        self._structures: dict = {}
        self._members: dict = {}  # In Objects node -> the objects it names
        self.frame_start, self.frame_count, self.fps = world.frame_range({})

    # -- What a value varies over --------------------------------------------

    def varies(self, node_id: str, output: str) -> frozenset:
        """What an output varies over, found from the links alone."""
        if node_id in self._varies:
            return self._varies[node_id]
        node = self.view.nodes[node_id]
        found = set(self.catalog.get(node["type"]).reads)
        if node["type"] == "expression":
            used = formula.names(self._formula(node_id))
            for names, what in ((formula.FRAME_NAMES, FRAME), (formula.VERTEX_NAMES, VERTEX),
                                (formula.OBJECT_NAMES, OBJECT)):
                if used & (names - set(self.view.inputs(node_id))):
                    found.add(what)
        if node["type"] == "random" and self.view.props(node_id)["domain"] == "VERTEX":
            found.add(VERTEX)
        for name in self.view.inputs(node_id):
            found |= self.input_varies(node_id, name)
        if VERTEX in found:
            found.add(OBJECT)
        self._varies[node_id] = frozenset(found)
        return self._varies[node_id]

    def input_varies(self, node_id, name) -> frozenset:
        out: frozenset = frozenset()
        for source, output in self.view.sources.get((node_id, name), ()):
            out |= self.varies(source, output)
        return out

    def _formula(self, node_id):
        if node_id not in self._formulas:
            text = self.view.props(node_id)["expression"]
            try:
                tree = formula.parse(text)
            except formula.FormulaError as exc:
                raise GraphError(str(exc), node_id) from None
            self._check_variables(node_id, tree)
            self._formulas[node_id] = tree
        return self._formulas[node_id]

    def _check_variables(self, node_id, tree):
        inputs = self.view.inputs(node_id)
        for name in inputs:
            if not name.isidentifier() or keyword.iskeyword(name) \
                    or name in formula.FUNCTIONS or name in formula.CONSTANTS:
                raise GraphError(
                    f"'{name}' cannot be a variable: a variable is one word, and not the name "
                    "of a function or a constant", node_id)
        builtin = formula.FRAME_NAMES | formula.VERTEX_NAMES | formula.OBJECT_NAMES
        used = formula.names(tree)
        # Every other name has an input, so what is left names a function.
        bare = sorted(used - builtin - set(inputs))
        if bare:
            raise GraphError(f"{bare[0]} is a function; call it, as in {bare[0]}(x)", node_id)
        listed = set(formula.listed_names(self.view.props(node_id)["variables"]))
        for name, socket in inputs.items():
            if name not in used or (node_id, name) in self.view.sources \
                    or self.view.nodes[node_id]["values"].get(name, socket.default):
                continue
            if name in builtin:
                self._warn(f"'{name}' is listed in Variables, so it is not the built-in {name}; "
                           "it is not wired and reads 0", node_id, name)
            elif name not in listed:
                self._warn(f"the formula reads {name}, which is not wired and is 0", node_id, name)

    def _warn(self, message, node_id, socket=""):
        row = GraphError(message, node_id, socket).report()
        if row not in self.setup.warnings:
            self.setup.warnings.append(row)

    # -- Values ----------------------------------------------------------------

    def input(self, node_id: str, name: str, ctx: Context):
        """The value at an input, unchecked for its limits."""
        socket = self.view.inputs(node_id)[name]
        sources = self.view.sources.get((node_id, name))
        if not sources:
            value = self.view.nodes[node_id]["values"].get(name, socket.default)
            return np.asarray(value, float) if socket.kind == "VECTOR" and value is not None else value
        source, output = sources[0]
        if socket.picks == "objects" and self.view.outputs(source)[output].kind == "OBJECTS":
            return self.objects(node_id, name, ctx)
        if not ctx.vertex and VERTEX in self.varies(source, output):
            # Said of this input, the one the value was wired into by mistake.
            raise GraphError(f"{node_id}.{name} takes one value per object, and the value wired into it differs "
                             "per vertex" + self._per_vertex_hint(node_id, name), node_id, name)
        kind = self.view.outputs(source)[output].kind if self.view.nodes[source]["type"] != "graph_output" \
            else self.view.props(source)["kind"]
        return convert(self.value(source, output, ctx, f"{node_id}.{name}"), kind, socket.kind)

    def _per_vertex_hint(self, node_id: str, name: str) -> str:
        """Where a per-vertex value like *name*'s goes instead."""
        sockets = self.view.inputs(node_id)
        others = [s.name for s in sockets.values() if s.mappable and s.kind == sockets[name].kind]
        if others:
            return (f"; a per-vertex value goes into {', '.join(repr(n) for n in others)} "
                    "(an input get_node_type marks per_vertex)")
        if self.view.nodes[node_id]["type"] == "pin" and name == "where":
            return ("; to pin vertices by it, set source to SELECTION and wire it into 'selection' "
                    "(an input get_node_type marks per_vertex)")
        return "; a value per vertex goes into an input get_node_type marks per_vertex"

    def value(self, node_id: str, output: str, ctx: Context, into: str = "what it drives"):
        """An output's value. *into* is the input it is read by, which a refusal names."""
        varies = self.varies(node_id, output)
        # The context less what this value does not read, so it is computed once.
        ctx = Context(
            *((ctx.object, ctx.index, ctx.count) if OBJECT in varies else ("", 0, 1)),
            ctx.frame if FRAME in varies else None, ctx.vertex if VERTEX in varies else False)
        if FIELD in varies:
            raise GraphError(f"this value exists only inside a force: it goes into a Force Script node, not {into}", node_id)
        if OBJECT in varies and not ctx.object:
            raise GraphError(f"this value differs per object, and nothing says which object {into} reads it for", node_id)
        if VERTEX in varies and not ctx.vertex:
            raise GraphError(f"this value differs per vertex, and {into} takes one value per object; "
                             "a value per vertex goes into an input get_node_type marks per_vertex", node_id)
        if FRAME in varies and ctx.frame is None:
            raise GraphError(f"this value changes with time, and {into} takes one that does not", node_id)
        key = (node_id, ctx)
        if key not in self._cache:
            try:
                with np.errstate(all="ignore"):
                    self._cache[key] = self._compute(node_id, ctx)
            except GraphError as exc:
                if exc.node:
                    raise
                raise GraphError(exc.message, node_id, exc.socket) from None
        result = self._cache[key]
        return result[output]

    def _compute(self, node_id, ctx) -> dict:
        node = self.view.nodes[node_id]
        kind, props = node["type"], self.view.props(node_id)

        def read(name):
            return self.input(node_id, name, ctx)

        if kind in ("float", "integer", "boolean", "vector", "text", "graph_input", "graph_output"):
            return {"value": read("value")}
        if kind == "math":
            args = [np.asarray(read(n), float) for n in self.view.inputs(node_id)]
            return {"value": _MATH[props["operation"]](*args)}
        if kind == "vector_math":
            return self._vector_math(props["operation"], read)
        if kind == "expression":
            tree = self._formula(node_id)
            env = {n: read(n) for n in self.view.inputs(node_id)}
            for name in formula.names(tree) - set(env):
                env[name] = self._builtin(node_id, name, ctx)
            return {"value": formula.evaluate(tree, env)}
        if kind == "combine_xyz":
            return {"vector": np.stack(np.broadcast_arrays(*(np.asarray(read(c), float) for c in "xyz")), axis=-1)}
        if kind == "separate_xyz":
            vector = read("vector")
            return {c: _column(vector, i) for i, c in enumerate("xyz")}
        if kind == "map_range":
            low, high = read("from_min"), read("from_max")
            t = (np.asarray(read("value"), float) - low) / (np.asarray(high, float) - low)
            if props["clamp"]:
                t = np.clip(t, 0.0, 1.0)
            if props["interpolation"] == "SMOOTH":
                t = t * t * (3.0 - 2.0 * t)
            start = read("to_min")
            return {"value": start + (np.asarray(read("to_max"), float) - start) * t}
        if kind == "compare":
            return {"result": _COMPARE[props["operation"]](read("a"), read("b"))}
        if kind == "match_text":
            try:
                patterns = split_names(read("pattern"))
            except ValueError as exc:
                raise GraphError(str(exc), node_id, "pattern") from None
            return {"result": any(fnmatch.fnmatchcase(read("text"), p) for p in patterns)}
        if kind == "in_objects":
            if node_id not in self._members:
                self._members[node_id] = frozenset(self.objects(node_id, "objects"))
            return {"result": ctx.object in self._members[node_id]}
        if kind == "boolean_math":
            a = np.asarray(read("a")) != 0
            return {"result": ~a if props["operation"] == "NOT"
                    else _BOOLEAN[props["operation"]](a, np.asarray(read("b")) != 0)}
        if kind == "switch":
            chosen = np.asarray(read("switch"))
            if chosen.ndim == 0:
                return {"result": read("on" if chosen else "off")}
            if props["kind"] in ("STRING", "ANY"):
                raise GraphError("text cannot differ per vertex", node_id, "switch")
            if props["kind"] == "VECTOR":
                chosen = chosen[:, None]
            return {"result": np.where(chosen, read("on"), read("off"))}
        if kind == "image_texture":
            return {"value": self.world.image(
                ctx.object, read("image"), read("uv_map"), props["channel"], props["outside"] == "REPEAT")}
        if kind == "object_transform":
            location, axes = self.world.transform(read("object"))
            return {"location": location, "x_axis": axes[0], "y_axis": axes[1], "z_axis": axes[2]}
        if kind == "uv":
            corner = self.world.uv(ctx.object, read("uv_map"))
            return {"u": corner[:, 0], "v": corner[:, 1]}
        if kind == "distance":
            return {"distance": self.world.distance(ctx.object, read("object"), props["to"] == "SURFACE")}
        if kind == "open_edge_distance":
            return {"distance": self.world.open_edge_distance(ctx.object)}
        if kind == "random":
            seed = float(read("seed"))
            cell = self.world.name_seed(ctx.object)
            if props["domain"] == "VERTEX":
                count = self.world.vertex_count(ctx.object)
                draw = formula._hash01(np.arange(count), cell, int(seed))
            else:
                draw = formula._hash01(cell, int(seed))
            low = read("minimum")
            return {"value": low + (np.asarray(read("maximum"), float) - low) * draw}
        if kind == "format_text":
            try:
                text = str(read("text")).format(
                    a=float(read("a")), b=float(read("b")), name=ctx.object, index=ctx.index)
            except (KeyError, IndexError, ValueError, AttributeError) as exc:
                raise GraphError(f"the text cannot be filled in: {exc}", node_id, "text") from None
            return {"text": text}
        if kind == "object_info":
            info = self.world.object_info(ctx.object)
            return {"name": ctx.object, "index": ctx.index, "count": ctx.count,
                    "location": np.asarray(info["location"], float),
                    "dimensions": np.asarray(info["dimensions"], float),
                    "vertex_count": info["vertex_count"]}
        if kind == "object_property":
            value = self.world.custom_property(ctx.object, read("name"))
            if value is None:
                return {"value": read("missing")}
            if props["kind"] != "STRING":
                rows = value if isinstance(value, (list, tuple)) else [value]
                if len(rows) != (3 if props["kind"] == "VECTOR" else 1) or not all(
                        isinstance(v, (bool, int, float)) for v in rows):
                    raise GraphError(
                        f"'{read('name')}' of {ctx.object} is {value!r}, not a {props['kind'].lower()}", node_id)
                value = np.asarray(value, float)
            return {"value": value if props["kind"] != "STRING" else str(value)}
        if kind == "vertex_info":
            points, normals = self.world.vertices(ctx.object)
            return {"position": points, "normal": normals, "index": np.arange(len(points)),
                    "count": len(points), "bounds": _in_bounds(points)}
        if kind == "vertex_attribute":
            count = self.world.vertex_count(ctx.object)
            self.setup.read.add(read("name"))
            values = self.world.attribute(ctx.object, read("name"))
            if values is None:
                missing = float(read("missing"))
                self._warn(f"{ctx.object} has no vertex group or float attribute '{read('name')}', "
                           f"so each of its vertices reads {missing:g}", node_id, "name")
                values = np.full(count, missing)
            return {"value": values}
        if kind == "time":
            frame = float(ctx.frame)
            return {"frame": frame, "seconds": (frame - self.frame_start) / self.fps,
                    "progress": (frame - self.frame_start) / max(1, self.frame_count - 1)}
        if kind == "scene_info":
            return {"frame_start": self.frame_start, "frame_count": self.frame_count, "fps": self.fps}
        if kind == "keyframes":
            keyed, text = props["interpolation"], read("keys")
            if props["kind"] == "FLOAT":
                return {"value": self._keyed(node_id, keyed, text, ctx.frame)}
            try:
                keys = parse_vector_keys(text)
            except ValueError as exc:
                raise GraphError(str(exc), node_id, "keys") from None
            return {"value": np.array([
                self._keyed(node_id, keyed, ",".join(f"{f}:{v[axis]!r}" for f, v in keys), ctx.frame)
                for axis in range(3)])}
        raise GraphError(f"a {kind} node gives no value", node_id)

    def _vector_math(self, op, read):
        a = np.asarray(read("a"), float)
        if op == "SCALE":
            return {"vector": a * _widen(a, read("scale"))}
        if op == "LENGTH":
            return {"value": np.linalg.norm(a, axis=-1)}
        if op == "NORMALIZE":
            length = np.linalg.norm(a, axis=-1, keepdims=True)
            return {"vector": np.divide(a, length, out=np.zeros_like(a), where=length > 0)}
        b = np.asarray(read("b"), float)
        if op == "DOT":
            return {"value": (a * b).sum(axis=-1)}
        if op == "DISTANCE":
            return {"value": np.linalg.norm(a - b, axis=-1)}
        if op == "CROSS":
            return {"vector": np.cross(a, b)}
        return {"vector": _MATH[op](a, b)}

    def _keyed(self, node_id, interpolation, text, frame):
        try:
            keys = parse_keys(text)
        except ValueError as exc:
            raise GraphError(str(exc), node_id, "keys") from None
        return keyed_value(interpolation, keys, frame)

    def _builtin(self, node_id, name, ctx):
        if name in formula.FRAME_NAMES:
            return ctx.frame if name == "frame" else (ctx.frame - self.frame_start) / self.fps
        if name in formula.OBJECT_NAMES:
            return float(getattr(ctx, name))
        points, normals = self.world.vertices(ctx.object)
        if name == "i":
            return np.arange(len(points), dtype=float)
        if name in "xyz":
            return points[:, "xyz".index(name)]
        if name in "uvw":
            return _in_bounds(points)[:, "uvw".index(name)]
        return normals[:, "xyz".index(name[1])]

    # -- Checked values ----------------------------------------------------------

    def setting(self, node_id, name, ctx):
        """The value an input holds for *ctx*, within its limits, as plain data."""
        socket = self.view.inputs(node_id)[name]
        value = plain(socket, self.input(node_id, name, ctx), node_id)
        if (value is None and not socket.optional and socket.default is None
                and socket.kind in ("FLOAT", "INT", "BOOL", "VECTOR") and self.view.nodes[node_id]["type"] != "action"):
            raise GraphError(f"give it its {name}", node_id, name)
        return value

    def settings(self, node_id, ctx, skip=()) -> dict:
        """Every value input of a node that is set or always present."""
        out = {}
        for name, socket in self.view.inputs(node_id).items():
            if name in skip or socket.kind not in VALUE_KINDS:
                continue
            if socket.optional and not self.view.is_set(node_id, name):
                continue
            out[name] = self.setting(node_id, name, ctx)
        return out

    def sampled(self, node_id, name, ctx) -> list:
        """An input over the solve, as the fewest ``[frame, value]`` keys whose
        straight lines pass through its value at every frame."""
        if self.frame_count > MAX_KEY_FRAMES:
            raise GraphError(f"a value that changes with time needs {MAX_KEY_FRAMES} frames or fewer", node_id, name)
        keys = simplified([
            [f, self.setting(node_id, name, replace(ctx, frame=float(f)))]
            for f in range(self.frame_start, self.frame_start + self.frame_count)
        ])
        # The last key holds, so one that repeats the key before it says nothing.
        while len(keys) > 2 and keys[-1][1] == keys[-2][1]:
            keys.pop()
        return keys

    # -- Structure -----------------------------------------------------------------

    def linked(self, node_id, name, ctx) -> list:
        """The structures wired to an input, in link order."""
        out = []
        for source, output in self.view.sources.get((node_id, name), ()):
            out += self.structure(source, output, ctx)
        return out

    def structure(self, node_id, output, ctx) -> list:
        node = self.view.nodes[node_id]
        if node.get("mute"):
            return []
        kind = node["type"]
        if kind in ("graph_input", "graph_output"):
            return self.linked(node_id, "value", ctx)
        if kind == "switch":
            return self.linked(node_id, "on" if self.setting(node_id, "switch", ctx) else "off", ctx)
        key = (node_id, ctx)
        if key not in self._structures:
            self._structures[key] = _STRUCTURES[kind](self, node_id, ctx)
        return self._structures[key]

    def objects(self, node_id, name, ctx=Context()) -> list:
        return list(dict.fromkeys(self.linked(node_id, name, ctx)))

    # -- The whole graph -------------------------------------------------------------

    def run(self) -> Setup:
        setup = self.setup
        outputs = self.view.of_type("output")
        if len(outputs) != 1:
            setup.errors.append(GraphError(
                f"a graph needs exactly one Solver Output node, and this has {len(outputs)}").report())
            return setup
        output = outputs[0]
        if self.view.nodes[output].get("mute"):
            setup.errors.append(GraphError(
                "the Solver Output node is muted, so nothing is applied; unmute it", output).report())
            return setup
        # The scene first: its frame range is what a value over time is sampled on.
        # Force field targets name groups, whose values are sampled on it too.
        scene = self.view.sources.get((output, "scene"), ())
        for source, socket in sorted(scene, key=lambda end: self._scene_rank(end[0])):
            self._collect(self._scene_part, source, socket)
        self._collect(self._force_script)
        self._cache.clear()
        for source, socket in self.view.sources.get((output, "groups"), ()):
            self._collect(lambda s, o: setup.groups.extend(self.structure(s, o, Context())), source, socket)
        self._collect(self._actions, output, "actions")
        self._unshared()
        self._unused()
        return setup

    def _unused(self):
        """Warn of each node whose result nothing reads: it, and what feeds only
        it, do nothing. Muted nodes are off on purpose."""
        todo = self.view.of_type("output") + self.view.of_type("graph_output")
        reached: set = set()
        while todo:
            node = todo.pop()
            if node in reached:
                continue
            reached.add(node)
            for name in self.view.inputs(node):
                todo += [s for s, _ in self.view.sources.get((node, name), ())]
        feeding = {s for sources in self.view.sources.values() for s, _ in sources}
        for node_id, node in self.view.nodes.items():
            if node_id not in reached and node_id not in feeding and not node.get("mute") \
                    and "/" not in node_id:
                self.setup.warnings.append(GraphError(
                    "does not reach Solver Output, so it does nothing", node_id).report())

    def _collect(self, work, *args):
        try:
            work(*args)
        except GraphError as exc:
            row = exc.report()
            if row not in self.setup.errors:
                self.setup.errors.append(row)

    def _scene_rank(self, node_id) -> int:
        found, todo = set(), [node_id]
        while todo:
            node = todo.pop()
            if node in found:
                continue
            found.add(node)
            for name in self.view.inputs(node):
                todo += [s for s, _ in self.view.sources.get((node, name), ())]
        kinds = {self.view.nodes[n]["type"] for n in found}
        return 0 if "scene_settings" in kinds else 2 if "group" in kinds else 1

    def _scene_part(self, source, socket):
        for part in self.structure(source, socket, Context()):
            _merge_scene(self.setup.scene, part)

    def _force_script(self):
        """All the forces as one script, since a scene has one."""
        from .field import script

        forces = self.setup.scene.pop("forces", None)
        if not forces:
            return
        both = {"script_text", "script_source"} & set(self.setup.scene.get("force_field", {}))
        if both:
            raise GraphError(
                "a scene has one force script, and Force Fields names another; "
                f"take {' and '.join(sorted(both))} off it", forces[0])
        self.setup.scene["force_script"] = script(self, list(dict.fromkeys(forces)))

    def _unshared(self):
        """An object belongs to one group, so a second claim is an error."""
        owner = {}
        for group in self.setup.groups:
            for row in group["objects"]:
                name = row["name"]
                if name in owner:
                    self.setup.errors.append(GraphError(
                        f"object '{name}' is also in group node {owner[name]}; an object belongs to one group",
                        group["node"], "objects").report())
                owner.setdefault(name, group["node"])

    def _actions(self, output, socket):
        done: dict = {}

        def visit(node_id):
            if node_id in done:
                return
            done[node_id] = None
            for source, _ in self.view.sources.get((node_id, "after"), ()):
                visit(source)
            node, props = self.view.nodes[node_id], self.view.props(node_id)
            if node.get("mute"):
                return
            args = self.settings(node_id, Context())
            if node["type"] == "action":
                if not props["tool"]:
                    raise GraphError("choose a tool", node_id)
                # A text input holds "" until it is given.
                missing = [n for n, s in self.view.inputs(node_id).items()
                           if s.kind in VALUE_KINDS and not s.optional
                           and (args.get(n) is None or s.default is None and args.get(n) == "")]
                if missing:
                    raise GraphError(f"{props['tool']} needs {', '.join(missing)}", node_id, missing[0])
                for name, spec in self.view.inputs(node_id).items():
                    named = [args.get(name)] if spec.picks == "object" else \
                        args.get(name) if spec.picks == "objects" else ()
                    for obj in named if isinstance(named, (list, tuple)) else split_names(named or ""):
                        if obj and not self.world.has_object(obj):
                            raise GraphError(f"the scene has no object '{obj}'", node_id, name)
                # What the tool would refuse when its step runs, refused before the first.
                for name, value in args.items():
                    if value is not None:
                        wrong = self.catalog.facts.argument_error(props["tool"], name, value)
                        if wrong:
                            raise GraphError(wrong, node_id, name)
            self.setup.actions.append({
                "node": node_id, "kind": node["type"], "tool": props.get("tool", ""),
                "until": props.get("until", ""), "args": args})

        for source, _ in self.view.sources.get((output, socket), ()):
            visit(source)


def _no_library(name):
    raise GraphError(f"there is no graph named '{name}'")


def _in_bounds(points):
    low = points.min(axis=0) if len(points) else np.zeros(3)
    size = (points.max(axis=0) - low) if len(points) else np.ones(3)
    return np.divide(points - low, size, out=np.zeros_like(points), where=size > 0)


def plain(socket, value, node_id):
    """An evaluated value as plain data, held to its socket's limits."""
    if value is None:
        return None
    if isinstance(value, (np.ndarray, np.generic)):
        if value.ndim > (1 if socket.kind == "VECTOR" else 0):
            raise GraphError("this takes one value per object, and the value differs per vertex", node_id, socket.name)
        value = value.tolist()
    if socket.kind == "INT" and isinstance(value, float):
        if not np.isfinite(value):
            raise GraphError(f"expected a finite number, got {value!r}", node_id, socket.name)
        value = int(round(value))
    if socket.kind == "BOOL":
        value = bool(value)
    if socket.kind == "FLOAT" and isinstance(value, bool):
        value = float(value)
    return check_value(socket, value, node_id)


def _merge_scene(scene: dict, part: dict) -> None:
    """Later parts win for a setting; lists join."""
    for key, value in part.items():
        if isinstance(value, dict):
            scene.setdefault(key, {}).update(value)
        else:
            scene.setdefault(key, []).extend(value)


# ---------------------------------------------------------------------------
# Structure nodes: each answers a list for a context
# ---------------------------------------------------------------------------


def _objects(ev, node_id, ctx):
    names = ev.setting(node_id, "names", ctx)
    missing = [n for n in names if not ev.world.has_object(n)]
    if missing:
        raise GraphError(f"no such object: {', '.join(missing)}{near(missing[0], ev.world.scene_objects())}",
                         node_id, "names")
    return names


def _collection_objects(ev, node_id, ctx):
    name = ev.setting(node_id, "collection", ctx)
    names = ev.world.collection_objects(name, ev.setting(node_id, "recursive", ctx))
    if names is None:
        raise GraphError(f"no collection is named '{name}'", node_id, "collection")
    return names


def _find_objects(ev, node_id, ctx):
    pattern = ev.setting(node_id, "pattern", ctx)
    return [n for n in ev.world.scene_objects() if fnmatch.fnmatchcase(n, pattern)]


def _filter_objects(ev, node_id, ctx):
    names = ev.objects(node_id, "objects", ctx)
    return [n for i, n in enumerate(names)
            if ev.setting(node_id, "keep", Context(n, i, len(names)))]


def _combine_objects(ev, node_id, ctx):
    a, b = ev.objects(node_id, "a", ctx), ev.objects(node_id, "b", ctx)
    op = ev.view.props(node_id)["operation"]
    if op == "UNION":
        return list(dict.fromkeys(a + b))
    b = set(b)
    return [n for n in a if (n in b) == (op == "INTERSECT")]


def _material(ev, node_id, ctx):
    values = {}
    for base in ev.linked(node_id, "base", ctx):
        if base["type"] not in (None, ev.view.props(node_id)["object_type"]):
            raise GraphError(f"the base material is for {base['type']}", node_id, "base")
        values = dict(base["values"])
        locks = base["locks"]
        painted = base.get("painted", ())
        break
    else:
        locks = painted = ()
    for name, socket in ev.view.inputs(node_id).items():
        if name != "base" and ev.view.is_set(node_id, name):
            values[name] = Ref(node_id, name)
    props = ev.view.props(node_id)
    return [{"type": props["object_type"], "values": values, "locks": tuple(locks),
             "painted": painted, "samples": props["map_samples"]}]


def _material_preset(ev, node_id, ctx):
    name = ev.setting(node_id, "preset", ctx)
    found = ev.world.preset(name)
    if found is None:
        raise GraphError(f"no material preset is named '{name}'; list_material_presets names them", node_id, "preset")
    object_type, values = found
    return [{"type": object_type, "locks": (), "samples": 16,
             "values": {k: Ref(node_id, k, v, True) for k, v in values.items()}}]


def _weight_map(ev, node_id, ctx):
    """A material map read from weights the meshes hold, as the panel's Add
    Map makes one, with its later samples."""
    rows = ev.linked(node_id, "material", ctx)
    if not rows:
        raise GraphError("wire a material in", node_id, "material")
    values = ev.settings(node_id, ctx)
    for name in ("parameter", "source_name"):
        if not values.get(name):
            raise GraphError(f"give the map its {name}", node_id, name)
    if values.get("target_value") is None:
        raise GraphError("give the map its target_value", node_id, "target_value")
    painted = rows[0].get("painted", ())
    if any(m["parameter"] == values["parameter"] for m in painted):
        raise GraphError(f"the material already has a map of {values['parameter']}", node_id, "parameter")
    item = {"parameter": values["parameter"], "source_type": values["source_type"],
            "source_name": values["source_name"], "target": values["target_value"],
            "samples": map_sample_rows(values.get("samples"), values["source_type"], node_id), "node": node_id}
    return [{**rows[0], "painted": (*painted, item)}]


def map_sample_rows(given, source_type, node_id) -> list:
    """``[[frame, name, source type], ...]`` by frame, from the list or JSON
    text of a Weight Map node's samples."""
    wrong = GraphError('samples are [frame, name] or [frame, name, source type] rows, such as '
                       '[[24, "Wet"], [48, "Dry", "ATTRIBUTE"]]', node_id, "samples")
    if given in (None, "", []):
        return []
    if isinstance(given, str):
        try:
            given = json.loads(given)
        except ValueError:
            raise wrong from None
    rows = []
    if not isinstance(given, (list, tuple)):
        raise wrong
    for row in given:
        if not (isinstance(row, (list, tuple)) and len(row) in (2, 3) and type(row[0]) is int
                and isinstance(row[1], str) and row[1]):
            raise wrong
        kind = row[2] if len(row) == 3 else source_type
        if kind not in ("VERTEX_GROUP", "ATTRIBUTE"):
            raise wrong
        rows.append([row[0], row[1], kind])
    rows.sort()
    if len({r[0] for r in rows}) != len(rows):
        raise GraphError("two samples are at the same frame", node_id, "samples")
    return rows


def _lock_material(ev, node_id, ctx):
    rows = ev.linked(node_id, "material", ctx)
    if not rows:
        raise GraphError("wire a material in", node_id, "material")
    names = _padlocks(ev, node_id, rows[0]["type"], ev.setting(node_id, "parameters", ctx))
    return [{**rows[0], "locks": tuple(sorted({*rows[0]["locks"], *names}))}]


def _padlocks(ev, node_id, object_type, names) -> list:
    """The lockable properties *names* stand for, each written as its property
    name or as the label its socket has, in any case."""
    lockable = ev.catalog.facts.lockable()
    settings = ev.catalog.facts.material(object_type) if object_type else {}
    known = {n.casefold(): n for n in lockable}
    offered = []
    for name, info in settings.items():
        if name not in lockable:
            continue
        label = info["schema"].get("ui", {}).get("label", name)
        offered.append(label)
        known[label.casefold()] = name
        known[label.partition(" (")[0].casefold()] = name  # without its unit
    unknown = [n for n in names if n.casefold() not in known]
    if unknown:
        raise GraphError(
            f"no padlock for {', '.join(unknown)}; " + (
                f"the padlocks are {', '.join(offered)}" if offered else "give the property name, such as friction"),
            node_id, "parameters")
    found = [known[n.casefold()] for n in names]
    foreign = [n for n in found if object_type and n not in settings]
    if foreign:
        ev._warn(f"the padlock of {', '.join(foreign)} has no effect on a {object_type} material",
                 node_id, "parameters")
    return found


def _setting_node(ev, node_id, ctx):
    if not ev.setting(node_id, "where", ctx):
        return []
    node = ev.view.nodes[node_id]
    moving = [n for n, s in ev.view.inputs(node_id).items() if s.animatable and FRAME in ev.input_varies(node_id, n)]
    values = ev.settings(node_id, ctx, skip=("where", *moving))
    for name in moving:
        values[f"{name}_keys"] = ev.sampled(node_id, name, ctx)
    if node["type"] in ("static_operation", "collision_window"):
        _check_window(node_id, values)
    if node["type"] == "velocity":
        moves = values.get("enable_translational", True) and values.get("speed")
        if not moves and not values.get("angular_speed"):
            row = GraphError(f"speed and angular speed are 0, so this sets the object at rest at frame "
                             f"{values.get('frame')}", node_id, "speed").report()
            if row not in ev.setup.warnings:
                ev.setup.warnings.append(row)
    return [{"kind": node["type"], "node": node_id, **ev.view.props(node_id), "values": values}]


def _pin(ev, node_id, ctx):
    if not ev.setting(node_id, "where", ctx):
        return []
    indices = None
    curve = ev.world.is_curve(ctx.object)
    # A node makes no pin on a curve, so the refusals name the tool that does.
    make = (f"add_pin_vertex_group makes one from control point indices, once Apply has put "
            f"{ctx.object} in its group")
    if ev.view.props(node_id)["source"] == "SELECTION":
        if curve:
            raise GraphError(f"{ctx.object} is a curve, which has no value per vertex to select by; set source "
                             f"to VERTEX_GROUP and name its pin. {make}", node_id, "selection")
        chosen = np.asarray(ev.input(node_id, "selection", replace(ctx, vertex=True)))
        count = ev.world.vertex_count(ctx.object)
        indices = np.flatnonzero(np.broadcast_to(chosen != 0, (count,)))
        if not len(indices):
            ev.setup.warnings.append(GraphError(
                f"the selection holds no vertex of {ctx.object}, so nothing is pinned there", node_id, "selection").report())
            return []
        group = "Node " + node_id
    else:
        group = ev.setting(node_id, "vertex_group", ctx)
        if not ev.world.has_vertex_group(ctx.object, group):
            if curve:
                raise GraphError(f"{ctx.object} has no pin '{group}'; {make}. Use Where to skip an object",
                                 node_id, "vertex_group")
            raise GraphError(f"{ctx.object} has no vertex group '{group}'; use Where to skip an object", node_id, "vertex_group")
    operations = ev.linked(node_id, "operations", ctx)
    if len({o["op_type"] == "TORQUE" for o in operations}) > 1:
        raise GraphError("a pin with a TORQUE operation takes no other kind", node_id, "operations")
    settings = ev.settings(node_id, ctx, skip=("where", "vertex_group", "selection"))
    _pin_switches(ev, node_id, settings)
    if operations and settings.get("follow_surface"):
        raise GraphError("a pin that follows a surface takes no operation", node_id, "operations")
    return [{"node": node_id, "object": ctx.object, "vertex_group": group, "indices": indices,
             "settings": settings, "operations": operations}]


# The pin settings behind each checkbox, which the tool refuses while it is off.
PIN_SWITCHES = {"use_pull": ("pull_strength",), "use_pin_duration": ("pin_duration",)}


def _pin_switches(ev, node_id, settings):
    """A value given without its checkbox turns it on. One whose checkbox the
    graph turns off is not written."""
    for switch, names in PIN_SWITCHES.items():
        for name in names:
            if name not in settings:
                continue
            if settings.setdefault(switch, True):
                continue
            del settings[name]
            ev._warn(f"{name} has no effect while {switch} is off", node_id, name)


def _check_window(node_id, values):
    start, end = values.get("frame_start"), values.get("frame_end")
    if start is not None and end is not None and end <= start:
        raise GraphError(f"frame_end must be after frame_start, and the window is [{start}-{end}]",
                         node_id, "frame_end")


def _check_centers(node_id, values):
    """The add-on takes the one center input the center mode reads. With no
    mode, a single center input picks it."""
    for prefix in ("spin", "scale"):
        mode = values.get(f"{prefix}_center_mode")
        if mode == "VERTEX" and values.get(f"{prefix}_center_vertex", -1) < 0:
            raise GraphError(f"{prefix}_center_mode is VERTEX and {prefix}_center_vertex names no vertex; pick one",
                             node_id, f"{prefix}_center_vertex")
        given = [(f"{prefix}_{suffix}", read_by) for suffix, read_by in CENTER_MODES.items()
                 if values.get(f"{prefix}_{suffix}") is not None]
        if mode is None and len(given) > 1:
            raise GraphError(f"{' and '.join(n for n, _ in given)} belong to different center modes; keep one",
                             node_id, given[1][0])
        for name, read_by in given:
            if mode is not None and mode != read_by:
                raise GraphError(f"{name} is read only while {prefix}_center_mode is {read_by}, and it is {mode}",
                                 node_id, name)


def _pin_operation(ev, node_id, ctx):
    values = ev.settings(node_id, ctx)
    _check_window(node_id, values)
    _check_centers(node_id, values)
    return [{"op_type": ev.view.props(node_id)["op_type"], **values}]


def _group(ev, node_id, ctx):
    names = ev.objects(node_id, "objects", ctx)
    object_type = ev.view.props(node_id)["object_type"]
    if not names:
        ev.setup.warnings.append(GraphError("the group has no objects, so it is not made", node_id, "objects").report())
        return []
    buckets: dict = {}
    for i, name in enumerate(names):
        at = Context(name, i, len(names))
        materials = ev.linked(node_id, "material", at)
        material = materials[0] if materials else {
            "type": object_type, "values": {}, "locks": (), "painted": (), "samples": 16}
        if material["type"] not in (None, object_type):
            raise GraphError(f"the material is for {material['type']} and the group is {object_type}", node_id, "material")
        look = ev.settings(node_id, at)
        values, keys, mapped = {}, {}, {}
        facts = ev.catalog.facts.material(object_type)
        for prop, ref in material["values"].items():
            if ref.constant:
                values[prop] = ref.value
                continue
            varies = ev.input_varies(ref.node, ref.socket)
            socket = ev.view.inputs(ref.node)[ref.socket]
            if FRAME in varies and not socket.animatable:
                raise GraphError(f"{prop} cannot change with time on a {object_type} group", ref.node, ref.socket)
            if VERTEX in varies:
                if not socket.mappable:
                    raise GraphError(f"{prop} cannot differ per vertex on a {object_type} group", ref.node, ref.socket)
                mapped[prop] = ref
            elif FRAME in varies:
                keys[prop] = ev.sampled(ref.node, ref.socket, at)
                values[prop] = keys[prop][0][1]
            else:
                values[prop] = ev.setting(ref.node, ref.socket, at)
        unknown = sorted(set(values) - set(facts))
        for prop in unknown:
            del values[prop]
        row = {"name": name, "settings": ev.linked(node_id, "settings", at)}
        pins = ev.linked(node_id, "pins", at)
        painted = list(material.get("painted", ()))
        mark = json.dumps([look, values, keys, sorted(mapped), painted, material["locks"], material["samples"]],
                          sort_keys=True)
        bucket = buckets.setdefault(mark, {
            "node": node_id, "type": object_type, "look": look, "material": values, "keys": keys,
            "mapped": mapped, "painted": painted, "samples": material["samples"], "locks": list(material["locks"]),
            "objects": [], "pins": [], "contexts": []})
        bucket["objects"].append(row)
        bucket["pins"] += pins
        bucket["contexts"].append(at)
    groups = list(buckets.values())
    used: dict = {}
    for at, group in enumerate(groups):
        group["key"] = f"{node_id}#{at}"
        look = group.pop("look")
        name = look.pop("name") or ev.view.nodes[node_id].get("label") or node_id
        used[name] = used.get(name, 0) + 1
        group["name"] = name if used[name] == 1 else f"{name} {used[name]}"
        group["look"] = look
        group["maps"] = _weight_maps(ev, group)
        group["painted"] = _painted_maps(ev, group)
        for key in ("mapped", "samples", "contexts"):
            del group[key]
        _check_switches(ev, group)
        _check_idle(ev, group)
    return groups


def _weight_maps(ev, group) -> list:
    """The weight maps of a group's per-vertex values: the least value over all
    its objects is weight 0 and the greatest is weight 1."""
    maps = []
    for prop, ref in group["mapped"].items():
        socket = ev.view.inputs(ref.node)[ref.socket]
        frames = [None]
        if FRAME in ev.input_varies(ref.node, ref.socket):
            count = max(2, min(int(group["samples"]), ev.frame_count))
            frames = sorted({int(round(f)) for f in np.linspace(
                ev.frame_start, ev.frame_start + ev.frame_count - 1, count)})
        fields = {}
        for at in group["contexts"]:
            for frame in frames:
                values = np.asarray(ev.input(ref.node, ref.socket, replace(
                    at, vertex=True, frame=None if frame is None else float(frame))), float)
                # Counted after the read, so a node that cannot read the object is named.
                values = np.broadcast_to(values, (ev.world.vertex_count(at.object),))
                if not np.isfinite(values).all():
                    raise GraphError(f"the value is not a finite number at every vertex of {at.object}", ref.node, ref.socket)
                fields[at.object, frame] = values
        low = min((float(v.min()) for v in fields.values() if len(v)), default=0.0)
        high = max((float(v.max()) for v in fields.values() if len(v)), default=0.0)
        check_value(socket, low, ref.node)
        check_value(socket, high, ref.node)
        group["material"][prop] = low
        if high - low <= 1e-9 * max(1.0, abs(high)):
            on = ", ".join(dict.fromkeys(at.object for at in group["contexts"]))
            ev._warn(f"{socket.title} is {low:g} at every vertex of {on}, so no weight map is written",
                     ref.node, ref.socket)
            continue
        maps.append({
            "parameter": socket.mappable, "property": prop, "low": low, "target": high, "node": ref.node, "socket": ref.socket,
            "title": socket.title,
            "weights": [{"frame": frame, "objects": {
                at.object: (fields[at.object, frame] - low) / (high - low) for at in group["contexts"]}}
                for frame in frames],
        })
    return maps


def painted_map_property(catalog, kind: str, item: dict, frame_start: int) -> str:
    """The material property the Weight Map *item* drives in a *kind* group.
    Raises GraphError where the map is no map such a group takes."""
    node, parameter = item["node"], item["parameter"]
    facts = catalog.facts.material(kind)
    prop = next((name for name, row in facts.items() if row["map"] == parameter), None)
    if prop is None:
        raise GraphError(f"'{parameter}' is not available as a map on a {kind} group", node, "parameter")
    check_value(catalog.inputs("material", {"object_type": kind})[prop], item["target"], node)
    if item["samples"]:
        if kind != "SHELL":
            raise GraphError(f"a {kind} group's map takes no samples", node, "samples")
        if item["samples"][0][0] <= frame_start:
            raise GraphError(f"a sample comes after the starting frame {frame_start}", node, "samples")
    return prop


def _painted_maps(ev, group) -> list:
    """The maps of a group's Weight Map nodes, refused as their tools would."""
    facts = ev.catalog.facts.material(group["type"])
    computed = {m["parameter"] for m in group["maps"]}
    out = []
    for item in group["painted"]:
        node, parameter = item["node"], item["parameter"]
        if parameter in computed and any(row["map"] == parameter for row in facts.values()):
            raise GraphError(f"the material already makes a map of {parameter} from a value that differs "
                             "per vertex", node, "parameter")
        prop = painted_map_property(ev.catalog, group["type"], item, ev.frame_start)
        out.append({**item, "property": prop})
    return out


def _check_idle(ev, group):
    """Values the group panel would not offer as things stand do nothing."""
    values, kind = group["material"], group["type"]

    def warn(message):
        ev.setup.warnings.append(GraphError(message, group["node"], "material").report())

    changing = next((n for n in ("keep_folds", "enable_bend_plasticity") if values.get(n)), None)
    if changing and values.get("bend_rest_angle_source") == "FROM_REFERENCE":
        for row in group["objects"]:
            if any(s["kind"] == "bend_reference" and s["values"].get("source") == "SHAPE_KEY_MIX"
                   for s in row["settings"]) and ev.world.mix_animated(row["name"]):
                warn(f"the shape-key mix of {row['name']} is animated and {changing} is on: Transfer refuses this")
    if values.get("ease_in") and not any(
            s["kind"] == "rest_shape" and s["values"].get("source") == "UV_PATTERN"
            for row in group["objects"] for s in row["settings"]):
        warn("ease_in has no effect: no object of the group is cut from a flat pattern")
    stitched = [n for n in ("stitch_stiffness", "stitch_weld") if n in values]
    if stitched and not any(ev.world.has_loose_edges(r["name"]) for r in group["objects"]):
        warn(f"{', '.join(stitched)} has no effect: no object of the group has a loose-edge stitch")
    elif kind == "SHELL" and "stitch_stiffness" in values and values.get("stitch_weld"):
        warn("stitch_stiffness has no effect while stitch_weld is on")


def _check_switches(ev, group):
    """A value whose checkbox is off does nothing, which is worth a warning."""
    for switch, names in ev.catalog.facts.switches().items():
        idle = [n for n in names if n in group["material"] and group["material"][n] is not False
                and n in ev.catalog.facts.material(group["type"])]
        if idle and switch in ev.catalog.facts.material(group["type"]) and not group["material"].get(switch):
            ev.setup.warnings.append(GraphError(
                f"{', '.join(idle)} has no effect while {switch} is off"
                + (", and Transfer refuses a map of it" if {m["property"] for m in (*group["maps"], *group["painted"])} & set(idle) else ""),
                group["node"], "material").report())


def _scene_settings(ev, node_id, ctx):
    values, keys = {}, {}
    names = [n for n in ev.view.inputs(node_id) if ev.view.is_set(node_id, n)]
    still = [n for n in names if FRAME not in ev.input_varies(node_id, n)]
    for name in still:
        values[name] = ev.setting(node_id, name, ctx)
    ev.frame_start, ev.frame_count, ev.fps = ev.world.frame_range(
        {**ev.setup.scene.get("parameters", {}), **values})
    for name in names:
        if name in still:
            continue
        if not ev.view.inputs(node_id)[name].animatable:
            raise GraphError(f"{name} cannot change with time", node_id, name)
        keys[name] = ev.sampled(node_id, name, ctx)
    return [{"parameters": values, "parameter_keys": keys}]


def _joined_keys(ev, node_id, names, ctx) -> list:
    """The keys of several inputs, at every frame any of them needs one."""
    tracks = {n: ev.sampled(node_id, n, ctx) for n in names if FRAME in ev.input_varies(node_id, n)}
    if not tracks:
        return []
    frames = sorted({f for keys in tracks.values() for f, _ in keys})
    return [{"frame": f, **{n: ev.setting(node_id, n, replace(ctx, frame=float(f))) for n in names}} for f in frames]


def _dynamic_parameter(ev, node_id, ctx):
    names = [n for n, s in ev.view.inputs(node_id).items() if not s.optional or ev.view.is_set(node_id, n)]
    keys = _joined_keys(ev, node_id, names, ctx)
    if not keys:
        raise GraphError("nothing here changes with time; wire a Keyframes node in, "
                         "or use Scene Settings for a constant", node_id)
    return [{"dynamic": {ev.view.props(node_id)["param_type"]: keys}}]


def _collider(ev, node_id, ctx):
    kind = ev.view.nodes[node_id]["type"].upper()
    moving = [n for n, s in ev.view.inputs(node_id).items() if s.animatable]
    keys = _joined_keys(ev, node_id, moving, ctx)
    at = replace(ctx, frame=float(ev.frame_start)) if keys else ctx
    values = ev.settings(node_id, at)
    if kind == "WALL" and not any(values["normal"]):
        raise GraphError("a wall's normal cannot be zero", node_id, "normal")
    values.setdefault("name", ev.view.nodes[node_id].get("label") or node_id)
    return [{"colliders": [{"node": node_id, "type": kind, "values": values, "keys": keys}]}]


def _pairs(first, second) -> list:
    """Every pair of an object of *first* with another of *second*. One and the
    same object on both is its own pair: seams within it."""
    first, second = list(first), list(second)
    if len(first) == 1 and first == second:
        return [(first[0], first[0])]
    return [(a, b) for a in first for b in second if a != b]


def _merge(ev, node_id, ctx):
    values = ev.settings(node_id, ctx)
    pairs = _pairs(ev.objects(node_id, "a", ctx), ev.objects(node_id, "b", ctx))
    if not pairs:
        raise GraphError("there is no pair to merge: A and B need different objects", node_id)
    values.pop("snap", None)
    snap = ev.setting(node_id, "snap", ctx)
    return [{"merges": [{"node": node_id, "a": a, "b": b, "snap": snap, "values": values} for a, b in pairs]}]


def _seam(ev, node_id, ctx):
    values = ev.settings(node_id, ctx)
    pairs = _pairs(ev.objects(node_id, "a", ctx), ev.objects(node_id, "b", ctx))
    if not pairs:
        raise GraphError("there is no pair to sew: A and B need different objects", node_id)
    return [{"seams": [{"node": node_id, "a": a, "b": b, "values": values} for a, b in pairs]}]


def _tack(ev, node_id, ctx):
    values = ev.settings(node_id, ctx)
    pairs = _pairs(ev.objects(node_id, "a", ctx), ev.objects(node_id, "b", ctx))
    if len(pairs) != 1:
        raise GraphError("a tack holds one piece to one other: give A and B one object each", node_id)
    if values.get("vertex_a") is None and values.get("at_a") is None:
        raise GraphError("say where on A: a vertex or a place on its pattern", node_id, "at_a")
    values["name"] = values.get("name") or ev.view.nodes[node_id].get("label") or node_id
    (a, b), = pairs
    return [{"tacks": [{"node": node_id, "a": a, "b": b, "values": values}]}]


def _fluid_emitter(ev, node_id, ctx):
    names, rows = ev.objects(node_id, "objects", ctx), []
    for i, name in enumerate(names):
        values = ev.settings(node_id, Context(name, i, len(names)))
        if not values.get("use_frame_range"):
            for key in ("frame_start", "frame_end"):
                if key in values:
                    raise GraphError("frames are read only with use_frame_range on", node_id, key)
        _check_window(node_id, values)
        unread, aim = ("speed", "OBJECT") if values.get("aim", "WORLD") != "OBJECT" else ("velocity", "WORLD")
        if unread in values:
            raise GraphError(f"{unread} is read only with aim {aim}", node_id, unread)
        rows.append({"node": node_id, "object": name, "values": values})
    return rows


def _fluid_sim(ev, node_id, ctx):
    values = ev.settings(node_id, ctx)
    name, emitters = values.pop("name"), ev.linked(node_id, "emitters", ctx)
    seen = set()
    for row in emitters:
        if row["object"] in seen:
            raise GraphError(f"'{row['object']}' is wired in as an emitter twice", node_id, "emitters")
        seen.add(row["object"])
    return [{"fluid_sims": [{"node": node_id, "name": name, "values": values, "emitters": emitters}]}]


def _trim(ev, node_id, ctx):
    values = ev.settings(node_id, ctx)
    pairs = _pairs(ev.objects(node_id, "a", ctx), ev.objects(node_id, "b", ctx))
    if len(pairs) != 1:
        raise GraphError("a trimming is sewn to one piece: give A and B one object each", node_id)
    if not values.get("points"):
        raise GraphError("say at which points it is sewn", node_id, "points")
    (a, b), = pairs
    return [{"trims": [{"node": node_id, "a": a, "b": b, "values": values}]}]


def _stitching(ev, node_id, ctx):
    """A row of stitches, a bar tack or a buttonhole: one object under one name."""
    values = ev.settings(node_id, ctx)
    pieces = ev.objects(node_id, "objects", ctx)
    if len(pieces) != 1:
        raise GraphError("it is drawn on one piece: give Objects one object", node_id, "objects")
    kind = ev.view.nodes[node_id]["type"]
    if kind == "topstitch":
        along = [k for k in ("seam", "runs", "path", "stitch_line") if values.get(k) not in (None, "", [])]
        values = {k: v for k, v in values.items() if k not in ("seam", "runs", "path", "stitch_line") or k in along}
        if len(along) != 1:
            raise GraphError("give one of seam, runs, path and stitch line", node_id, "runs")
    else:
        points = [values.get(k) not in (None, "", []) for k in ("a", "b")]
        if values.get("vertices") in (None, "", []):
            if not all(points):
                raise GraphError("give both A and B, or two vertices", node_id, "b" if points[0] else "a")
        elif any(points):
            raise GraphError("give A and B or vertices, not both", node_id, "vertices")
    values["name"] = values.get("name") or ev.view.nodes[node_id].get("label") or node_id
    return [{"tailor": [{"kind": kind, "node": node_id, "objects": pieces, "values": values}]}]


def _fasten(ev, node_id, ctx):
    values = ev.settings(node_id, ctx)
    pairs = _pairs(ev.objects(node_id, "a", ctx), ev.objects(node_id, "b", ctx))
    if len(pairs) != 1:
        raise GraphError("a trimming is fastened to one piece: give A and B one object each", node_id)
    (a, b), = pairs
    return [{"tailor": [{"kind": "fasten", "node": node_id, "objects": [a, b], "values": values}]}]


def _hold_edge(ev, node_id, ctx):
    values = ev.settings(node_id, ctx)
    pieces = ev.objects(node_id, "objects", ctx)
    if len(pieces) != 1:
        raise GraphError("a hold is on one piece: give Objects one object", node_id, "objects")
    if values.get("vertices") in (None, "", []):
        raise GraphError("say which vertices are held", node_id, "vertices")
    return [{"tailor": [{"kind": "hold_edge", "node": node_id, "objects": pieces, "values": values}]}]


def _finished_view(ev, node_id, ctx):
    return [{"tailor": [{"kind": "finished_view", "node": node_id, "objects": ev.objects(node_id, "objects", ctx),
                         "values": ev.settings(node_id, ctx)}]}]


def _checkpoints(ev, node_id, ctx):
    try:
        frames = parse_frames(ev.setting(node_id, "frames", ctx))
    except ValueError as exc:
        raise GraphError(str(exc), node_id, "frames") from None
    from ..core.limits import MAX_TIMELINE_FRAME

    if frames and frames[-1] > MAX_TIMELINE_FRAME:
        raise GraphError(f"frame {frames[-1]} is past frame {MAX_TIMELINE_FRAME}, the last frame a Blender "
                         "timeline holds", node_id, "frames")
    early = [f for f in frames if f <= ev.frame_start]
    if early:
        raise GraphError(f"frame {early[0]} is not after the starting frame {ev.frame_start}", node_id, "frames")
    return [{"checkpoints": frames}]


def _force_field_target(ev, node_id, ctx):
    keys = [g["key"] for g in ev.linked(node_id, "groups", ctx)]
    source = ev.setting(node_id, "source", ctx)
    if source != "SCRIPT" and not ev.world.has_field(source):
        raise GraphError(f"no force field object '{source}'; name one, or SCRIPT", node_id, "source")
    return [{"targets": {source: keys}}]


def _plain_scene(section):
    return lambda ev, node_id, ctx: [{section: ev.settings(node_id, ctx)}]


_STRUCTURES = {
    "objects": _objects, "collection_objects": _collection_objects, "find_objects": _find_objects,
    "filter_objects": _filter_objects, "combine_objects": _combine_objects,
    "material": _material, "material_preset": _material_preset, "lock_material": _lock_material,
    "weight_map": _weight_map,
    "group": _group, "pin": _pin, "pin_operation": _pin_operation,
    "scene_settings": _scene_settings, "dynamic_parameter": _dynamic_parameter,
    "wall": _collider, "sphere": _collider, "merge": _merge, "seam": _seam, "tack": _tack, "trim": _trim,
    "topstitch": _stitching, "bar_tack": _stitching, "buttonhole": _stitching, "fasten": _fasten,
    "hold_edge": _hold_edge, "finished_view": _finished_view,
    "fluid_sim": _fluid_sim, "fluid_emitter": _fluid_emitter, "checkpoints": _checkpoints,
    "force_field": _plain_scene("force_field"), "visualization": _plain_scene("visualization"),
    "flow_view": _plain_scene("flow_view"),
    "connection": _plain_scene("connection"), "force_field_target": _force_field_target,
    "force_script": lambda ev, node_id, ctx: [{"forces": [node_id]}],
    **{k: _setting_node for k in (
        "velocity", "static_operation", "collision_window", "object_locks", "hinge",
        "tetrahedralizer", "rest_shape", "grainline", "turn_edge", "fold_lines", "stitch_line", "rest_angle_map", "bend_reference", "include", "refine_in_passes",
        "allow_intersection")},
}


def reaching(catalog, doc, world, library, node_id):
    """The objects *node_id*'s values are read for, found by following its
    outputs to the object lists they act on. None when it reaches none."""
    ev = Evaluator(catalog, doc, world, library)
    after: dict = {}
    for (target, _), sources in ev.view.sources.items():
        for source, _ in sources:
            after.setdefault(source, []).append(target)
    names: dict = {}
    seen, todo, found = set(), [node_id], False
    while todo:
        for target in after.get(todo.pop(), ()):
            if target in seen:
                continue
            seen.add(target)
            if "objects" in ev.view.inputs(target):
                found = True
                names.update(dict.fromkeys(ev.objects(target, "objects")))
            else:
                todo.append(target)
    return list(names) if found else None


def listed(catalog, doc, world, library, types) -> dict:
    """``{node: objects}`` of the object-list nodes of *types* that evaluate."""
    ev = Evaluator(catalog, doc, world, library)
    out = {}
    for node_id, node in ev.view.nodes.items():
        if node["type"] in types:
            try:
                out[node_id] = list(dict.fromkeys(ev.structure(node_id, "objects", Context())))
            except GraphError:
                continue  # Its own message says why.
    return out


def evaluate(catalog, doc, world, library=None) -> Setup:
    """*doc*'s setup. What is wrong with the graph is in its ``errors``."""
    try:
        return Evaluator(catalog, doc, world, library).run()
    except GraphError as exc:
        return Setup(errors=[exc.report()])
