# File: nodes/graph.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A node graph as plain data, which is also its JSON form. No bpy here.
#
#   {"nodes": [{"id": "Cloth", "type": "group", "props": {"object_type": "SHELL"},
#               "values": {"name": "Shirt"}, "location": [0, 0]}],
#    "links": [["Mat.material", "Cloth.material"]]}
#
# "props" are the node's own choices and "values" its unlinked inputs. A link
# runs from an output to an input; the links of one multi input keep their
# order in the list.

from __future__ import annotations

import copy
import json
from difflib import get_close_matches
import math
import re

from . import formula
from .catalog import KINDS, VALUE_KINDS, Catalog, Socket
from .layout import place
from .recipes import ALL_RECIPES, expanded, named, span


class GraphError(ValueError):
    """What is wrong with a graph, and at which node."""

    def __init__(self, message: str, node: str = "", socket: str = ""):
        super().__init__(message)
        self.message, self.node, self.socket = message, node, socket

    def report(self) -> dict:
        return {"node": self.node, "socket": self.socket, "message": self.message}

    def __str__(self):
        where = self.node + (f".{self.socket}" if self.socket else "")
        return f"{where}: {self.message}" if where else self.message


def near(name, known) -> str:
    """The words that offer the name in *known* closest to *name*, or ""."""
    close = get_close_matches(str(name), [str(k) for k in known], 1)
    return f"; did you mean '{close[0]}'?" if close else ""


def split_end(end: str) -> tuple:
    """``(node, socket)`` of "node.socket". A node's own name may hold dots."""
    node, dot, socket = str(end).rpartition(".")
    if not dot or not node or not socket:
        raise GraphError(f"'{end}' does not name a socket; write node.socket")
    return node, socket


def typed_numbers(text: str, kind: str):
    """The numbers of a text typed as "20, 21", or None where it is not one."""
    parts = text.replace(",", " ").split()
    pattern = r"[+-]?\d+" if kind == "INT" else r"[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?"
    if not parts or not all(re.fullmatch(pattern, part) for part in parts):
        return None
    return [(int if kind == "INT" else float)(part) for part in parts]


def split_names(text: str) -> list:
    """Names separated by commas or lines, or a JSON list of them, which can
    hold a name with a comma in it."""
    # A pattern may open with a set, [ab]*, so a list is told by its quote.
    if text.lstrip().startswith(('["', "[]")):
        try:
            names = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"names that start with [\" are a JSON list, and this is not one: {exc}") from None
        if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
            raise ValueError("names that start with [\" are a JSON list of texts")
        return names
    return [n.strip() for n in text.replace("\n", ",").split(",") if n.strip()]


def join_names(names: list) -> str:
    """*names* as a text that split_names reads back."""
    plain = not any(set(n) & set(",\n") or n != n.strip() or n.startswith(('["', "[]")) for n in names)
    return ", ".join(names) if plain else json.dumps(names)


def shown_node(node_id: str) -> str:
    """The node of the open graph a report on *node_id* shows on: a node inside
    a subgraph shows on the subgraph node."""
    return node_id.partition("/")[0]


def takes(socket, source: str) -> bool:
    """Whether the input *socket* takes a link that gives *source*. A list of
    objects an action names takes an object list too."""
    return can_link(source, socket.kind) or source == "OBJECTS" and socket.picks == "objects"


def can_link(source: str, target: str) -> bool:
    if source == target:
        return True
    if "ANY" in (source, target):
        return source in VALUE_KINDS and target in VALUE_KINDS
    numeric = ("FLOAT", "INT", "BOOL")
    return (source in numeric and target in (*numeric, "VECTOR", "STRING")) or (
        source == "VECTOR" and target == "STRING")


def check_value(socket, value, node: str = ""):
    """*value* as *socket* stores it, or a GraphError."""
    def refuse(why):
        raise GraphError(f"{why}, got {value!r}", node, socket.name)

    kind = socket.kind
    if kind not in VALUE_KINDS:
        refuse("this input takes a link, not a value")
    if socket.numbers and isinstance(value, str) and (rows := typed_numbers(value, socket.numbers)) is not None:
        return rows
    if value is None or kind == "ANY":
        return value
    if socket.names:
        if isinstance(value, str):
            try:
                return split_names(value)
            except ValueError as exc:
                raise GraphError(str(exc), node, socket.name) from None
        if not isinstance(value, (list, tuple)) or not all(isinstance(v, str) for v in value):
            refuse("expected a list of names")
        return list(value)
    if kind == "BOOL":
        if not isinstance(value, (bool, int)) or value not in (0, 1):
            refuse("expected true or false")
        return bool(value)
    if kind == "STRING":
        if not isinstance(value, str):
            refuse("expected text")
        if socket.choices:
            by_fold = {str(c).casefold(): c for c in socket.choices}
            if value.strip().casefold() not in by_fold:
                refuse(f"expected one of {', '.join(map(str, socket.choices))}")
            return by_fold[value.strip().casefold()]
        return value
    rows = value if kind == "VECTOR" else [value]
    if kind == "VECTOR" and (not isinstance(value, (list, tuple)) or len(value) != 3):
        refuse("expected three numbers")
    for row in rows:
        if isinstance(row, bool) or not isinstance(row, (int, float)) or not math.isfinite(row):
            refuse("expected a finite number")
        if socket.minimum is not None and row < socket.minimum:
            refuse(f"the least it takes is {socket.minimum:g}")
        if socket.maximum is not None and row > socket.maximum:
            refuse(f"the most it takes is {socket.maximum:g}")
    if kind == "INT":
        if float(value) != int(value):
            refuse("expected a whole number")
        return int(value)
    return [float(v) for v in value] if kind == "VECTOR" else float(value)


def check_props(catalog: Catalog, node_id: str, type_id: str, given: dict) -> dict:
    known = {p.name: p for p in catalog.get(type_id).props}
    out = {}
    for name, value in given.items():
        prop = known.get(name)
        if prop is None:
            if name in catalog.inputs(type_id, catalog.props(type_id, {})):
                raise GraphError(f"'{name}' is an input of node type {type_id}, not a property: "
                                 "give it in values", node_id)
            raise GraphError(
                f"node type {type_id} has no property '{name}'" + near(name, known)
                + (f"; it has {', '.join(known)}" if known else ""), node_id)
        if prop.choices:
            match = [c for c in prop.choices if str(c).casefold() == str(value).strip().casefold()]
            if not match:
                raise GraphError(f"{name} is one of {', '.join(prop.choices)}, got {value!r}", node_id)
            value = match[0]
        elif type(value) is not type(prop.default):
            raise GraphError(f"{name} takes a {type(prop.default).__name__}, got {value!r}", node_id)
        out[name] = value
    return out


def refuse_property(catalog: Catalog, node_id: str, type_id: str, name: str) -> None:
    """A property named where an input goes is refused with where it goes."""
    if any(p.name == name for p in catalog.get(type_id).props):
        raise GraphError(f"'{name}' is a property of node type {type_id}, not an input: "
                         "give it in props; it takes no link", node_id)


def normalized(catalog: Catalog, doc: dict) -> dict:
    """*doc* checked whole: known types, sockets, values, links and no cycle."""
    if not isinstance(doc, dict):
        raise GraphError("a graph is an object with nodes and links")
    extra = set(doc) - {"nodes", "links", "name", "version"}
    if extra:
        raise GraphError(f"a graph has no {', '.join(sorted(extra))}")
    for part in ("nodes", "links"):
        if not isinstance(doc.get(part, []), (list, tuple)):
            raise GraphError(f"{part} is a list, got {doc[part]!r}")
    nodes, seen = [], set()
    for row in doc.get("nodes", ()):
        if not isinstance(row, dict) or not row.get("id") or not isinstance(row["id"], str):
            raise GraphError(f"every node needs an id, got {row!r}")
        node_id = row["id"]
        extra = set(row) - {"id", "type", "props", "values", "location", "label", "mute"}
        if extra:
            raise GraphError(f"a node has no {', '.join(sorted(extra))}", node_id)
        if node_id in seen:
            raise GraphError("two nodes have this id", node_id)
        seen.add(node_id)
        type_id = row.get("type", "")
        for part in ("props", "values"):
            if not isinstance(row.get(part) or {}, dict):
                raise GraphError(f"{part} is an object, {{name: value}}, got {row[part]!r}", node_id)
        if not isinstance(type_id, str) or type_id not in catalog.types:
            raise GraphError(f"there is no node type {type_id!r}{near(type_id, catalog.types)}; "
                             "list_node_types names them", node_id)
        try:
            props = check_props(catalog, node_id, type_id, row.get("props") or {})
            inputs = catalog.inputs(type_id, props)
        except KeyError as exc:
            raise GraphError(str(exc.args[0]), node_id) from None
        values = {}
        for name, value in (row.get("values") or {}).items():
            if name not in inputs:
                refuse_property(catalog, node_id, type_id, name)
                raise GraphError(
                    f"node type {type_id} has no input '{name}' with these properties" + near(name, inputs)
                    + (f"; it has {', '.join(inputs)}" if inputs else ""), node_id, name)
            values[name] = check_value(inputs[name], value, node_id)
        location = row.get("location")
        if location is not None and not _is_location(location):
            raise GraphError("location is [x, y]", node_id)
        out = {"id": node_id, "type": type_id, "props": props, "values": values,
               "location": None if location is None else [float(v) for v in location]}
        if row.get("label"):
            out["label"] = str(row["label"])
        if row.get("mute"):
            out["mute"] = True
        nodes.append(out)
    result = {"nodes": nodes, "links": []}
    view = View(catalog, result)
    taken, filled = set(), set()  # the links, and the inputs they fill
    for link in doc.get("links", ()):
        if not isinstance(link, (list, tuple)) or len(link) != 2:
            raise GraphError(f"a link is [\"node.output\", \"node.input\"], got {link!r}")
        (a, out_name), (b, in_name) = split_end(link[0]), split_end(link[1])
        for end in (a, b):
            if end not in view.nodes:
                raise GraphError(f"a link names node '{end}', which the graph does not have{near(end, view.nodes)}")
        source, target = view.outputs(a).get(out_name), view.inputs(b).get(in_name)
        if source is None:
            raise GraphError(f"no output '{out_name}'{near(out_name, view.outputs(a))}; "
                             f"it has {', '.join(view.outputs(a)) or 'none'}", a)
        if target is None:
            refuse_property(catalog, b, view.nodes[b]["type"], in_name)
            raise GraphError(f"no input '{in_name}'{near(in_name, view.inputs(b))}; "
                             f"it has {', '.join(view.inputs(b)) or 'none'}", b)
        if not takes(target, source.kind):
            raise GraphError(f"takes {target.kind}, and {link[0]} gives {source.kind}", b, in_name)
        pair = (f"{a}.{out_name}", f"{b}.{in_name}")
        if pair in taken or (not target.multi and pair[1] in filled):
            raise GraphError("this input is linked twice", b, in_name)
        taken.add(pair)
        filled.add(pair[1])
        result["links"].append(list(pair))
    order = View(catalog, result).order()
    # A node given no location, as an agent adds one, gets a free spot.
    place(catalog, nodes, result["links"], order)
    return result


def _is_location(value) -> bool:
    return isinstance(value, (list, tuple)) and len(value) == 2 and all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in value)


class View:
    """Lookups over a normalized graph."""

    def __init__(self, catalog: Catalog, doc: dict):
        self.catalog, self.doc = catalog, doc
        self.nodes = {n["id"]: n for n in doc["nodes"]}
        self.sources: dict = {}
        for source, target in doc["links"]:
            self.sources.setdefault(split_end(target), []).append(split_end(source))
        self._inputs: dict = {}

    def props(self, node_id):
        node = self.nodes[node_id]
        return self.catalog.props(node["type"], node["props"])

    def inputs(self, node_id):
        if node_id not in self._inputs:
            node = self.nodes[node_id]
            self._inputs[node_id] = self.catalog.inputs(node["type"], node["props"])
        return self._inputs[node_id]

    def outputs(self, node_id):
        node = self.nodes[node_id]
        return self.catalog.outputs(node["type"], node["props"])

    def is_set(self, node_id, name):
        return name in self.nodes[node_id]["values"] or (node_id, name) in self.sources

    def of_type(self, type_id):
        return [n["id"] for n in self.doc["nodes"] if n["type"] == type_id]

    def order(self) -> list:
        """Node ids, each after the nodes it reads. Refuses a cycle."""
        reads: dict = {n: [] for n in self.nodes}
        for (node, _), sources in self.sources.items():
            reads[node] += [s for s, _ in sources]
        done, state = [], {}
        for root in self.nodes:
            stack = [(root, iter(reads[root]))] if root not in state else []
            state.setdefault(root, 1)
            while stack:
                node, rest = stack[-1]
                step = next((s for s in rest if state.get(s) != 2), None)
                if step is None:
                    stack.pop()
                    state[node] = 2
                    done.append(node)
                elif state.get(step) == 1:
                    raise GraphError("the links form a loop through this node", step)
                else:
                    state[step] = 1
                    stack.append((step, iter(reads[step])))
        return done


_EDIT_FIELDS = {
    "add": ({"node"}, set()), "remove": ({"id"}, set()), "rename": ({"id", "to"}, set()),
    "set": ({"id"}, {"props", "values", "label", "location", "mute"}),
    "link": ({"from", "to"}, set()), "unlink": ({"to"}, {"from"}),
    "recipe": ({"recipe"}, {"to", "low", "high", "location"}),
    "arrange": (set(), set()),
    "place": ({"id", "from"}, {"object"}),
}


def edited(catalog: Catalog, doc: dict, edits: list, report: dict | None = None, place=None) -> dict:
    """*doc* after *edits*, checked once as a whole at the end, so an edit may
    pass through a state that is not a graph yet.

    *report* receives ``added``, the ids of the nodes the edits made, and
    ``dropped``, the values and links a change of properties took away, and
    ``left_as_wired``, the inputs a ``place`` edit found linked. *place* gives
    the values of a ``place`` edit, which only Blender can read."""
    nodes = {n["id"]: {**n, "props": dict(n["props"]), "values": dict(n["values"])} for n in doc["nodes"]}
    links = [tuple(link) for link in doc["links"]]
    added: list = []
    dropped: list = []
    wired: list = []
    touched: dict = {}   # node id -> the last edit that named it
    arranged = False
    for at, edit in enumerate(edits):
        try:
            if not isinstance(edit, dict) or edit.get("op") not in _EDIT_FIELDS:
                raise GraphError(f"op is one of {', '.join(_EDIT_FIELDS)}")
            op = edit["op"]
            needed, more = _EDIT_FIELDS[op]
            given = set(edit) - {"op"}
            if needed - given or given - needed - more:
                raise GraphError(f"{op} takes {', '.join(sorted(needed))}"
                                 + (f" and any of {', '.join(sorted(more))}" if more else ""))
            for key in ("id", "to", "from"):
                if key in edit and not isinstance(edit[key], str):
                    raise GraphError(f"{key} is text, got {edit[key]!r}")
            for key in ("props", "values"):
                if not isinstance(edit.get(key) or {}, dict):
                    raise GraphError(f"{key} is an object, {{name: value}}, got {edit[key]!r}")
            if "location" in edit and not _is_location(edit["location"]):
                raise GraphError("location is [x, y]")
            if op not in ("add", "link", "unlink", "recipe", "arrange") and edit["id"] not in nodes:
                raise GraphError(f"there is no node '{edit['id']}'{near(edit['id'], nodes)}")
            if op == "add":
                row = edit["node"]
                if not isinstance(row, dict) or not isinstance(row.get("id"), str):
                    raise GraphError("node needs an id and a type")
                if row["id"] in nodes:
                    raise GraphError("two nodes have this id", row["id"])
                nodes[row["id"]] = dict(row)
                added.append(row["id"])
                touched[row["id"]] = at
            elif op == "arrange":
                arranged = True
            elif op == "recipe":
                held = set(nodes)
                links = _add_recipe(catalog, nodes, links, edit)
                new_ids = [k for k in nodes if k not in held]
                added += new_ids
                touched.update(dict.fromkeys(new_ids, at))
            elif op == "place":
                node = nodes[edit["id"]]
                touched[edit["id"]] = at
                if node["type"] not in ("wall", "sphere"):
                    raise GraphError("place puts an Invisible Wall or an Invisible Sphere node", edit["id"])
                held = catalog.inputs(node["type"], check_props(
                    catalog, node["id"], node["type"], node.get("props") or {}))
                for name, value in place(edit["from"], edit.get("object")).items():
                    if name not in held:
                        continue
                    if any(k[1] == f"{edit['id']}.{name}" for k in links):
                        wired.append(f"{edit['id']}.{name}")
                    else:
                        node["values"] = {**(node.get("values") or {}), name: value}
            elif op == "remove":
                del nodes[edit["id"]]
                added = [k for k in added if k != edit["id"]]
                links = [k for k in links if edit["id"] not in (split_end(k[0])[0], split_end(k[1])[0])]
            elif op == "rename":
                old, new = edit["id"], edit["to"]
                if new in nodes:
                    raise GraphError("two nodes have this id", new)
                nodes = {(new if k == old else k): ({**v, "id": new} if k == old else v) for k, v in nodes.items()}
                links = [tuple(f"{new}.{split_end(e)[1]}" if split_end(e)[0] == old else e for e in k) for k in links]
                added = [new if k == old else k for k in added]
                touched[new] = at
            elif op == "set":
                node = nodes[edit["id"]]
                touched[edit["id"]] = at
                before = dict(node.get("values") or {})
                sockets = catalog.inputs(node["type"], check_props(
                    catalog, node["id"], node["type"], node.get("props") or {})) if edit.get("props") else {}
                for key in ("props", "values"):
                    merged = {**(node.get(key) or {}), **(edit.get(key) or {})}
                    node[key] = {k: v for k, v in merged.items() if v is not None}
                node.update({k: edit[k] for k in ("label", "location", "mute") if k in edit})
                # An input the new properties no longer give takes its value and links along.
                if edit.get("props"):
                    held = catalog.inputs(node["type"], check_props(catalog, node["id"], node["type"], node["props"]))
                    if node["type"] == "expression":
                        _keep_variables(node, held, links)
                    node["values"] = {k: v for k, v in node["values"].items()
                                      if k in held or k in (edit.get("values") or {})}
                    # A value a new node starts with is no loss.
                    dropped += [f"{edit['id']}.{k} = {v!r}" for k, v in before.items()
                                if k not in held and k in sockets
                                and (sockets[k].optional or v != sockets[k].starting)]
                    kept = [k for k in links
                            if split_end(k[1])[0] != edit["id"] or split_end(k[1])[1] in held]
                    dropped += [f"link {a} to {b}" for a, b in links if (a, b) not in kept]
                    links = kept
            elif op == "link":
                node, name = split_end(edit["to"])
                if node not in nodes:
                    raise GraphError(f"there is no node '{node}'{near(node, nodes)}")
                row = nodes[node]
                touched[split_end(edit["from"])[0]] = touched[node] = at
                target = catalog.inputs(row["type"], check_props(
                    catalog, node, row["type"], row.get("props") or {})).get(name)
                if target is not None and not target.multi:
                    links = [k for k in links if k[1] != edit["to"]]
                if (edit["from"], edit["to"]) not in links:
                    links.append((edit["from"], edit["to"]))
            else:
                left = [k for k in links if k[1] != edit["to"] or edit.get("from", k[0]) != k[0]]
                if len(left) == len(links):
                    raise GraphError(f"no link to '{edit['to']}'" + (f" from '{edit['from']}'" if "from" in edit else ""))
                links = left
        except GraphError as exc:
            raise GraphError(f"edit {at}: {exc.message}", exc.node, exc.socket) from None
        except KeyError as exc:
            raise GraphError(f"edit {at}: {exc.args[0]}") from None
    if arranged:
        nodes = {k: {**row, "location": None} for k, row in nodes.items()}
    try:
        result = normalized(catalog, {"nodes": list(nodes.values()), "links": [list(k) for k in links]})
    except GraphError as exc:
        at = touched.get(exc.node)
        if at is None:
            raise
        raise GraphError(f"edit {at}: {exc.message}", exc.node, exc.socket) from None
    if report is not None:
        report.update(added=added, dropped=dropped, left_as_wired=wired)
    return result


def _keep_variables(node, held, links) -> None:
    """A formula that cannot be read names no inputs, so an edit that would take
    a wired or set one away with it is refused."""
    text = (node["props"] or {}).get("expression", "0")
    try:
        formula.parse(text)
    except formula.FormulaError as exc:
        used = {split_end(k[1])[1] for k in links if split_end(k[1])[0] == node["id"]} | set(node["values"])
        if used - set(held):
            raise GraphError(str(exc), node["id"]) from None


def _add_recipe(catalog, nodes, links, edit) -> list:
    """Put a recipe's nodes in *nodes*, and wire it into ``to``. Returns the links."""
    recipe = named(edit["recipe"])
    if recipe is None:
        ids = [r.id for r in ALL_RECIPES]
        raise GraphError(f"recipe is one of {', '.join(ids)}{near(edit['recipe'], ids)}")
    if (recipe.force or recipe.actions) and {"to", "low", "high"} & set(edit):
        what = "a force" if recipe.force else "a chain of actions"
        raise GraphError(f"'{recipe.label}' is {what}: it goes into Solver Output by itself and takes no to, low or high")
    # With a location and no input, as the Add menu gives, a map stands unwired.
    if not (recipe.force or recipe.actions) and not {"to", "location"} & set(edit):
        raise GraphError(f"'{recipe.label}' is a weight map: give to, the per_vertex input it drives, as node.input")
    low, high, choose = 1.0, 10.0, False
    if "to" in edit:
        node, name = split_end(edit["to"])
        if node not in nodes:
            raise GraphError(f"there is no node '{node}'")
        row = nodes[node]
        inputs = catalog.inputs(row["type"], check_props(catalog, node, row["type"], row.get("props") or {}))
        socket = inputs.get(name)
        if socket is None or not socket.mappable:
            raise GraphError("this input takes no value per vertex", node, name)
        if recipe.moves and not socket.animatable:
            raise GraphError(f"{socket.title} cannot change with time, as '{recipe.label}' does", node, name)
        # Off, its checkbox would leave the map without effect.
        for switch, behind in catalog.facts.switches().items():
            if name in behind and switch in inputs and not any(k[1] == f"{node}.{switch}" for k in links):
                row["values"] = {**(row.get("values") or {}), switch: True}
        low, high = span(socket, (row.get("values") or {}).get(name))
        choose = socket.kind == "BOOL"
    low, high = (check_value(Socket(k, "FLOAT", v), edit.get(k, v)) for k, v in (("low", low), ("high", high)))
    rows, wires, result = expanded(recipe, nodes, low, high, choose)
    if "location" in edit:
        x, y = edit["location"]
        for row in rows:
            row["location"] = [x, y]
            x += catalog.get(row["type"]).width + 80.0
    nodes.update({row["id"]: row for row in rows})
    if "to" in edit:
        links = [k for k in links if k[1] != edit["to"]]
        wires.append((result, edit["to"]))
    if recipe.force or recipe.actions:
        ends = [k for k, row in nodes.items() if row["type"] == "output"]
        wires += [(result, f"{ends[0]}.{'scene' if recipe.force else 'actions'}")] if len(ends) == 1 else []
    return links + wires


def interface(doc: dict) -> dict:
    """The sockets a graph shows as a subgraph, as ``{"inputs": [...], "outputs": [...]}``
    of ``(name, kind, default)``."""
    sides: dict = {"inputs": [], "outputs": []}
    for node in sorted(doc["nodes"], key=lambda n: -n.get("location", (0, 0))[1]):
        side = {"graph_input": "inputs", "graph_output": "outputs"}.get(node["type"])
        if side is None:
            continue
        name = node["props"].get("name") or side[:-1].title()
        kind = node["props"].get("kind", "FLOAT")
        if any(name == row[0] for row in sides[side]):
            raise GraphError(f"two graph {side} are named '{name}'", node["id"])
        sides[side].append((name, kind if kind in KINDS else "FLOAT", node["values"].get("value")))
    return sides


def flattened(catalog: Catalog, doc: dict, library, _path=()) -> dict:
    """*doc* with every subgraph node replaced by the nodes of its graph, whose
    ids become "node/inner". *library(name)* answers a normalized graph."""
    out: dict = {"nodes": [], "links": []}
    inner_of: dict = {}
    for node in doc["nodes"]:
        if node["type"] != "subgraph":
            out["nodes"].append(node)
            continue
        if node.get("mute"):
            # Kept whole, so it is passed by as any muted node is.
            out["nodes"].append(node)
            continue
        name = node["props"].get("graph", "")
        if name in _path:
            raise GraphError(f"graph '{name}' uses itself", node["id"])
        try:
            sub = flattened(catalog, library(name), library, (*_path, name))
        except GraphError as exc:
            inner = f"{node['id']}/{exc.node}" if exc.node else node["id"]
            raise GraphError(exc.message, inner, exc.socket) from None
        ends = {"graph_input": {}, "graph_output": {}}
        for child in copy.deepcopy(sub["nodes"]):
            if child["type"] in ends:
                title = child["props"].get("name") or {"graph_input": "Input", "graph_output": "Output"}[child["type"]]
                ends[child["type"]][title] = f"{node['id']}/{child['id']}"
                if child["type"] == "graph_input" and title in node["values"]:
                    child["values"]["value"] = node["values"][title]
            child["id"] = f"{node['id']}/{child['id']}"
            out["nodes"].append(child)
        out["links"] += [[f"{node['id']}/{a}", f"{node['id']}/{b}"] for a, b in sub["links"]]
        inner_of[node["id"]] = ends
    for source, target in doc["links"]:
        (a, out_name), (b, in_name) = split_end(source), split_end(target)
        # A graph_input or graph_output node passes "value" through, so a link
        # to the subgraph's socket is a link to that node.
        if a in inner_of:
            source = f"{inner_of[a]['graph_output'][out_name]}.value"
        if b in inner_of:
            target = f"{inner_of[b]['graph_input'][in_name]}.value"
        out["links"].append([source, target])
    return out


def bypassed(catalog: Catalog, doc: dict) -> dict:
    """*doc*, a flattened graph, with every link from a muted value, material or
    object-list node led past it, as the editor draws it: from the node's first linked input of
    the output's kind (Float and Integer stand for each other) that the target
    takes. With no such input the link is gone, and the target holds its own value. A muted padlock node so
    passes its material on, a muted material node its base, and a muted Filter
    Objects node the objects it was given. A muted node
    that makes a group, a setting or an action is left to what reads it."""
    view = View(catalog, doc)

    def kind(node_id, output):
        return view.outputs(node_id)[output].kind

    def drawn(through, out):
        numbers = ("FLOAT", "INT")
        return through == out or "ANY" in (through, out) or (through in numbers and out in numbers)

    def past(source, target, seen):
        node_id, output = source
        if not view.nodes[node_id].get("mute") or kind(node_id, output) not in (*VALUE_KINDS, "MATERIAL", "OBJECTS"):
            return source
        if node_id in seen:
            return None
        found = []
        for name in view.inputs(node_id):
            for linked in view.sources.get((node_id, name), ()):
                end = past(linked, target, {*seen, node_id})
                if (end is not None and drawn(kind(*end), kind(node_id, output))
                        and takes(target, kind(*end))):
                    found.append(end)
        same = [end for end in found if kind(*end) == kind(node_id, output)]
        return (same or found or [None])[0]

    links = []
    for source, target in doc["links"]:
        a, b = split_end(source), split_end(target)
        end = past(a, view.inputs(b[0])[b[1]], set())
        if end is not None:
            links.append([f"{end[0]}.{end[1]}", target])
    return {**doc, "links": links}
