# File: nodes/layout.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Where nodes stand in the editor: data runs left to right, each node one
# column left of what it feeds, beside it, and no two overlap. Pure Python.

from __future__ import annotations

_GAP_X, _GAP_Y = 60.0, 30.0
_HEAD, _ROW = 45.0, 22.0

# The rows a node draws besides its sockets: its buttons and lists.
_BUTTON_ROWS = {"output": 2, "wall": 1, "sphere": 1, "checkpoints": 1, "objects": 1,
                "collection_objects": 1, "find_objects": 1, "filter_objects": 1, "combine_objects": 1}
# Past this many rows a list on a node folds, as the editor draws it.
_NAMES_SHOWN = 8


def _listed(node: dict) -> int:
    """The rows of a list a node draws from one of its texts."""
    if node["type"] == "objects":
        names = node["values"].get("names") or []
        if isinstance(names, str):
            names = [n for n in names.replace("\n", ",").split(",") if n.strip()]
        return min(len(names), _NAMES_SHOWN)
    if node["type"] == "keyframes":
        keys = node["values"].get("keys")
        count = len([k for k in keys.split(",") if k.strip()]) if isinstance(keys, str) else 2
        return 1 + min(count, _NAMES_SHOWN) + (count > _NAMES_SHOWN)
    return 0


def _height(catalog, node: dict, linked: set) -> float:
    given = catalog.props(node["type"], node["props"])
    rows = len(given) + len(catalog.outputs(node["type"], given))
    rows += _BUTTON_ROWS.get(node["type"], 0) + _listed(node)
    # A formula longer than its field is also written out below it.
    length = len(given.get("expression", ""))
    if length > 52:
        rows += -(-length // 47)
    addable = False
    for name, socket in catalog.inputs(node["type"], given).items():
        wired = (node["id"], name) in linked
        if socket.optional and not wired and name not in node["values"]:
            addable = True
            continue
        rows += 4 if socket.kind == "VECTOR" and not wired else 1
    return _HEAD + _ROW * (rows + addable)


def _ends(links):
    from .graph import split_end

    for source, target in links:
        yield split_end(source)[0], *split_end(target)


def arrange(catalog, nodes: list, links: list, order: list) -> None:
    """Give every node a location. *order* has each node after what feeds it.

    A node stands level with the first node feeding it, and what feeds its
    next input stands below what feeds the one before, so each branch keeps
    to a band of its own."""
    by_id = {n["id"]: n for n in nodes}
    feeds: dict = {i: [] for i in by_id}
    sources: dict = {i: [] for i in by_id}
    linked = set()
    for source, target, name in _ends(links):
        feeds[source].append(target)
        sources[target].append((name, source))
        linked.add((target, name))
    column: dict = {}
    for i in reversed(order):
        column[i] = 1 + max((column[t] for t in feeds[i]), default=-1)
    lefts, x = [], 0.0
    for at in range(max(column.values(), default=-1) + 1):
        x -= max(float(catalog.get(by_id[i]["type"]).width) for i in by_id if column[i] == at) + _GAP_X
        lefts.append(x)
    for i, rows in sources.items():
        # In socket order, and those of one input in the order of their links.
        sockets = list(catalog.inputs(by_id[i]["type"], by_id[i]["props"])) if rows else []
        sources[i] = [source for _, source in sorted(rows, key=lambda row: sockets.index(row[0]))]

    floor: dict = {}  # column -> where its next node may start
    spot: dict = {}
    seen: set = set()

    def visit(i, top):
        seen.add(i)
        top = min(top, floor.get(column[i], 0.0))
        return i, top, iter(sources[i])

    for root in (i for i in by_id if not feeds[i]):
        stack = [visit(root, 0.0)]
        while stack:
            i, top, rest = stack[-1]
            source = next((s for s in rest if s not in seen), None)
            if source is not None:
                stack.append(visit(source, top))
                continue
            stack.pop()
            # Level with its first source, where that one had to start lower.
            placed = next((spot[s][1] for s in sources[i] if s in spot), top)
            y = min(top, placed, floor.get(column[i], 0.0))
            spot[i] = (lefts[column[i]], y)
            floor[column[i]] = y - _height(catalog, by_id[i], linked) - _GAP_Y
    for i, node in by_id.items():
        node["location"] = list(spot[i])


def place(catalog, nodes: list, links: list, order: list) -> None:
    """Give each node without a location one below the others, left of what it feeds."""
    new = [n for n in nodes if not n.get("location")]
    if not new:
        return
    if len(new) == len(nodes):
        arrange(catalog, nodes, links, order)
        return
    by_id = {n["id"]: n for n in nodes}
    linked = {(t, name) for _, t, name in _ends(links)}
    floor = min(n["location"][1] - _height(catalog, n, linked) for n in nodes if n.get("location"))
    # From the last node back, so a chain runs leftward along one row.
    row: list = []
    # A node that feeds nothing placed goes left of the Solver Output, or of
    # everything where there is none: data runs left to right.
    placed = [n for n in nodes if n.get("location")]
    ends = [n for n in placed if n["type"] == "output"] or placed
    left_of_all = min(n["location"][0] for n in ends)
    for node in sorted(new, key=lambda n: -order.index(n["id"])):
        fed = [by_id[t]["location"][0] for s, t, _ in _ends(links) if s == node["id"] and by_id[t].get("location")]
        width = float(catalog.get(node["type"]).width) + _GAP_X
        x = min(fed) - width if fed else left_of_all - width
        y = min([floor, *(bottom for left, right, bottom in row if left < x + width and x < right)]) - _GAP_Y
        node["location"] = [x, y]
        row.append((x, x + width, y - _height(catalog, node, linked)))
