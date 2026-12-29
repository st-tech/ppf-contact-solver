# File: nodes/key_rows.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The keys of a Keyframes node as rows to edit. The node's text stays what the
# graph holds: the rows are read from it, and a changed row writes it anew.

from __future__ import annotations

import bpy  # pyright: ignore
from bpy.props import FloatProperty, FloatVectorProperty  # pyright: ignore

from ..core.float_text import decimal_floats
from ..i18n.text import iface_
from .evaluate import parse_each, parse_keys, parse_vector_keys

# The rows a Keyframes node shows before it offers the rest. An animated
# setting read from a scene has a key at most frames.
ROWS_SHOWN = 8

# Raised while the rows and the text are being written from one another, so
# neither is read back from the other.
_busy = 0


def keys_socket(node):
    return next((s for s in node.inputs if s.identifier == "keys"), None)


def number(value) -> str:
    text = repr(float(decimal_floats(float(value))))
    return text[:-2] if text.endswith(".0") else text


def parsed(node) -> list:
    """``[(frame, value or (x, y, z))]`` of the node's text. ValueError."""
    read = parse_vector_keys if node.p_kind == "VECTOR" else parse_keys
    return list(read(keys_socket(node).value))


def follow_kind(node) -> None:
    """Write the keys of the other kind anew as this node's kind: a number is
    each of a vector's three, and a vector's X is the number."""
    socket = keys_socket(node)
    try:
        parsed(node)
        return
    except ValueError:
        pass
    vector = node.p_kind == "VECTOR"
    try:
        keys = (parse_keys if vector else parse_vector_keys)(socket.value)
    except ValueError:
        return  # Neither kind reads it, and Check says why.
    socket.value = text_of([(frame, (value,) * 3 if vector else value[0]) for frame, value in keys])


def text_of(keys) -> str:
    return ", ".join(
        f"{number(frame)}: " + (" ".join(map(number, value)) if isinstance(value, tuple) else number(value))
        for frame, value in keys)


def row_keys(node) -> list:
    """``[(frame, value or (x, y, z))]`` of the node's rows, in their order."""
    return [(r.frame, tuple(r.vector) if node.p_kind == "VECTOR" else r.value) for r in node.rows]


def read_rows(node) -> None:
    """Make the rows those of the text. A text that names no keys has none."""
    global _busy
    if _busy or keys_socket(node) is None:
        return
    try:
        keys = parse_each(parse_vector_keys if node.p_kind == "VECTOR" else parse_keys, keys_socket(node).value)
    except ValueError:
        keys = []
    _busy += 1
    try:
        node.rows.clear()
        for frame, value in keys:
            row = node.rows.add()
            row.frame = frame
            if node.p_kind == "VECTOR":
                row.vector = value
            else:
                row.value = value
    finally:
        _busy -= 1


def _row_changed(row, context):
    global _busy
    if _busy:
        return
    tree, pointer = row.id_data, row.as_pointer()
    node = next((n for n in tree.nodes if getattr(n, "type_id", "") == "keyframes"
                 and any(r.as_pointer() == pointer for r in n.rows)), None)
    if node is None:
        return
    _busy += 1
    try:
        keys_socket(node).value = text_of(row_keys(node))
    finally:
        _busy -= 1


class SolverKeyRow(bpy.types.PropertyGroup):
    """One key of a Keyframes node."""

    # [feature] prop:SolverKeyRow.frame
    frame: FloatProperty(name="Frame", precision=0, update=_row_changed, options=set())  # pyright: ignore
    # [feature] prop:SolverKeyRow.value
    value: FloatProperty(name="Value", precision=4, update=_row_changed, options=set())  # pyright: ignore
    # [feature] prop:SolverKeyRow.vector
    vector: FloatVectorProperty(name="Value", precision=4, update=_row_changed, options=set())  # pyright: ignore


def draw(layout, node) -> None:
    socket = keys_socket(node)
    if socket is None or socket.is_linked:
        return
    column = layout.column(align=True)
    total = len(node.rows)
    for at, row in enumerate(node.rows):
        if at == ROWS_SHOWN and not node.show_all_rows:
            break
        line = column.row(align=True)
        line.prop(row, "frame", text="")
        if node.p_kind == "VECTOR":
            line.prop(row, "vector", text="")
        else:
            line.prop(row, "value", text="")
        remove = line.operator("ppf_nodes.remove_key", text="", icon="X")
        remove.node, remove.index = node.name, at
    if total > ROWS_SHOWN:
        column.prop(node, "show_all_rows", toggle=True,
                    text=iface_("Show Fewer") if node.show_all_rows
                    else iface_("Show {} More").format(total - ROWS_SHOWN))
    layout.operator("ppf_nodes.add_key", icon="KEY_HLT").node = node.name


def read_all() -> None:
    from .tree import trees

    for tree in trees():
        for node in tree.nodes:
            if getattr(node, "type_id", "") == "keyframes":
                read_rows(node)
