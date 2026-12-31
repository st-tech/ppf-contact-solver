# File: nodes/tree.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The Blender side of a graph: the node tree, its sockets, one node class for
# each type of the catalog, and the two-way step between a tree and the plain
# graph the evaluator reads.
#
# A node's sockets are the catalog's. An optional one is made when its setting
# is added and removed with it, so the sockets of a node are the settings it
# writes.

from __future__ import annotations

import contextlib
import json
import textwrap
from unicodedata import east_asian_width

import bpy  # pyright: ignore
from bpy.props import (  # pyright: ignore
    BoolProperty,
    CollectionProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)

from ..core.utils import redraw_all_windows
from ..i18n.text import iface_, join
from ..models.enum_props import EnumProperty, dynamic_enum_items
from . import formula, pickers, tooltips
from .catalog import ACTION_MENU, CENTER_MODES, KINDS, connection_offers
from .facts import catalog
from .graph import GraphError, interface, join_names, normalized, typed_numbers, split_end, split_names

TREE_ID = "PPFSolverNodeTree"
NODE_PREFIX = "PPFSolverNode_"
SOCKET_PREFIX = "PPFSolverSocket_"
MAX_ID_BYTES = 63

_COLORS = {
    "FLOAT": (0.63, 0.63, 0.63, 1), "INT": (0.35, 0.55, 0.36, 1), "BOOL": (0.8, 0.65, 0.84, 1),
    "VECTOR": (0.39, 0.39, 0.78, 1), "STRING": (0.44, 0.7, 1.0, 1), "ANY": (0.5, 0.5, 0.5, 1),
    "OBJECTS": (0.93, 0.62, 0.36, 1), "MATERIAL": (0.92, 0.46, 0.51, 1), "SETTING": (0.6, 0.8, 0.5, 1),
    "PIN": (0.95, 0.85, 0.3, 1), "PIN_OP": (0.75, 0.62, 0.15, 1), "GROUP": (0.0, 0.84, 0.64, 1),
    "SCENE": (0.7, 0.35, 0.8, 1), "EMITTER": (0.55, 0.7, 0.75, 1), "FLOW": (0.95, 0.95, 0.95, 1),
}

# Raised while a tree is written from a graph, so its own writes schedule nothing,
# and while the classes are registered and unregistered: Blender then calls the
# update of every tree in the file, whose class is not whole yet, and reading a
# setting of such a tree fails or crashes Blender.
_writing = 0

# What the last check or Apply found, by tree session_uid: the errors and the
# warnings as {node: [message]}, and the sidebar's whole answer of the last Check.
reports: dict = {}
# The objects each list node gave then: {tree session_uid: {node: [name]}}.
listed: dict = {}
cautions: dict = {}
checked: dict = {}
# "APPLIED" or "EDITED", for a graph applied or edited since the file was read.
states: dict = {}
# The scenes (session_uid) each graph marked "APPLIED" was applied to since then.
applied_in: dict = {}


def mark_applied(tree, scene) -> None:
    if states.get(tree.session_uid) != "APPLIED":
        applied_in[tree.session_uid] = set()
    states[tree.session_uid] = "APPLIED"
    applied_in[tree.session_uid].add(scene.session_uid)
    redraw_status()


def redraw_status() -> None:
    """Draw the node editors again. Where a graph stands is in their header
    and sidebar, and an operator that ends at once tags neither for it."""
    redraw_all_windows("NODE_EDITOR")


def forget_reports() -> None:
    reports.clear()
    listed.clear()
    cautions.clear()
    checked.clear()
    states.clear()
    applied_in.clear()


def is_writing() -> bool:
    return bool(_writing)


@contextlib.contextmanager
def writing():
    """The add-on's own writes to a tree, whose updates schedule nothing."""
    global _writing
    _writing += 1
    try:
        yield
    finally:
        _writing -= 1


def _outdate(tree) -> list:
    """What was found out about *tree*, and the graphs using it, is of before the
    edit. Returns those graphs, *tree* first."""
    todo, seen, walked = [tree], set(), []
    while todo:
        one = todo.pop()
        if one.session_uid in seen:
            continue
        seen.add(one.session_uid)
        walked.append(one)
        for found in (reports, cautions, checked, listed):
            found.pop(one.session_uid, None)
        states[one.session_uid] = "EDITED"
        todo += [find_tree(name) for name in subgraph_users(one)]
    return walked


def changed(tree) -> None:
    from .collider_view import forget_batches

    forget_batches()
    if _writing or tree is None or getattr(tree, "bl_idname", "") != TREE_ID:
        return
    for outdated in _outdate(tree):
        _schedule(outdated)


def _schedule(tree) -> None:
    from .map_view import shown

    if tree.auto_apply or shown:
        from .editor import schedule_auto_apply

        schedule_auto_apply()


def _value_changed(self, context):
    node = getattr(self, "node", None)  # A tree's own setting has no node.
    if node is not None and self.unset:
        self.unset = False
    if node is not None and node.type_id == "keyframes":
        from .key_rows import read_rows

        read_rows(node)
    elif node is not None and not _writing and self.identifier.endswith("_center_mode"):
        _follow_center_mode(node, self.identifier.partition("_")[0], self.value)
    changed(self.id_data)


def _follow_center_mode(node, prefix, mode) -> None:
    """Show the center input *mode* reads, and drop the ones it does not. A
    linked one stays, and Check says what is wrong with it."""
    wanted = None
    for suffix, read_by in CENTER_MODES.items():
        name = f"{prefix}_{suffix}"
        held = next((s for s in node.inputs if s.identifier == name), None)
        if read_by == mode.upper():
            wanted = name
        elif held is not None and not held.is_linked:
            # Kept on the node, so switching the mode back gives the center again.
            node["held_" + name] = list(held.value) if held.kind == "VECTOR" else held.value
            node.inputs.remove(held)
    if wanted is not None:
        made = all(s.identifier != wanted for s in node.inputs)
        node.rebuild((wanted,))
        if made and "held_" + wanted in node:
            value = node["held_" + wanted]
            set_socket_value(node.inputs[wanted], value if isinstance(value, int) else list(value))


# Words of a choice that are not written with one capital.
_WORDS = {"ARAP": "ARAP", "SSH": "SSH", "GPU": "GPU", "CPU": "CPU", "CUDA": "CUDA", "ROCM": "ROCm",
          "FTETWILD": "fTetWild", "TETGEN": "TetGen"}
# Each dropdown's items, kept for good: Blender points into their strings.
_CHOICE_ITEMS: dict = {}


def _choice_label(choice: str) -> str:
    return " ".join(_WORDS.get(w, w if any(c.isdigit() for c in w) else w.title()) for w in choice.split("_"))


@dynamic_enum_items
def _choice_items(self, context):
    spec = declared(self)
    if spec is not None and spec.labels:
        key = ("", spec.labels)
        if key not in _CHOICE_ITEMS:
            _CHOICE_ITEMS[key] = [(str(i), label, "", i) for i, label in enumerate(spec.labels)]
        return _CHOICE_ITEMS[key]
    choices = spec.choices if spec is not None else ()
    held = self.value
    # A saved text that is none of the choices is shown as it is.
    extra = None if held.casefold() in {c.casefold() for c in choices} else held
    names = spec.choice_names if spec is not None else ()
    key = (extra, choices, names)
    if key not in _CHOICE_ITEMS:
        named = dict(names)  # As the panels show them; a choice with no property is read from its name.
        rows = [(c, named[c] if c in named else _choice_label(c), "", i) for i, c in enumerate(choices)]
        if extra is not None:
            rows.append((extra or "UNSET", extra or "Not Set", "Not one of the choices", len(rows)))
        _CHOICE_ITEMS[key] = rows
    return _CHOICE_ITEMS[key]


def _choice_get(self):
    spec = declared(self)
    if spec is not None and spec.labels:
        return int(self.value)
    held = (self.value or "UNSET").casefold()
    return next((i for i, row in enumerate(_choice_items(self, None)) if row[0].casefold() == held), 0)


def _choice_set(self, index):
    spec = declared(self)
    self.value = index if spec is not None and spec.labels else _choice_items(self, None)[index][0]
def _auto_apply_changed(self, context):
    if not _writing:
        _schedule(self)  # no edit of the graph


def _presets():
    from ..core.material_presets import load_material_presets

    return load_material_presets()


def _text_changed(self, context):
    if not _writing:
        with writing():
            pickers.typed(self, declared(self))
    _value_changed(self, context)  # a center mode or the keys of a node are text too


def _material_type(node):
    """The group type of the material that reaches *node*, or None where only
    Check could tell."""
    seen = set()
    while node is not None and node.name not in seen:
        seen.add(node.name)
        kind = getattr(node, "type_id", "")
        if kind == "material":
            return node.p_object_type
        if kind == "material_preset":
            preset = node.inputs.get("preset")
            if preset is None or preset.is_linked:
                return None
            return _presets().get(preset.value, {}).get("object_type")
        socket = node.inputs.get("material") if kind == "lock_material" else None
        if socket is None or not socket.is_linked:
            return None
        source = _source(socket.links[0])
        node = source.node if source is not None else None
    return None


def _padlock_choices(edit_text, object_type):
    """The list typed so far, continued by each padlock it does not name."""
    held = [n.strip() for n in edit_text.split(",")][:-1]
    head = "".join(f"{n}, " for n in held if n)
    facts = catalog().facts
    offered = facts.material(object_type) if object_type else facts.lockable()
    return [head + n for n in facts.lockable() if n in offered and n not in held]


def _choices(self, context, edit_text):
    at = (getattr(self.node, "type_id", ""), self.identifier)
    if at == ("lock_material", "parameters"):
        return _padlock_choices(edit_text, _material_type(self.node))
    if at == ("material_preset", "preset"):
        return [(name, row.get("object_type", "")) for name, row in _presets().items()]
    socket = declared(self)
    names = pickers.suggestions(self.node, self.identifier, socket.picks if socket is not None else "")
    if names is not None:
        return names
    return list(socket.choices) if socket is not None else []


def declared(socket):
    """The catalog's entry for a socket, or None for one it no longer has."""
    node = socket.node
    if not getattr(node, "type_id", ""):
        return None
    try:
        rows = catalog().outputs(node.type_id, node.props()) if socket.is_output \
            else catalog().inputs(node.type_id, node.props())
    except (KeyError, GraphError):
        return None
    return rows.get(socket.identifier)


# None is animatable: a graph reads a value as it is, so a key on one would be
# ignored. A value over time comes from a Keyframes or Time node.
_VALUES = {
    "FLOAT": lambda: FloatProperty(name="Value", precision=4, update=_value_changed, options=set()),
    "INT": lambda: IntProperty(name="Value", update=_value_changed, options=set()),
    "BOOL": lambda: BoolProperty(name="Value", update=_value_changed, options=set()),
    "VECTOR": lambda: FloatVectorProperty(
        name="Value", subtype="XYZ", precision=4, update=_value_changed, options=set()),
    "STRING": lambda: StringProperty(
        name="Value", update=_text_changed, search=_choices, search_options={"SUGGESTION"}, options=set()),
    # Any JSON value, as its text.
    "ANY": lambda: StringProperty(name="Value", description="A JSON value", update=_value_changed, options=set()),
}


def _clamped(socket, value):
    spec = declared(socket)
    if spec is not None and spec.kind in ("FLOAT", "INT"):
        if spec.minimum is not None:
            value = max(value, spec.minimum)
        if spec.maximum is not None:
            value = min(value, spec.maximum)
    return value


def _widget(prop_type, **options):
    """A widget over a socket's value that shows it its own way, and holds what
    is dragged or typed to the socket's limits. The value stays in ``value``."""
    def write(socket, value):
        socket.value = _clamped(socket, value)

    return prop_type(name="Value", get=lambda socket: socket.value, set=write, **options)


_WIDGETS = {
    "FLOAT": lambda: {
        "ui": _widget(FloatProperty, precision=4),
        "ui_fine": _widget(FloatProperty, precision=5),
        "ui_angle": _widget(FloatProperty, subtype="ANGLE", unit="ROTATION"),
        "ui_percent": _widget(FloatProperty, subtype="PERCENTAGE", precision=2)},
    "INT": lambda: {"ui": _widget(IntProperty)},
    "VECTOR": lambda: {"ui_color": _widget(FloatVectorProperty, subtype="COLOR", size=3, min=0.0, max=1.0)},
}


def widget_of(spec) -> str:
    """The property a socket's value is edited through."""
    if spec is None:
        return "value"
    if spec.kind == "VECTOR":
        return "ui_color" if spec.subtype == "COLOR" else "value"
    if spec.kind == "FLOAT":
        if spec.subtype == "ANGLE":
            return "ui_angle"
        if spec.subtype == "PERCENTAGE":
            return "ui_percent"
        if spec.precision > 4:
            return "ui_fine"
    if spec.kind in ("FLOAT", "INT") and (spec.minimum is not None or spec.maximum is not None):
        return "ui"
    return "value"


# ---------------------------------------------------------------------------
# What a material holds before a node's own settings
# ---------------------------------------------------------------------------


def inherited(node, name) -> tuple:
    """``(known, value)`` of a setting *node* does not give itself. *value* is
    None where nothing wired in gives it, and *known* is False where only Check
    could tell, as with a value wired through."""
    if node.type_id == "group":
        from ..models.groups import OBJECT_GROUP_DEFAULTS, get_object_type

        color = get_object_type(node.p_object_type)
        looks = {"color": list(color[:3]), "alpha": color[3], "show_color": True,
                 "pin_size": OBJECT_GROUP_DEFAULTS["pin_overlay_size"]}
        return True, looks.get(name)
    if node.type_id != "material":
        return True, None
    seen = set()
    socket = node.inputs.get("base")
    while socket is not None and socket.is_linked:
        source = _source(socket.links[0])
        if source is None or source.node.name in seen:
            break
        at = source.node
        seen.add(at.name)
        kind = getattr(at, "type_id", "")
        if kind == "lock_material":
            socket = at.inputs.get("material")
        elif kind == "material":
            held = at.inputs.get(name)
            if held is not None:
                return (False, None) if held.is_linked else (True, socket_value(held))
            socket = at.inputs.get("base")
        elif kind == "material_preset":
            preset = at.inputs.get("preset")
            if preset is None or preset.is_linked:
                return False, None
            return True, _presets().get(preset.value, {}).get(name)
        else:
            return False, None
    return True, None


def _title(socket, spec) -> str:
    """*spec*'s title. A Young's modulus says which unit its number is in,
    which the density-normalized switch decides."""
    if spec.name not in ("shell_young_modulus", "solid_young_modulus", "rod_young_modulus"):
        return spec.title
    held = socket.node.inputs.get("young_mod_density_normalized")
    if held is not None:
        known, value = not held.is_linked, held.value
    else:
        known, value = inherited(socket.node, "young_mod_density_normalized")
    if not known:
        return "Young's Modulus"
    return "Young's Modulus (Pa)" if value is not None and not value else spec.title


def _beside(layout, node, title):
    """A label for *title* that is wide enough for it, and the room beside it
    for its field."""
    shown = iface_(title)
    cells = len(shown) + sum(east_asian_width(c) in "WF" for c in shown)  # A wide letter takes two.
    split = layout.split(factor=min(0.5, (cells * 7 + 16) / (node.width - 40)))
    split.label(text=title)
    return split


class _Socket:
    kind = ""

    @property
    def picks(self) -> str:
        spec = declared(self) if self.kind == "STRING" and not self.is_output else None
        return spec.picks if spec is not None and not self.is_linked else ""

    def _draw_objects(self, layout, node, title):
        column = layout.column(align=True)
        column.label(text=title)
        rows = self.object_rows
        for at, (item, missing) in enumerate(zip(rows, pickers.rows_missing(rows))):
            line = column.row(align=True)
            line.alert = missing
            line.prop(item, "object", text="")
            gone = line.operator("ppf_nodes.remove_object", text="", icon="X")
            gone.node, gone.socket, gone.index = node.name, self.identifier, at
            if missing and item.object is None:
                note = column.row()
                note.alert = True
                note.label(text=iface_("Missing: {}").format(item.stored), icon="ERROR", translate=False)
        if not rows and self.value:
            column.label(text=self.value, translate=False)
        line = column.row(align=True)
        add = line.operator("ppf_nodes.add_objects", text=iface_("Add Selected"), icon="ADD", translate=False)
        add.node, add.socket = node.name, self.identifier
        empty = line.operator("ppf_nodes.add_object_row", text="", icon="PLUS")
        empty.node, empty.socket = node.name, self.identifier
        picked = line.operator("ppf_nodes.select_objects", text="", icon="RESTRICT_SELECT_OFF")
        picked.node, picked.socket, picked.index = node.name, self.identifier, -1

    def draw(self, context, layout, node, text):
        spec = declared(self)
        title = _title(self, spec) if spec is not None else text
        linked = self.is_linked or self.is_output
        # The rows of an Objects node are drawn by the node.
        rows = spec is not None and spec.names and node.type_id == "objects"
        if linked or rows or self.kind not in _VALUES:
            layout.label(text=title)
        elif spec is not None and spec.picks == "objects":
            self._draw_objects(layout, node, title)
        elif self.unset and spec is not None:
            line = layout.row(align=True)
            line.alert = not spec.optional
            line.label(text=title)
            give = line.operator("ppf_nodes.set_value", text=iface_("Set"), translate=False)
            give.node, give.socket = node.name, self.identifier
        elif spec is not None and (spec.choices or spec.labels):
            layout.prop(self, "choice", text=title)
        elif spec is not None and spec.picks in pickers._TYPES:
            found = getattr(self, pickers.pointer(spec.picks))
            column = _beside(layout, node, title).column(align=True)
            script = spec.picks == "field" and self.value == pickers.SCRIPT
            column.prop(self, pickers.pointer(spec.picks), text="",
                        **({"placeholder": pickers.SCRIPT} if script else {}))
            if found is None and self.value and not script:
                row = column.row()
                row.alert = True
                row.label(text=iface_("Missing: {}").format(self.value), icon="ERROR", translate=False)
        elif self.kind == "VECTOR":
            layout.column(align=True).prop(self, widget_of(spec), text=title)
        elif self.kind == "STRING":
            _beside(layout, node, title).row().prop(self, widget_of(spec), text="")
        else:
            layout.prop(self, widget_of(spec), text=title)
        if not linked and spec is not None:
            from .widgets import socket_buttons

            socket_buttons(layout, self, node, spec)
        if not linked and spec is not None and spec.mappable:
            add = layout.operator_menu_enum("ppf_nodes.add_recipe", "recipe", text="", icon="TEXTURE")
            add.node, add.socket = node.name, self.identifier
        if self.is_linked and not self.is_output and spec is not None and spec.mappable:
            from .map_view import showing

            on = showing(self.id_data, self.identifier)
            layout.operator("ppf_nodes.show_map", text="", icon="HIDE_OFF" if on else "HIDE_ON",
                            emboss=False).setting = self.identifier
        if not self.is_output and spec is not None and spec.optional:
            # Not an X: a text field draws one of its own, which clears it.
            remove = layout.operator("ppf_nodes.remove_setting", text="", icon="REMOVE", emboss=False)
            remove.node, remove.socket = node.name, self.identifier

    def draw_color(self, context, node):
        return _COLORS[self.kind]

    @classmethod
    def draw_color_simple(cls):
        return _COLORS[cls.kind]


def _socket_class(kind):
    fields = {"value": _VALUES[kind]()} if kind in _VALUES else {}
    if kind in _VALUES:
        # Holds no value yet: a new input the add-on has no start for.
        fields["unset"] = BoolProperty(options={"HIDDEN"})
    if kind in _WIDGETS:
        fields.update(_WIDGETS[kind]())
    if kind in ("STRING", "INT"):  # The dropdown of an input with fixed choices.
        fields["choice"] = EnumProperty(
            name="Value", items=_choice_items, get=_choice_get, set=_choice_set, options=set())
    if kind == "STRING":
        fields.update(pickers.socket_fields())
        fields["object_rows"] = CollectionProperty(type=pickers.ObjectRow)
        fields["ref"] = StringProperty(options={"HIDDEN"})
    return type(SOCKET_PREFIX + kind, (_Socket, bpy.types.NodeSocket), {
        "bl_idname": SOCKET_PREFIX + kind, "bl_label": kind.replace("_", " ").title(), "kind": kind,
        "__annotations__": fields})


def socket_value(socket):
    """A socket's own value as the graph holds it."""
    if not socket.is_output and socket.kind in _VALUES and socket.unset:
        return None
    if socket.kind == "ANY":
        text = socket.value.strip()
        if not text:
            return None
        spec = declared(socket)
        if spec is not None and spec.numbers and (rows := typed_numbers(text, spec.numbers)) is not None:
            return rows
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return text
    if socket.kind in ("FLOAT", "VECTOR"):
        from ..core.float_text import decimal_floats

        return decimal_floats(list(socket.value) if socket.kind == "VECTOR" else float(socket.value))
    if socket.kind == "STRING" and not socket.is_output:
        spec = declared(socket)
        if spec is not None and spec.picks in pickers._REFERRED and not spec.names:
            return pickers.current(socket, spec.picks)
        if spec is not None and spec.names:
            if socket.node.type_id == "objects":
                return pickers.names_of(socket.node)
            if spec.picks == "objects" and len(socket.object_rows):
                return pickers.names_of(socket)
            # A list argument with no default is not given while its field is
            # blank; "[]" gives the empty list.
            if spec.default is None and not socket.value.strip():
                return [] if spec.empty_is_list else None
            try:
                return pickers.present_names(socket, spec.picks, split_names(socket.value))
            except ValueError:
                return socket.value  # Check says what is wrong with it.
        if spec is not None and spec.picks in pickers._TYPES:
            found = getattr(socket, pickers.pointer(spec.picks))
            return found.name if found is not None else socket.value
    return socket.value


def set_socket_value(socket, value) -> None:
    if socket.kind not in _VALUES or value is None:
        return
    if socket.kind == "ANY":
        value = value if isinstance(value, str) else json.dumps(value)
    if socket.kind == "STRING":
        spec = declared(socket)
        if spec is not None and (spec.names or spec.picks):
            with writing():
                pickers.set_value(socket, spec, value)
                socket.unset = False
            return
        if isinstance(value, list):
            value = join_names(value)
    if socket_value(socket) != value:
        socket.value = value
    if socket.unset:
        socket.unset = False


class SolverNodeTree(bpy.types.NodeTree):
    """A solver setup as nodes."""

    bl_idname = TREE_ID
    bl_label = "Contact Solver Nodes"
    bl_icon = "NODETREE"

    # [feature] prop:SolverNodeTree.auto_apply
    auto_apply: BoolProperty(  # pyright: ignore
        name="Auto Apply", default=False, update=_auto_apply_changed,
        description="Apply the graph after each edit. An edit that would delete a fetched animation waits for Apply")

    def update(self):
        changed(self)


class _Node:
    type_id = ""

    @classmethod
    def poll(cls, tree):
        return tree.bl_idname == TREE_ID

    def props(self) -> dict:
        return {p.name: getattr(self, "p_" + p.name) for p in catalog().get(self.type_id).props}

    def draw_rows(self, context, layout):
        socket = self.inputs.get("names")
        if socket is None or socket.is_linked:
            return
        column = layout.column(align=True)
        rows = self.object_rows
        if not len(rows):
            for name in pickers.names_of(self):  # A linked file's graph holds them as text.
                column.label(text=name, translate=False)
        shown = len(rows) if self.show_all_rows else min(len(rows), _ROWS_SHOWN)
        listed_rows = rows[:shown]
        for at, (item, missing) in enumerate(zip(listed_rows, pickers.rows_missing(listed_rows))):
            line = column.row(align=True)
            line.alert = missing
            line.prop(item, "object", text="")
            picked = line.operator("ppf_nodes.select_objects", text="", icon="RESTRICT_SELECT_OFF")
            picked.node, picked.index = self.name, at
            gone = line.operator("ppf_nodes.remove_object", text="", icon="X")
            gone.node, gone.index = self.name, at
            if missing and item.object is None:
                note = column.row()
                note.alert = True
                note.label(text=iface_("Missing: {}").format(item.stored), icon="ERROR", translate=False)
        if len(rows) > _ROWS_SHOWN:
            column.prop(self, "show_all_rows", toggle=True,
                        text=iface_("Show Fewer") if self.show_all_rows
                        else iface_("Show {} More").format(len(rows) - _ROWS_SHOWN))
        line = layout.row(align=True)
        line.operator("ppf_nodes.add_objects", text=iface_("Add Selected"), icon="ADD", translate=False).node = self.name
        line.operator("ppf_nodes.add_object_row", text="", icon="PLUS").node = self.name
        picked = line.operator("ppf_nodes.select_objects", text="", icon="RESTRICT_SELECT_OFF")
        picked.node, picked.index = self.name, -1

    def draw_list(self, context, layout):
        names = listed.get(self.id_data.session_uid, {}).get(self.name)
        line = layout.row(align=True)
        if names is not None:
            line.label(text=iface_("{} objects").format(len(names)), translate=False)
        picked = line.operator("ppf_nodes.select_objects", text="Select", icon="RESTRICT_SELECT_OFF")
        picked.node, picked.index = self.name, -1

    def init(self, context):
        self.width = catalog().get(self.type_id).width
        self.rebuild(self.shown_inputs())
        if not _writing:
            self.start_window(())

    def shown_inputs(self) -> tuple:
        """The optional inputs a node added in the editor starts with."""
        return tuple(s.name for s in catalog().inputs(self.type_id, self.props()).values() if s.shown)

    def start_window(self, held):
        """Move the frame inputs just made to the starting frame, as the add-on
        does for a new operation."""
        made = [s for s in self.inputs if s.identifier in ("frame_start", "frame_end") and s.identifier not in held]
        if not made or self.type_id not in ("pin_operation", "static_operation", "collision_window"):
            return
        from ..core.encoder import resolve_start_frame
        from ..models.groups import get_addon_data

        shift = int(resolve_start_frame(get_addon_data(bpy.context.scene).state)) - 1
        if shift > 0:
            for socket in made:
                socket.value += shift

    def unreadable(self) -> bool:
        """Whether this is an Expression whose formula cannot be read, which
        names no inputs: those it has stay, with their links."""
        if self.type_id != "expression":
            return False
        try:
            formula.parse(self.p_expression)
        except formula.FormulaError:
            return True
        return False

    def rebuild(self, keep=()):
        """Give the node the sockets its properties call for, with the optional
        ones it has and those named by *keep*. Values and links of a socket
        that stays are kept."""
        for rows, live, inputs in (
                (catalog().inputs(self.type_id, self.props()), self.inputs, True),
                (catalog().outputs(self.type_id, self.props()), self.outputs, False)):
            held = {s.identifier: s for s in live}
            wanted = [s for s in rows.values()
                      if not s.optional or s.name in held or s.name in keep]
            stays = inputs and self.unreadable()
            retyped = {}  # name -> (value, sources) of a socket whose kind changed
            for name, socket in held.items():
                if not stays and (name not in {s.name for s in wanted}
                                  or socket.bl_idname != SOCKET_PREFIX + rows[name].kind):
                    # A file saved when this input had another kind: a list
                    # argument was a JSON text.
                    if inputs and name in rows and rows[name].names:
                        retyped[name] = (socket_value(socket), [link.from_socket for link in socket.links])
                    live.remove(socket)
            for at, spec in enumerate(wanted):
                found = next((i for i, s in enumerate(live) if s.identifier == spec.name), None)
                if found is None:
                    options = {"use_multi_input": True} if inputs and spec.multi else {}
                    made = live.new(SOCKET_PREFIX + spec.kind, spec.title, identifier=spec.name, **options)
                    if inputs and spec.mappable:
                        made.display_shape = "DIAMOND"  # It takes a value per vertex.
                    if spec.kind in _VALUES and spec.starting is not None:
                        set_socket_value(made, spec.starting)
                    elif spec.kind in ("FLOAT", "INT", "BOOL", "VECTOR"):
                        made.unset = True
                    value, sources = retyped.get(spec.name, (None, ()))
                    if isinstance(value, (str, list)) and all(isinstance(v, str) for v in value):
                        set_socket_value(made, value)
                    for source in sources:
                        self.id_data.links.new(source, made)
                    found = len(live) - 1
                if live[found].description != (text := tooltips.held(tooltips.shown(spec))):
                    live[found].description = text
                if found != at:
                    live.move(found, at)

    def draw_buttons(self, context, layout):
        for prop in catalog().get(self.type_id).props:
            if prop.name == "map_samples" and self.p_map_samples == prop.default and not any(
                    s.is_linked and s.identifier != "base" for s in self.inputs):
                continue  # Only a value wired in can vary by vertex and frame.
            if prop.name == "expression":
                layout.prop(self, "p_expression", text="", placeholder="Formula")
                if len(self.p_expression) > self.width / 6.5:  # The field shows less than this.
                    wrapped(layout, self.p_expression, self.width, "BLANK1")
                continue
            layout.prop(self, "p_" + prop.name, text="" if prop.choices else _prop_label(prop.name))
        if self.type_id == "material_preset":
            _draw_preset(layout, self)
        if self.type_id == "material" and self.p_object_type == "ROD":
            _draw_strands(layout, self)
        if self.type_id == "scene_settings":
            _draw_playback(context.scene, layout, self)
        if self.type_id == "objects":
            self.draw_rows(context, layout)
        elif self.type_id in pickers.LIST_NODES:
            self.draw_list(context, layout)
        if self.addable():
            layout.operator("ppf_nodes.add_setting", icon="ADD").node = self.name
        from .widgets import node_buttons

        node_buttons(layout, self)
        from . import actions

        if actions.running_node(self.id_data.name) == self.name and self.type_id != "output":
            layout.label(text="Running", icon="TIME")
        if self.type_id == "output":
            row = layout.row(align=True)
            row.operator("ppf_nodes.apply", icon="CHECKMARK")
            row = layout.row(align=True)
            row.operator("ppf_nodes.run_actions", icon="PLAY")
            if actions.running():
                row = layout.row(align=True)
                row.operator("ppf_nodes.stop_actions", icon="SNAP_FACE")
                row.operator("ppf_nodes.cancel_actions", icon="CANCEL")
            for icon, text in actions.status_lines(self.id_data.name):
                wrapped(layout, text, self.width, icon)
            if actions.has_results(self.id_data.name):
                layout.operator("ppf_nodes.copy_results", icon="COPYDOWN")
            from ..ui.dynamics.removed_pins import draw_removed_pins

            draw_removed_pins(layout, context, line=lambda box, note: wrapped(
                box, iface_(note[1]).format(**note[2]), self.width, note[0]))
        uid = self.id_data.session_uid
        rows = [("ERROR", m) for m in reports.get(uid, {}).get(self.name, ())] \
            + [("INFO", m) for m in cautions.get(uid, {}).get(self.name, ())]
        for icon, message in rows[:3]:
            wrapped(layout, message, self.width, icon, alert=icon == "ERROR")
        if len(rows) > 3:
            layout.label(text=iface_("and {count} more").format(count=len(rows) - 3), translate=False)

    def insert_link(self, link):
        # A material takes the type of the group it is first wired to, straight
        # or through reroutes, whichever of the two links is drawn last.
        if _writing:
            return
        if self.type_id == "material" and link.from_node == self:
            for node, socket in _targets(link.to_node, link.to_socket):
                if getattr(node, "type_id", "") == "group" and socket.identifier == "material":
                    self.take_type(node.p_object_type)
        elif (self.type_id == "group" and link.to_node == self and link.to_socket.identifier == "material"
                and link.from_node.bl_idname == "NodeReroute"):
            source = _source(link)
            if source is not None and getattr(source.node, "type_id", "") == "material":
                source.node.take_type(self.p_object_type)

    def take_type(self, object_type):
        """Retype a material that has nothing of its own and feeds at most one
        input, since a group of another type refuses it."""
        base = self.inputs.get("base")
        if len(self.inputs) == 1 and not base.is_linked and len(self.outputs[0].links) <= 1:
            if self.p_object_type != object_type:
                self.p_object_type = object_type

    def addable(self) -> list:
        held = {s.identifier: s for s in self.inputs}
        rows = [s for s in catalog().inputs(self.type_id, self.props()).values()
                if s.optional and s.name not in held]
        # Only the center input the center mode reads is offered.
        for prefix in ("spin", "scale"):
            mode = held.get(f"{prefix}_center_mode")
            centers = {f"{prefix}_{suffix}": read_by for suffix, read_by in CENTER_MODES.items()}
            if mode is not None and not mode.is_linked:
                rows = [s for s in rows if centers.get(s.name, mode.value.upper()) == mode.value.upper()]
            elif mode is None and held.keys() & centers.keys():
                rows = [s for s in rows if s.name not in centers]
        if self.type_id == "connection":
            typed = held.get("server_type")
            if typed is not None and not typed.is_linked:
                rows = [s for s in rows if connection_offers(typed.value, s.name)]
        return rows


def _draw_playback(scene, layout, node):
    """The panel's line on frames that play slower or faster than real, for the
    rates the node leaves the scene with."""
    from ..models.groups import get_addon_data
    from ..ui.dynamics import status_notes

    held = {s.identifier: s for s in node.inputs}
    names = ("use_scene_fps", "frame_rate", "time_scale")
    if not held.keys() & set(names) or any(n in held and held[n].is_linked for n in names):
        return
    state = get_addon_data(scene).state
    note = status_notes.playback_note(
        scene, *(held[n].value if n in held else getattr(state, n) for n in names))
    if note is not None:
        status_notes.draw_note(layout, note)


def _draw_preset(layout, node):
    """The group type a preset is for, and what it sets."""
    socket = node.inputs.get("preset")
    if socket is None or socket.is_linked:
        return
    row = _presets().get(socket.value)
    if row is None:
        return
    kind = row.get("object_type", "")
    settings = catalog().inputs("material", {"object_type": kind})
    column = layout.column(align=True)
    column.label(text=kind.title(), icon="MATERIAL")
    for name, value in row.items():
        if name in settings and not isinstance(value, bool):
            text = f"{value:g}" if isinstance(value, (int, float)) else str(value)
            column.label(text=join(": ", [iface_(settings[name].title), text]), translate=False)


def _draw_strands(layout, node) -> None:
    """What the rod stands for in the air of the fluid simulator it names."""
    from ..models.groups import OBJECT_GROUP_DEFAULTS
    from ..ui.dynamics.status_notes import strands_note

    values = []
    for name in ("fluid_sim", "rod_density", "strand_diameter"):
        socket = node.inputs.get(name)
        known, value = inherited(node, name) if socket is None else (not socket.is_linked, socket_value(socket))
        if not known:
            return
        values.append(OBJECT_GROUP_DEFAULTS[name] if value is None else value)
    if values[0]:
        icon, message, shown = strands_note(*values[1:])
        wrapped(layout, iface_(message).format(**shown), node.width, icon)


def _retype(node):
    """Rebuild a material node for another group type. Poisson's ratio carries
    over, and the node says which settings the new type has no input for."""
    held = {s.identifier: (s.name, socket_value(s) if not s.is_linked else None)
            for s in node.inputs if s.identifier != "base"}
    rows = catalog().inputs(node.type_id, node.props())
    moved = {}
    for name, (_, value) in held.items():
        other = f"{node.p_object_type.lower()}_poisson_ratio"
        if name not in rows and name.endswith("_poisson_ratio") and not name.startswith("skin_"):
            if other in rows and value is not None:
                moved[other] = (name, value)
    node.rebuild(tuple(moved))
    for name, (_, value) in moved.items():
        set_socket_value(node.inputs[name], value)
    carried = {old for old, _ in moved.values()}
    return [title for name, (title, _) in held.items() if name not in rows and name not in carried]


def wrapped(layout, text: str, width: float, icon: str, alert: bool = False) -> None:
    """*text* over as many lines as *width*, in UI units, asks: a label is one line."""
    column = layout.column(align=True)
    column.alert = alert
    for at, line in enumerate(textwrap.wrap(text, max(16, int((width - 30) / 6.5))) or [""]):
        column.label(text=line, icon=icon if at == 0 or icon == "NONE" else "BLANK1", translate=False)


def _rebuild(self, context):
    if not _writing:
        dropped = []
        if self.type_id == "material":
            dropped = _retype(self)
        else:
            held = tuple(s.identifier for s in self.inputs)
            self.rebuild(self.shown_inputs())
            self.start_window(held)
        if self.type_id == "group":
            for link in self.inputs["material"].links:
                source = _source(link)
                if source is not None and getattr(source.node, "type_id", "") == "material":
                    source.node.take_type(self.p_object_type)
        if self.type_id == "keyframes":
            from .key_rows import follow_kind, read_rows

            follow_kind(self)
            read_rows(self)
        changed(self.id_data)
        if dropped:
            cautions.setdefault(self.id_data.session_uid, {})[self.name] = [
                iface_("Removed, not on {type}: {names}").format(
                    type=iface_(self.p_object_type.title()), names=join(", ", [iface_(t) for t in dropped]))]


def _tool_choices(self, context, edit_text):
    # A tool that only reads does nothing as a step unless the Add menu offers
    # it; typed, it still works.
    offered = {tool for _, tools in ACTION_MENU for tool in tools}
    return [n for n in catalog().facts.tool_names() if n in offered or not n.startswith(("get_", "list_"))]


def _action_label(self):
    from .actions import title

    # Blender shows the text a node answers as it is, so it is translated here.
    return iface_(title(self.p_tool) if self.p_tool else self.bl_label)


def _graph_choices(self, context, edit_text):
    return [t.name for t in trees() if t != self.id_data]


def _prop_label(name: str) -> str:
    """The English a node's own setting, or one of its choices, is shown by."""
    return name.replace("_", " ").title()


def _prop(spec):
    label = _prop_label(spec.name)
    if spec.choices:
        return EnumProperty(
            name=label, description=spec.description, default=spec.default, update=_rebuild, options=set(),
            items=[(c, _prop_label(c), "", i) for i, c in enumerate(spec.choices)])
    if isinstance(spec.default, bool):
        return BoolProperty(name=label, description=spec.description, default=spec.default, update=_rebuild,
                            options=set())
    if isinstance(spec.default, int):
        return IntProperty(name=label, description=spec.description, default=spec.default, min=2, max=64,
                           update=_rebuild, options=set())
    search = {"tool": _tool_choices, "graph": _graph_choices}.get(spec.name)
    extra = {"search": search} if search else {}
    if spec.name == "graph":
        extra.update(get_transform=_graph_name, set_transform=_hold_graph)
    return StringProperty(name=label, description=spec.description, default=spec.default, update=_rebuild,
                          options=set(), **extra)


# A Subgraph node holds the graph it names, so a rename from anywhere (the
# editor's header, the Outliner) is read at once. The name is kept beside it for
# a graph that is gone, and follows the held graph's so that one which was
# renamed and then deleted never leaves its node on a new graph of the old name.


def _graph_name(node, stored, _is_set):
    return node.graph_tree.name if node.graph_tree is not None else stored


def _hold_graph(node, new, _stored, _is_set):
    node.graph_tree = find_tree(new)
    return new


def bind_subgraphs() -> None:
    """Hold the graph of each Subgraph node that has only its name: of an older
    file, or made again under that name. Keep the name of a held graph. Call
    inside writing()."""
    for held in trees():
        if held.library is not None:
            continue
        for node in held.nodes:
            if getattr(node, "type_id", "") != "subgraph":
                continue
            if (found := node.graph_tree) is None:
                if (found := find_tree(node.p_graph)) is not None:
                    node.graph_tree = found
                    node.graph_named = found.name
            elif node.graph_named != found.name:
                node.p_graph = found.name  # Holds by name, so restore the graph itself.
                node.graph_tree = found
                node.graph_named = found.name


# The rows an Objects node shows before it offers the rest.
_ROWS_SHOWN = 8


def _node_class(node_type):
    rows = {}
    if node_type.id == "subgraph":
        rows["graph_tree"] = PointerProperty(type=SolverNodeTree, options={"HIDDEN"})
        rows["graph_named"] = StringProperty(options={"HIDDEN"})  # the name p_graph stores
    if node_type.id == "keyframes":
        from .key_rows import SolverKeyRow

        rows["rows"] = CollectionProperty(type=SolverKeyRow)
        rows["show_all_rows"] = BoolProperty(name="Show All", default=False)
    if node_type.id == "objects":
        rows["object_rows"] = CollectionProperty(type=pickers.ObjectRow)
        rows["show_all_rows"] = BoolProperty(name="Show All", default=False)
    cls = type(NODE_PREFIX + node_type.id, (_Node, bpy.types.Node), {
        "bl_idname": NODE_PREFIX + node_type.id, "bl_label": node_type.label,
        "bl_description": node_type.description, "type_id": node_type.id, "__doc__": node_type.description,
        "__annotations__": {**rows, **{"p_" + p.name: _prop(p) for p in node_type.props}}})
    if node_type.id == "action":
        cls.draw_label = _action_label  # "Transfer Data" rather than "Action"
    return cls


# ---------------------------------------------------------------------------
# Tree <-> graph
# ---------------------------------------------------------------------------


def trees() -> list:
    return [t for t in bpy.data.node_groups if t.bl_idname == TREE_ID]


def find_tree(name):
    return next((t for t in trees() if t.name == name), None)


# A rename from the editor's header or the Outliner tells the add-on nothing, so
# what outlives one call holds a graph by its session_uid and reads the name.


def tree_of(uid):
    return next((t for t in trees() if t.session_uid == uid), None)


def _targets(node, socket) -> list:
    """``(node, socket)`` of each input a link into *socket* of *node* reaches,
    through reroutes."""
    if node.bl_idname != "NodeReroute":
        return [(node, socket)]
    return [end for link in node.outputs[0].links for end in _targets(link.to_node, link.to_socket)]


def _incoming(tree) -> dict:
    """``{(node name, input identifier): links}`` of each linked input, in one
    walk. ``NodeSocket.links`` walks every link of the tree, so asking it for
    each socket costs sockets times links."""
    found: dict = {}
    for link in tree.links:
        found.setdefault((link.to_node.name, link.to_socket.identifier), []).append(link)
    return found


def _source(link, incoming=None):
    """The output a link starts from, seen through reroutes. A caller that
    follows many links gives the tree's *incoming* (:func:`_incoming`)."""
    seen = set()
    while link is not None and link.from_node.bl_idname == "NodeReroute":
        reroute = link.from_node
        if reroute.name in seen:
            return None
        seen.add(reroute.name)
        feeding = reroute.inputs[0].links if incoming is None \
            else incoming.get((reroute.name, reroute.inputs[0].identifier))
        link = feeding[0] if feeding else None
    return link.from_socket if link is not None else None


def _fed(socket, incoming=None) -> bool:
    """Whether a live link gives the input its value. One through a muted link,
    a loose reroute or a muted node leaves the socket's own to count."""
    if not socket.is_linked:
        return False
    links = socket.links if incoming is None else incoming.get((socket.node.name, socket.identifier), ())
    return any(not link.is_muted and (source := _source(link, incoming)) is not None and not source.node.mute
               for link in links)


def _node_rows(tree, incoming, types=None) -> list:
    """The nodes of *tree* as a graph holds them, or those of *types*."""
    nodes = []
    for node in tree.nodes:
        if not getattr(node, "type_id", "") or types is not None and node.type_id not in types:
            continue
        defaults = {p.name: p.default for p in catalog().get(node.type_id).props}
        sockets = node.inputs
        if node.unreadable():
            named = catalog().inputs(node.type_id, node.props())
            sockets = [s for s in node.inputs if s.identifier in named]
        row = {
            "id": node.name, "type": node.type_id,
            "props": {k: v for k, v in node.props().items() if v != defaults[k]},
            "values": {s.identifier: v for s in sockets
                       if s.kind in _VALUES and not _fed(s, incoming) and (v := socket_value(s)) is not None},
            "location": [round(v, 1) for v in node.location_absolute],
        }
        if node.label:
            row["label"] = node.label
        if node.mute:
            row["mute"] = True
        nodes.append(row)
    return nodes


def interface_rows(tree) -> list:
    """The graph inputs and outputs of *tree*, which are all that
    :func:`~.graph.interface` reads of it. A Subgraph node asks on every
    redraw, so the rest of the graph is not read."""
    return _node_rows(tree, _incoming(tree), ("graph_input", "graph_output"))


def raw_graph(tree) -> dict:
    """*tree* as a graph, not checked."""
    incoming = _incoming(tree)
    nodes = _node_rows(tree, incoming)
    links = []
    for link in tree.links:
        if link.is_muted or not getattr(link.to_node, "type_id", ""):
            continue
        source = _source(link, incoming)
        target = link.to_node
        if target.unreadable() and link.to_socket.identifier not in catalog().inputs(target.type_id, target.props()):
            continue
        if source is not None and getattr(source.node, "type_id", ""):
            links.append((link.to_node.name, link.to_socket.identifier, link.multi_input_sort_id,
                          source.node.name, source.identifier))
    # A linked input whose source leads nowhere, through a loose reroute, is unlinked.
    links.sort(key=lambda row: row[:3])
    return {"nodes": nodes, "links": [[f"{a}.{o}", f"{b}.{i}"] for b, i, _, a, o in links]}


def read_graph(tree) -> dict:
    return normalized(catalog(), raw_graph(tree))


def library(name) -> dict:
    tree = find_tree(name)
    if tree is None:
        raise GraphError(f"there is no graph named '{name}'")
    return read_graph(tree)


def write_graph(tree, doc) -> None:
    """Make *tree* hold *doc*, a normalized graph. A node that stays keeps its
    place in the editor's selection and its frame."""
    global _writing
    for row in doc["nodes"]:
        if len(row["id"].encode()) > MAX_ID_BYTES:
            raise GraphError(f"a node id takes at most {MAX_ID_BYTES} bytes", row["id"])
    before = raw_graph(tree)
    _writing += 1
    try:
        wanted = {n["id"]: n for n in doc["nodes"]}
        for node in list(tree.nodes):
            if getattr(node, "type_id", "") and (
                    node.name not in wanted or wanted[node.name]["type"] != node.type_id):
                tree.nodes.remove(node)
        # A frame or reroute may hold a name a node is to have.
        for node in tree.nodes:
            if not getattr(node, "type_id", "") and node.name in wanted:
                node.name = node.bl_idname
        linked: dict = {}
        for _, target in doc["links"]:
            node, socket = split_end(target)
            linked.setdefault(node, set()).add(socket)
        for row in doc["nodes"]:
            node = tree.nodes.get(row["id"])
            if node is None:
                node = tree.nodes.new(NODE_PREFIX + row["type"])
                node.name = row["id"]
                # Blender selects a new node, and dragging or deleting one
                # selected node acts on every selected one.
                node.select = False
            full = catalog().props(row["type"], row["props"])
            for name, value in full.items():
                if getattr(node, "p_" + name) != value:
                    setattr(node, "p_" + name, value)
            named = {*row["values"], *linked.get(row["id"], ())}
            for socket in list(node.inputs):
                spec = declared(socket)
                if spec is not None and spec.optional and socket.identifier not in named:
                    node.inputs.remove(socket)
            node.rebuild(named)
            for socket in node.inputs:
                spec = declared(socket)
                if socket.identifier in row["values"]:
                    set_socket_value(socket, row["values"][socket.identifier])
                elif socket.identifier not in named and spec is not None and socket.kind in _VALUES:
                    if spec.starting is not None:
                        set_socket_value(socket, spec.starting)
                    elif socket.kind in ("STRING", "ANY"):
                        pickers.clear(socket, spec)  # What it held is no longer given.
                    else:
                        socket.unset = True
            if [round(v, 1) for v in node.location_absolute] != row["location"]:
                node.location_absolute = row["location"]
            node.label = row.get("label", "")
            # Set only where it differs: each set of it walks the whole tree.
            if node.mute != bool(row.get("mute")):
                node.mute = bool(row.get("mute"))
        _write_links(tree, doc["links"])
    finally:
        _writing -= 1
    tree.interface_update(bpy.context)
    changed(tree)


def _by_input(links) -> dict:
    """The sources of each linked input, in order."""
    out: dict = {}
    for source, target in links:
        out.setdefault(target, []).append(source)
    return out


def _write_links(tree, links) -> None:
    """Relink only the inputs whose sources differ. An input that keeps its
    sources keeps its links as drawn, through the artist's reroutes."""
    held, wanted = _by_input(raw_graph(tree)["links"]), _by_input(links)
    drawn = _incoming(tree)
    for target in {*held, *wanted}:
        if held.get(target) == wanted.get(target):
            continue
        node, name = split_end(target)
        socket = next(s for s in tree.nodes[node].inputs if s.identifier == name)
        for link in drawn.get((node, name), ()):
            tree.links.remove(link)
        for source in wanted.get(target, ()):
            a, out_name = split_end(source)
            tree.links.new(next(s for s in tree.nodes[a].outputs if s.identifier == out_name), socket)


def rename_tree(tree, new_name: str) -> list:
    """Rename *tree* and everything that names it by text. Returns the graphs
    whose Subgraph nodes now name it anew."""
    global _writing
    old = tree.name
    users = []
    _writing += 1
    try:
        # Before the rename: a node that holds the graph reads the new name at once.
        naming = [(other, node) for other in trees() for node in other.nodes
                  if getattr(node, "type_id", "") == "subgraph" and node.p_graph == old]
        tree.name = new_name
        for other, node in naming:
            node.p_graph = tree.name
            if other.name not in users:
                users.append(other.name)
    finally:
        _writing -= 1
    return users


def subgraph_users(tree) -> list:
    """The graphs with a Subgraph node that names *tree*."""
    return [other.name for other in trees() if other != tree and any(
        getattr(n, "type_id", "") == "subgraph" and n.p_graph == tree.name for n in other.nodes)]


def refresh_users(tree) -> None:
    """Rebuild the subgraph nodes that show *tree*, after its interface changed."""
    interface(raw_graph(tree))
    for other in trees():
        for node in other.nodes:
            if getattr(node, "type_id", "") == "subgraph" and node.p_graph == tree.name:
                node.rebuild()


# ---------------------------------------------------------------------------
# What a scene keeps
# ---------------------------------------------------------------------------


class SceneNodes(bpy.types.PropertyGroup):
    """The scene's graph, and the record of what it made."""

    # [feature] prop:SceneNodes.tree
    tree: PointerProperty(  # pyright: ignore
        type=SolverNodeTree, name="Graph", description="The graph Apply writes to this scene")
    # What Apply wrote, as JSON (nodes/apply.py). Not for editing.
    # [feature] prop:SceneNodes.record
    record: StringProperty(default="{}", options={"HIDDEN"})  # pyright: ignore


def scene_nodes(scene=None):
    return (scene or bpy.context.scene).zozo_contact_solver_nodes


_classes: list = []


def register():
    global _writing
    from .key_rows import SolverKeyRow

    _classes.extend([SolverKeyRow, pickers.ObjectRow, SolverNodeTree, SceneNodes])
    _classes.extend(_socket_class(kind) for kind in KINDS)
    _classes.extend(_node_class(t) for t in catalog().types.values())
    _writing += 1
    try:
        for cls in _classes:
            bpy.utils.register_class(cls)
    finally:
        _writing -= 1
    bpy.types.Scene.zozo_contact_solver_nodes = PointerProperty(type=SceneNodes)


def unregister():
    global _writing
    from .facts import forget_catalog

    if hasattr(bpy.types.Scene, "zozo_contact_solver_nodes"):
        del bpy.types.Scene.zozo_contact_solver_nodes
    _writing += 1
    try:
        while _classes:
            bpy.utils.unregister_class(_classes.pop())
    finally:
        _writing -= 1
    forget_reports()
    forget_catalog()
