# File: nodes/pickers.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The inputs that name something of the file. A node holds the datablock itself,
# so a rename follows, and beside it the name, which is what the graph and its
# JSON hold.
#
# Blender counts a node's pointer as a user of the object, so an object deleted
# from the scene would stay in the file and keep its name from a new one.
# follow() lets go of such an object, keeps its name in the node, and removes
# the object when nothing else uses it, as Delete would have.

from __future__ import annotations

import bpy  # pyright: ignore
from bpy.app.handlers import persistent  # pyright: ignore
from bpy.props import PointerProperty, StringProperty  # pyright: ignore

from .graph import GraphError, join_names, split_names
from .world import GROUPABLE, is_field

# The node types whose result is a list worth a count.
LIST_NODES = ("collection_objects", "find_objects", "filter_objects", "combine_objects")

# A "field" is a force field object, and an input that names none means the script.
SCRIPT = "SCRIPT"

_TYPES = {"object": bpy.types.Object, "field": bpy.types.Object, "collection": bpy.types.Collection,
          "image": bpy.types.Image, "text": bpy.types.Text}


def pointer(kind: str) -> str:
    """The property of a socket that holds a datablock of *kind*."""
    return "p_" + kind


def lookup(kind: str, name: str, scene=None):
    """The datablock a graph means by *name*, or None."""
    if not name:
        return None
    if kind == "object":
        return (scene or bpy.context.scene).objects.get(name)
    if kind == "field":
        obj = None if name == SCRIPT else (scene or bpy.context.scene).objects.get(name)
        return obj if obj is not None and is_field(obj) else None
    return getattr(bpy.data, kind + "s").get(name)


def _in_scene(obj) -> bool:
    # A name two objects carry resolves to the local one, so the other is not offered.
    return bpy.context.scene.objects.get(obj.name) == obj


def _pickable(self, obj) -> bool:
    return obj.type in GROUPABLE and _in_scene(obj)


def _row_picked(self, context):
    from . import tree

    if tree.is_writing():
        return
    with tree.writing():
        self.stored = self.object.name if self.object else ""
    tree.changed(self.id_data)


class ObjectRow(bpy.types.PropertyGroup):
    """One object of an Objects node."""

    # [feature] prop:ObjectRow.object
    object: PointerProperty(  # pyright: ignore
        name="Object", type=bpy.types.Object, poll=_pickable, update=_row_picked)
    # [feature] prop:ObjectRow.stored
    stored: StringProperty(options={"HIDDEN"})  # pyright: ignore

    @property
    def shown(self) -> str:
        return self.object.name if self.object else self.stored

    def missing(self) -> bool:
        """Whether the row names something the scene does not give by it."""
        if self.object is not None:
            return not _in_scene(self.object)
        return bool(self.stored)


def _picker(kind):
    def picked(self, context):
        from . import tree

        if tree.is_writing():
            return
        found = getattr(self, pointer(kind))
        with tree.writing():
            self.value = found.name if found else SCRIPT if kind == "field" else ""
        tree.changed(self.id_data)

    polls = {"object": lambda self, obj: _in_scene(obj),
             "field": lambda self, obj: _in_scene(obj) and is_field(obj) and obj.name != SCRIPT}
    extra = {"poll": polls[kind]} if kind in polls else {}
    return PointerProperty(name=kind.title(), type=_TYPES[kind], update=picked, **extra)


def socket_fields() -> dict:
    """The pointers a text socket has, one for each kind it may name."""
    return {pointer(kind): _picker(kind) for kind in _TYPES}


# ---------------------------------------------------------------------------
# The names of an Objects node
# ---------------------------------------------------------------------------


def names_of(node) -> list:
    if len(node.object_rows):
        return [row.shown for row in node.object_rows if row.shown]
    # A graph saved with the names as one text holds them on the socket.
    socket = node.inputs.get("names")
    try:
        return split_names(socket.value) if socket is not None else []
    except ValueError:
        return [socket.value]


def set_names(node, names: list) -> None:
    """Make the rows of *node* name *names*. A row that names one of them keeps
    its object. Call inside tree.writing()."""
    held = {row.shown: row.object for row in node.object_rows if row.object}
    node.object_rows.clear()
    for name in names:
        row = node.object_rows.add()
        row.stored = name
        row.object = held.get(name) or lookup("object", name)


def add_objects(node, objects) -> int:
    """Add a row for each of *objects* the node does not name. Returns how many."""
    from . import tree

    have = set(names_of(node))
    new = [o for o in objects if o.name not in have]
    with tree.writing():
        adopt(node)
        for obj in new:
            row = node.object_rows.add()
            row.stored, row.object = obj.name, obj
    return len(new)


def adopt(node) -> None:
    """Turn a node's text of names into rows. Call inside tree.writing()."""
    socket = node.inputs.get("names")
    if socket is None or not socket.value or len(node.object_rows):
        return
    try:
        names = split_names(socket.value)
    except ValueError:
        return  # Check says what is wrong with it.
    set_names(node, names)
    socket.value = ""


def typed(socket, spec) -> None:
    """A text written to a socket that names something: hold what it names.
    Call inside tree.writing()."""
    if spec is None:
        return
    if spec.names and socket.node.type_id == "objects":
        try:
            names = split_names(socket.value)
        except ValueError:
            node = socket.node
            node.object_rows.clear()  # The text stays, and Check refuses it.
            return
        set_names(socket.node, names)
        socket.value = ""
    elif spec.picks:
        setattr(socket, pointer(spec.picks), lookup(spec.picks, socket.value))


def set_value(socket, spec, value) -> None:
    """Write *value*, as the graph holds it, to a socket that names something."""
    if spec.names and socket.node.type_id == "objects":
        names = split_names(value) if isinstance(value, str) else list(value)
        if names != names_of(socket.node):
            set_names(socket.node, names)
            socket.value = ""
        return
    if not isinstance(value, str):
        # An empty list a blank field would not give back (tree.socket_value).
        value = "[]" if spec.names and spec.default is None and not value else join_names(list(value))
    socket.value = value
    typed(socket, spec)


# ---------------------------------------------------------------------------
# Following the file
# ---------------------------------------------------------------------------


def _bindings():
    """``(tree, holder, pointer property, name property, kind)`` of each name a
    local graph holds."""
    from . import tree

    for held in tree.trees():
        if held.library is not None:
            continue
        for node in held.nodes:
            if getattr(node, "type_id", "") == "objects":
                for row in node.object_rows:
                    yield held, row, "object", "stored", "object"
            for socket in getattr(node, "inputs", ()):
                if getattr(socket, "kind", "") != "STRING":
                    continue
                set_kinds = [k for k in _TYPES if getattr(socket, pointer(k)) is not None]
                if not (set_kinds or socket.value):
                    continue
                kind = socket.picks
                for other in set_kinds:
                    if other != kind:
                        setattr(socket, pointer(other), None)  # It no longer names one.
                if kind:
                    yield held, socket, pointer(kind), "value", kind


# The names that held a datablock at the last follow.
_held: set = set()


@persistent
def follow(_scene=None, _depsgraph=None):
    """Keep each held datablock and its name together: a rename updates the
    name, a deleted object is let go of, and a name that exists again is held."""
    from . import tree

    screen = bpy.context.screen
    if (screen is not None and screen.is_animation_playing) or bpy.app.is_job_running("RENDER"):
        return
    stale, holding = set(), set()  # graphs to mark as edited
    released = set()  # objects no scene has
    with tree.writing():
        tree.bind_subgraphs()
        rows = list(_bindings())
        if not rows:
            return
        present = {o.as_pointer() for s in bpy.data.scenes for o in s.objects}
        for held, holder, ptr, attr, kind in rows:
            found, name = getattr(holder, ptr), getattr(holder, attr)
            if found is None:
                if (again := lookup(kind, name)) is not None:
                    setattr(holder, ptr, again)
                    holding.add((held.session_uid, kind, name))
                elif (held.session_uid, kind, name) in _held:
                    stale.add(held)  # Blender removed it outright.
                continue
            if found.name != name:
                setattr(holder, attr, found.name)
                stale.add(held)
            if kind in ("object", "field") and found.as_pointer() not in present:
                setattr(holder, ptr, None)
                released.add(found)
                stale.add(held)
            else:
                holding.add((held.session_uid, kind, found.name))
    for obj in released:
        # A linked object is its library's, and takes no name of a local one.
        if obj.users == 0 and obj.library is None:
            bpy.data.objects.remove(obj)
    _held.clear()
    _held.update(holding)
    for held in stale:
        tree.changed(held)


@persistent
def load(_scene=None, _depsgraph=None):
    """A graph saved with names as text gets its rows and pointers."""
    from . import tree

    _held.clear()  # of the file that closed
    with tree.writing():
        tree.bind_subgraphs()
        for held in tree.trees():
            if held.library is not None:
                continue
            for node in held.nodes:
                if getattr(node, "type_id", "") == "objects":
                    adopt(node)
                for socket in getattr(node, "inputs", ()):
                    spec = tree.declared(socket)
                    if spec is not None and spec.picks and socket.value:
                        typed(socket, spec)


# ---------------------------------------------------------------------------
# Suggestions
# ---------------------------------------------------------------------------


def wired_objects(node):
    """The scene's objects wired to a node, or None while it reaches none."""
    from .evaluate import reaching
    from .facts import catalog
    from .tree import library, read_graph
    from .world import World

    scene = bpy.context.scene
    try:
        names = reaching(catalog(), read_graph(node.id_data), World(scene), library, node.name)
    except GraphError:
        return None
    if names is None:
        return None
    return [o for name in names if (o := scene.objects.get(name)) is not None]


def input_objects(node, name: str):
    """The scene's objects wired to the input *name*, or None while it is not
    wired. Raises GraphError where what is wired cannot be read."""
    from .evaluate import Context, Evaluator
    from .facts import catalog
    from .tree import library, read_graph
    from .world import World

    socket = next((s for s in node.inputs if s.identifier == name), None)
    if socket is None or not socket.is_linked:
        return None
    scene = bpy.context.scene
    names = Evaluator(catalog(), read_graph(node.id_data), World(scene), library).objects(node.name, name, Context())
    return [o for n in names if (o := scene.objects.get(n)) is not None]


def objects_reaching(node) -> list:
    """The scene's objects a node's values are read for: those wired to it,
    or every object while nothing is."""
    found = wired_objects(node)
    return list(bpy.context.scene.objects) if found is None else found


def vertex_group_names(obj):
    if obj.type == "MESH":
        return [g.name for g in obj.vertex_groups]
    if obj.type == "CURVES":
        return ["Roots", *(a.name for a in obj.data.attributes if not a.name.startswith("."))]
    return [k[len("_pin_"):] for k in obj.keys() if k.startswith("_pin_")]


def _attributes(obj):
    names = [g.name for g in obj.vertex_groups] if obj.type == "MESH" else []
    for row in getattr(obj.data, "attributes", ()):
        if (row.domain == "POINT" and row.data_type in ("FLOAT", "INT", "BOOLEAN", "INT8")
                and not row.name.startswith(".")):
            names.append(row.name)
    return names


def _uv_maps(obj):
    return [layer.name for layer in obj.data.uv_layers] if obj.type == "MESH" else []


def _shape_keys(obj):
    keys = getattr(obj.data, "shape_keys", None)
    return [k.name for k in keys.key_blocks] if keys is not None else []


_OF_OBJECTS = {
    ("pin", "vertex_group"): vertex_group_names,
    ("vertex_attribute", "name"): _attributes,
    ("image_texture", "uv_map"): _uv_maps,
    ("uv", "uv_map"): _uv_maps,
    ("bend_reference", "name"): _shape_keys,
}


def _presets():
    from ..core.material_presets import load_material_presets

    return list(load_material_presets())


def _groups():
    from ..models.groups import iterate_active_object_groups

    return [g.name for g in iterate_active_object_groups(bpy.context.scene) if g.name]


def suggestions(node, name: str):
    """What a text input offers, or None for one with no list of its own."""
    kind = getattr(node, "type_id", "")
    rows = _OF_OBJECTS.get((kind, name))
    if rows is not None:
        return sorted({n for o in objects_reaching(node) for n in rows(o)})
    if (kind, name) == ("material_preset", "preset"):
        return _presets()
    if kind == "action" and name == "group_uuid":
        return _groups()
    return None
