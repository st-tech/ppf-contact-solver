# File: nodes/pickers.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The inputs that name something of the file. A node holds the datablock itself,
# so a rename follows, and beside it the name, which is what the graph and its
# JSON hold. What is not a datablock is held by what the add-on knows it by: a
# group or a fluid simulator by its UUID, a pin by its object and the vertex
# group, told from the others when it is renamed.
#
# Blender counts a node's pointer as a user of the object, so an object deleted
# from the scene would stay in the file and keep its name from a new one.
# follow() lets go of such an object, keeps its name in the node, and removes
# the object when nothing else uses it, as Delete would have.

from __future__ import annotations

import json

import bpy  # pyright: ignore
from bpy.app.handlers import persistent  # pyright: ignore
from bpy.props import PointerProperty, StringProperty  # pyright: ignore

from ..core.compat.nodes import names_stored_as_text
from .graph import GraphError, join_names, split_names
from .world import GROUPABLE, is_field

# The node types whose result is a list worth a count.
LIST_NODES = ("collection_objects", "find_objects", "filter_objects", "combine_objects")

# A "field" is a force field object, and an input that names none means the script.
SCRIPT = "SCRIPT"

_TYPES = {"object": bpy.types.Object, "field": bpy.types.Object, "collection": bpy.types.Collection,
          "image": bpy.types.Image, "text": bpy.types.Text, "material": bpy.types.Material}

# The kinds held by an identity of the add-on's own, not by a pointer.
_REFERRED = ("group", "groups", "sim", "pin")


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


def rows_missing(rows) -> list:
    """:meth:`ObjectRow.missing` of each of *rows*. For many of them the scene
    is walked once, since a lookup by name walks its objects."""
    if len(rows) <= 8:
        return [row.missing() for row in rows]
    by_name: dict = {}
    for obj in bpy.context.scene.objects:
        by_name.setdefault(obj.name, obj)
    return [bool(row.stored) if row.object is None else by_name.get(row.object.name) != row.object for row in rows]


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


def _text_socket(holder):
    """The socket whose text holds the names of *holder*, an Objects node or an
    input that lists objects."""
    return holder if isinstance(holder, bpy.types.NodeSocket) else holder.inputs.get("names")


def holder_of(node, socket: str = ""):
    """What holds the rows: *node*, or its input *socket*."""
    return next(s for s in node.inputs if s.identifier == socket) if socket else node


def names_of(holder) -> list:
    if len(holder.object_rows):
        return [row.shown for row in holder.object_rows if row.shown]
    return names_stored_as_text(_text_socket(holder), split_names)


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
    """Add a row for each of *objects* the node, or the input, does not name.
    Returns how many."""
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
    socket = _text_socket(node)
    if socket is None or not socket.value or len(node.object_rows):
        return
    try:
        names = split_names(socket.value)
    except ValueError:
        return  # Check says what is wrong with it.
    if names:  # "[]" stays: it says none, where blank says nothing.
        set_names(node, names)
        socket.value = ""


def typed(socket, spec) -> None:
    """A text written to a socket that names something: hold what it names.
    Call inside tree.writing()."""
    if spec is None:
        return
    holder = _holder(socket, spec)
    if holder is not None:
        if not socket.value:
            return
        try:
            names = split_names(socket.value)
        except ValueError:
            holder.object_rows.clear()  # The text stays, and Check refuses it.
            return
        set_names(holder, names)
        if names:
            socket.value = ""
    elif spec.picks in _REFERRED:
        bind(socket, spec.picks)
    elif spec.picks:
        setattr(socket, pointer(spec.picks), lookup(spec.picks, socket.value))


def set_value(socket, spec, value) -> None:
    """Write *value*, as the graph holds it, to a socket that names something."""
    holder = _holder(socket, spec)
    if holder is not None:
        names = split_names(value) if isinstance(value, str) else list(value)
        if names != names_of(holder) or not names:
            set_names(holder, names)
            socket.value = "" if names or spec.default is not None else "[]"
        return
    if not isinstance(value, str):
        # An empty list a blank field would not give back (tree.socket_value).
        value = "[]" if spec.names and spec.default is None and not value else join_names(list(value))
    socket.value = value
    typed(socket, spec)


def clear(socket, spec) -> None:
    """Leave an input that names something, or a text one, with nothing given.
    Call inside tree.writing()."""
    holder = _holder(socket, spec)
    if holder is not None:
        holder.object_rows.clear()
    if socket.value:
        socket.value = ""
    if spec.picks:
        typed(socket, spec)


def _holder(socket, spec):
    """What holds the object rows of a socket, or None for one without."""
    if spec.picks == "objects":
        return socket
    return socket.node if spec.names and socket.node.type_id == "objects" else None


# ---------------------------------------------------------------------------
# What is held by an identity of the add-on's own
# ---------------------------------------------------------------------------


def _identity(socket) -> dict:
    return json.loads(socket.ref) if socket.ref else {}


def _group_named(name):
    from ..models.groups import get_active_group_by_uuid, iterate_active_object_groups

    scene = bpy.context.scene
    if get_active_group_by_uuid(scene, name) is not None:
        return ""  # A UUID follows a rename as it is.
    found = [g.uuid for g in iterate_active_object_groups(scene) if g.name == name]
    return found[0] if len(found) == 1 else ""


def _group_name(uid, otherwise):
    """What names the group *uid* and no other: its name, or the UUID itself
    while it has none or shares it."""
    from ..models.groups import get_active_group_by_uuid, iterate_active_object_groups

    scene = bpy.context.scene
    group = get_active_group_by_uuid(scene, uid) if uid else None
    if group is None:
        return otherwise
    name = group.name
    if not name or sum(g.name == name for g in iterate_active_object_groups(scene)) > 1:
        return uid
    return name


def _sim_uuid(name):
    from ..models.fluid_sims import sim_by_name
    from ..models.groups import get_addon_data

    sim = sim_by_name(get_addon_data(bpy.context.scene).state, name)
    return sim.uuid if sim is not None else ""


def _sim_name(uid, otherwise):
    from ..models.fluid_sims import sim_by_uuid
    from ..models.groups import get_addon_data

    sim = sim_by_uuid(get_addon_data(bpy.context.scene).state, uid)
    return sim.name if sim is not None else otherwise


def _pin_parts(text):
    from ..models.groups import _split_pin_identifier

    return _split_pin_identifier(text)


def _renamed_group(obj, held: dict) -> str:
    """The present name of the vertex group *held* names: itself while the
    object has it, or the one new name where exactly it is gone."""
    now = vertex_group_names(obj)
    if held["vg"] in now:
        return held["vg"]
    new = [n for n in now if n not in held["names"]]
    return new[0] if len(new) == 1 and len(now) == len(held["names"]) else held["vg"]


def present_names(socket, picks, names: list) -> list:
    """*names* of a list input, each held group by the name it has now."""
    if picks != "groups":
        return names
    held = _identity(socket)
    return [_group_name(held.get(n), n) for n in names]


def current(socket, picks) -> str:
    """The text of a referred input by the present names."""
    from ..models.groups import encode_vertex_group_identifier

    if picks == "group":
        return _group_name(socket.ref, socket.value)
    if picks == "sim":
        return _sim_name(socket.ref, socket.value)
    held, obj = _identity(socket), socket.p_object
    if not held or obj is None or not _in_scene(obj):
        return socket.value
    vg = _renamed_group(obj, held)
    if socket.value.startswith("["):
        return encode_vertex_group_identifier(obj.name, vg)
    return f"{obj.name}::{vg}"


def bind(socket, picks) -> None:
    """Hold what the text of a referred input names now. Call inside tree.writing()."""
    text, ref = socket.value, ""
    if picks == "group":
        ref = _group_named(text) if text else ""
    elif picks == "sim":
        ref = _sim_uuid(text) if text else ""
    elif picks == "groups":
        from .tree import socket_value

        names = socket_value(socket)  # A text that is no list names none.
        found = {n: _group_named(n) for n in names} if isinstance(names, list) else {}
        found = {n: uid for n, uid in found.items() if uid}
        ref = json.dumps(found) if found else ""
    else:
        parts = _pin_parts(text)
        obj = lookup("object", parts[0]) if parts else None
        socket.p_object = obj
        if obj is not None and parts[1] in (names := vertex_group_names(obj)):
            ref = json.dumps({"vg": parts[1], "names": names})
    if socket.ref != ref:
        socket.ref = ref


def _follow_ref(socket, picks) -> bool:
    """Bring a referred input's text up to the present names. Returns whether it changed."""
    obj = socket.p_object if picks == "pin" else None
    if obj is not None and obj.name not in bpy.context.scene.objects:
        socket.p_object = None  # Deleted: let go of it.
        if obj.users == 0 and obj.library is None:
            bpy.data.objects.remove(obj)
        return True
    if picks == "groups":
        renamed = any(_group_name(uid, n) != n for n, uid in _identity(socket).items())
        if renamed:
            from .tree import socket_value

            socket.value = join_names(socket_value(socket))
        bind(socket, picks)
        return renamed
    text = current(socket, picks)
    changed = text != socket.value
    if changed:
        socket.value = text
    bind(socket, picks)
    return changed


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
                for row in socket.object_rows:
                    yield held, row, "object", "stored", "object"
                set_kinds = [k for k in _TYPES if getattr(socket, pointer(k)) is not None]
                if not (set_kinds or socket.value):
                    continue
                # Asked last: it reads the catalog, and this runs on every
                # update of the scene.
                kind = socket.picks
                if kind in _REFERRED:
                    continue  # _referred follows these.
                for other in set_kinds:
                    if other != kind:
                        setattr(socket, pointer(other), None)  # It no longer names one.
                if kind in _TYPES:
                    yield held, socket, pointer(kind), "value", kind


def _referred():
    """``(tree, socket, kind)`` of each input a local graph holds by identity."""
    from . import tree

    for held in tree.trees():
        if held.library is not None:
            continue
        for node in held.nodes:
            for socket in getattr(node, "inputs", ()):
                # One with no text, identity or object holds nothing to follow.
                if (getattr(socket, "kind", "") == "STRING"
                        and (socket.value or socket.ref or socket.p_object is not None)
                        and (kind := socket.picks) in _REFERRED):
                    yield held, socket, kind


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
        for held, socket, kind in _referred():
            if _follow_ref(socket, kind):
                stale.add(held)
        if not rows and not stale:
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
                    # What is already held by identity stays: its text may
                    # be a name the file was saved with before a follow.
                    if spec is not None and spec.picks and socket.value and not socket.ref:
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


def _pins():
    return sorted(f"{o.name}::{g}" for o in bpy.context.scene.objects
                  if o.type in GROUPABLE for g in vertex_group_names(o))


def _sims():
    from ..models.groups import get_addon_data

    return [s.name for s in get_addon_data(bpy.context.scene).state.fluid_sims]


def _of_every_object(collection):
    return sorted({row.name for o in bpy.context.scene.objects for row in getattr(o, collection, ())})


# The names an object holds in a list of the add-on's own.
_LISTED = {"line": "ppf_stitch_lines", "stitch_line": "ppf_stitch_lines", "map_name": "ppf_angle_maps"}


def suggestions(node, name: str, picks: str = ""):
    """What a text input offers, or None for one with no list of its own."""
    kind = getattr(node, "type_id", "")
    offered = {"group": _groups, "groups": _groups, "sim": _sims, "pin": _pins}.get(picks)
    if offered is not None:
        return offered()
    if name in _LISTED:
        return _of_every_object(_LISTED[name])
    rows = _OF_OBJECTS.get((kind, name))
    if rows is not None:
        return sorted({n for o in objects_reaching(node) for n in rows(o)})
    if (kind, name) == ("material_preset", "preset"):
        return _presets()
    return None
