# File: core/uuid_registry.py
# License: GPL-3.0-or-later
#
# Stable UUID-based identification for Blender objects.
# UUIDs are stored as custom properties on objects and persist across renames.
# Vertex groups are identified by a content hash of their vertex indices,
# enabling recovery after renames.

from __future__ import annotations

import contextlib
import functools
import hashlib
import re
import struct
import time
import uuid as _uuid

import bpy  # pyright: ignore
import numpy as np

_OBJ_UUID_KEY = "_solver_uuid"


def _is_writable(obj: bpy.types.Object) -> bool:
    """True when a custom property written to obj is kept by the .blend.

    Nothing written on a library-linked object is saved. A library override
    takes the write, and the property is gone on the next open: Blender
    saves an override's differences from its source, and a property the
    source lacks is none of them. An identifier recorded there would leave
    the group, pair or reference that names it pointing at nothing. An
    override whose source already carries an identifier keeps that one.
    """
    return obj.library is None and obj.override_library is None


def identifiers_of(objects) -> dict:
    """Each writable object's identifier, None where it has none, by
    session uid. ``restore_identifiers`` puts them back."""
    return {
        obj.session_uid: obj.get(_OBJ_UUID_KEY)
        for obj in objects if _is_writable(obj)
    }


def restore_identifiers(before: dict) -> None:
    """Give every object read by ``identifiers_of`` the identifier it had.

    For a call that answered it wrote nothing after stamping objects it
    checked: no undo step takes those stamps back.
    """
    for obj in bpy.data.objects:
        if obj.session_uid not in before:
            continue
        uid = before[obj.session_uid]
        if obj.get(_OBJ_UUID_KEY) == uid:
            continue
        if uid is None:
            del obj[_OBJ_UUID_KEY]
            _index.objects = None
        else:
            obj[_OBJ_UUID_KEY] = uid
            _index.objects = None


def resolve_uuid_owner(
    objs: "list[bpy.types.Object]", prev_name: "str | None", held_for=None,
) -> "bpy.types.Object":
    """Pick the original object among several sharing one UUID.

    The object made first wins (see below). Among objects the open file was
    read with, the one whose name matches *prev_name* (the last-known name
    of the UUID's holder, this file only), else the one under the name the
    records keep, else the shortest name. Used by get_or_create_object_uuid,
    the depsgraph handler and the settle pass, so the original-vs-copy
    decision is identical everywhere.

    *held_for*, when given, answers ``_names_records_hold`` for a UUID from
    one walk made for every UUID a pass resolves.

    An object of this file wins over a linked one of the same UUID (a
    library that is a copy of this file): the linked one cannot take or lose
    a UUID, and a group's member is the object it can write to.
    """
    writable = [o for o in objs if _is_writable(o)]
    if writable:
        objs = writable
    # A copy (Scene > Full Copy, Duplicate, an append) is a new object, made
    # after the one it copies, and Blender keeps an object's session_uid
    # through undo and redo. So an object the open file was read with is
    # never the copy of one made since, and of two made since, the earlier
    # is the original. Names cannot tell: Blender gives a copy the lowest
    # free number, so the copy of "Field.002" is "Field.001" when that name
    # is free, and the shorter or smaller name was the copy's.
    loaded = [o for o in objs if _read_with_file(o)]
    if not loaded:
        return min(objs, key=lambda o: o.session_uid)
    objs = loaded
    if len(objs) == 1:
        return objs[0]
    # Only a file saved with a shared UUID (before the copies were told
    # apart) gets here: both were read with it.
    if prev_name:
        for o in objs:
            if o.name == prev_name:
                return o
    # A record (a group's member, a pin, a merge pair, a force field's
    # source, a bend reference) names its object by UUID and keeps the name
    # it last saw: the object under that name is the one it means.
    uid = str(objs[0].get(_OBJ_UUID_KEY, ""))
    held = held_for(uid) if held_for is not None else _names_records_hold({uid})[uid]
    for o in objs:
        if o.name in held:
            return o
    return min(objs, key=lambda o: (len(o.name), o.name))


# The largest session_uid among the objects the open file was read with
# (None while a file is being read, and before the add-on first looked).
# Blender numbers every new data-block above every existing one.
_read_watermark: list = [None]


def _note_read_objects() -> None:
    # Blender enables add-ons at startup before it reads the startup file,
    # with no data to read; that file's load_post sets the mark.
    if not isinstance(bpy.data, bpy.types.BlendData):
        _read_watermark[0] = None
        return
    _read_watermark[0] = max((o.session_uid for o in bpy.data.objects), default=0)


def _read_with_file(obj) -> bool:
    mark = _read_watermark[0]
    return mark is None or obj.session_uid <= mark


def _record_name_fields(props, ident: str) -> tuple:
    """The fields of a record that hold the display name of the object its
    string field *ident* names by UUID."""
    if ident == "uuid":
        return ("name",)
    if ident.endswith("_uuid"):
        stem = ident[:-len("_uuid")]
        return (stem, stem + "_name")
    return ()


def _names_records_hold(uids: "set[str]") -> "dict[str, set[str]]":
    """The object names every record of every scene keeps for each UUID of
    *uids*, from one walk."""
    from ..models.groups import decode_vertex_group_identifier, get_addon_data, has_addon_data

    found: dict = {uid: set() for uid in uids}

    def walk(pg, depth: int) -> None:
        if depth > 8:
            return
        props = {prop.identifier: prop for prop in pg.bl_rna.properties}
        for ident, prop in props.items():
            if ident == "rna_type":
                continue
            if prop.type == "STRING":
                names = found.get(getattr(pg, ident))
                if names is None:
                    continue
                if ident == "object_uuid" and "name" in props and "vg_hash" in props:
                    obj_name, _ = decode_vertex_group_identifier(pg.name)
                    if obj_name:
                        names.add(obj_name)
                    continue
                for name_ident in _record_name_fields(props, ident):
                    if name_ident in props and props[name_ident].type == "STRING":
                        names.add(getattr(pg, name_ident))
                        break
            elif prop.type == "POINTER":
                child = getattr(pg, ident)
                if isinstance(child, bpy.types.PropertyGroup):
                    walk(child, depth + 1)
            elif prop.type == "COLLECTION":
                for item in getattr(pg, ident):
                    if isinstance(item, bpy.types.PropertyGroup):
                        walk(item, depth + 1)

    for scene in bpy.data.scenes:
        if has_addon_data(scene):
            walk(get_addon_data(scene), 0)
    for names in found.values():
        names.discard("")
    return found


def _rewrite_uids(pg, mapping: dict, changed: set) -> None:
    """Replace each UUID *old* of *mapping* (old -> (new, new_name)) by its
    *new* in every string of the property group *pg* and the groups nested
    in it, and give each record that named the object by *old* the display
    name *new_name*. Adds to *changed* every *old* that was replaced.

    Walks the registered properties, so a reference a later version adds is
    covered without a list to extend. A string that only contains *old*
    (the cross-stitch JSON of a merge pair) is rewritten as well. One walk
    for every copy of a scene: a walk per copy made a Full Copy of a scene
    of n objects cost n walks of n records.
    """
    _rewrite_uids_in(pg, mapping, _held_uuids(mapping), changed, 0)


# A UUID as ``uuid4`` writes it, also where one overlaps another.
_UUID_TEXT = re.compile(
    r"(?=([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}))")


def _held_uuids(mapping: dict):
    """A function giving the keys of *mapping* a text contains, in the order
    of *mapping*. Trying each key on each text cost keys times texts."""
    order = {old: i for i, old in enumerate(mapping)}
    others = [old for old in mapping if len(old) != 36 or not _UUID_TEXT.match(old)]
    shortest = min(map(len, mapping))

    def held(text: str) -> list:
        if len(text) <= shortest:
            return []
        found = {uid for uid in _UUID_TEXT.findall(text) if uid in order}
        found.update(old for old in others if old in text)
        return sorted(found, key=order.__getitem__)

    return held


def _rewrite_uids_in(pg, mapping: dict, held, changed: set, depth: int) -> None:
    """:func:`_rewrite_uids`, *held* being its ``_held_uuids``."""
    from ..models.groups import (
        decode_vertex_group_identifier,
        encode_vertex_group_identifier,
    )

    if depth > 8:
        return
    props = {prop.identifier: prop for prop in pg.bl_rna.properties}
    for ident, prop in props.items():
        if ident == "rna_type":
            continue
        if prop.type == "STRING":
            value = getattr(pg, ident)
            hit = mapping.get(value)
            if hit is None:
                rewritten = value
                for old in held(value):
                    if old in rewritten:
                        rewritten = rewritten.replace(old, mapping[old][0])
                        changed.add(old)
                if rewritten != value:
                    setattr(pg, ident, rewritten)
                continue
            new, new_name = hit
            setattr(pg, ident, new)
            changed.add(value)
            # A record names its object by uuid and keeps the name to show.
            if ident == "object_uuid" and "name" in props and "vg_hash" in props:
                _, vg = decode_vertex_group_identifier(pg.name)
                if vg is not None:
                    pg.name = encode_vertex_group_identifier(new_name, vg)
            else:
                for name_ident in _record_name_fields(props, ident):
                    if name_ident in props and props[name_ident].type == "STRING":
                        setattr(pg, name_ident, new_name)
                        break
        elif prop.type == "POINTER":
            child = getattr(pg, ident)
            if isinstance(child, bpy.types.PropertyGroup):
                _rewrite_uids_in(child, mapping, held, changed, depth + 1)
        elif prop.type == "COLLECTION":
            for item in getattr(pg, ident):
                if isinstance(item, bpy.types.PropertyGroup):
                    _rewrite_uids_in(item, mapping, held, changed, depth + 1)


def _hand_over_copies(pairs: list) -> set:
    """Hand the scenes that hold a copy but not its original over to the
    copy, for every ``(copy, owner, uid, new_uid)`` of *pairs* at once.

    Scene > Full Copy (and appending a scene from a copy of this file) makes
    every object a new one with the UUID of the original, and the scene's
    groups, pins, merge pairs and force fields still name that UUID. The
    original is not in the new scene, so each tool and button of that scene
    read and wrote the other scene's object, its cache and its pins. The
    UUID stays with the original; the references in the scenes that hold the
    copy and not the original follow the copy, which gets its *new_uid*. A
    solve cache or capture is the original's and is not carried over: the
    copy drops the modifier that plays the original's file and the captured
    flags of the pins that named it. Of two copies of one UUID in a scene
    that does not hold the original, the one made first takes the records.

    Returns the ``as_pointer()`` of every copy a scene was handed to.
    """
    from ..models.groups import get_addon_data, has_addon_data, iterate_object_groups

    if not pairs:
        return set()
    ordered = sorted(pairs, key=lambda pair: pair[0].session_uid)
    handed: set = set()
    for scene in bpy.data.scenes:
        if not has_addon_data(scene):
            continue
        held = {o.as_pointer() for o in scene.objects}
        mapping: dict = {}
        takers: dict = {}
        for copy, owner, uid, new_uid in ordered:
            if (copy.as_pointer() not in held or owner.as_pointer() in held
                    or uid in mapping):
                continue
            mapping[uid] = (new_uid, copy.name)
            takers[uid] = copy
        if not mapping:
            continue
        changed: set = set()
        _rewrite_uids(get_addon_data(scene), mapping, changed)
        for uid in changed:
            handed.add(takers[uid].as_pointer())
        if not changed:
            continue
        given = {mapping[uid][0] for uid in changed}
        # The scene's record of fetched frames was the original's: the copy
        # owns no solve under its new UUID, so the record must not read as
        # frames its objects have (a Bake or a render stayed silent about the
        # unfetched ones, and a Fetch All skipped them).
        state = get_addon_data(scene).state
        for new in given:
            state.note_dropped_cache(new)
        for group in iterate_object_groups(scene):
            for pin_item in group.pin_vertex_groups:
                if pin_item.object_uuid in given and pin_item.has_captured_anim:
                    from ..ui.dynamics.pin_capture_ops import drop_captured_flag
                    drop_captured_flag(pin_item)
    if handed:
        from .pc2 import CACHE_FOLDER_KEY, remove_orphan_solver_cache
        for copy, _, _, _ in pairs:
            if copy.as_pointer() not in handed:
                continue
            remove_orphan_solver_cache(copy)
            # A Curve or Hair Curves object names the folder its solve is in
            # on itself; the copy owns no solve, so the record is the
            # original's.
            if CACHE_FOLDER_KEY in copy:
                del copy[CACHE_FOLDER_KEY]
    return handed


def adopt_copy_in_scenes(copy: bpy.types.Object, owner: bpy.types.Object,
                         uid: str, new_uid: str) -> bool:
    """:func:`_hand_over_copies` for one copy. Returns True when a scene was
    handed over."""
    return copy.as_pointer() in _hand_over_copies([(copy, owner, uid, new_uid)])


def _drop_copied_tints(pairs: list) -> None:
    """Give a copy of a group's member back the default viewport color.

    Shift+D, Alt+D, copy and paste and Separate hand the member's group tint
    to the new object, which is in no group: it read as simulated while the
    solver never saw it. *pairs* is ``(copy, owner, uid)`` for copies no
    scene was handed to. A color that is not the member's is the user's own.
    """
    from ..models.groups import has_addon_data, iterate_active_object_groups

    if not pairs:
        return
    members = {
        assigned.uuid
        for scene in bpy.data.scenes if has_addon_data(scene)
        for group in iterate_active_object_groups(scene)
        for assigned in group.assigned_objects
    }
    for copy, owner, uid in pairs:
        if uid in members and tuple(copy.color) == tuple(owner.color):
            copy.color = (1.0, 1.0, 1.0, 1.0)


def get_or_create_object_uuid(obj: bpy.types.Object) -> str:
    """Get or assign a stable UUID for a Blender object.

    If another object shares the same UUID (duplicate), the object that is
    referenced by a group keeps its UUID; the other gets a fresh one.

    For library-linked objects and library overrides no custom prop is
    kept, so we return any existing UUID but never create one.  Callers
    that receive an empty string MUST treat the object as unidentifiable.
    """
    uid = obj.get(_OBJ_UUID_KEY)
    if uid:
        uid = str(uid)
        # Only run duplicate-resolution for writable objects.  A linked
        # object cannot participate in reassignment anyway.
        if not _is_writable(obj):
            return uid
        # Fast path: the depsgraph rename/duplicate handler keeps UUIDs
        # unique and warms ``_cache`` (uuid -> owner name); ``resolve_*``
        # also warms it via ``get_object_by_uuid``. When the cache maps
        # this uid back to *this* exact object there is a single owner, so
        # the O(M) collision scan below is redundant. Skipping it turns the
        # common encode case (this is called several times per object) from
        # O(objects^2) into O(objects). The authoritative scan still runs
        # on a cold/miss cache, so correctness is unchanged.
        # An object of this file (writable, not an evaluated copy) is the one
        # its name resolves to: local names are unique and come first.
        # Asking ``bpy.data.objects.get`` instead walks the object list.
        if _cache.get(uid) == obj.name and not obj.is_evaluated:
            return uid
        # Gather every object currently carrying this UUID. A duplicate
        # (e.g. produced by duplicate-obj) copies the custom property, so
        # more than one object may share it; handle >2-way collisions too.
        # The walk warms the cache for every UUID on one object: a script in
        # a background Blender, where no settle pass runs, asks about each
        # object of a file it just opened, and a walk each grew with the
        # square of the file.
        carriers: dict = {}
        for o in bpy.data.objects:
            held = o.get(_OBJ_UUID_KEY)
            if held:
                carriers.setdefault(str(held), []).append(o)
        for held, owners in carriers.items():
            if len(owners) == 1:
                _cache[held] = owners[0].name
        objs = carriers.get(uid, [])
        if len(objs) <= 1:
            _cache[uid] = obj.name
            return uid
        # Decide who keeps the UUID using the same policy as the depsgraph
        # handler: prefer the object tracked under this UUID in the previous
        # tick (_prev_names), else the shortest name. Reassign every other
        # writable object a fresh UUID. Names alone are NOT the deciding
        # factor; they may have diverged since the duplicate appeared.
        owner = resolve_uuid_owner(objs, _prev_names.get(uid))
        for other in objs:
            if other is owner or not _is_writable(other):
                # Unwritable non-owners (library-linked) cannot be fixed
                # here; the duplicate UUID persists harmlessly until a
                # writable copy is made.
                continue
            new_uid = str(_uuid.uuid4())
            other[_OBJ_UUID_KEY] = new_uid
            _index.objects = None
            _cache[new_uid] = other.name
            if not adopt_copy_in_scenes(other, owner, uid, new_uid):
                _drop_copied_tints([(other, owner, uid)])
            # If the object we were handed is itself a non-owner, return
            # its NEW UUID rather than the original.
            if other is obj:
                uid = new_uid
        return uid
    if not _is_writable(obj):
        return ""
    uid = str(_uuid.uuid4())
    obj[_OBJ_UUID_KEY] = uid
    _index.objects = None
    if not obj.is_evaluated:
        _cache[uid] = obj.name
    return uid


def get_object_uuid(obj: bpy.types.Object) -> str:
    """Get UUID of an object, or empty string if none assigned."""
    uid = obj.get(_OBJ_UUID_KEY)
    return str(uid) if uid else ""


_cache: dict[str, str] = {}  # uuid -> object name (lazy, warm)


class _Shared(list):
    """The objects of this file that carry one UUID, in Blender's order: a
    copy the settle pass has not told apart yet."""


class _ObjectIndex:
    """What the open ``object_index`` blocks share, and how many ``settled``
    blocks are open. Empty outside them, so there is nothing of a file here
    for a load to forget."""

    def __init__(self):
        self.depth = 0  # nested blocks open
        self.objects: "dict | None" = None  # UUID -> object, once asked
        self.memo: dict = {}  # what ``index_memo`` built
        self.settled = 0  # nested ``settled`` blocks open
        # UUIDs of the groups whose pin names a tool has brought up to date
        # within the ``settled`` blocks now open.
        self.pins_synced: set = set()


_index = _ObjectIndex()


@contextlib.contextmanager
def object_index():
    """Answer ``get_object_by_uuid`` from one walk of the file while the body
    runs.

    ``bpy.data.objects.get`` walks the object list, so a loop of lookups grows
    with the square of the file. Only for code that adds, removes, renames or
    re-identifies no object: a panel draw, a viewport draw, an enum items
    callback.
    """
    _index.depth += 1
    try:
        yield
    finally:
        _index.depth -= 1
        if not _index.depth:
            _index.objects = None
            _index.memo.clear()


def index_memo(key, build):
    """``build()``, built once per *key* while an ``object_index`` block is
    open. Outside one it builds every time.

    A panel draw asks a dropdown for its items several times, and each
    dropdown of a group lists the same objects.
    """
    if not _index.depth:
        return build()
    found = _index.memo.get(key)
    if found is None:
        found = _index.memo[key] = build()
    return found


def object_named(name: str) -> "bpy.types.Object | None":
    """``bpy.data.objects.get(name)``, from one walk of the file while an
    ``object_index`` block is open: that lookup walks the object list."""
    if not _index.depth:
        return bpy.data.objects.get(name)
    return index_memo("objects by name", _first_by_name).get(name)


def _first_by_name() -> dict:
    found: dict = {}
    for obj in bpy.data.objects:
        found.setdefault(obj.name, obj)
    return found


def with_object_index(fn):
    """Run *fn*, a function taking the arguments it is given, inside
    ``object_index``. For draw methods and poll functions."""
    @functools.wraps(fn)
    def wrapper(self, context):
        with object_index():
            return fn(self, context)

    return wrapper


def _indexed_objects() -> dict:
    found = _index.objects
    if found is None:
        found = {}
        for obj in bpy.data.objects:
            uid = obj.get(_OBJ_UUID_KEY)
            if not uid:
                continue
            uid = str(uid)
            held = found.get(uid)
            if held is None:
                found[uid] = obj
            elif obj.library is None:
                # An object of this file before a linked one, as below.
                if isinstance(held, _Shared):
                    held.append(obj)
                elif held.library is not None:
                    found[uid] = obj
                else:
                    found[uid] = _Shared((held, obj))
        _index.objects = found
    return found


def get_object_by_uuid(uid: str) -> "bpy.types.Object | None":
    """Find a Blender object by its UUID. O(1) inside ``object_index``."""
    if not uid:
        raise ValueError("get_object_by_uuid called with empty/None UUID")
    if _index.depth:
        obj = _indexed_objects().get(uid)
        if not isinstance(obj, _Shared):
            return obj
        # The one the cache names, else the first, as below. Asking Blender by
        # name walks the object list, once for each object after a Full Copy.
        name = _cache.get(uid)
        obj = next((one for one in obj if one.name == name), obj[0])
        _cache[uid] = obj.name
        return obj
    # Try cache
    name = _cache.get(uid)
    if name:
        obj = bpy.data.objects.get(name)
        if obj and obj.get(_OBJ_UUID_KEY) == uid:
            return obj
    # Cache miss — scan once. An object of this file before a linked one that
    # carries the same UUID (a library that is a copy of this file), whatever
    # order Blender lists them in.
    linked = None
    for obj in bpy.data.objects:
        if obj.get(_OBJ_UUID_KEY) == uid:
            if obj.library is not None:
                linked = linked or obj
                continue
            _cache[uid] = obj.name
            return obj
    if linked is not None:
        _cache[uid] = linked.name
    return linked


def resolve_assigned(assigned) -> "bpy.types.Object | None":
    """Resolve an AssignedObject by UUID.

    Syncs display-cache names if the object was renamed.
    Auto-migration at load_post (core.compat.scene_identifiers) populates
    UUIDs on every AssignedObject before this is reached — a missing UUID
    here means the record was never migrated (e.g. programmatic insertion
    without going through the proper API), and we return None to surface
    the failure rather than silently pick by name.
    """
    uid = getattr(assigned, "uuid", "")
    if not uid:
        raise ValueError(
            f"resolve_assigned: AssignedObject has empty UUID"
            f" (name={getattr(assigned, 'name', '?')})"
        )
    obj = get_object_by_uuid(uid)
    if obj is None:
        return None
    if hasattr(assigned, "name") and assigned.name != obj.name:
        _sync_all_names(uid, obj.name)
    return obj


def _sync_all_names(uid: str, new_name: str):
    """:func:`_sync_names` for one UUID."""
    _sync_names({uid: new_name})


def _sync_names(names: "dict[str, str]"):
    """Sync every stored display name that references a UUID of *names*
    (UUID -> the object's current name) across the addon.

    One walk for every UUID of a pass: the first update of every object after
    a file is opened (or of many objects added at once) syncs them all, and a
    walk per object made that grow with the square of the object count.

    Identity-carrying strings that get reconciled:
      - AssignedObject.name                  (group membership display)
      - PinVertexGroupItem.name              (composite [obj][vg])
      - MergePairItem.object_a / object_b    (snap-pair display)

    Not synced here: vertex-group renames.  Those don't change an object's
    name; ``resolve_pin`` handles VG-rename reconciliation via content hash.
    cross_stitch_json is UUID-only since the latest migration.
    """
    if not names:
        return
    try:
        from ..models.groups import (
            decode_vertex_group_identifier,
            encode_vertex_group_identifier,
            get_addon_data,
            iterate_active_object_groups,
        )
        scene = bpy.context.scene
        if not scene:
            return
        for group in iterate_active_object_groups(scene):
            for assigned in group.assigned_objects:
                new_name = names.get(assigned.uuid)
                if new_name is not None and assigned.name != new_name:
                    assigned.name = new_name
            for pin_item in group.pin_vertex_groups:
                new_name = names.get(pin_item.object_uuid)
                if new_name is None:
                    continue
                obj_name, vg_name = decode_vertex_group_identifier(pin_item.name)
                if obj_name and obj_name != new_name:
                    pin_item.name = encode_vertex_group_identifier(new_name, vg_name)
        root = get_addon_data(scene)
        if hasattr(root, "state"):
            for pair in (*root.state.merge_pairs, *root.state.tacks):
                new_name = names.get(pair.object_a_uuid)
                if new_name is not None and pair.object_a != new_name:
                    pair.object_a = new_name
                new_name = names.get(pair.object_b_uuid)
                if new_name is not None and pair.object_b != new_name:
                    pair.object_b = new_name
    except Exception:
        pass


@functools.cache
def _pin_name_decoder():
    # ``models.groups`` needs this module first, and an import statement for
    # each pin of a redraw is a good part of looking the pin up.
    from ..models.groups import decode_vertex_group_identifier
    return decode_vertex_group_identifier


def resolve_pin(pin_item) -> "bpy.types.Object | None":
    """Resolve a PinVertexGroupItem's object by UUID, syncing stale names."""
    uid = getattr(pin_item, "object_uuid", "")
    if not uid:
        raise ValueError(
            f"resolve_pin: PinVertexGroupItem has empty object_uuid"
            f" (name={getattr(pin_item, 'name', '?')})"
        )
    obj = get_object_by_uuid(uid)
    if not obj:
        return None
    # Sync stale pin identifier for object and vertex group renames
    try:
        obj_name, vg_name = _pin_name_decoder()(pin_item.name)
        if obj_name and vg_name:
            updated_obj = obj_name != obj.name
            if not updated_obj and _vg_slot_exists(obj, vg_name):
                return obj  # nearly every pin of every draw and tool call
            # Resolve VG rename via content hash
            stored_hash = int(pin_item.vg_hash) if pin_item.vg_hash else 0
            old_vg_name = vg_name
            if stored_hash:
                current_vg = resolve_vg_name(obj, vg_name, stored_hash)
                if current_vg != vg_name:
                    vg_name = current_vg
                    updated_obj = True  # force name update
            if updated_obj:
                from ..models.groups import encode_vertex_group_identifier
                # VG rename: carry the captured cache, which is keyed by the
                # vertex-group name, FIRST. A move that fails (a file held
                # open, a closed folder) leaves the pin on the old name, so
                # the next resolve retries it, instead of a pin that names
                # the new group with its capture left under the old one.
                if old_vg_name != vg_name:
                    if obj.type in ("MESH", "CURVES"):
                        from .pc2 import move_pin_anim_pc2
                        try:
                            move_pin_anim_pc2(obj, old_vg_name, vg_name)
                        except OSError as exc:
                            from .timer_failures import report_timer_failure
                            report_timer_failure(
                                "pin capture file rename",
                                OSError(
                                    f"the capture of pin '{old_vg_name}' of "
                                    f"'{obj.name}' could not follow its "
                                    f"vertex group to '{vg_name}': {exc}"
                                ),
                            )
                            return obj
                pin_item.name = encode_vertex_group_identifier(obj.name, vg_name)
                if old_vg_name != vg_name:
                    old_key = f"_pin_{old_vg_name}"
                    new_key = f"_pin_{vg_name}"
                    if old_key in obj and new_key not in obj:
                        obj[new_key] = obj[old_key]
                        del obj[old_key]
    except Exception:
        pass
    return obj


def sync_pins_of_object(object_uuid: str) -> None:
    """Bring every pin naming this object, in every group of every scene, up
    to date with the object's present vertex group names.

    A vertex group belongs to the object, and a Linked Copy of a scene shares
    the object, so renaming a pin's group in one scene leaves the pins of the
    other scenes (and of other groups) naming a group that is gone. The
    panel's next draw would bring them up; a reader that does not draw (an
    MCP tool, the encoder) would see the old name until then.
    """
    from ..models.groups import iterate_object_groups

    for scene in bpy.data.scenes:
        for group in iterate_object_groups(scene):
            for pin_item in group.pin_vertex_groups:
                if pin_item.object_uuid == object_uuid:
                    resolve_pin(pin_item)


# ---------------------------------------------------------------------------
# Vertex group identification by content hash
# ---------------------------------------------------------------------------

def _get_vg_indices(obj: bpy.types.Object, vg_name: str) -> list[int]:
    """Get sorted vertex indices belonging to a vertex group."""
    vg = obj.vertex_groups.get(vg_name)
    if not vg:
        return []
    idx = vg.index
    indices = []
    for v in obj.data.vertices:
        for g in v.groups:
            if g.group == idx:
                indices.append(v.index)
                break
    return sorted(indices)


def hash_indices(indices: list[int]) -> int:
    """Compute a 64-bit blake2b hash from sorted vertex indices."""
    if not indices:
        return 0
    data = np.sort(np.array(indices, dtype="<u4")).tobytes()
    digest = hashlib.blake2b(data, digest_size=8).digest()
    return struct.unpack("<Q", digest)[0]


def _get_curve_pin_indices(obj: bpy.types.Object, vg_name: str) -> list[int]:
    """Get pin indices from a curve's custom property."""
    import json as _json
    raw = obj.get(f"_pin_{vg_name}")
    if raw:
        return sorted(_json.loads(raw))
    return []


def compute_vg_hash(obj: bpy.types.Object, vg_name: str) -> int:
    """Compute a 64-bit content hash from vertex/pin indices."""
    if obj.type == "CURVE":
        return hash_indices(_get_curve_pin_indices(obj, vg_name))
    if obj.type == "CURVES":
        from .hair_curves import pin_indices
        return hash_indices(pin_indices(obj, vg_name))
    return hash_indices(_get_vg_indices(obj, vg_name))


def _iter_vg_candidates(obj: bpy.types.Object):
    """Yield (name, hash) for all vertex group / curve pin slots on obj."""
    if obj.type == "MESH":
        # One walk over the vertices for every group: a walk per group made a
        # rename scan grow with groups times vertices.
        members: dict[int, list[int]] = {}
        if len(obj.vertex_groups):
            for v in obj.data.vertices:
                index = v.index
                for g in v.groups:
                    found = members.setdefault(g.group, [])
                    if not found or found[-1] != index:
                        found.append(index)
        for vg in obj.vertex_groups:
            yield vg.name, hash_indices(members.get(vg.index, []))
    elif obj.type == "CURVE":
        for key in obj.keys():
            if key.startswith("_pin_"):
                name = key[5:]
                yield name, hash_indices(_get_curve_pin_indices(obj, name))
    elif obj.type == "CURVES":
        from .hair_curves import pin_indices, pin_names
        for name in pin_names(obj):
            yield name, hash_indices(pin_indices(obj, name))


def _vg_slot_exists(obj: bpy.types.Object, vg_name: str) -> bool:
    """True when *obj* still carries a vertex group / curve pin slot *vg_name*.

    O(1)-ish name lookup, with no vertex walk, unlike ``compute_vg_hash``.
    """
    if obj.type == "MESH":
        return obj.vertex_groups.get(vg_name) is not None
    if obj.type == "CURVE":
        return obj.get(f"_pin_{vg_name}") is not None
    if obj.type == "CURVES":
        from .hair_curves import pin_exists
        return pin_exists(obj, vg_name)
    return False


def resolve_vg_name(obj: bpy.types.Object, stored_name: str, stored_hash: int) -> str:
    """Resolve the current vertex group name, following a RENAME if one happened.

    The hash exists to survive a rename: same contents, different name. A
    rename is therefore the only thing it can recover, and a rename always
    leaves ``stored_name`` absent. So when a slot named ``stored_name`` is
    still present this returns it immediately, hashing nothing.

    That order matters because the scan is expensive and must stay off the
    common path. ``_iter_vg_candidates`` walks every vertex and its group
    memberships in Python, so a large mesh costs hundreds of thousands of
    iterations per scan. ``resolve_pin`` reaches this function, and the Groups
    panel calls ``resolve_pin`` several times per redraw, so a scan on the
    common path is a per-redraw cost measured in hundreds of milliseconds.

    A membership change must not reach the scan, and does not. Welding or
    deleting vertices rewrites a pin group's index list, so its content hash
    stops matching while its name stays valid; the scan would then search for
    a rename that never happened, find nothing (no slot carries the old hash),
    and repair nothing, so the same fruitless scan would repeat on every
    redraw for as long as the mismatch lives in the .blend. Checking the name
    first is what keeps a content change from being read as a rename.

    Deliberate trade-off: if a group is renamed A -> B AND a NEW group named A
    is created, the stored name A resolves, so the pin stays on the new A
    rather than following the old contents to B. Distinguishing those two
    requires the full scan on every lookup, at the cost above. A plain rename,
    where the old name is gone, is followed exactly.
    """
    if not obj:
        return stored_name
    # The slot is still there: not a rename. Its contents may well have changed
    # (a weight edit, or a merge), which is not this function's business.
    if _vg_slot_exists(obj, stored_name):
        return stored_name
    # The stored name is gone, so a rename is the only thing the hash can
    # still recover. This is the one path that pays for the scan. Two groups
    # with the same contents (a Copy Vertex Group) cannot say which one was
    # renamed, so only a unique match is followed; otherwise the stored name
    # stays, finds no group, and the encoder refuses the pin by name.
    from .pin_rename import pin_name_refusal

    matches = [name for name, h in _iter_vg_candidates(obj) if h == stored_hash]
    # A name a pin cannot hold ("][") is not followed: stored, it would read
    # back as another object's pin. The pin stays on the old name and shows as
    # missing, with why.
    if len(matches) == 1 and pin_name_refusal(matches[0]):
        return stored_name
    return matches[0] if len(matches) == 1 else stored_name


# ---------------------------------------------------------------------------
# Depsgraph handler for rename detection
# ---------------------------------------------------------------------------

_prev_names: dict[str, str] = {}  # uuid -> last known name
_duplicate_detected: list[bool] = [False]  # set by handler, consumed after loop


def _adopt_stripped_copy(copy, owner, uid: str) -> None:
    """A copy that just lost the UUID it shared with *owner* takes a fresh one
    when a scene that holds it and not *owner* names that UUID."""
    new_uid = str(_uuid.uuid4())
    copy[_OBJ_UUID_KEY] = new_uid
    _index.objects = None
    if adopt_copy_in_scenes(copy, owner, uid, new_uid):
        _cache[new_uid] = copy.name
        return
    _drop_copied_tints([(copy, owner, uid)])
    del copy[_OBJ_UUID_KEY]
    _index.objects = None


def _split_shared_uuids() -> "dict[str, bpy.types.Object]":
    """Give every object that shares a UUID with another but is not its
    owner its own, and return the UUID -> owner index of the file.

    The one pass the depsgraph handler, the settle timer and every MCP tool
    call run. Builds the index once: O(M).

    When multiple objects share a UUID (duplication copies custom props),
    iteration order cannot be trusted to pick the original: Blender's
    internal ID list may place the copy first. Collisions are resolved via
    _prev_names[uid], which records the last-known name of the object that
    held this UUID before the duplicate appeared. Without this, a copy
    iterated first would become the "owner", and its rename-vs-prev_name
    mismatch would fire _sync_all_names, swapping the group's AssignedObject
    name from the original to the duplicate.
    """
    # Every tool call and every edit of an object comes here, nearly always to
    # find each UUID on one object.
    alone: dict[str, bpy.types.Object] = {}
    names: dict[str, str] = {}
    carriers = 0
    for obj in bpy.data.objects:
        uid = obj.get(_OBJ_UUID_KEY)
        if uid:
            uid = str(uid)
            carriers += 1
            alone[uid] = obj
            names[uid] = obj.name
    if len(alone) == carriers:
        # Warm the lookup cache: after a file is opened it is empty, and
        # get_or_create_object_uuid would otherwise scan every object for
        # each object it is asked about.
        _cache.update(names)
        return alone

    by_uuid: dict[str, list[bpy.types.Object]] = {}
    for obj in bpy.data.objects:
        uid = obj.get(_OBJ_UUID_KEY)
        if uid:
            by_uuid.setdefault(str(uid), []).append(obj)

    uuid_index: dict[str, bpy.types.Object] = {}
    stripped: list = []
    shared = {uid for uid, objs in by_uuid.items() if len(objs) > 1}
    walked: list = []

    def held_for(uid: str) -> "set[str]":
        # One walk of the records for every shared UUID, made only when a
        # decision comes down to the names they keep.
        if not walked:
            walked.append(_names_records_hold(shared))
        return walked[0][uid]

    for uid, objs in by_uuid.items():
        if len(objs) == 1:
            uuid_index[uid] = objs[0]
            _cache[uid] = objs[0].name
            continue
        # Resolve the original via the shared policy: prefer the object
        # tracked under this UUID in the previous tick (_prev_names), else
        # the name a group holds, else the shortest name (Blender appends
        # ".NNN" to copies).
        owner = resolve_uuid_owner(objs, _prev_names.get(uid), held_for)
        uuid_index[uid] = owner
        # Strip UUID from every non-owner now: the copy may not appear in
        # depsgraph.updates (only the new object's update fires for a
        # duplicate; the original is unchanged), and Scene > Full Copy
        # fires no update at all.
        for o in objs:
            if o is owner:
                continue
            if _is_writable(o):
                del o[_OBJ_UUID_KEY]
                _index.objects = None
                _duplicate_detected[0] = True
                stripped.append((o, owner, uid, str(_uuid.uuid4())))
    # A copy takes a fresh UUID only where a scene that holds it and not its
    # original names the shared one.
    handed = _hand_over_copies(stripped)
    _drop_copied_tints([
        (copy, owner, uid) for copy, owner, uid, _ in stripped
        if copy.as_pointer() not in handed
    ])
    for copy, _, _, new_uid in stripped:
        if copy.as_pointer() in handed:
            copy[_OBJ_UUID_KEY] = new_uid
            _index.objects = None
            _cache[new_uid] = copy.name
    return uuid_index


# What the settle timer last saw: a change of either count, the scenes or
# the file is what a copy that fired no update leaves.
_settled_key: list = [None]


def _data_key():
    return (len(bpy.data.objects), tuple(s.name for s in bpy.data.scenes),
            bpy.data.filepath)


# ---------------------------------------------------------------------------
# Pin content hashes after a membership edit
# ---------------------------------------------------------------------------
#
# A rename of a pin's vertex group is followed by the hash of its members. An
# assign or a weight edit changes the members and not the name, so the hash is
# taken again once the edit has settled: left as it was, a rename after it
# matched no group and the pin was lost.

# Object UUID -> when Blender last reported its data's geometry changed.
_edited_members: dict[str, float] = {}
# How long the data must have been quiet before it is read again, so a drag or
# a paint stroke is not paying for a walk of the vertices on every step.
_MEMBERS_QUIET_S = 0.4


def _note_edited_members(depsgraph) -> None:
    edited = {
        update.id.original for update in depsgraph.updates
        if update.is_updated_geometry
        and isinstance(update.id, (bpy.types.Mesh, bpy.types.Curves))
    }
    if not edited:
        return
    now = time.monotonic()
    for update in depsgraph.updates:
        if not isinstance(update.id, bpy.types.Object):
            continue
        obj = update.id.original
        uid = obj.get(_OBJ_UUID_KEY)
        if uid and obj.data in edited:
            _edited_members[str(uid)] = now


# Vertices whose members are read between two yields of ``_hash_members_steps``
# (about 2 ms).
_MEMBERS_PER_STEP = 4096


def _hash_members_steps(uid: str, names: "set[str]", current):
    """The content hash of each pin slot in *names* of the object *uid*, as
    ``{name: hash}``, with None for a slot it does not have (a rename not
    followed yet). In steps: one walk over the vertices reads every slot.

    None as a whole when the mesh changed under the read (``current()`` answers
    False, or Edit Mode was entered or left): what was read is then of no
    single state of it.
    """
    obj = get_object_by_uuid(uid)
    if obj is None or obj.type not in ("MESH", "CURVES"):
        return dict.fromkeys(names)
    if obj.type == "CURVES":
        from .hair_curves import pin_exists
        return {
            name: compute_vg_hash(obj, name) if pin_exists(obj, name) else None
            for name in names
        }
    slots = {name: group.index for name in names
             if (group := obj.vertex_groups.get(name)) is not None}
    members: dict = {index: [] for index in slots.values()}
    start, editing = 0, obj.data.is_editmode
    while slots:
        # Taken anew each step: the mesh or the edit session read in the last
        # one can have been replaced while the interface ran.
        if obj.data.is_editmode != editing:
            return None
        if editing:
            # The mesh data-block is behind the edit session; read the session.
            import bmesh  # pyright: ignore

            session = bmesh.from_edit_mesh(obj.data)
            weights = session.verts.layers.deform.active
            if weights is None:
                break
            session.verts.ensure_lookup_table()
            verts = session.verts
        else:
            verts = obj.data.vertices
        stop = min(start + _MEMBERS_PER_STEP, len(verts))
        for at, vert in enumerate(verts[start:stop], start):
            held = vert[weights].keys() if editing else [g.group for g in vert.groups]
            for index in held:
                listed = members.get(index)
                if listed is not None and (not listed or listed[-1] != at):
                    listed.append(at)
        start = stop
        if start >= len(verts):
            break
        yield
        if not current():
            return None
        obj = get_object_by_uuid(uid)
        # A group deleted or moved renumbers the ones after it.
        if obj is None or obj.type != "MESH" or slots != {
                name: group.index for name in names
                if (group := obj.vertex_groups.get(name)) is not None}:
            return None
    return {name: hash_indices(members[slots[name]]) if name in slots else None
            for name in names}


def _edited_pins(ready):
    """``(uid, slot name, pin item)`` of every pin on an object of *ready*."""
    from ..models.groups import (
        decode_vertex_group_identifier,
        iterate_object_groups,
    )

    for scene in bpy.data.scenes:
        for group in iterate_object_groups(scene):
            for pin_item in group.pin_vertex_groups:
                uid = pin_item.object_uuid
                if uid in ready:
                    _, vg_name = decode_vertex_group_identifier(pin_item.name)
                    if vg_name:
                        yield uid, vg_name, pin_item


def _refresh_pin_hashes_steps(quiet_for: float):
    """:func:`refresh_edited_pin_hashes` in steps.

    An object stays in ``_edited_members`` until its hashes are written. One
    edited again while it was read (its time there moved on), or read across
    an undo or a redo, is left there for the next pass, so nothing written is
    of a mesh read part before and part after a change.
    """
    from ..mcp.undo_steps import history_moves

    now = time.monotonic()
    ready = {
        uid: at for uid, at in _edited_members.items() if now - at >= quiet_for
    }
    if not ready:
        return
    moves = history_moves()
    names: "dict[str, set[str]]" = {}
    for uid, vg_name, _pin in _edited_pins(ready):
        names.setdefault(uid, set()).add(vg_name)

    def current(uid):
        return _edited_members.get(uid) == ready[uid] and history_moves() == moves

    hashes = {}
    for uid, wanted in names.items():
        if current(uid):
            hashes[uid] = yield from _hash_members_steps(
                uid, wanted, lambda uid=uid: current(uid))
            yield
    # Written in one go, from the pins as they are named now: one renamed or
    # made while the meshes were read has no hash here and is read next time.
    missed = set()
    for uid, vg_name, pin_item in _edited_pins(ready):
        if not current(uid):
            continue
        read = hashes.get(uid)
        if read is None or vg_name not in read:
            missed.add(uid)
        elif read[vg_name] is not None and pin_item.vg_hash != str(read[vg_name]):
            pin_item.vg_hash = str(read[vg_name])
    for uid in ready:
        if uid not in missed and current(uid):
            del _edited_members[uid]


def refresh_edited_pin_hashes(quiet_for: float = 0.0) -> None:
    """Restate the content hash of every pin of an object whose geometry has
    been quiet for *quiet_for* seconds since it last changed."""
    if not _edited_members:
        return
    # Run in one go, so one walk of the file finds every object: an undo of a
    # large scene reports each of them as edited.
    with object_index():
        for _ in _refresh_pin_hashes_steps(quiet_for):
            pass


@contextlib.contextmanager
def settled():
    """Run the copy pass once, and not again for each tool call the body makes,
    and bring each group's pin names up to date once (``pin_names_synced``).
    Each pass walks every object of the file, and each sync every pin of the
    group, so a body that calls one tool per object or pin costs N squared
    without it. Only for a body that copies no object and renames no object or
    vertex group."""
    settle_shared_uuids()
    _index.settled += 1
    try:
        yield
    finally:
        _index.settled -= 1
        if not _index.settled:
            _index.pins_synced.clear()


def in_settled() -> bool:
    """Whether a ``settled`` block is open."""
    return bool(_index.settled)


def pin_names_current(group_uuid: str) -> bool:
    """Whether the stored pin names of the group are known to be up to date: a
    ``settled`` block is open and has synced them, so a pin that a search by
    name does not find is not there."""
    return bool(_index.settled) and group_uuid in _index.pins_synced


def pin_names_synced(group_uuid: str) -> bool:
    """Whether the pins of the group need no further sync: True inside a
    ``settled`` block that has asked before. The first ask answers False, and
    the caller syncs them."""
    if not _index.settled:
        return False
    if group_uuid in _index.pins_synced:
        return True
    _index.pins_synced.add(group_uuid)
    return False


def _tell_copies_apart() -> None:
    """The copy pass alone, without the pins' content hashes."""
    _split_shared_uuids()
    _settled_key[0] = _data_key()
    _finish_duplicates()


def settle_shared_uuids(hashes: bool = True) -> None:
    """Run the pass that tells a copy from its original, now.

    Scene > Full Copy makes every object of the scene a new one with the
    original's UUID, and Blender fires no depsgraph update for it: until an
    object was edited, the new scene's groups, pins and merge pairs resolved
    to the other scene's objects, in the panel and in every tool. Every MCP
    tool call runs this first, so what a tool reads and writes is the file
    as it is; the settle timer runs it for the panel.

    *hashes* False leaves the pins' content hashes to that timer, which reads
    the members of an edited mesh a slice at a time.
    """
    if _index.settled:
        return
    _tell_copies_apart()
    if hashes:
        refresh_edited_pin_hashes()


_SETTLE_INTERVAL_S = 0.5
# The hash refresh the settle timer is part way through, how long one tick of
# it works, and how soon the next follows.
_hash_pass: list = [None]
_HASH_TICK_S = 0.01
_HASH_INTERVAL_S = 0.01
_READ = object()  # the refresh came to its end


def _advance_hash_pass() -> bool:
    """Work on the pin hashes for one tick. True while there is more to do.

    The read is a Python step per vertex: done whole, it held the interface
    for half a second on 640,000 pinned vertices, after every edit of them."""
    if _hash_pass[0] is None:
        if not _edited_members:
            return False
        _hash_pass[0] = _refresh_pin_hashes_steps(_MEMBERS_QUIET_S)
    deadline = time.monotonic() + _HASH_TICK_S
    try:
        while _hash_pass[0] is not None and time.monotonic() < deadline:
            if next(_hash_pass[0], _READ) is _READ:
                _hash_pass[0] = None
    except BaseException:
        _hash_pass[0] = None
        raise
    return _hash_pass[0] is not None


@bpy.app.handlers.persistent
def _settle_tick():
    """Run the copy pass when the file's objects or scenes changed since it
    last ran. O(1) otherwise.

    A pass that raised is reported and tried again on the next tick: Blender
    never calls a timer that raised again, and the panel would stop telling a
    copy from its original for the rest of the session."""
    left = False
    try:
        if _data_key() != _settled_key[0]:
            _tell_copies_apart()
        left = _advance_hash_pass()
    except Exception as e:
        from .timer_failures import report_timer_failure
        report_timer_failure("copy settle pass", e)
    else:
        from .timer_failures import timer_step_ok
        timer_step_ok("copy settle pass")
    return _HASH_INTERVAL_S if left else _SETTLE_INTERVAL_S


def _finish_duplicates() -> None:
    """Redraw the overlays once a copy lost its UUID."""
    if _duplicate_detected[0]:
        _duplicate_detected[0] = False
        try:
            from ..ui.dynamics.overlay import apply_object_overlays
            apply_object_overlays()
        except Exception:
            pass


@bpy.app.handlers.persistent
def _on_depsgraph_update(scene, depsgraph):
    """Detect object renames and keep display names in sync.

    Also strips duplicate UUIDs from copied objects immediately.
    Duplicate detection scans by UUID (never by name) — names are
    unstable across renames and can collide independently of identity.

    The UUID index is built once per invocation — O(M) — so that
    per-update duplicate checks are O(1) instead of O(M), giving
    O(N+M) total instead of the previous O(N*M).
    """
    # During animation playback objects are never renamed or duplicated,
    # yet a frame change reports every animated object as updated — which
    # would run the full O(N+M) rename/duplicate scan on every frame for
    # no possible result. Skip it while playing; renames/duplicates are
    # editing actions handled on the next non-playback update.
    screen = getattr(bpy.context, "screen", None)
    if screen is not None and screen.is_animation_playing:
        return
    # Fast path: skip the O(M) index build when no object was updated.
    has_object_update = False
    for update in depsgraph.updates:
        if isinstance(update.id, bpy.types.Object):
            has_object_update = True
            break
    if not has_object_update:
        return

    _note_edited_members(depsgraph)
    uuid_index = _split_shared_uuids()

    # Prune _prev_names for deleted objects.  The index already contains
    # every live UUID, so anything absent is stale.
    stale = [u for u in _prev_names if u not in uuid_index]
    for u in stale:
        del _prev_names[u]
        _cache.pop(u, None)

    renamed = False
    to_sync: dict[str, str] = {}
    for update in depsgraph.updates:
        if not isinstance(update.id, bpy.types.Object):
            continue
        # An update carries the evaluated copy; the index above holds the
        # objects of ``bpy.data``, so compare and write through the original.
        # Compared as is, every moved or edited object looked like a copy of
        # itself.
        obj = update.id.original
        uid = obj.get(_OBJ_UUID_KEY)
        if not uid:
            continue
        uid = str(uid)
        # Duplicate check: O(1) lookup.  uuid_index's owner was
        # already resolved above via _prev_names; anything else is a
        # copy whose UUID the collision pass should have stripped.
        # This branch catches the residual case where _is_writable
        # refused the strip (library-linked).
        owner = uuid_index.get(uid)
        if owner is not None and owner is not obj:
            if _is_writable(obj):
                del obj[_OBJ_UUID_KEY]
                _index.objects = None
                _duplicate_detected[0] = True
                _adopt_stripped_copy(obj, owner, uid)
            continue
        # Genuine rename or first encounter
        prev = _prev_names.get(uid)
        if prev != obj.name:
            _cache[uid] = obj.name
            to_sync[uid] = obj.name
            if prev is not None:
                renamed = True
        _prev_names[uid] = obj.name

    _sync_names(to_sync)
    if _duplicate_detected[0]:
        _finish_duplicates()
    elif renamed:
        # A pure rename updated name fields in group-membership /
        # pin-list / merge-pair PropertyGroups. Those panels otherwise
        # stay stuck on the old name until the next unrelated redraw.
        try:
            for window in bpy.context.window_manager.windows:
                for area in window.screen.areas:
                    area.tag_redraw()
        except Exception:
            pass


@bpy.app.handlers.persistent
def _forget_file_on_load(*_):
    """What this module knows of the file being closed is not of the next:
    its names (another file can call an original what this one calls a
    copy) and its objects' read mark."""
    _prev_names.clear()
    _cache.clear()
    _read_watermark[0] = None
    _settled_key[0] = None
    _duplicate_detected[0] = False
    _edited_members.clear()
    _hash_pass[0] = None


@bpy.app.handlers.persistent
def _note_file_loaded(*_):
    """Mark what the new file was read with, and have the settle pass run on
    it: a file saved with a shared UUID (before this pass, or by a reverted
    session) can open with the object count, scene names and path the pass
    last saw, so the settle timer's change test alone would never look."""
    _forget_file_on_load()
    _note_read_objects()


_STATE_HANDLERS = (
    ("load_pre", _forget_file_on_load),
    ("load_post", _note_file_loaded),
)


def _remove_handlers() -> None:
    names = {"_on_depsgraph_update"} | {fn.__name__ for _, fn in _STATE_HANDLERS}
    for list_name in {"depsgraph_update_post"} | {ln for ln, _ in _STATE_HANDLERS}:
        handlers = getattr(bpy.app.handlers, list_name)
        for h in list(handlers):
            if getattr(h, "__name__", "") in names and str(
                getattr(h, "__module__", "")
            ).endswith("core.uuid_registry"):
                handlers.remove(h)


def register():
    """Register the rename detection handler, the file handlers and the
    settle timer."""
    # Drop any stale copies left by a previous reload (function identity
    # changes across reloads, so `in` alone wouldn't find them).
    _remove_handlers()
    bpy.app.handlers.depsgraph_update_post.append(_on_depsgraph_update)
    for list_name, fn in _STATE_HANDLERS:
        getattr(bpy.app.handlers, list_name).append(fn)
    _note_read_objects()
    _settled_key[0] = None
    if not bpy.app.timers.is_registered(_settle_tick):
        bpy.app.timers.register(_settle_tick, first_interval=_SETTLE_INTERVAL_S,
                                persistent=True)


def unregister():
    """Unregister the handlers and the settle timer."""
    _remove_handlers()
    if bpy.app.timers.is_registered(_settle_tick):
        bpy.app.timers.unregister(_settle_tick)
    _hash_pass[0] = None
    _prev_names.clear()
    _cache.clear()
    _read_watermark[0] = None
