# File: core/compat/nodes.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""Node graphs saved in an older form."""


def names_stored_as_text(socket, split) -> list:
    """The names held as one text on *socket* by a graph saved that way, read
    with *split*; [] when there is no such socket."""
    try:
        return split(socket.value) if socket is not None else []
    except ValueError:
        return [socket.value]


# A list an Apply wrote, by the kind its record section is named after.
_LISTS = {"velocity": "velocity_keyframes", "static_operation": "static_ops",
          "collision_window": "collision_windows"}
# Past this many entries the lists an Apply may have written are not searched.
_SEARCHED = 12


def mark_graph_entries(scene) -> str:
    """Mark the list entries a graph's record says an Apply wrote.

    A record saved before entries were marked holds a digest of what its section
    held once written. The entries that still give that digest are the graph's,
    whatever was added by hand around them. A section whose own entries were
    edited since gives no match, and Apply then keeps all it holds.
    """
    import json

    if scene.library is not None:
        return ""
    store = getattr(scene, "zozo_contact_solver_nodes", None)
    record = json.loads(store.record or "{}") if store is not None else {}
    marked = 0
    for group_uuid, noted in record.get("groups", {}).items():
        group = _group(scene, group_uuid)
        if group is None:
            continue
        for section, held in noted.get("sections", {}).items():
            kind, _, rest = section.partition("|")
            if kind in _LISTS:
                marked += _mark_list(group, _LISTS[kind], rest, held)
            elif kind == "pin":
                marked += _mark_pin(group, rest, held)
    return f"marked {marked} entries a node graph had written" if marked else ""


def _group(scene, uuid):
    from ...models.groups import iterate_active_object_groups

    return next((g for g in iterate_active_object_groups(scene) if g.uuid == uuid), None)


def _written(entries: list, digest_of, wanted: str) -> list:
    """The most of *entries*, in their order, that give the digest *wanted*."""
    from itertools import combinations

    if len(entries) > _SEARCHED:
        return entries if digest_of(entries) == wanted else []
    for size in range(len(entries), 0, -1):
        for chosen in combinations(entries, size):
            if digest_of(list(chosen)) == wanted:
                return list(chosen)
    return []


def _mark(entries: list, digest_of, held) -> int:
    if any(e.from_graph for e in entries):
        return 0
    found = _written(entries, digest_of, held[1])
    for entry in found:
        entry.from_graph = True
    return len(found)


def _mark_list(group, attribute: str, object_key: str, held) -> int:
    from ...nodes.apply import digest, dump
    from ..uuid_registry import get_object_by_uuid

    for assigned in group.assigned_objects:
        obj = get_object_by_uuid(assigned.uuid) if assigned.uuid else None
        if object_key == assigned.uuid or (obj is not None and obj.name == object_key):
            return _mark(list(getattr(assigned, attribute)),
                         lambda chosen: digest([dump(e) for e in chosen]), held)
    return 0


def _mark_pin(group, rest: str, held) -> int:
    from ...models.groups import decode_vertex_group_identifier
    from ...nodes.apply import digest, dump, settable
    from ..uuid_registry import get_object_by_uuid

    object_key, _, group_name = rest.partition("|")
    names = settable("set_pin_settings")
    for item in group.pin_vertex_groups:
        obj = get_object_by_uuid(item.object_uuid) if item.object_uuid else None
        if (obj is None or object_key not in (item.object_uuid, obj.name)
                or decode_vertex_group_identifier(item.name)[1] != group_name):
            continue
        # The vertices count in the digest only where the graph named them.
        members = [None]
        if obj.type == "MESH" and group_name in obj.vertex_groups:
            index = obj.vertex_groups[group_name].index
            members.append(digest([v.index for v in obj.data.vertices
                                   if any(g.group == index for g in v.groups)]))
        entries = [o for o in item.operations if o.op_type != "EMBEDDED_MOVE"]
        settings = dump(item, names)
        for held_members in members:
            found = _mark(entries, lambda chosen: digest([settings, [dump(o) for o in chosen], held_members]), held)
            if found:
                return found
    return 0
