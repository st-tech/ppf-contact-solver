# What of a simulated object the artist can edit, as one short digest each.
#
# Transfer keeps the digests of what it sent, and the Run button compares them
# with the scene as it is drawn: an object that was edited since then gets a
# sign there, before Run checks the whole scene and refuses. A digest reads the
# data as it is stored, so no frame is changed and nothing is evaluated: what
# the solver's cache, an armature or a keyframe does to the object is no edit.
# An edit of an animation or of a modifier is not seen here; Run finds it.

from __future__ import annotations

import hashlib

import numpy as np

from .numpy_mesh_utils import loop_vertex_indices

# session_uid of an object -> (what its digest was read from, the digest).
_digests: dict = {}


def forget() -> None:
    """An undo, a redo or a file load replaced the data."""
    _digests.clear()


def _is_animated(id_data) -> bool:
    data = id_data.animation_data
    return data is not None and bool(data.action or data.drivers or data.nla_tracks)


def _placement(obj) -> bytes:
    """Where *obj* stands by its own fields and those of its parents, but for
    the ones an animation sets."""
    rows = []
    while obj is not None:
        if not _is_animated(obj):
            # In one go: value by value was half of the check of 2000 objects,
            # which the Run button makes at every redraw.
            rows.append(np.array(obj.matrix_basis, dtype=np.float32).tobytes())
        obj = obj.parent
    return b"".join(rows)


def _shape(mesh) -> str:
    """The points and faces of *mesh*, and its shape keys."""
    found = hashlib.blake2b(digest_size=8)

    def add(collection, field, count, kind):
        values = np.empty(count, dtype=kind)
        collection.foreach_get(field, values)
        found.update(values.tobytes())

    add(mesh.vertices, "co", 3 * len(mesh.vertices), np.float32)
    # The corners and the face sizes, the bytes ``loops.vertex_index`` and
    # ``polygons.loop_total`` hand out one element at a time (90 ms on a mesh
    # of a million triangles), from the layers those are stored in.
    found.update(loop_vertex_indices(mesh).tobytes())
    starts = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_start", starts)
    ends = np.full(1, len(mesh.loops), dtype=np.int32)
    found.update(np.diff(starts, append=ends).tobytes())
    keys = mesh.shape_keys
    if keys is not None:
        for block in keys.key_blocks:
            add(block.data, "co", 3 * len(block.data), np.float32)
        if not _is_animated(keys):
            found.update(repr([(b.value, b.mute) for b in keys.key_blocks]).encode())
    return found.hexdigest()


def _digest(obj) -> str:
    """The digest of *obj*, whose points are read again only when Blender has
    reported a geometry update of it."""
    from ..ui.dynamics.overlay_geometry.pins import geometry_edits

    shape = ""
    if obj.type == "MESH":
        edits = geometry_edits(obj)
        held = _digests.get(obj.session_uid)
        if held is None or held[0] != edits:
            held = _digests[obj.session_uid] = (edits, _shape(obj.data))
        shape = held[1]
    return shape + hashlib.blake2b(_placement(obj), digest_size=4).hexdigest()


def digests(scene) -> dict:
    """``{object uuid: [name, digest, folds]}`` of the simulated objects of
    *scene*. *folds* names what the solver is given of the folds of earlier
    solves (``numpy_mesh_utils.SOLVED_FOLDS``)."""
    from ..models.groups import iterate_active_object_groups
    from .numpy_mesh_utils import folds_names
    from .uuid_registry import get_object_by_uuid, object_index

    out = {}
    # The Run button asks this at every redraw: a lookup per object walked the
    # file's object list, which grew with the square of the objects.
    with object_index():
        for group in iterate_active_object_groups(scene):
            for assigned in group.assigned_objects:
                obj = get_object_by_uuid(assigned.uuid) if assigned.included and assigned.uuid else None
                if obj is not None:
                    folds = folds_names(obj.data)[0] if obj.type == "MESH" else ""
                    out[assigned.uuid] = [obj.name, _digest(obj), folds]
    return out


def changed_since_transfer(scene) -> list:
    """The names of the objects that are not as the last accepted upload has
    them: edited, added or taken out since. Empty where none is recorded."""
    from ..models.groups import get_addon_data

    sent = get_addon_data(scene).state.get_transfer_edits()
    if not sent:
        return []
    now = digests(scene)
    changed = [row[0] for uid, row in now.items() if uid not in sent or sent[uid][1:] != row[1:]]
    return changed + [row[0] for uid, row in sent.items() if uid not in now]
