# File: pin_keys.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# Vertex keyframes are F-curves on ``vertices[i].co``, so they name a vertex by
# its index. An edit that reorders a mesh's vertices (a sort, a delete, a
# merge) moves a pin's vertex group with the vertices and leaves the curves on
# the old indices, where they drive other vertices. Make Keyframe therefore
# stamps each vertex it keys with that index, in an attribute that travels with
# the vertex, so the move can be seen and refused.

import re

import bmesh  # pyright: ignore

from ..i18n.text import iface_
from .utils import get_id_fcurves

#: Point attribute: index + 1 the vertex had when it was keyed, 0 if never.
STAMP = ".ppf_keyed_vertex"
#: Mesh property: the indices stamped, so a deleted vertex is missed too.
RECORD = "ppf_keyed_vertices"

_VERTEX_CO = re.compile(r"vertices\[(\d+)\]\.co$")


def keyed_vertex_indices(mesh) -> set:
    """The indices the vertex position curves of *mesh* name."""
    return {
        int(m.group(1))
        for fc in get_id_fcurves(mesh)
        if (m := _VERTEX_CO.match(fc.data_path))
    }


def _stamps(mesh, indices) -> dict:
    """``{index: stamp}`` for the *indices* that exist on *mesh*."""
    if mesh.is_editmode:
        bm = bmesh.from_edit_mesh(mesh)
        layer = bm.verts.layers.int.get(STAMP)
        bm.verts.ensure_lookup_table()
        return {
            i: (bm.verts[i][layer] if layer is not None else 0)
            for i in indices if i < len(bm.verts)
        }
    attribute = mesh.attributes.get(STAMP)
    return {
        i: (attribute.data[i].value if attribute is not None else 0)
        for i in indices if i < len(mesh.vertices)
    }


def renumbered_keys(mesh) -> list:
    """The keyed indices whose curves no longer drive the vertex they were
    made on. Keys made before the stamp existed, or by hand, are not listed:
    nothing says which vertex they were made on."""
    recorded = set(mesh.get(RECORD, ()))
    if not recorded:
        return []
    held = recorded & keyed_vertex_indices(mesh)
    stamps = _stamps(mesh, held)
    return sorted(i for i in held if stamps.get(i) != i + 1)


def renumbered_keys_refusal(obj) -> str:
    """Why the vertex keyframes of *obj* cannot be used, or ""."""
    moved = renumbered_keys(obj.data)
    if not moved:
        return ""
    return iface_(
        "The vertices of '{object}' were reordered or deleted after its pin "
        "keyframes were made, so {count} keyed vertex indices now drive other "
        "vertices. Delete All Keyframes on its keyed pins, then make the "
        "keyframes again."
    ).format(object=obj.name, count=len(moved))


def renumbering_refusal(objects) -> str:
    """Why an edit that deletes or merges vertices of *objects* cannot run,
    or "": the vertex keyframes would stay on the old indices."""
    held = [obj.name for obj in objects if keyed_vertex_indices(obj.data)]
    if not held:
        return ""
    return iface_(
        "{objects}: the mesh has vertex keyframes (pin keyframes), which name "
        "vertices by index, and this edit renumbers the vertices. Delete the "
        "keyframes first (Delete All Keyframes), then key again afterward."
    ).format(objects=", ".join(held))


def stamp_keyed_vertices(mesh, indices) -> None:
    """Record that the vertices *indices* of *mesh* (Object Mode) were just
    keyed."""
    attribute = mesh.attributes.get(STAMP)
    if attribute is None:
        attribute = mesh.attributes.new(STAMP, "INT", "POINT")
    for i in indices:
        attribute.data[i].value = i + 1
    earlier = set(mesh.get(RECORD, ())) & keyed_vertex_indices(mesh)
    mesh[RECORD] = sorted(earlier | set(indices))
