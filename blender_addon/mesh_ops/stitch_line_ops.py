# File: stitch_line_ops.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Making, changing and removing Stitch Lines. The buttons, the MCP tools, the
# Python API and the node editor all end in the functions here.

import contextlib
import hashlib
import random

import numpy as np

import bmesh  # pyright: ignore
import bpy  # pyright: ignore

from bpy.props import IntProperty  # pyright: ignore
from bpy.app.handlers import persistent  # pyright: ignore
from bpy.types import Operator  # pyright: ignore
from bpy_extras import view3d_utils  # pyright: ignore
from mathutils import Vector  # pyright: ignore
from mathutils.interpolate import poly_3d_calc  # pyright: ignore

from ..core import fold_lines, selection, stitch_lines
from ..core.selection import selected_objects
from ..core.availability import refuse_when_unavailable
from ..core.numpy_mesh_utils import edge_vertex_indices, unique_pairs
from ..core.pc2 import get_static_deform_cache, has_mesh_cache
from ..core.op_reports import told
from ..core.pin_keys import renumbering_refusal
from ..core.stepped import drain
from ..core.stepped_op import Outcome, SteppedOperator, StepOwner, owned_by
from ..core.utils import attach_modal
from ..i18n.text import iface_
from ..models import stitch_lines as stitch_models
from ..models.enum_props import EnumProperty
from ..models.groups import get_addon_data, invalidate_overlays
from . import seam_ops, stitch_cut
from .cleaning_ops import edit_mode_refusal, mesh_edit_refusal, poll_mesh_edit

# A curve is sampled far more finely than the cloth; its points are kept this
# part of the mesh's mean edge apart.
_CURVE_SPACING = 0.75
# A line whose length is within this part of what it was made with is whole.
_WHOLE = 0.01


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------


def edge_ids(obj) -> tuple:
    """``(edges (N, 2), line ids (N,))`` of the edges of mesh *obj* on a line.
    Reads what Edit Mode shows."""
    none = np.empty((0, 2), dtype=np.int64), np.empty(0, dtype=np.int64)
    if obj is None or obj.type != "MESH":
        return none
    mesh = obj.data
    if obj.mode == "EDIT":
        bm = bmesh.from_edit_mesh(mesh)
        layer = bm.edges.layers.int.get(stitch_lines.ATTRIBUTE)
        if layer is None:
            return none
        bm.verts.index_update()
        rows = [(e.verts[0].index, e.verts[1].index, e[layer]) for e in bm.edges if e[layer]]
        rows = np.array(rows, dtype=np.int64).reshape(-1, 3)
        return rows[:, :2], rows[:, 2]
    held = mesh.attributes.get(stitch_lines.ATTRIBUTE)
    if held is None or held.domain != "EDGE" or held.data_type != "INT":
        return none
    ids = np.empty(len(mesh.edges), dtype=np.int32)
    held.data.foreach_get("value", ids)
    marked = np.flatnonzero(ids)
    if not len(marked):
        return none
    return edge_vertex_indices(mesh)[marked].astype(np.int64), ids[marked].astype(np.int64)


def _keys_near(mesh, edges) -> tuple:
    """``(places, keys)``: the edges of *mesh* that run between two vertices of
    *edges* ``(N, 2)``, few of a mesh, and the ``fold_lines.edge_keys`` of each."""
    count = len(mesh.vertices)
    ends = edge_vertex_indices(mesh)
    near = np.zeros(count, dtype=bool)
    near[edges[(edges >= 0) & (edges < count)]] = True
    places = np.flatnonzero(near[ends[:, 0]] & near[ends[:, 1]])
    return places, fold_lines.edge_keys(ends[places], count)


def _lengths(obj) -> dict:
    """The length of each line of *obj* in its own coordinates, by line id."""
    edges, ids = edge_ids(obj)
    if not len(edges):
        return {}
    co = np.empty(3 * len(obj.data.vertices), dtype=np.float32)
    obj.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    sizes = np.linalg.norm(co[edges[:, 0]] - co[edges[:, 1]], axis=1)
    found, at = np.unique(ids, return_inverse=True)
    return dict(zip(found.tolist(), np.bincount(at, weights=sizes).tolist()))


def find_line(obj, line):
    """The row of *obj* named *line*. Raises ValueError when there is none."""
    for item in obj.ppf_stitch_lines:
        if item.name == line:
            return item
    names = ", ".join(item.name for item in obj.ppf_stitch_lines) or "none"
    raise ValueError(f"'{obj.name}' has no stitch line '{line}'; its lines are: {names}")


def describe(obj) -> list:
    """Each line of *obj* with its values, edges and length in world units."""
    edges, ids = edge_ids(obj)
    seam_ops._sync_edit(obj)
    matrix = np.array(obj.matrix_world)
    co = np.empty(3 * len(obj.data.vertices), dtype=np.float32)
    obj.data.vertices.foreach_get("co", co)
    world = co.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
    out = []
    for item in obj.ppf_stitch_lines:
        own = edges[ids == item.line_id]
        length = float(np.linalg.norm(world[own[:, 0]] - world[own[:, 1]], axis=1).sum()) if len(own) else 0.0
        out.append({
            "name": item.name,
            "stretch": item.stretch,
            "bend": item.bend,
            "shorten": item.shorten,
            "color": list(item.color),
            "edges": own.tolist(),
            "length": length,
        })
    return out


def lined(group, obj) -> bool:
    """Whether *obj* of *group* ships stitch lines."""
    return group.object_type == "SHELL" and obj.type == "MESH" and len(edge_ids(obj)[0]) > 0


def payload(obj) -> dict:
    """The stitch lines of *obj* as the scene carries them: the five arrays of
    its edges, in the object's vertex numbers. Empty without a line. Raises
    ValueError for an edge whose line has no values."""
    seam_ops._sync_edit(obj)
    edges, ids = edge_ids(obj)
    if not len(edges):
        return {}
    rows = {item.line_id: item for item in obj.ppf_stitch_lines}
    lost = sorted(set(ids.tolist()) - set(rows))
    if lost:
        raise ValueError(iface_(
            "'{object}' has edges of a stitch line whose settings are gone, as after "
            "joining objects. Select those edges and press Stitch Selected Edges"
        ).format(object=obj.name))
    loose = np.empty(len(obj.data.edges), dtype=bool)
    obj.data.edges.foreach_get("is_loose", loose)
    # The line's own edges are of this mesh, so its loose ones are among them.
    places, keys = _keys_near(obj.data, edges)
    if np.isin(fold_lines.edge_keys(edges, len(obj.data.vertices)), keys[loose[places]]).any():
        raise ValueError(iface_(
            "'{object}' has a stitch line along a loose edge, which is not cloth. "
            "Remove that line"
        ).format(object=obj.name))
    values = {i: stitch_lines.checked_values(r.stretch, r.bend, r.shorten) for i, r in rows.items()}
    table = np.array([values[i] for i in ids.tolist()], dtype=np.float32)
    return {
        "line_edge": edges.astype(np.uint32),
        "line_id": ids.astype(np.uint32),
        "line_stretch": table[:, 0],
        "line_bend": table[:, 1],
        "line_shorten": table[:, 2],
    }


# --------------------------------------------------------------------------
# Refusals
# --------------------------------------------------------------------------


def _write_refusal(context_scene, obj, edges) -> str:
    """Why lines of *obj* cannot be written, or "". *edges* is whether the mesh
    is written, not only a line's values. Not in Edit Mode, whose undo would
    bring back the edges and not the rows of the object."""
    if obj is None or obj.type != "MESH":
        return iface_("Stitch lines need a mesh")
    reason = seam_ops.write_refusal(context_scene) or mesh_edit_refusal()
    if reason or not edges:
        from ..core.linked_data import linked_data_refusal

        return reason or linked_data_refusal([obj])
    if obj.mode == "EDIT":
        return iface_("Leave Edit Mode to add or remove a stitch line")
    reason = edit_mode_refusal([obj])
    if reason:
        return reason
    if obj.data.users > 1:
        return iface_(
            "'{object}' shares its mesh with another object, whose edges would change "
            "too. Make it single-user first"
        ).format(object=obj.name)
    return ""


def _growth_refusal(context_scene, obj) -> str:
    """Why vertices cannot be added to *obj*, or ""."""
    from ..core.uuid_registry import get_object_uuid

    uid = get_object_uuid(obj)
    if uid and any(uid in (pair.object_a_uuid, pair.object_b_uuid)
                   for pair in get_addon_data(context_scene).state.merge_pairs):
        return iface_(
            "'{object}' is sewn or snapped, and a new line would add vertices to it. "
            "Remove the seam or snap, draw the line, then sew or snap again. "
            "Stitch Selected Edges works as it is"
        ).format(object=obj.name)
    reason = renumbering_refusal([obj])
    if reason:
        return reason
    if has_mesh_cache(obj) or get_static_deform_cache(obj) is not None:
        return iface_(
            "'{object}' has a simulation or capture cache for its present vertex count. "
            "Clear the animation first"
        ).format(object=obj.name)
    return ""


# --------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------


def _new_id() -> int:
    # Drawn at random, so that two objects joined into one do not hand each
    # other's thread to their lines: an id with no row is refused at Transfer.
    return random.SystemRandom().randrange(1, 2**31 - 1)


def _new_item(obj, name, values, line_id):
    """A new row of *obj* for the line *line_id*, its name not taken."""
    names = {item.name for item in obj.ppf_stitch_lines}
    name = name.strip() or next(
        f"Line {k}" for k in range(1, len(names) + 2) if f"Line {k}" not in names)
    taken = [tuple(round(c, 2) for c in item.color) for item in obj.ppf_stitch_lines]
    base, n = name, 1
    while name in names:
        n += 1
        name = f"{base} {n}"
    item = obj.ppf_stitch_lines.add()
    item.line_id = line_id
    item.name = name
    item.color = min(stitch_lines.COLORS, key=lambda c: taken.count(tuple(round(x, 2) for x in c)))
    item.stretch, item.bend, item.shorten = values
    obj.ppf_stitch_lines_index = len(obj.ppf_stitch_lines) - 1
    return item


def _named(obj, name):
    """The row of *obj* already called *name*, or None."""
    name = name.strip()
    return next((item for item in obj.ppf_stitch_lines if name and item.name == name), None)


def _drop_item(obj, line_id):
    for k, item in enumerate(obj.ppf_stitch_lines):
        if item.line_id == line_id:
            obj.ppf_stitch_lines.remove(k)
            break
    obj.ppf_stitch_lines_index = max(0, min(obj.ppf_stitch_lines_index, len(obj.ppf_stitch_lines) - 1))


def values_of(preset="TOPSTITCH", stretch=None, bend=None, shorten=None) -> tuple:
    """The values of a new line: the preset's, with each given one in its place."""
    if preset not in stitch_lines.LINE_PRESETS:
        raise ValueError(f"A preset is one of {', '.join(stitch_lines.LINE_PRESETS)}")
    _, *base = stitch_lines.LINE_PRESETS[preset]
    given = stretch, bend, shorten
    return stitch_lines.checked_values(*[b if g is None else g for b, g in zip(base, given)])


def _curve_paths(curve) -> list:
    """The splines of *curve* as ``[(world points, closed), ...]``."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated = curve.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    try:
        co = [np.array(curve.matrix_world @ v.co) for v in mesh.vertices]
        ends = [tuple(e.vertices) for e in mesh.edges]
    finally:
        evaluated.to_mesh_clear()
    from ..core.seam import chains_from_edges

    paths = [(np.array([co[i] for i in run]), closed) for run, closed in chains_from_edges(ends)]
    if not paths:
        raise ValueError(f"The curve '{curve.name}' has no path")
    return paths


def _pin_groups(scene, obj) -> list:
    """The numbers of the vertex groups of *obj* that pins hold."""
    from ..core.uuid_registry import get_object_uuid
    from ..models.groups import decode_vertex_group_identifier, iterate_active_object_groups

    uid = get_object_uuid(obj)
    names = {decode_vertex_group_identifier(pin.name)[1]
             for group in iterate_active_object_groups(scene)
             for pin in group.pin_vertex_groups if uid and pin.object_uuid == uid}
    return [vg.index for vg in obj.vertex_groups if vg.name in names]


def _digest(paths, matrix) -> str:
    digest = hashlib.sha256()
    for world, closed, thin in paths:
        placed = np.asarray(world, dtype=np.float64) @ matrix[:3, :3].T + matrix[:3, 3]
        digest.update(f"{len(placed)},{bool(closed)},{thin};".encode())
        digest.update((np.round(placed, 5) + 0.0).astype(np.float32).tobytes())
    return digest.hexdigest()


def _drawn_along_of(obj, paths) -> str:
    """What names *paths* on *obj*: the points in the world and in its own
    coordinates. Either one the same is the same path, so that a piece moved
    after the cut, with its curve or without, is not cut again."""
    return f"{_digest(paths, np.eye(4))} {_digest(paths, np.array(obj.matrix_world.inverted()))}"


def _same_path(key, other) -> bool:
    return bool(set(key.split()) & set(other.split()))


def curve_key(curve) -> str:
    """What names the path of *curve* where it is now."""
    return _digest([(p, c, _CURVE_SPACING) for p, c in _curve_paths(curve)], np.eye(4))


def _on_base(obj, points) -> list:
    """World *points* on *obj* as it is shown, taken to its own mesh, in mesh
    coordinates: a shape key or a modifier may show it elsewhere. A modifier
    that changes the topology leaves no such map; the points are then read as
    lying on the mesh itself, and refused where they are not near it."""
    inverse = obj.matrix_world.inverted()
    local = [inverse @ Vector(p) for p in points]
    mesh = obj.data
    shown = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    posed = shown.data
    if len(posed.vertices) != len(mesh.vertices) or len(posed.polygons) != len(mesh.polygons):
        return local
    here, there = (np.empty(3 * len(mesh.vertices), dtype=np.float32) for _ in range(2))
    mesh.vertices.foreach_get("co", here)
    posed.vertices.foreach_get("co", there)
    if np.array_equal(here, there):
        return local
    out = []
    for p in local:
        hit, at, _, face = shown.closest_point_on_mesh(p)
        if not hit:
            raise ValueError(iface_("'{object}' has no face to draw on").format(object=obj.name))
        corners = posed.polygons[face].vertices
        weights = poly_3d_calc([posed.vertices[v].co for v in corners], at)
        base = sum((mesh.vertices[v].co * w for v, w in zip(corners, weights)), Vector((0.0, 0.0, 0.0))) / sum(weights)
        out.append(base + (p - at))
    return out


def _draw(scene, obj, paths, line_id, write=True):
    """Steps that cut *paths*, ``[(world points, closed, spacing or None), ...]``, into
    mesh *obj*. The last step writes it, if all of them fit and with *write*. Returns the
    edge count."""
    mesh = obj.data
    old = bool((edge_ids(obj)[1] == line_id).any())
    placed = [(_on_base(obj, world), closed, thin) for world, closed, thin in paths]
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        yield
        layers = bm.edges.layers.int
        layer = layers.get(stitch_lines.ATTRIBUTE) or layers.new(stitch_lines.ATTRIBUTE)
        if old:
            for e in bm.edges:
                if e[layer] == line_id:
                    e[layer] = 0
        local_paths = []
        co = np.empty(3 * len(mesh.vertices), dtype=np.float32)
        mesh.vertices.foreach_get("co", co)
        ends = co.reshape(-1, 3)[edge_vertex_indices(mesh)]
        size = float(np.linalg.norm(ends[:, 0] - ends[:, 1], axis=1).mean()) if len(ends) else 0.0
        for local, closed, thin in placed:
            if thin:
                local = [Vector(p) for p in stitch_lines.thin_points(np.array(local), thin * size)]
            local_paths.append((local, closed))
        yield
        try:
            count = yield from stitch_cut.cut(bm, local_paths, layer, line_id, _pin_groups(scene, obj))
        except stitch_cut.CutError:
            # Better points would not help a cloth that takes no new vertex.
            if reason := _growth_refusal(scene, obj):
                raise ValueError(reason) from None
            raise
        reason = _growth_refusal(scene, obj) if len(bm.verts) != len(mesh.vertices) else ""
        if reason:
            raise ValueError(reason)
        if write:
            bm.to_mesh(mesh)
    finally:
        bm.free()
    if write:
        mesh.update()
    return count


def _mark_edges(obj, edges, line_id):
    """Give the edges ``(N, 2)`` of *obj* the line *line_id* (0 takes them off)."""
    mesh = obj.data
    held = mesh.attributes.get(stitch_lines.ATTRIBUTE) or mesh.attributes.new(
        stitch_lines.ATTRIBUTE, "INT", "EDGE")
    ids = np.empty(len(mesh.edges), dtype=np.int32)
    held.data.foreach_get("value", ids)
    places, keys = _keys_near(mesh, edges)
    ids[places[np.isin(keys, fold_lines.edge_keys(edges, len(mesh.vertices)))]] = line_id
    held.data.foreach_set("value", ids)
    mesh.update()


def _plan_line(scene, obj, points, curve, runs, closed, name, preset, stretch, bend, shorten) -> tuple:
    """``(values, paths, edges, key, old row, edges it holds)`` of a line asked
    for: *paths* to cut or *edges* to mark, neither when *old* runs there
    already. Raises ValueError."""
    if sum(x is not None for x in (points, curve, runs)) != 1:
        raise ValueError("Give a stitch line as points, a curve or edges: exactly one of them")
    values = values_of(preset, stretch, bend, shorten)
    reason = _write_refusal(scene, obj, edges=True)
    if reason:
        raise ValueError(reason)
    paths = edges = None
    if points is not None:
        paths = [(stitch_lines.parse_points(points), closed, None)]
    elif curve is not None:
        if curve.type != "CURVE":
            raise ValueError(f"'{curve.name}' is not a curve")
        paths = [(p, c or closed, _CURVE_SPACING) for p, c in _curve_paths(curve)]
    else:
        runs = [run + run[:1] if closed else run for run in stitch_lines.parse_runs(runs)]
        pairs = np.array([pair for run in runs for pair in zip(run, run[1:])], dtype=np.int64)
        edges = [tuple(pair) for pair in unique_pairs(np.sort(pairs, axis=1)).tolist()]
    key = _drawn_along_of(obj, paths) if edges is None else hashlib.sha256(str(edges).encode()).hexdigest()
    # With no name given, the line that runs there is the one meant.
    old = _named(obj, name) if name.strip() else next(
        (item for item in obj.ppf_stitch_lines if _same_path(item.drawn_along, key)), None)
    held = int((edge_ids(obj)[1] == old.line_id).sum()) if old is not None else 0
    whole = held and abs(_lengths(obj)[old.line_id] - old.path_length) <= _WHOLE * old.path_length
    if whole and _same_path(old.drawn_along, key):
        # There already: a second cut would land beside the first, a cloth sewn
        # since could not take it, and a line cut across has split the edges.
        return values, None, None, key, old, held
    if edges is not None:
        # The key above names the edges as asked for, so that a line cut across
        # since is known again.
        count = len(obj.data.vertices)
        edges = stitch_lines.across_cuts(obj.data, edges)
        if old is not None:
            ends, ids = edge_ids(obj)
            if set(fold_lines.edge_keys(ends[ids == old.line_id], count).tolist()) == set(
                    fold_lines.edge_keys(edges, count).tolist()):
                # The edges it runs on already, as a graph read from the scene
                # asks: it keeps the path it was drawn along, so that drawing
                # that path again is still known.
                return values, None, None, old.drawn_along, old, held
        known = np.isin(fold_lines.edge_keys(edges, count), _keys_near(obj.data, edges)[1])
        strange = np.flatnonzero(~known | (edges.min(axis=1) < 0) | (edges.max(axis=1) >= count))
        if len(strange):
            a, b = edges[strange[0]].tolist()
            raise ValueError(f"'{obj.name}' has no edge from vertex {a} to {b}")
    return values, paths, edges, key, old, held


def check_line(scene, obj, *, points=None, curve=None, runs=None, closed=False, name="",
               preset="TOPSTITCH", stretch=None, bend=None, shorten=None, color=None):
    """Raise the ValueError ``add_line`` would, writing nothing."""
    _check_color(color)
    _, paths, _, _, old, _ = _plan_line(
        scene, obj, points, curve, runs, closed, name, preset, stretch, bend, shorten)
    if paths is not None:
        drain(_draw(scene, obj, paths, old.line_id if old is not None else 2**31 - 1, write=False))


def add_line(scene, obj, **asked):
    """:func:`add_line_steps` run to its end."""
    return drain(add_line_steps(scene, obj, **asked))


def add_line_steps(scene, obj, *, points=None, curve=None, runs=None, closed=False, name="",
                   preset="TOPSTITCH", stretch=None, bend=None, shorten=None, color=None):
    """A new stitch line on *obj*, from exactly one of: *points* on its surface
    (world), a *curve* object lying on it, or *runs* of vertices along its
    edges. A line of that *name* is replaced, so that a node graph or a script
    can run again; one that runs there already keeps its edges. Returns
    ``(row, edge count)``. Raises ValueError with nothing written. The scene is
    as it was until the last step."""
    _check_color(color)
    values, paths, edges, key, old, count = _plan_line(
        scene, obj, points, curve, runs, closed, name, preset, stretch, bend, shorten)
    line_id = _new_id() if old is None else old.line_id
    before = _lengths(obj)
    if paths is not None:
        count = yield from _draw(scene, obj, paths, line_id)
    item = _new_item(obj, name, values, line_id) if old is None else next(
        row for row in obj.ppf_stitch_lines if row.line_id == line_id)
    if edges is not None:
        held, ids = edge_ids(obj)
        if old is not None:
            _mark_edges(obj, held[ids == item.line_id], 0)
        _mark_edges(obj, edges, item.line_id)
        count = len(edges)
    item.drawn_along = key
    item.stretch, item.bend, item.shorten = values
    if color is not None:
        item.color = color
    # A line drawn over another takes its edges; a row left with none goes.
    # Removing a row moves the others, so the new one is found again by name.
    # One that lost a part of itself to the new line is whole without it.
    made, alive = item.name, _lengths(obj)
    if paths is not None or edges is not None:
        for row in obj.ppf_stitch_lines:
            row.path_length += alive.get(row.line_id, 0.0) - before.get(row.line_id, 0.0)
        item.path_length = alive[item.line_id]
    for row in [r.line_id for r in obj.ppf_stitch_lines if r.line_id not in alive]:
        _drop_item(obj, row)
    invalidate_overlays()
    return find_line(obj, made), count


_ROW = ("line_id", "drawn_along", "path_length", "name", "color", "stretch", "bend", "shorten")


@contextlib.contextmanager
def all_or_none(obj):
    """Put the lines and the mesh of *obj* back as they were when the block
    raises, so that several lines are written together or not at all."""
    rows = [{k: tuple(v) if k == "color" else v for k in _ROW for v in (getattr(item, k),)}
            for item in obj.ppf_stitch_lines]
    if obj.mode == "EDIT":
        # Every write of edges is refused there, so there is nothing to undo.
        yield
        return
    before = bmesh.new()
    before.from_mesh(obj.data)
    try:
        yield
    except Exception:
        before.to_mesh(obj.data)
        obj.data.update()
        obj.ppf_stitch_lines.clear()
        for row in rows:
            item = obj.ppf_stitch_lines.add()
            for k, v in row.items():
                setattr(item, k, v)
        invalidate_overlays()
        raise
    finally:
        before.free()


def _check_color(color):
    if color is not None and (len(color) != 3 or not all(0.0 <= c <= 1.0 for c in color)):
        raise ValueError(f"color must be [r, g, b] with each in [0, 1], got {list(color)}")


def set_line(scene, obj, line, *, stretch=None, bend=None, shorten=None, new_name="", color=None):
    """Change the values or the name of the line named *line*."""
    reason = _write_refusal(scene, obj, edges=False)
    if reason:
        raise ValueError(reason)
    item = find_line(obj, line)
    values = stitch_lines.checked_values(
        item.stretch if stretch is None else stretch,
        item.bend if bend is None else bend,
        item.shorten if shorten is None else shorten,
    )
    _check_color(color)
    if new_name and not new_name.strip():
        raise ValueError("new_name is blank: a name has to show something to pick the line by")
    # Stored as add_line stores a name, which is how it looks one up again.
    new_name = new_name.strip()
    if new_name and new_name != item.name:
        if any(other.name == new_name for other in obj.ppf_stitch_lines):
            raise ValueError(f"'{obj.name}' already has a stitch line '{new_name}'")
        item.name = new_name
    item.stretch, item.bend, item.shorten = values
    if color is not None:
        item.color = color
    invalidate_overlays()
    return item


def remove_line(scene, obj, line) -> int:
    """Make the edges of the line named *line* plain cloth and drop its row.
    The mesh keeps the vertices the line added. Returns how many edges."""
    reason = _write_refusal(scene, obj, edges=True)
    if reason:
        raise ValueError(reason)
    item = find_line(obj, line)
    edges, ids = edge_ids(obj)
    own = edges[ids == item.line_id]
    if len(own):
        _mark_edges(obj, own, 0)
    _drop_item(obj, item.line_id)
    invalidate_overlays()
    return len(own)


# --------------------------------------------------------------------------
# Operators
# --------------------------------------------------------------------------


def piece(context):
    """The active object when it is a mesh, or None."""
    obj = selection.active_object(context)
    return obj if obj is not None and obj.type == "MESH" else None


def other_curve(context):
    """The one other selected curve, or None."""
    curves = [o for o in selected_objects(context) if o.type == "CURVE"]
    return curves[0] if len(curves) == 1 else None


class _LineOperator(Operator):
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return seam_ops._poll(cls) and poll_mesh_edit(cls) and piece(context) is not None


def surface_hit(context, obj, event):
    """The point of *obj* under the mouse in the world, or None."""
    region, view = context.region, context.region_data
    if region is None or view is None:
        return None
    mouse = event.mouse_region_x, event.mouse_region_y
    origin = view3d_utils.region_2d_to_origin_3d(region, view, mouse)
    direction = view3d_utils.region_2d_to_vector_3d(region, view, mouse)
    inverse = obj.matrix_world.inverted()
    start = inverse @ origin
    ray = (inverse @ (origin + direction)) - start
    hit, location, _, _ = obj.ray_cast(start, ray.normalized())
    return obj.matrix_world @ location if hit else None


# The path being drawn, read by the viewport handler of the panel module:
# {"object": name, "points": [...], "cursor": point or None, "closed": bool}.
drawing: dict = {}


@persistent
def _forget_drawing(*_args):
    """load_post: Blender drops the drawing operator with the file, uncancelled."""
    drawing.clear()


# [node] stitch_line.points, stitch_line.closed
# [feature] op:object.stitch_line_draw
@refuse_when_unavailable
class OBJECT_OT_StitchLineDraw(_LineOperator):
    """Click points on the cloth to draw a stitch line. Edges are made to follow it"""

    bl_idname = "object.stitch_line_draw"
    bl_label = "Draw Stitch Line"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return (poll_mesh_edit(cls) and super().poll(context)
                and selection.mode(context) == "OBJECT" and not drawing)

    def execute(self, context):
        # Run without a mouse there is nothing to draw with.
        return seam_ops._fail(self, iface_("Draw a stitch line in a 3D viewport"))

    def invoke(self, context, event):
        obj = piece(context)
        reason = _write_refusal(context.scene, obj, edges=True) or _growth_refusal(context.scene, obj)
        if reason:
            return seam_ops._fail(self, reason)
        if context.area is None or context.area.type != "VIEW_3D":
            return seam_ops._fail(self, iface_("Draw a stitch line in a 3D viewport"))
        drawing.update(object=obj.name, points=[], cursor=None, closed=False)
        context.window.cursor_modal_set("PAINT_CROSS")
        self._timer = attach_modal(self, context, 0.1)
        self._help(context)
        return {"RUNNING_MODAL"}

    def _help(self, context):
        context.area.header_text_set(iface_(
            "Stitch line: click to add a point | Backspace: undo a point | "
            "C: close the loop | Enter or right click: finish | Esc: cancel | {count} points"
        ).format(count=len(drawing["points"])))
        context.area.tag_redraw()

    def _end(self, context):
        drawing.clear()
        context.window_manager.event_timer_remove(self._timer)
        context.window.cursor_modal_restore()
        if context.area is not None:
            context.area.header_text_set(None)
            context.area.tag_redraw()

    # What the cut of the drawn line ended with, from Enter until it is read.
    _cut = None

    def _cut_ended(self, context):
        if not self._cut:
            return {"PASS_THROUGH"}
        outcome, self._cut = self._cut[0], None
        if "refused" in drawing:
            # The points stay, to be mended with Backspace and new clicks.
            context.area.header_text_set(iface_(
                "{reason} | Backspace: undo a point | Esc: cancel").format(reason=drawing.pop("refused")))
            context.area.tag_redraw()
            return {"RUNNING_MODAL"}
        added = drawing.get("added")
        self._end(context)
        if added is None or "FINISHED" not in (outcome.result or ()):
            return {"CANCELLED"}
        self.report({"INFO"}, iface_("Added {name}: {count} edges").format(name=added[0], count=added[1]))
        return {"FINISHED"}

    def modal(self, context, event):
        obj = bpy.data.objects.get(drawing.get("object", ""))
        if obj is None or context.area is None:
            self._end(context)
            return {"CANCELLED"}
        if self._cut is not None:
            return self._cut_ended(context)
        kind, pressed = event.type, event.value == "PRESS"
        if kind in {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE", "TRACKPADPAN", "TRACKPADZOOM"}:
            return {"PASS_THROUGH"}
        if kind == "MOUSEMOVE":
            drawing["cursor"] = surface_hit(context, obj, event)
            context.area.tag_redraw()
        elif kind == "LEFTMOUSE" and pressed:
            hit = surface_hit(context, obj, event)
            if hit is not None:
                drawing["points"].append(hit)
                self._help(context)
        elif kind == "BACK_SPACE" and pressed:
            del drawing["points"][-1:]
            self._help(context)
        elif kind == "C" and pressed:
            drawing["closed"] = not drawing["closed"]
            context.area.tag_redraw()
        elif kind in {"RET", "NUMPAD_ENTER", "RIGHTMOUSE"} and pressed:
            if len(drawing["points"]) < 2:
                self._end(context)
                return {"CANCELLED"}
            # A long line is cut in slices, by an operator of its own that takes
            # the events until it ends. It may outlive this one, so it is given
            # a list and not this operator.
            self._cut = ended = []
            drawing.pop("added", None)
            owner = StepOwner(ended.append)
            reason = _write_refusal(context.scene, obj, edges=True)
            if reason:                          # a job started since the drawing did
                drawing["refused"] = reason
                ended.append(Outcome(canceled=True))
                return self._cut_ended(context)
            with owned_by(owner):
                result = bpy.ops.object.stitch_line_cut("INVOKE_DEFAULT")
            if not owner.taken:
                ended.append(Outcome(result=result))
            return self._cut_ended(context)
        elif kind == "ESC" and pressed:
            self._end(context)
            return {"CANCELLED"}
        return {"RUNNING_MODAL"}

    def cancel(self, context):
        self._end(context)


# [node] none: the end of Draw Stitch Line, which presses it
# [feature] op:object.stitch_line_cut
@refuse_when_unavailable
class OBJECT_OT_StitchLineCut(SteppedOperator, Operator):
    """Click points on the cloth to draw a stitch line. Edges are made to follow it"""

    bl_idname = "object.stitch_line_cut"
    bl_label = "Draw Stitch Line"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        return poll_mesh_edit(cls) and bool(drawing)

    def steps(self, context, job):
        try:
            item, count = yield from add_line_steps(
                context.scene, bpy.data.objects[drawing["object"]],
                points=[tuple(p) for p in drawing["points"]], closed=drawing["closed"])
        except ValueError as exc:
            drawing["refused"] = str(exc)
            return {"CANCELLED"}
        drawing["added"] = item.name, count
        return {"FINISHED"}


# [node] stitch_line.edges
# [feature] op:object.stitch_line_from_selection
@refuse_when_unavailable
class OBJECT_OT_StitchLineFromSelection(_LineOperator):
    """Make the edges selected in Edit Mode a stitch line, without changing the mesh"""

    bl_idname = "object.stitch_line_from_selection"
    bl_label = "Stitch Selected Edges"

    @classmethod
    def poll(cls, context):
        return (poll_mesh_edit(cls) and super().poll(context)
                and selection.mode(context) == "EDIT_MESH")

    def execute(self, context):
        obj = piece(context)
        # A line holds edges, so the selected ones need not be put into runs.
        runs = seam_ops.selected_edges(obj)
        if not runs:
            return seam_ops._fail(self, iface_("Select the edges the thread runs along"))
        # The step this leaves is then one of Object Mode, which undoes the
        # edges and the row together.
        selection.set_mode("OBJECT")
        try:
            add_line(context.scene, obj, runs=runs)
        except ValueError as exc:
            return seam_ops._fail(self, exc)
        return {"FINISHED"}


# [node] stitch_line.curve_name
# [feature] op:object.stitch_line_from_curve
@refuse_when_unavailable
class OBJECT_OT_StitchLineFromCurve(SteppedOperator, _LineOperator):
    """Draw the selected curve onto the active mesh as a stitch line. Select the curve, then the mesh"""

    bl_idname = "object.stitch_line_from_curve"
    bl_label = "Stitch Along Curve"

    @classmethod
    def poll(cls, context):
        return (poll_mesh_edit(cls) and super().poll(context)
                and selection.mode(context) == "OBJECT" and other_curve(context) is not None)

    def steps(self, context, job):
        try:
            yield from add_line_steps(context.scene, piece(context), curve=other_curve(context))
        except ValueError as exc:
            return seam_ops._fail(told(self), exc)
        return {"FINISHED"}


class _RowOperator(_LineOperator):
    # [feature] prop:_RowOperator.index
    index: IntProperty(options={"HIDDEN"})  # pyright: ignore

    def row(self, context):
        obj = piece(context)
        if not 0 <= self.index < len(obj.ppf_stitch_lines):
            return obj, None
        return obj, obj.ppf_stitch_lines[self.index]


# [node] action.remove_stitch_line
# [feature] op:object.stitch_line_remove
@refuse_when_unavailable
class OBJECT_OT_StitchLineRemove(_RowOperator):
    """Make this line plain cloth again. The mesh keeps its vertices"""

    bl_idname = "object.stitch_line_remove"
    bl_label = "Remove Stitch Line"

    def execute(self, context):
        obj, item = self.row(context)
        if item is None:
            return {"CANCELLED"}
        if obj.mode == "EDIT":
            selection.set_mode("OBJECT")  # As in Stitch Selected Edges.
        try:
            remove_line(context.scene, obj, item.name)
        except ValueError as exc:
            return seam_ops._fail(self, exc)
        return {"FINISHED"}


# [node] action.select_stitch_line
# [feature] op:object.stitch_line_select
@refuse_when_unavailable
class OBJECT_OT_StitchLineSelect(_RowOperator):
    """Select the edges of this line in Edit Mode"""

    bl_idname = "object.stitch_line_select"
    bl_label = "Select Stitch Line"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        obj, item = self.row(context)
        if item is None:
            return {"CANCELLED"}
        edges, ids = edge_ids(obj)
        wanted = {tuple(sorted(e)) for e in edges[ids == item.line_id].tolist()}
        if obj.mode != "EDIT":
            selection.set_mode("EDIT")
        bm = bmesh.from_edit_mesh(obj.data)
        bm.verts.index_update()
        for seq in (bm.faces, bm.edges, bm.verts):
            for element in seq:
                if element.select:
                    element.select = False
        bm.select_mode = {"EDGE"}
        context.tool_settings.mesh_select_mode = (False, True, False)
        # Only the edges at the ends of the line's are looked at.
        bm.verts.ensure_lookup_table()
        for i in {i for e in wanted for i in e}:
            for e in bm.verts[i].link_edges:
                if tuple(sorted(v.index for v in e.verts)) in wanted:
                    e.select_set(True)
        bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
        obj.ppf_stitch_lines_index = self.index
        return {"FINISHED"}


# [node] stitch_line.preset
# [feature] op:object.stitch_line_preset
@refuse_when_unavailable
class OBJECT_OT_StitchLinePreset(_RowOperator):
    """Set the three values of this line to a common kind of thread"""

    bl_idname = "object.stitch_line_preset"
    bl_label = "Stitch Line Preset"

    # [feature] prop:OBJECT_OT_StitchLinePreset.preset
    preset: EnumProperty(  # pyright: ignore
        name="Preset",
        items=[(key, row[0], "") for key, row in stitch_lines.LINE_PRESETS.items()],
    )

    def execute(self, context):
        obj, item = self.row(context)
        if item is None:
            return {"CANCELLED"}
        stretch, bend, shorten = values_of(self.preset)
        try:
            set_line(context.scene, obj, item.name, stretch=stretch, bend=bend, shorten=shorten)
        except ValueError as exc:
            return seam_ops._fail(self, exc)
        return {"FINISHED"}


_CLASSES = (
    OBJECT_OT_StitchLineDraw,
    OBJECT_OT_StitchLineCut,
    OBJECT_OT_StitchLineFromSelection,
    OBJECT_OT_StitchLineFromCurve,
    OBJECT_OT_StitchLineRemove,
    OBJECT_OT_StitchLineSelect,
    OBJECT_OT_StitchLinePreset,
)


def register():
    stitch_models.register()
    if _forget_drawing not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_forget_drawing)
    for cls in _CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    drawing.clear()
    if _forget_drawing in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_forget_drawing)
    from ..ui.dynamics.utils import unregister_classes

    # Ends a running modal first: Blender frees one of an unregistered class
    # without calling its cancel().
    unregister_classes(_CLASSES)
    stitch_models.unregister()
