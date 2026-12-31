# File: hold_ops.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Hold: an edge of the cloth, such as a waist, stays on the body and moves with
# it. A hold is a pin that follows the surface of the body (core/pin_follow.py),
# so the solver, the Pins list and the node editor see nothing new.
#
# A garment that nothing holds rests where its top opening becomes as narrow as
# the body under it. ``sliding`` finds the openings that have to go down some
# way before they rest there.

import numpy as np

import bpy  # pyright: ignore
from bpy.props import BoolProperty  # pyright: ignore
from bpy.types import Operator  # pyright: ignore

from ..core import edit_sync, girth, pin_follow, selection
from ..core.availability import refuse_when_unavailable
from ..core.numpy_mesh_utils import edge_vertex_indices, loop_edge_indices, loop_vertex_indices
from ..core.stepped import drain, running_label
from ..core.uuid_registry import get_object_by_uuid, get_object_uuid, get_or_create_object_uuid, hash_indices
from ..i18n.text import iface_
from ..models.groups import (
    decode_vertex_group_identifier, encode_vertex_group_identifier, invalidate_overlays, iterate_active_object_groups, member_index,
)
from . import seam_ops

NAME = "Hold"
# An opening slides when it rests this far down, as a part of the body's size:
# 1.7 cm on a figure of 1.7 m.
_SLIDES = 0.01

# ``sliding`` of a scene, and the scene and the object updates it is of.
_found = {"key": None, "slides": []}


# --------------------------------------------------------------------------
# The pins
# --------------------------------------------------------------------------


def _group_of(scene, obj):
    """The active Shell group that holds *obj*, or None."""
    uid = get_object_uuid(obj)
    for group in iterate_active_object_groups(scene):
        if uid and group.object_type == "SHELL" and any(a.uuid == uid for a in group.assigned_objects):
            return group
    return None


def _pins_of(group, obj) -> list:
    """``(pin, vertex group name)`` of every pin on *obj*."""
    uid = get_object_uuid(obj)
    return [(p, decode_vertex_group_identifier(p.name)[1]) for p in group.pin_vertex_groups if uid and p.object_uuid == uid]


def _holds_of(group, obj) -> list:
    return [(p, name) for p, name in _pins_of(group, obj) if pin_follow.follows(p)]


def _slots(obj, names) -> set:
    return {vg.index for vg in obj.vertex_groups if vg.name in names}


def _is_pinned(scene, obj) -> bool:
    """Whether a pin holds any vertex of *obj*. Ctrl+Z in Edit Mode takes the
    vertices out of a pin and leaves the pin, so an empty one counts for none."""
    group = _group_of(scene, obj)
    pins = _pins_of(group, obj) if group is not None else []
    return bool(pins) and bool(_members(obj, {name for _, name in pins}))


def _members(obj, names) -> set:
    """The vertices in any vertex group of *names*, as Edit Mode shows them."""
    slots = _slots(obj, names)
    if not slots:
        return set()
    if obj.mode == "EDIT":
        import bmesh  # pyright: ignore

        bm = bmesh.from_edit_mesh(obj.data)
        layer = bm.verts.layers.deform.active
        if layer is None:
            return set()
        bm.verts.index_update()
        return {v.index for v in bm.verts if (own := v[layer]) and not slots.isdisjoint(own.keys())}
    held = set()
    for v in obj.data.vertices:
        for g in v.groups:
            if g.group in slots:
                held.add(v.index)
                break
    return held


def _hash_of(obj, name) -> str:
    """``compute_vg_hash`` of the vertex group *name*, read as :func:`_members` reads it."""
    return str(hash_indices(sorted(_members(obj, {name}))))


def _pins_by_object(scene) -> dict:
    """The pins of every object in a Shell group, ``{UUID: [(pin, vertex group
    name)]}``: :func:`_pins_of` in :func:`_group_of` for each of them, from one
    walk of the groups instead of one per object."""
    out: dict = {}
    for group in iterate_active_object_groups(scene):
        if group.object_type != "SHELL":
            continue
        own = {a.uuid for a in group.assigned_objects if a.uuid} - out.keys()
        out.update((uid, []) for uid in own)
        for pin in group.pin_vertex_groups:
            if pin.object_uuid in own:
                out[pin.object_uuid].append((pin, decode_vertex_group_identifier(pin.name)[1]))
    return out


def slots(scene, obj) -> set:
    """The numbers of the vertex groups that hold *obj* on a body."""
    group = _group_of(scene, obj)
    return _slots(obj, {name for _, name in _holds_of(group, obj)}) if group is not None else set()


def slots_of_all(scene, objects) -> list:
    """:func:`slots` of each of *objects*, from one walk of the groups: the
    pins of a group are walked once, not once per object."""
    owner, held = {}, {}
    for group in iterate_active_object_groups(scene):
        if group.object_type != "SHELL":
            continue
        own = {a.uuid for a in group.assigned_objects if a.uuid} - owner.keys()
        owner.update(dict.fromkeys(own))
        for pin in group.pin_vertex_groups:
            if pin.object_uuid in own and pin_follow.follows(pin):
                held.setdefault(pin.object_uuid, set()).add(decode_vertex_group_identifier(pin.name)[1])
    names = [held.get(get_object_uuid(obj)) for obj in objects]
    return [_slots(obj, own) if own else set() for obj, own in zip(objects, names)]


def _write(obj, name, vertices, put) -> None:
    """Put *vertices* in the vertex group *name*, or take them out."""
    vg = obj.vertex_groups[name]
    if obj.mode != "EDIT":
        if put:
            vg.add(sorted(vertices), 1.0, "REPLACE")
        else:
            vg.remove(sorted(vertices))
        return
    import bmesh  # pyright: ignore

    bm = bmesh.from_edit_mesh(obj.data)
    layer = bm.verts.layers.deform.verify()
    bm.verts.ensure_lookup_table()
    for v in vertices:
        weights = bm.verts[v][layer]
        if put:
            weights[vg.index] = 1.0
        elif vg.index in weights:
            del weights[vg.index]
    bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
    edit_sync.changed(obj)
    seam_ops._sync_edit(obj)


def _writable(scene, obj, vertices):
    """The group of *obj*, or a ValueError saying why it cannot be held."""
    from ..core.linked_data import linked_data_refusal

    seam_ops._require_writable(scene)
    group = _group_of(scene, obj) if obj.type == "MESH" else None
    if group is None:
        raise ValueError(iface_("Only cloth can be held: '{name}' is not in a Shell group").format(name=obj.name))
    linked = linked_data_refusal([obj])
    if linked:
        raise ValueError(linked)
    seam_ops._sync_edit(obj)
    count = len(obj.data.vertices)
    for vertex in sorted(vertices):
        if not 0 <= vertex < count:
            raise ValueError(iface_("'{object}' has {count} vertices; no vertex {vertex}").format(
                object=obj.name, count=count, vertex=vertex))
    return group


def _nearest_body(scene, obj, vertices):
    """The body whose skin is nearest to *vertices*."""
    from mathutils import Vector  # pyright: ignore
    from mathutils.bvhtree import BVHTree  # pyright: ignore

    points = [Vector(p) for p in seam_ops._world_array(scene, obj)[sorted(vertices)]]
    best = None
    for body, points_b, tri in _bodies(scene):
        tree = BVHTree.FromPolygons(points_b.tolist(), tri.tolist(), all_triangles=True)
        far = sum(tree.find_nearest(p)[3] for p in points)
        if best is None or far < best[0]:
            best = far, body
    if best is None:
        raise ValueError(iface_("There is no body to hold the cloth on; select the figure and press Body"))
    return best[1]


def hold(scene, obj, vertices, body=None):
    """Hold *vertices* of the cloth *obj* on *body*, or on the nearest one. A
    vertex that a pin has already stays with it. Returns the body and how many
    vertices were added. Raises ValueError and writes nothing when refused."""
    vertices = {int(v) for v in vertices}
    group = _writable(scene, obj, vertices)
    if not vertices:
        raise ValueError(iface_("Select the edge to hold"))
    if body is None:
        body = _nearest_body(scene, obj, vertices)
    elif body.name not in pin_follow.collider_names(scene):
        raise ValueError(pin_follow.not_a_collider(body.name))
    refusal = pin_follow.pin_refusal(group, obj.type, False)
    if refusal:
        raise ValueError(refusal)
    pins = _pins_of(group, obj)
    new = vertices - _members(obj, {name for _, name in pins})
    if not new:
        raise ValueError(iface_("This edge is pinned already"))
    uuid = get_or_create_object_uuid(obj)
    if not uuid:
        raise ValueError(iface_("'{name}' is not writable (library-linked)").format(name=obj.name))
    # A second edge on the same body joins the pin of the first.
    pin, name = next(((p, n) for p, n in pins if n.partition(".")[0] == NAME and n in obj.vertex_groups
                      and pin_follow.followed_name(p) == body.name), (None, ""))
    if pin is None:
        # Clearing the groups leaves a hold's vertex group on the mesh. No pin
        # uses it, and it names none but these vertices, so it is this hold's.
        if (NAME in obj.vertex_groups and NAME not in {n for _, n in pins}
                and _members(obj, {NAME}) <= vertices):
            name = NAME
        else:
            active = obj.vertex_groups.active_index
            name = obj.vertex_groups.new(name=NAME).name
            # The group the artist works on stays the active one.
            if active >= 0:
                obj.vertex_groups.active_index = active
    _write(obj, name, new, True)
    if pin is None:
        pin = group.pin_vertex_groups.add()
        pin.name = encode_vertex_group_identifier(obj.name, name)
        pin.object_uuid = uuid
        pin_follow.set_followed(pin, body.name)
        group.pin_vertex_groups_index = len(group.pin_vertex_groups) - 1
    pin.vg_hash = _hash_of(obj, name)
    invalidate_overlays()
    return body, len(new)


def release(scene, obj, vertices=None) -> int:
    """Let go of *vertices* of *obj*, or of all that is held. A hold with
    nothing left goes with its vertex group. Returns how many were let go."""
    from ..models.collection_utils import safe_update_index

    vertices = None if vertices is None else {int(v) for v in vertices}
    group = _writable(scene, obj, vertices or ())
    gone, dropped = 0, False
    for pin, name in reversed(_holds_of(group, obj)):
        has = _members(obj, {name})
        out = has if vertices is None else has & vertices
        if not out and has:
            continue
        gone += len(out)
        if out != has:
            _write(obj, name, out, False)
            pin.vg_hash = _hash_of(obj, name)
            continue
        dropped = True
        index = next(k for k, p in enumerate(group.pin_vertex_groups) if p == pin)
        group.pin_vertex_groups.remove(index)
        group.pin_vertex_groups_index = safe_update_index(index, len(group.pin_vertex_groups))
        if name in obj.vertex_groups and name.partition(".")[0] == NAME:
            obj.vertex_groups.remove(obj.vertex_groups[name])
    if not gone and not dropped:
        raise ValueError(iface_("Nothing is held on '{name}' there").format(name=obj.name))
    invalidate_overlays()
    return gone


def described(scene) -> list:
    """``{"object", "pin", "body", "vertices"}`` of every hold."""
    out, pins = [], _pins_by_object(scene)
    for obj in seam_ops._shell_pieces(scene):
        for pin, name in pins.get(get_object_uuid(obj), ()):
            if not pin_follow.follows(pin):
                continue
            run = sorted(_members(obj, {name}))
            if run:
                out.append({"object": obj.name, "pin": name, "body": pin_follow.followed_name(pin), "vertices": run})
    return out


def outline(obj, vertices) -> np.ndarray:
    """The edges ``(n, 2)`` between two of *vertices* that border the rest of
    the cloth: a held edge itself, or the outline of a held area."""
    with edit_sync.edited_mesh(obj) as mesh:
        ends, corner, edge = edge_vertex_indices(mesh), loop_vertex_indices(mesh), loop_edge_indices(mesh)
    mesh = obj.data
    inside = np.zeros(len(mesh.vertices), dtype=bool)
    inside[vertices] = True
    full = np.zeros(len(ends))
    if len(mesh.polygons):
        start = np.empty(len(mesh.polygons), dtype=np.int32)
        mesh.polygons.foreach_get("loop_start", start)
        faces = np.logical_and.reduceat(inside[corner], start)
        full = np.bincount(edge, np.repeat(faces, np.diff(np.append(start, len(corner)))), len(ends))
    return ends[inside[ends].all(axis=1) & (full < 2)]


def outline_in_edit(obj, slots) -> np.ndarray:
    """:func:`outline` of the vertex groups with the indices *slots*, as Edit
    Mode has them: the places ``(n, 2, 3)`` of the ends in the world."""
    import bmesh  # pyright: ignore

    bm = bmesh.from_edit_mesh(obj.data)
    layer = bm.verts.layers.deform.active
    inside = set() if layer is None else {v for v in bm.verts if any(k in slots for k in v[layer].keys())}
    edges = {e for v in inside for e in v.link_edges if e.other_vert(v) in inside
             and sum(all(c in inside for c in f.verts) for f in e.link_faces) < 2}
    place = obj.matrix_world
    return np.array([[place @ v.co for v in e.verts] for e in edges], dtype=np.float32).reshape(-1, 2, 3)


# --------------------------------------------------------------------------
# What slides
# --------------------------------------------------------------------------


def _bodies(scene) -> list:
    """``(object, points, triangles)`` of every body as it stands now."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    out = []
    for body in pin_follow.colliders(scene).values():
        posed = body.obj.evaluated_get(depsgraph)
        mesh = posed.to_mesh()
        try:
            points = np.empty(3 * len(mesh.vertices), dtype=np.float32)
            mesh.vertices.foreach_get("co", points)
            tri = np.empty(3 * len(mesh.loop_triangles), dtype=np.int32)
            mesh.loop_triangles.foreach_get("vertices", tri)
        finally:
            posed.to_mesh_clear()
        place = np.array(posed.matrix_world, dtype=np.float64)
        points = points.reshape(-1, 3) @ place[:3, :3].T + place[:3, 3]
        tri = tri.reshape(-1, 3)
        if len(tri):
            out.append((body.obj, points, tri))
    return out


def _joined(parent, x):
    while parent.setdefault(x, x) != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def _openings_steps(scene):
    """The openings of each sewn garment, as ``[[edge, ...], ...]`` per garment,
    an edge being ``(object, vertex, vertex)``. An opening is a closed ring of
    cut edges that no seam joins, and it may run over several pieces. A step
    for each piece."""
    pieces = {obj.name: obj for obj in seam_ops._shell_pieces(scene)}
    sewn = seam_ops._sewn_edges(scene)
    garment, corner = {}, {}
    with member_index():        # both pieces of every seam are asked for their group
        for pair in seam_ops._state(scene).merge_pairs:
            seams = seam_ops.read_seams(pair)
            a, b = seam_ops.pair_roles(scene, pair) if seams else (None, None)
            if a is None or a.name not in pieces or b.name not in pieces:
                continue
            garment[_joined(garment, a.name)] = _joined(garment, b.name)
            for seam in seams:
                far = seam["b"][::-1] if seam["reverse"] else seam["b"]
                for x, y in ((seam["a"][0], far[0]), (seam["a"][-1], far[-1])):
                    corner[_joined(corner, (a.name, x))] = _joined(corner, (b.name, y))
    ring, degree, edges = {}, {}, []
    for name, obj in pieces.items():
        yield
        for x, y in seam_ops._boundary_edges(obj):
            if frozenset((x, y)) in sewn.get(name, ()):
                continue
            p, q = _joined(corner, (name, x)), _joined(corner, (name, y))
            ring[_joined(ring, p)] = _joined(ring, q)
            degree[p], degree[q] = degree.get(p, 0) + 1, degree.get(q, 0) + 1
            edges.append((name, x, y, p))
    open_ends = {_joined(ring, p) for p, n in degree.items() if n != 2}
    rings: dict = {}
    for name, x, y, p in edges:
        if _joined(ring, p) not in open_ends:
            rings.setdefault(_joined(garment, name), {}).setdefault(_joined(ring, p), []).append((pieces[name], x, y))
    return [list(found.values()) for found in rings.values()]


def sliding(scene) -> list:
    """:func:`sliding_steps` run to its end."""
    return drain(sliding_steps(scene))


def sliding_steps(scene):
    """The garments that slide down the body: ``{"runs": [(object, vertices)],
    "slides"}``, the vertices of the top opening of each and how far down it
    comes to rest, in meters. One that has a pin anywhere is taken as held. It
    yields as it goes down the body (``core.stepped``) and writes nothing."""
    bodies = _bodies(scene)
    if not bodies:
        return []
    base = np.cumsum([0] + [len(points) for _, points, _ in bodies])
    points = np.concatenate([body[1] for body in bodies])
    tri = np.concatenate([body[2] + b for body, b in zip(bodies, base)])
    tape = girth.Tape(points, tri)
    out = []
    openings = yield from _openings_steps(scene)
    # Names, not pins: a list of pins is not kept over a yield.
    pinned = {uid: {name for _, name in pins} for uid, pins in _pins_by_object(scene).items() if pins}
    for rings in openings:
        yield
        pieces = {obj.name: obj for ring in rings for obj, _, _ in ring}
        if any(names and _members(obj, names) for obj in pieces.values()
               for names in (pinned.get(get_object_uuid(obj)),)):
            continue
        with member_index():
            arrays = {name: seam_ops._piece_arrays(scene, obj) for name, obj in pieces.items()}

        def places(ring, arrays=arrays):
            return np.array([arrays[obj.name][0][v] for obj, *edge in ring for v in edge])

        top = max(rings, key=lambda ring: places(ring)[:, 2].mean())
        length = sum(float(np.linalg.norm(arrays[obj.name][1][x] - arrays[obj.name][1][y])) for obj, x, y in top)
        down = yield from tape.way_down(places(top), length)
        if down > _SLIDES * tape.size:
            runs: dict = {}
            for obj, x, y in top:
                runs.setdefault(obj.name, set()).update((x, y))
            out.append({"runs": [(name, sorted(run)) for name, run in runs.items()], "slides": down})
    return out


def found(scene, epoch=None) -> list:
    """:func:`sliding` as the panel shows it, less what is held since. *epoch*
    counts the object updates seen so far; without one, the last answer."""
    # Not inside a sliced run, which a whole walk down the body would stall.
    if (epoch is not None and _found["key"] != (scene.session_uid, epoch) and selection.mode(bpy.context) == "OBJECT"
            and not running_label()):
        _found["key"], _found["slides"] = (scene.session_uid, epoch), sliding(scene)
    if _found["key"] is None or _found["key"][0] != scene.session_uid:
        return []

    def loose(item):
        for name, _run in item["runs"]:
            obj = scene.objects.get(name)
            if obj is None or _is_pinned(scene, obj):
                return False
        return True

    return [item for item in _found["slides"] if loose(item)]


# --------------------------------------------------------------------------
# The button
# --------------------------------------------------------------------------


def picked(context) -> list:
    """``(object, vertices)`` of the selected edges of the cloth in Edit Mode."""
    out = []
    for obj in selection.objects_in_mode(context):
        if obj.type == "MESH" and seam_ops._is_shell(context.scene, obj):
            run = {v for chain, _closed in seam_ops.chains_from_selection(obj) for v in chain}
            if run:
                out.append((obj, run))
    return out


def is_held(context) -> bool:
    """Whether every selected edge of the cloth in Edit Mode is held."""
    import bmesh  # pyright: ignore

    some = False
    for obj in selection.objects_in_mode(context):
        if obj.type != "MESH" or not obj.data.total_edge_sel or not seam_ops._is_shell(context.scene, obj):
            continue
        some, on = True, slots(context.scene, obj)
        if not on:
            return False
        bm = bmesh.from_edit_mesh(obj.data)
        layer = bm.verts.layers.deform.active
        if layer is None:
            return False
        for e in bm.edges:
            if e.select and not all(on & set(v[layer].keys()) for v in e.verts):
                return False
    return some


# [node] hold_edge, hold_edge.vertices, pin.follow_surface
# [feature] op:object.tailor_hold
@refuse_when_unavailable
class OBJECT_OT_TailorHold(Operator):
    """Hold the selected edge on the body, as a waistband: it moves with the body and does not slide. Press again to let go"""

    bl_idname = "object.tailor_hold"
    bl_label = "Hold"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_TailorHold.sliding
    sliding: BoolProperty(options={"HIDDEN", "SKIP_SAVE"})  # pyright: ignore

    @classmethod
    def poll(cls, context):
        return seam_ops._poll(cls)

    @edit_sync.once()
    def execute(self, context):
        scene = context.scene
        try:
            if self.sliding:
                return self._hold_runs([(scene.objects[name], run) for item in found(scene) for name, run in item["runs"]])
            if selection.mode(context) == "EDIT_MESH":
                runs = picked(context)
                return self._release(runs) if is_held(context) else self._hold_runs(runs)
            obj = selection.active_object(context)
            return self._release([(obj, None)] if obj is not None else [])
        except ValueError as exc:
            return seam_ops._fail(self, exc)

    def _hold_runs(self, runs):
        if not runs:
            raise ValueError(iface_("Select the edge to hold"))
        scene = bpy.context.scene
        # All or none: a garment held on one side only is torn.
        for obj, run in runs:
            _writable(scene, obj, run)
        body = None
        for obj, run in runs:
            if not set(run) <= _members(obj, {name for _, name in _pins_of(_group_of(scene, obj), obj)}):
                body, _count = hold(scene, obj, run)
        if body is None:
            raise ValueError(iface_("This edge is pinned already"))
        self.report({"INFO"}, iface_("Held on '{body}'").format(body=body.name))
        return {"FINISHED"}

    def _release(self, runs):
        if not runs:
            raise ValueError(iface_("Select the edge to hold"))
        for obj, run in runs:
            release(bpy.context.scene, obj, run)
        self.report({"INFO"}, iface_("Let go"))
        return {"FINISHED"}


classes = (OBJECT_OT_TailorHold,)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
