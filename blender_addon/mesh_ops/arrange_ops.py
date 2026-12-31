# File: arrange_ops.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Arrange: the sewn, flat cut pieces of a garment brought from rough places round
# a dressed figure to a start the solver accepts. The maths is in core/arrange.py;
# this reads the scene as Transfer would ship it, writes the vertices back, and
# holds the result to Check Start Pose. A result that does not pass is not left in
# the scene.

from __future__ import annotations

import json

import bpy  # pyright: ignore
import numpy as np
from bpy.props import FloatProperty, StringProperty  # pyright: ignore
from bpy.types import Operator  # pyright: ignore

from ..core import arrange as core
from ..core import stepped
from ..core.availability import refuse_when_unavailable
from ..core.op_reports import told
from ..core.selection import mode
from ..core.stepped_op import SteppedOperator
from ..i18n.text import iface_, join

DEFAULT_CLEARANCE = 0.0035
MAX_CLEARANCE = 0.1
# What the last run of the button came to, for the tool that pressed it: "done",
# or "refused" with the reason.
last: dict = {}
# Places named in a refusal.
_MAX_NAMED = 3
# How much too long, in percent, a piece that Ease In draws in is told to be.
_STARTS_LONG = 5.0
# Under so many percent over a patch, or in fewer triangles than this share of the
# piece, what is too long is a spot, and the piece is not too small.
_SMALL_SPOT, _FEW = 5.0, 0.03


def _solid_out(points, tri):
    """*tri* turned so that the faces of a closed surface look out."""
    a, b, c = (points[tri[:, k]] for k in range(3))
    volume = float(np.einsum("ij,ij->i", a - points.mean(axis=0), np.cross(b - a, c - a)).sum())
    return tri[:, ::-1] if volume < 0.0 else tri


# What lies on the figure this near, and is no thicker with all that is under it,
# is gone over: a collar leaf, a pocket flap, a shirt.
_LIES, _THICK = 0.025, 0.04


def _open_faces(tree, points, tri):
    """*tri* without the faces that lie under something thin with open air beyond:
    cloth goes over that, not in between. An arm or the other thigh is not thin. A
    face with air on one side alone looks there, however it was drawn."""
    from mathutils import Vector  # pyright: ignore

    def look(x, way):
        """What is on this side: ``"free"``, ``"under"`` a thin layer, or ``"shut"``."""
        gone = 0.0
        while True:
            place, normal, _, far = tree.ray_cast(x + 1e-5 * way, way)
            if place is None or far > _LIES:
                # The next face seen from behind: this is inside a body.
                if place is not None and normal.dot(way) > 0.0:
                    return "shut"
                return "under" if gone else "free"
            gone += far
            if gone > _THICK:
                return "shut"
            x = place

    a, b, c = (points[tri[:, k]] for k in range(3))
    normal = np.cross(b - a, c - a)
    normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-20)[:, None]
    keep, turn = np.ones(len(tri), bool), np.zeros(len(tri), bool)
    for i, (x, n) in enumerate(zip(((a + b + c) / 3.0).tolist(), normal.tolist())):
        front, back = look(Vector(x), Vector(n)), look(Vector(x), -Vector(n))
        keep[i] = "free" in (front, back) or "under" not in (front, back)
        turn[i] = back == "free" and front != "free"
    return np.where(turn[:, None], tri[:, ::-1], tri)[keep]


def _figure(pieces):
    """``(nearest, points, triangles)`` of the objects the cloth goes round. What
    lies under a thin layer is never the nearest."""
    if not pieces:
        # Nothing to go round: the cloth stays where it lies.
        up = np.array([0.0, 1.0, 0.0])
        return ((lambda p: (p - up, np.tile(up, (len(p), 1)))),
                np.zeros((3, 3)), np.zeros((0, 3), dtype=np.int64))
    from mathutils.bvhtree import BVHTree  # pyright: ignore

    base = np.concatenate([[0], np.cumsum([len(p.points) for p in pieces])])
    points = np.concatenate([p.points for p in pieces])
    tri = np.concatenate([_solid_out(p.points, p.tri) + b for p, b in zip(pieces, base)])
    tree = BVHTree.FromPolygons(points.tolist(), tri.tolist())
    seen = _open_faces(tree, points, tri)
    if len(seen):
        tree = BVHTree.FromPolygons(points.tolist(), seen.tolist())
    else:
        seen = tri
    ways = core.surface_ways(points, seen)

    def nearest(p):
        found = [tree.find_nearest(x) for x in p.tolist()]
        q = np.array([f[0] for f in found], dtype=np.float64).reshape(-1, 3)
        return q, ways(q, np.array([f[2] for f in found], dtype=np.int64), p)

    return nearest, points, tri


def _ties(scene, state, at, base, rest, owner, welded):
    """The stitches of every seam between two of the pieces, as `core.Ties`."""
    from .seam_ops import seam_keep_gap

    source, corners, weight, keep = [], [], [], []
    for pair in state.merge_pairs:
        if not pair.cross_stitch_json:
            continue
        data = json.loads(pair.cross_stitch_json)
        a, b = at.get(data.get("source_uuid")), at.get(data.get("target_uuid"))
        if a is None or b is None:
            continue
        gap = seam_keep_gap(scene, pair)
        for ind, w in zip(data["ind"], data["w"]):
            one = ind[0] if len(ind) == 4 else ind[int(np.argmax(w[:3]))]
            source.append(base[a] + one)
            corners.append([base[b] + i for i in ind[-3:]])
            weight.append(w[-3:])
            keep.append(gap)
    source = np.array(source, dtype=np.int64)
    corners = np.array(corners, dtype=np.int64).reshape(-1, 3)
    weight = np.array(weight, dtype=np.float64).reshape(-1, 3)
    keep = np.array(keep, dtype=np.float64)
    # Two stitches of one piece (the point of a dart) are no farther apart than cut.
    same = owner[source] == owner[corners[:, 0]]
    cut = np.linalg.norm(rest[source] - (weight[:, :, None] * rest[corners]).sum(axis=1), axis=1)
    keep = np.where(same, np.minimum(keep, cut), keep)
    main = corners[np.arange(len(source)), weight.argmax(axis=1)] if len(source) else source
    return core.Ties(source, corners, weight, np.where(welded[source] == welded[main], 0.0, keep),
                     welded if (welded != np.arange(len(welded))).any() else None)


def _split_as_drawn(cloth, base, tri):
    """``split(p)``: the triangles Blender, and with it the solver, makes of the
    pieces at *p*. A quad is cut from its first corner to its third, but along the
    other diagonal where the first would fold it over, so bent cloth has other
    triangles than flat cloth."""
    quads, at = [], []
    first = np.cumsum([0] + [len(p.tri) for p in cloth])
    for p, b, t in zip(cloth, base, first):
        mesh = p.obj.data
        mesh.calc_loop_triangles()
        count = len(mesh.loop_triangles)
        corners, face = np.empty(3 * count, dtype=np.int64), np.empty(count, dtype=np.int64)
        mesh.loop_triangles.foreach_get("vertices", corners)
        mesh.loop_triangles.foreach_get("polygon_index", face)
        # A modifier that changes the faces makes its own.
        if not np.array_equal(corners.reshape(-1, 3), p.tri):
            continue
        start, size = np.empty(len(mesh.polygons), dtype=np.int64), np.empty(len(mesh.polygons), dtype=np.int64)
        mesh.polygons.foreach_get("loop_start", start)
        mesh.polygons.foreach_get("loop_total", size)
        around = np.empty(len(mesh.loops), dtype=np.int64)
        mesh.loops.foreach_get("vertex_index", around)
        four = np.flatnonzero(size == 4)
        quads.append(around[start[four][:, None] + np.arange(4)] + b)
        at.append(np.searchsorted(face, four) + t)
    if not quads:
        return lambda p: tri
    quads, at = np.concatenate(quads), np.concatenate(at)

    def split(p):
        a, b, c, d = (p[quads[:, k]] for k in range(4))
        folded = (np.cross(b - a, c - a) * np.cross(d - a, c - a)).sum(axis=1) > 0
        out = tri.copy()
        out[at] = np.where(folded[:, None], quads[:, [0, 1, 3]], quads[:, [0, 1, 2]])
        out[at + 1] = np.where(folded[:, None], quads[:, [1, 2, 3]], quads[:, [0, 2, 3]])
        return out

    return split


def _writable(piece):
    """Why the vertices of *piece* cannot be written, or ""."""
    from ..core.linked_data import linked_data_refusal

    obj, mesh = piece.obj, piece.obj.data
    if obj.library is not None or linked_data_refusal([obj]):
        return iface_("'{name}' is linked from another file")
    if mesh.users - (1 if mesh.use_fake_user else 0) > 1:
        return iface_("'{name}' shares its mesh with another object. Make it single user")
    if mesh.is_editmode:
        return iface_("Leave Edit Mode of '{name}' first")
    stored = _local(mesh) @ piece.linear.T + piece.shift
    if np.abs(stored - piece.points).max(initial=0.0) > 1e-5:
        return iface_("'{name}' is moved by a modifier or a shape key at the start. Apply it first")
    return ""


def _local(mesh):
    co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def _put_points(mesh, co):
    mesh.vertices.foreach_set("co", co.reshape(-1))
    if mesh.shape_keys is not None:
        # The mesh shows its basis, not its own vertices.
        mesh.shape_keys.reference_key.data.foreach_set("co", co.reshape(-1))
    mesh.update()


def _names(given):
    if isinstance(given, str):
        given = given.split(",")
    return [name.strip() for name in given or () if name.strip()]


def _pressed(context, piece):
    """The shape *piece* was pressed into (its bending reference), or None."""
    from ..core.encoder.mesh import _encode_bend_reference_verts

    local = _encode_bend_reference_verts(piece.group, piece.assigned, piece.obj, context)
    return None if local is None else np.asarray(local, dtype=np.float64) @ piece.linear.T


def arrange_scene_steps(context, job=None, objects=(), collider=(), clearance=DEFAULT_CLEARANCE, layers=()):
    """:func:`_arrange_at_start_steps` on the starting frame, wherever the timeline
    stands: it goes there and back, however the steps end."""
    from ..core.encoder import resolve_start_frame
    from ..core.encoder.steps import restore_frame
    from ..core.frame_mark import at_mark, frame_mark, unkeyed_change
    from ..models.groups import get_addon_data

    scene = context.scene
    start, mark = resolve_start_frame(get_addon_data(scene).state), frame_mark(scene)
    if at_mark(scene, (start, 0.0)):
        return (yield from _arrange_at_start_steps(context, job, objects, collider, clearance, layers))
    lost = unkeyed_change(scene)
    if lost:
        raise ValueError(iface_(
            "'{name}' has a change that is not keyed, and going to the starting frame {frame} would undo it. "
            "Key it first").format(name=lost, frame=start))
    try:
        scene.frame_set(start)
        return (yield from _arrange_at_start_steps(context, job, objects, collider, clearance, layers))
    finally:
        restore_frame(scene, *mark)


def _arrange_at_start_steps(context, job, objects, collider, clearance, layers):
    """Bring the sewn pieces *objects* (empty: every Shell piece) round the
    objects *collider* (empty: every Static object). A generator of steps that
    returns ``{"moved": {name: largest distance}, "stretched": triangles still over
    their Strain Limit, "patterns": the flat pieces whose shape was kept as their cut, "too_small": triangles over 10 % longer than cut in pieces
    whose mesh is their cut, "longest_percent": the most any of those pieces is
    stretched, "rounds": n}``. Raises ValueError, with every piece where
    it was, when it finds no clean start."""
    from ..core import start_check
    from ..core.encoder.params import object_contact_lengths
    from ..core.pattern import EASE_IN_LIMIT, PatternError, assigned_pattern
    from ..core.transform import world_matrix
    from ..models.groups import get_addon_data, member_index
    from ..models.material_maps import eases_in

    scene = context.scene
    state = get_addon_data(scene).state
    everything = yield from start_check._piece_steps(context, state, [])
    named = {p.obj.name: p for p in everything}
    objects, collider, layers = _names(objects), _names(collider), _names(layers)
    for name in (*objects, *collider, *layers):
        if name not in named:
            raise ValueError(iface_("'{name}' is not a mesh in an active group").format(name=name))
    for name in (*objects, *layers):
        if named[name].group.object_type != "SHELL":
            raise ValueError(iface_("'{name}' is not a Shell piece").format(name=name))
    for name in collider:
        if named[name].group.object_type != "STATIC":
            raise ValueError(iface_("'{name}' is not in a Static group").format(name=name))
    cloth = [p for p in everything if p.group.object_type == "SHELL"]
    free = [p for p in cloth if not objects or p.obj.name in objects]
    if not free:
        raise ValueError(iface_("No Shell piece to arrange"))
    solid = [p for p in everything if p.group.object_type == "STATIC" and (not collider or p.obj.name in collider)]
    chosen = {p.obj.name for p in free}
    before_it = yield from start_check.check_start_pose_steps(context)
    unsound = set(before_it["not_checked_names"])
    for row in before_it["crossing"] + before_it["too_close"]:
        unsound.update((row["a"], row["b"]))
    unsound.update(row["object"] for kind in ("over_strain", "off_pattern") for row in before_it[kind])
    # The lists are cut off at their end.
    listed = all(len(before_it[kind]) < start_check.MAX_PAIRS for kind in (
        "crossing", "too_close", "over_strain", "off_pattern"))
    given = []
    for p in cloth:
        matrix = np.array(world_matrix(p.obj), dtype=np.float64)
        p.linear, p.shift = matrix[:3, :3], matrix[:3, 3]
        if p.obj.name in chosen:
            why = _writable(p)
            if why:
                raise ValueError(why.format(name=p.obj.name))
        rest = p.points
        if p.assigned.rest_shape_source == "UV_PATTERN":
            try:
                flat, flat_tri = assigned_pattern(p.assigned, p.obj)
            except PatternError as exc:
                raise ValueError(str(exc)) from exc
            if len(flat) != len(p.points) or not np.array_equal(flat_tri, p.tri):
                raise ValueError(iface_(
                    "The pattern of '{object}' has other triangles than its mesh. "
                    "Apply the modifiers that change its faces").format(object=p.obj.name))
            rest = np.zeros((len(flat), 3))
            rest[:, :flat.shape[1]] = flat
        gap, offset = object_contact_lengths(p.group, p.assigned)
        limit = p.group.strain_limit_percent / 100.0 if p.group.enable_strain_limit else 0.0
        given.append(core.Piece(
            p.obj.name, p.points, p.tri, rest, offset, gap, limit=limit or 0.05,
            accept=max(limit, EASE_IN_LIMIT) if limit and eases_in(p.group) else limit or np.inf,
            held=p.pinned if p.obj.name in chosen else np.ones(len(p.points), dtype=bool),
            pressed=_pressed(context, p), sound=listed and p.obj.name not in unsound,
            asked=p.obj.name in objects))
    base = np.concatenate([[0], np.cumsum([len(p.points) for p in cloth])])
    owner = np.repeat(np.arange(len(cloth)), np.diff(base))
    yield
    welded = start_check._welds(context, state, cloth, base)
    yield
    with member_index():
        ties = _ties(scene, state, {p.uuid: k for k, p in enumerate(cloth)}, base,
                     np.concatenate([g.rest for g in given]), owner, welded)
    yield
    tri = np.concatenate([p.tri + b for p, b in zip(cloth, base)])
    split = _split_as_drawn(cloth, base, tri)
    order = [layers.index(p.obj.name) if p.obj.name in layers else None for p in cloth]
    margin = np.array([g.offset for g in given])[owner[tri[:, 0]]]

    def arranged():
        nearest, solid_points, solid_tri = _figure(solid)
        return (yield from core.arrange_steps(
            given, ties, nearest, core.Settings(clearance=float(np.float32(clearance))), order,
            lambda p: core.find_crossings(p, split(p), solid_points, solid_tri, welded=welded), split,
            lambda p, drawn: start_check.pairs_within(p, drawn, margin, welded, 1.02)))

    def shown(share):
        if job is not None:
            job.progress = share

    # From the figure to the places it is arrays alone, and one round of it can
    # take a second, so it is worked out on a thread.
    places, rep = yield from stepped.steps_in_thread(arranged(), shown)
    if rep.crossing and rep.sound:
        return _kept(free)
    if rep.crossing:
        raise ValueError(_no_start(context.scene, [p.obj.name for p in cloth], owner, tri,
                                   np.concatenate([p.points for p in cloth]), np.concatenate(places), rep))
    # Nothing is written before here. The result is written whole and then
    # checked in slices; a run that fails or is stopped on the way takes it back.
    from ..core.pattern import keep_flat_cut

    before, moved, kept = [], {}, {}
    for p, new in zip(cloth, places):
        if p.obj.name not in chosen:
            continue
        way = np.linalg.norm(new - p.points, axis=1)
        # What lies flat is the cut; once it has moved only the pattern knows it.
        cut = keep_flat_cut(p.obj, p.assigned) if way.any() else None
        if cut is not None and cut.back is not None:
            kept[p.obj.name] = cut.back
        co = _local(p.obj.data)
        before.append((p.obj.data, co))
        there = co.copy()
        gone = (way > 0.0) & ~p.pinned
        there[gone] = (new[gone] - p.shift) @ np.linalg.inv(p.linear).T
        _put_points(p.obj.data, there)
        moved[p.obj.name] = float(way.max(initial=0.0))
    context.view_layer.update()
    try:
        report = yield from start_check.check_start_pose_steps(context)
        bad = [row for kind in ("crossing", "too_close") for row in report[kind]
               if row["a"] in chosen or row["b"] in chosen]
        if rep.sound and (bad or any(row["object"] in chosen for row in report["over_strain"] + report["off_pattern"])):
            raise _Worse
        if bad:
            text = iface_(
                "No clean start found, so nothing was moved. Still crossing: {places}. "
                "Lay those pieces farther apart"
            ) if bad[0] in report["crossing"] else iface_(
                "No clean start found, so nothing was moved. Still too close: {places}. "
                "Lay those pieces farther apart")
            where = {p.obj.name: (p.tri if p.rod is None else p.rod, p.points) for p in everything}
            where.update({p.obj.name: (p.tri, new) for p, new in zip(cloth, places)})
            rows = []
            for row in bad[:_MAX_NAMED]:
                corners, points = where[row["a"]]
                heights = points[corners[[pair[0] for pair in row["triangles"]]], 1]
                rows.append(iface_("{a} / {b} ({count} at height {height})").format(
                    a=row["a"], b=row["b"], count=row["count"], height=_height(scene, np.median(heights))))
            raise ValueError(text.format(places=join(", ", rows)))
    except BaseException as exc:
        # An undo, a redo or a file load has replaced what was written.
        if job is not None and job.stale:
            raise
        for back in kept.values():
            back()
        for mesh, co in before:
            _put_points(mesh, co)
        context.view_layer.update()
        if not isinstance(exc, _Worse):
            raise
        # The marks in the view are those of the start again.
        yield from start_check.check_start_pose_steps(context)
        return _kept(free)
    from .seam_ops import places_moved

    places_moved(context.scene, [p.obj for p in cloth if p.obj.name in moved])
    if job is not None:
        job.wrote = True
    # Where the mesh itself is the cut, or no Strain Limit holds it, the start check
    # has nothing to say of its size.
    longest = {} if rep.longest is None else {
        p.obj.name: 100.0 * (float(x) - 1.0) for p, x in zip(cloth, rep.longest) if p.obj.name in chosen}
    large = {} if rep.large is None else {
        p.obj.name: int(n) for p, n in zip(cloth, rep.large)
        if n and p.obj.name in chosen
        and (p.assigned.rest_shape_source != "UV_PATTERN" or not p.group.enable_strain_limit)}
    over = {row["object"]: row for row in report["over_strain"] if row["object"] in chosen}
    crumpled = [row for row in report["off_pattern"] if row["object"] in chosen]
    where = {p.obj.name: new for p, new in zip(cloth, places)}
    crumpled_height = {row["object"]: float(where[row["object"]][row["vertices"], 1].mean()) for row in crumpled}
    size = {name: longest[name] for name in large}
    size.update({name: row["worst_percent"] for name, row in over.items()})
    # What an artist sees is the patch, not its longest triangle.
    spots = {p.obj.name: (100.0 * (x - 1.0), float(np.concatenate(places)[v, 1]))
             for p, (x, v) in zip(cloth, rep.spots or [])}
    worst = max(size, key=lambda name: (spots[name][0], size[name]), default="")
    percent, height = spots.get(worst, (0.0, 0.0))
    # What Ease In draws in is no fault, but it is to be known.
    eased = {p.obj.name: round(spots[p.obj.name][0], 1) for p in cloth
             if p.obj.name in chosen and eases_in(p.group) and spots.get(p.obj.name, (0.0,))[0] >= _STARTS_LONG}
    many = {**large, **{name: row["count"] for name, row in over.items()}}
    total = {p.obj.name: len(p.tri) for p in cloth}
    return {"moved": moved, "rounds": rep.rounds, "too_small": sum(large.values()),
            "stretched": sum(row["count"] for row in over.values()), "patterns": list(kept),
            "longest_percent": round(max(longest.values(), default=0.0), 1),
            "worst": worst, "worst_percent": round(size.get(worst, 0.0), 1),
            "too_small_percent": round(percent, 1), "worst_height": round(height, 3),
            "small_spot": percent < _SMALL_SPOT or many.get(worst, 0) < _FEW * total.get(worst, 0),
            "crumpled": {row["object"]: row["count"] for row in crumpled}, "crumpled_height": crumpled_height, "kept": False,
            "starts_long": eased,
            "ease_in_helps": bool(over) and size[worst] < 100.0 * EASE_IN_LIMIT
            and not any(eases_in(p.group) for p in cloth if p.obj.name in over)}


class _Worse(Exception):
    """A clean start came out worse than it was."""


def _kept(pieces):
    """What the call returns when it leaves a clean start as it was."""
    return {"moved": {p.obj.name: 0.0 for p in pieces}, "rounds": 0, "too_small": 0, "stretched": 0,
            "patterns": [], "longest_percent": 0.0, "worst": "", "worst_percent": 0.0,
            "too_small_percent": 0.0, "worst_height": 0.0, "small_spot": True, "crumpled": {}, "crumpled_height": {},
            "ease_in_helps": False, "kept": True, "starts_long": {}}


def _height(scene, meters) -> str:
    return bpy.utils.units.to_string(scene.unit_settings.system, "LENGTH", float(meters), precision=3)


def _no_start(scene, names, owner, tri, start, points, rep) -> str:
    """Why no clean start was found: what still crosses, the worst first, and where."""
    def by_pieces(pairs, at):
        found: dict = {}
        for a, b in pairs.tolist():
            key = tuple(sorted((names[owner[tri[a, 0]]], names[owner[tri[b, 0]]])))
            found.setdefault(key, []).append(float(at[tri[a], 1].mean()))
        return sorted(found.items(), key=lambda kv: -len(kv[1]))

    still = by_pieces(rep.pairs, points)
    itself = {a for (a, b), _ in still if a == b}
    for (a, b), heights in by_pieces(rep.tangled, start):
        if a == b and a in itself:
            return iface_(
                "'{name}' crosses itself before it is arranged, at height {height}. Untangle it there first"
            ).format(name=a, height=_height(scene, np.median(heights)))
    rows = [iface_("{a} / {b} ({count} at height {height})").format(
        a=a, b=b, count=len(heights), height=_height(scene, np.median(heights))) for (a, b), heights in still]
    rows.extend(iface_("{name} in the figure").format(name=name)
                for name in sorted({names[owner[i]] for i in rep.inside.tolist()}))
    text = iface_("No clean start found, so nothing was moved. Still crossing: {places}. "
                  "Lay out each of them flatter") \
        if still and len(itself) == len(still) and not len(rep.inside) else iface_(
            "No clean start found, so nothing was moved. Still crossing: {places}. "
            "Lay those pieces farther apart")
    return text.format(places=join(", ", rows[:_MAX_NAMED]))


def summary(done, scene) -> str:
    """One line for the status bar."""
    if done["kept"]:
        return iface_("The clean start was kept: arranged, it would have been worse")
    if not done["rounds"]:
        return iface_("The start is clean already, so nothing was moved")
    if done["crumpled"]:
        name = max(done["crumpled"], key=done["crumpled"].get)
        return iface_(
            "Arranged {count} pieces, but '{name}' is out of shape at height {height}. Check shows it"
        ).format(count=len(done["moved"]), name=name, height=_height(scene, done["crumpled_height"][name]))
    if done["worst"]:
        height = _height(scene, done["worst_height"])
        if done["small_spot"]:
            return iface_(
                "Arranged {count} pieces, but a small spot of '{name}' is stretched {percent:.0f}% over its cut "
                "at height {height}. Check shows it"
            ).format(count=len(done["moved"]), name=done["worst"], percent=done["worst_percent"], height=height)
        text = iface_(
            "'{name}' is {percent:.0f}% too small at height {height}. Cut it wider there, or use Ease In"
        ) if done["ease_in_helps"] else iface_(
            "'{name}' is {percent:.0f}% too small at height {height}. Cut it wider there, or scale the pieces up")
        return text.format(name=done["worst"], percent=done["too_small_percent"], height=height)
    if done["starts_long"]:
        name = max(done["starts_long"], key=done["starts_long"].get)
        return iface_(
            "Arranged {count} pieces. '{name}' starts up to {percent:.0f}% long, and Ease In draws it in"
        ).format(count=len(done["moved"]), name=name, percent=done["starts_long"][name])
    return iface_("Arranged {count} pieces").format(count=len(done["moved"]))


# [node] action.arrange_on
# [feature] op:object.tailor_arrange
@refuse_when_unavailable
class OBJECT_OT_TailorArrange(SteppedOperator, Operator):
    """Bring the sewn pieces from rough places round the figure to a clean start"""

    bl_idname = "object.tailor_arrange"
    bl_label = "Arrange"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_TailorArrange.clearance
    clearance: FloatProperty(  # pyright: ignore
        name="Clearance", default=DEFAULT_CLEARANCE, min=0.0, soft_max=0.02, max=MAX_CLEARANCE,
        subtype="DISTANCE", precision=4,
        description="How far the cloth starts off the figure",
    )
    # [feature] prop:OBJECT_OT_TailorArrange.objects
    objects: StringProperty(  # pyright: ignore
        name="Pieces", default="",
        description="Names of the Shell pieces to move, separated by commas; empty moves every one",
    )
    # [feature] prop:OBJECT_OT_TailorArrange.collider
    collider: StringProperty(  # pyright: ignore
        name="Figure", default="",
        description="Names of the Static objects to go round, separated by commas; empty takes every one",
    )
    # [feature] prop:OBJECT_OT_TailorArrange.layers
    layers: StringProperty(  # pyright: ignore
        name="Layers", default="",
        description="Names of pieces that lie on each other, the inner one first, separated by commas",
    )

    @classmethod
    def poll(cls, context):
        from .cleaning_ops import poll_mesh_edit

        if not poll_mesh_edit(cls):
            return False
        if mode(context) != "OBJECT":
            cls.poll_message_set(iface_("Switch to Object Mode first"))
            return False
        return True

    def steps(self, context, job):
        last.clear()
        try:
            done = yield from arrange_scene_steps(
                context, job, self.objects, self.collider, self.clearance, self.layers)
        except ValueError as exc:
            last["refused"] = exc.args[0]
            told(self).report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        last["done"] = done
        told(self).report({"WARNING"} if done["worst"] or done["crumpled"] else {"INFO"}, summary(done, context.scene))
        return {"FINISHED"}


def _can_reach(points, move, corners) -> np.ndarray:
    """Which of *points* can meet the triangles *corners* on their way by the
    vector *move*: those whose way enters the box round them."""
    low, high = corners.reshape(-1, 3).min(axis=0), corners.reshape(-1, 3).max(axis=0)
    slack = 1e-5 + 1e-5 * float(max(np.abs(low).max(), np.abs(high).max(), np.abs(points).max(initial=0.0)))
    first, last = np.minimum(points, points + move), np.maximum(points, points + move)
    return ((last >= low - slack) & (first <= high + slack)).all(axis=1)


def figure_in_the_way(context, piece, move) -> bool:
    """Whether a Static object lies in the way of *piece* moved by *move*, a
    vector in Blender's world."""
    from mathutils import Vector  # pyright: ignore
    from mathutils.bvhtree import BVHTree  # pyright: ignore

    from ..core import start_check
    from ..core.transform import _swap_axes
    from ..core.utils import vertex_group_reads
    from ..models.groups import get_addon_data

    far = float(np.linalg.norm(move))
    if far == 0.0:
        return False
    with vertex_group_reads():
        everything = start_check._pieces(context, get_addon_data(context.scene).state, [])
    way = Vector(_swap_axes(move / far))
    move_there = np.array(way) * far
    points = [np.asarray(p.points) for p in everything if p.obj == piece]
    for solid in everything:
        if solid.group.object_type != "STATIC" or not len(solid.tri):
            continue
        rows = [row for rows in points for row in rows[_can_reach(rows, move_there, solid.points[solid.tri])].tolist()]
        if not rows:
            continue
        tree = BVHTree.FromPolygons(solid.points.tolist(), solid.tri.tolist())
        if any(tree.ray_cast(p, way, far)[0] is not None for p in rows):
            return True
    return False


def arrange_on(context, objects=(), collider=(), clearance=DEFAULT_CLEARANCE, layers=()) -> dict:
    """:func:`arrange_scene_steps`, run to its end."""
    return stepped.drain(arrange_scene_steps(context, None, objects, collider, clearance, layers))


classes = (OBJECT_OT_TailorArrange,)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    from ..ui.dynamics.utils import unregister_classes

    # Ends a running modal first: Blender frees one of an unregistered class
    # without calling its cancel().
    unregister_classes(classes)
