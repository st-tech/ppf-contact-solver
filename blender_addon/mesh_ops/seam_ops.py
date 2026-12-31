# File: seam_ops.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Tailoring: sew a run of edges of one piece onto a run of edges of another.
# Seams join SHELL pieces to SHELL pieces only.
#
# A seam is stored in ``pair.seams_json`` as a JSON list of
#   {"name": str, "a": [vertex, ...], "b": [vertex, ...], "reverse": bool,
#    "notches": [[i, j], ...], "stride": int, "ease": str, "ease_power": float,
#    "fold_angle": float}
# ``a`` holds mesh vertex indices of the pair's stitch SOURCE object (the pair's
# object A), ``b`` of its TARGET (object B), each in chain order. ``b`` is kept
# in the order it was picked and ``reverse`` flips it when the stitch is built.
# A notch ``[i, j]`` ties ``a[i]`` to ``b[j]`` (positions of the stored lists).
# ``a_count`` and ``b_count`` are the vertex counts of the two meshes the runs
# were picked on: after a vertex is added or removed the numbers in ``a`` and
# ``b`` name other points, so such a seam is refused rather than rebuilt.
# ``fold_angle`` is the angle the closed seam rests at when the pair is welded or
# the seam is ``welded`` or ``joins``, in degrees, positive toward the front of A (``core/seam_fold.py``). A seam
# saved without one rests flat. A ``welded`` seam joins its two edges vertex to
# vertex in the solve, where any other is held by stitches that can slide.
# ``allowance``, only where it has one: {"kind": of ``core/seam_layers.SEAMS``,
# "width": meters, "on": "a" or "b", the side it lies on when it lies on one}.
# The maths is ``core/seam.py``; this module reads and writes the meshes and
# the pair.
import json

import numpy as np

import bpy  # pyright: ignore

from bpy.types import Operator  # pyright: ignore
from bpy.props import BoolProperty, FloatProperty, IntProperty, StringProperty  # pyright: ignore

from ..core.compat import seam_runs
from ..core import seam as seam_math
from ..core import seam_fold
from ..core import seam_layers
from ..core import seam_pick
from ..core import edit_sync
from ..core import fold_lines
from ..core import selection
from ..core.selection import selected_objects
from ..core import stitch_cache
from ..core import stitch_lines
from ..core.availability import linked_scene_reason, refuse_when_unavailable
from ..core.numpy_mesh_utils import edge_vertex_indices, loop_edge_indices, loop_vertex_indices
from ..core.pattern import read_pattern
from ..core.op_reports import told
from ..core import stepped
from ..core.stepped import drain
from ..core.stepped_op import SteppedOperator
from ..core.uuid_registry import (
    get_object_by_uuid,
    get_or_create_object_uuid,
)
from ..i18n.text import iface_, tip_
from ..models.collection_utils import find_merge_pair_index
from ..models.enum_props import EnumProperty
from ..models.groups import get_addon_data, invalidate_overlays, member_index, member_row, member_rows
from . import snap_ops


# --------------------------------------------------------------------------
# Storage
# --------------------------------------------------------------------------


def read_seams(pair) -> list:
    """The seams stored on *pair*, as a list of dicts (empty when none)."""
    text = pair.seams_json
    if not text:
        return []
    seams = json.loads(text)
    if not isinstance(seams, list):
        raise ValueError(iface_("The stored seams are not a list; rebuild the seam"))
    out = []
    for item in seams:
        counts = {
            key: int(item[key]) for key in ("a_count", "b_count") if key in item
        }
        out.append({
            **counts,
            "name": str(item.get("name", "")),
            "a": [int(v) for v in item.get("a", [])],
            "b": [int(v) for v in item.get("b", [])],
            "reverse": bool(item.get("reverse", False)),
            "notches": [[int(i), int(j)] for i, j in item.get("notches", [])],
            "stride": max(1, int(item.get("stride", 1))),
            "ease": str(item.get("ease", "uniform")),
            "ease_power": float(item.get("ease_power", 2.0)),
            "fold_angle": float(item.get("fold_angle", 0.0)),
            # A pleated seam: the fraction of B each vertex of A goes to.
            **({"at": [float(v) for v in item["at"]]} if "at" in item else {}),
            **({"allowance": dict(item["allowance"])} if "allowance" in item else {}),
            **({"welded": True} if item.get("welded") else {}),
            # Sewn, and joined vertex to vertex once it has closed.
            **({"joins": True} if item.get("joins") else {}),
        })
    return out


def write_seams(pair, seams) -> None:
    """Store *seams* on *pair*. Does not rebuild the stitch."""
    pair.seams_json = json.dumps(list(seams), separators=(",", ":")) if seams else ""
    if pair.seams_index >= len(seams):
        pair.seams_index = max(0, len(seams) - 1)


def write_refusal(scene) -> str:
    """Why the seams of *scene* cannot be changed now, or "". The buttons, the
    MCP tools and Tailor mode all end in the functions that call this, so none
    of them writes during a job or into a scene that would drop the write."""
    return linked_scene_reason(scene) or snap_ops.snap_refusal()


def _require_writable(scene) -> None:
    reason = write_refusal(scene)
    if reason:
        raise ValueError(reason)


def seam_chain_edges(chain, closed=False) -> list:
    """The edges ``(i, j)`` of the run *chain*, one per consecutive pair, plus
    the closing edge of a *closed* run."""
    chain = [int(v) for v in chain]
    edges = list(zip(chain[:-1], chain[1:]))
    if closed and len(chain) > 2 and chain[0] != chain[-1]:
        edges.append((chain[-1], chain[0]))
    return edges


def seam_chain(vertices, closed=False) -> list:
    """A run of vertices as a seam chain: a closed run repeats its first
    vertex so that its closing edge is part of the chain."""
    vertices = [int(v) for v in vertices]
    if closed and vertices and vertices[0] != vertices[-1]:
        vertices.append(vertices[0])
    return vertices


def selected_edges(obj) -> list:
    """The selected edges of mesh *obj* as vertex pairs.

    Reads the edit-mesh in edit mode (the selection the artist sees) and the
    stored mesh otherwise."""
    import bmesh  # pyright: ignore

    if obj.type != "MESH":
        return []
    if obj.mode == "EDIT":
        bm = bmesh.from_edit_mesh(obj.data)
        owned = False
    else:
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        owned = True
    try:
        return [
            (e.verts[0].index, e.verts[1].index) for e in bm.edges if e.select
        ]
    finally:
        if owned:
            bm.free()


def chains_from_selection(obj) -> list:
    """The runs of :func:`selected_edges` as ``[(vertices, closed), ...]``."""
    return seam_math.chains_from_edges(selected_edges(obj))


# --------------------------------------------------------------------------
# Pair and points
# --------------------------------------------------------------------------


def _state(scene):
    return get_addon_data(scene).state


def pair_roles(scene, pair):
    """``(source_obj, target_obj)`` of *pair*: side A and side B of its seams.
    ``(None, None)`` when an object is gone or the pair is not shell-shell."""
    obj_a = get_object_by_uuid(pair.object_a_uuid)
    obj_b = get_object_by_uuid(pair.object_b_uuid)
    if obj_a is None or obj_b is None:
        return None, None
    if not (_is_shell(scene, obj_a) and _is_shell(scene, obj_b)):
        return None, None
    source, target, _ = snap_ops._resolve_stitch_source_target(scene, obj_a, obj_b)
    return source, target


def _is_shell(scene, obj) -> bool:
    return snap_ops._get_group_type_by_obj(scene, obj) == "SHELL"


def shells_among(scene, objects) -> list:
    """The meshes of *objects* that are in a Shell group, in order, from one
    walk of the groups: :func:`_is_shell` walks them for each object."""
    from ..core.uuid_registry import get_object_uuid

    kind: dict = {}
    for group in snap_ops.iterate_active_object_groups(scene):
        group_type = group.object_type
        for assigned in group.assigned_objects:
            kind.setdefault(assigned.uuid, group_type)
    return [obj for obj in objects if obj.type == "MESH"
            and (uid := get_object_uuid(obj)) and kind.get(uid) == "SHELL"]


def _sync_edit(obj):
    edit_sync.sync(obj)


def _world_array(scene, obj) -> np.ndarray:
    _sync_edit(obj)
    return snap_ops._shipped_world_array(scene, obj, synced=True)


def _assigned_of(scene, obj):
    """The entry of *obj* in the active Shell group holding it, or None."""
    from ..core.uuid_registry import get_object_uuid

    group, row = member_row(scene, get_object_uuid(obj))
    return row if group is not None and group.object_type == "SHELL" else None


def pattern_settings(scene, obj):
    """``(UV map, scale)`` when *obj* is cut from a flat pattern, or None."""
    assigned = _assigned_of(scene, obj)
    if assigned is None or assigned.rest_shape_source != "UV_PATTERN":
        return None
    return assigned.pattern_uv_map, float(assigned.pattern_scale)


def _cut_array(scene, obj, world) -> np.ndarray:
    """The points a seam of *obj* is measured on: its flat pattern when it is
    cut from one, whose edges are as long as the cloth's, and otherwise the
    placed piece *world*, which is then the shape it rests in. Raises
    ValueError when the pattern cannot be read."""
    settings = pattern_settings(scene, obj)
    if settings is None:
        return world
    return read_pattern(obj, *settings)[0]


def _piece_arrays(scene, obj):
    """``(world, cut)``: the placed piece and the cloth it is measured on."""
    world = _world_array(scene, obj)
    return world, _cut_array(scene, obj, world)


def _arrays_of(scene, obj, memo):
    """:func:`_piece_arrays`, read once per piece into the dict *memo*, a
    refusal too. *memo* None reads them now."""
    if memo is None:
        return _piece_arrays(scene, obj)
    found = memo.get(obj)
    if found is None:
        try:
            found = _piece_arrays(scene, obj)
        except ValueError as exc:
            found = exc
        memo[obj] = found
    if isinstance(found, ValueError):
        raise found
    return found


def _check_range(chain, count, obj):
    if any(v < 0 or v >= count for v in chain):
        raise ValueError(iface_(
            "The seam names a vertex that '{name}' does not have; select the "
            "edges again"
        ).format(name=obj.name))


_NAMED_GAPS = 5  # as many as a message stays readable with


def _refuse_unjoined(chain, obj) -> None:
    """Refuse a run that steps between vertices no edge joins. Such a seam ties
    points along a path that is not on the cloth."""
    with edit_sync.edited_mesh(obj) as mesh:
        ends, count = edge_vertex_indices(mesh), len(mesh.vertices)
    steps = np.array([chain[:-1], chain[1:]], dtype=np.int64).T
    on = np.zeros(count, dtype=bool)
    on[steps] = True
    near = ends[on[ends[:, 0]] & on[ends[:, 1]]]        # few of a mesh
    joined = np.isin(fold_lines.edge_keys(steps, count), fold_lines.edge_keys(near, count))
    gaps = [(a, b) for a, b in steps[~joined].tolist() if a != b]
    if not gaps:
        return
    named = ", ".join(f"{a} and {b}" for a, b in gaps[:_NAMED_GAPS])
    if len(gaps) > _NAMED_GAPS:
        named += f" (+{len(gaps) - _NAMED_GAPS})"
    raise ValueError(iface_(
        "A seam runs along edges, and '{name}' has no edge between vertices {pairs}. "
        "List every vertex of the run in order"
    ).format(name=obj.name, pairs=named))


def _built(seam, pts_a, pts_b):
    """``(chain_a, chain_b, points_a, points_b, notches)`` of *seam* as the
    maths wants it: side B already running with side A."""
    chain_a = list(seam["a"])
    chain_b = list(seam["b"])
    notches = [(int(i), int(j)) for i, j in seam["notches"]]
    if seam["reverse"]:
        chain_b.reverse()
        last = len(chain_b) - 1
        notches = [(i, last - j) for i, j in notches]
    notches.sort()
    return chain_a, chain_b, pts_a[chain_a], pts_b[chain_b], notches


def _mesh_issue(seam, source, target):
    """Why the runs of *seam* no longer name the points they were picked on,
    or None."""
    for side, obj in (("a", source), ("b", target)):
        if obj.type != "MESH":
            continue
        chain = seam[side]
        count = len(obj.data.vertices)
        if chain and max(chain) >= count:
            return iface_(
                "seam '{seam}' names vertices '{object}' no longer has; "
                "sew it again"
            ).format(seam=seam["name"], object=obj.name)
        held = seam.get(side + "_count")
        if held is not None and held != count:
            return iface_(
                "seam '{seam}' was sewn when '{object}' had {expected} "
                "vertices, and it has {now} now; remove it and sew it again"
            ).format(seam=seam["name"], object=obj.name, expected=held, now=count)
    return None


def _validate_seam(seam, source, target):
    if len(seam["a"]) < 2 or len(seam["b"]) < 2:
        raise ValueError(iface_("A seam needs at least one edge on each piece"))
    _check_range(seam["a"], len(source.data.vertices), source)
    _check_range(seam["b"], len(target.data.vertices), target)
    issue = _mesh_issue(seam, source, target)
    if issue:
        raise ValueError(issue)


def seam_problem(scene, pair):
    """Why a seam of *pair* no longer fits its meshes, or None."""
    seams = read_seams(pair)
    if not seams:
        return None
    source, target = pair_roles(scene, pair)
    if source is None:
        return None
    for seam in seams:
        issue = _mesh_issue(seam, source, target)
        if issue:
            return issue
    return None


def _corners(obj):
    """``(loop_points, following, face)`` of the face corners of mesh *obj*."""
    with edit_sync.edited_mesh(obj) as mesh:
        points = loop_vertex_indices(mesh)
    mesh = obj.data
    start = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_start", start)
    total = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_total", total)
    points = points.astype(np.int64)
    return (points, *seam_fold.next_corner(points, start, total))


def _cut_side(obj, chain, name):
    """``(faces, ways)`` beside the run *chain* of *obj* (``seam_fold.beside``).
    Raises ValueError when it is not all on the cut edge: only cloth that ends
    at a seam can turn about it."""
    faces, ways = seam_fold.beside(chain, *_corners(obj), len(obj.data.vertices))
    if not ways.all():
        raise ValueError(iface_(
            "seam '{seam}' cannot fold: its run lies on the face of '{object}', "
            "not on its cut edge").format(seam=name, object=obj.name))
    return faces, ways


def _fold_sides(seam, source, target):
    """``(side A, side B)`` of *seam* as :func:`_cut_side` gives them, B in the
    order that runs with A. Raises ValueError when the seam cannot fold."""
    b = seam["b"][::-1] if seam["reverse"] else seam["b"]
    side_a = _cut_side(source, seam["a"], seam["name"])
    side_b = _cut_side(target, b, seam["name"])
    if not seam_fold.one_way(side_a[1]):
        raise ValueError(iface_(
            "seam '{seam}' cannot fold: the faces of '{object}' along it point to "
            "both sides. Recalculate its normals"
        ).format(seam=seam["name"], object=source.name))
    return side_a, side_b


def _weld_folds(seam, source, target) -> None:
    """Raise ValueError unless the welded *seam* can rest at an angle: its
    welded edges then have one front, which says to which side they fold."""
    (_, ways_a), (_, ways_b) = _fold_sides(seam, source, target)
    if not seam_fold.fronts_agree(ways_a, ways_b):
        raise ValueError(iface_(
            "seam '{seam}' cannot fold welded: the fronts of its two sides point to "
            "opposite sides. Flip the normals of one, or leave it stitched"
        ).format(seam=seam["name"]))


def one_cloth(seam) -> bool:
    """Whether the edges of *seam* become one in the solve, from the start or
    once closed. It then folds by itself, without the pair's Weld."""
    return bool(seam.get("welded") or seam.get("joins"))


def _checked_fold(seam, source, target, angle, toward) -> float:
    """*angle* as the seam stores it, toward the front of A. *toward* is the
    piece whose front it was given for, or None for the front of both. Raises
    ValueError when the seam cannot fold, or when the two fronts look to
    opposite sides and *toward* does not say which one is meant."""
    angle = float(angle)
    if not abs(angle) <= seam_fold.LIMIT:
        raise ValueError(iface_("A fold is from -180 to 180 degrees"))
    if angle == 0.0:
        return 0.0
    (_, ways_a), (_, ways_b) = _fold_sides(seam, source, target)
    if toward is not None and toward not in (source, target):
        raise ValueError(iface_("'{name}' is not a piece of this seam").format(name=toward.name))
    if toward == source or seam_fold.fronts_agree(ways_a, ways_b):
        return angle
    if toward is None:
        raise ValueError(iface_(
            "The fronts of '{a}' and '{b}' point to opposite sides across this "
            "seam; say toward which piece's front it folds"
        ).format(a=source.name, b=target.name))
    return -angle


def fold_problem(scene, pair):
    """Why a folded seam of *pair* cannot fold, or None."""
    seams = [seam for seam in read_seams(pair) if seam["fold_angle"]]
    if not seams:
        return None
    source, target = pair_roles(scene, pair)
    if source is None:
        return None
    for seam in seams:
        if _mesh_issue(seam, source, target):
            continue        # seam_problem names it
        try:
            _fold_sides(seam, source, target)
        except ValueError as exc:
            return str(exc)
    return None


def _centers(points, obj, faces):
    """The middle of each of *faces* of mesh *obj*, with its vertices at *points*."""
    polygons = obj.data.polygons
    return np.array([points[list(polygons[int(f)].vertices)].mean(axis=0) for f in faces])


def pose_fold(scene, pair, index) -> tuple:
    """``(mean, low, high)``, the fold of seam *index* of *pair* in the start
    pose, in degrees toward the front of A. Raises ValueError when it cannot be
    read."""
    seams = read_seams(pair)
    if not 0 <= index < len(seams):
        raise ValueError(iface_("No such seam"))
    source, target = pair_roles(scene, pair)
    if source is None:
        raise ValueError(iface_("This pair cannot be sewn"))
    seam = seams[index]
    _validate_seam(seam, source, target)
    (faces_a, ways_a), (faces_b, _) = _fold_sides(seam, source, target)
    side_a, side_b = _piece_arrays(scene, source), _piece_arrays(scene, target)
    chain_a, chain_b, _, _, notches = _built(seam, side_a[0], side_b[0])
    ties, segment, t = seam_math.match(
        side_a[1][chain_a], side_b[1][chain_b], notches=notches,
        ease=seam["ease"], power=seam["ease_power"], at=seam.get("at"))
    centers_a = _centers(side_a[0], source, faces_a)
    centers_b = _centers(side_b[0], target, faces_b)
    angles, sizes = seam_fold.pose_angles(
        side_a[0], chain_a, centers_a, ways_a, side_b[0], chain_b, centers_b, segment + t)
    found = seam_fold.mean_angle(angles, sizes)
    if found is None:
        raise ValueError(iface_("Seam '{name}' has no angle to read in the start pose").format(
            name=seam["name"]))
    return seam_fold.past_half_turn(found, seam_fold.in_front(
        side_a[0], chain_a, centers_a, ways_a, centers_b, segment + t, sizes))


def fold_from_pose(scene, pair, index) -> tuple:
    """Set the fold of a seam to the one it has in the start pose. Returns
    ``(fold, low, high)`` in degrees, the last two the least and the greatest
    angle along the seam."""
    mean, low, high = pose_fold(scene, pair, index)
    fold = round(mean, 1)
    _store_fold(scene, pair, index, fold)
    return fold, low, high


def fold_varies(fold, low, high) -> bool:
    """Whether the angles read along a seam are too far apart for one value."""
    return max(fold - low, high - fold) > seam_fold.VARIES


def flip_fold(scene, pair, index) -> float:
    """Fold seam *index* to its other side. Returns the new fold in degrees."""
    seams = read_seams(pair)
    if not 0 <= index < len(seams):
        raise ValueError(iface_("No such seam"))
    fold = 0.0 - seams[index]["fold_angle"]
    _store_fold(scene, pair, index, fold)
    return fold


def _store_fold(scene, pair, index, fold) -> None:
    """Store the fold of seam *index*, toward the front of A. The ties do not
    depend on it, so the stitch stays."""
    _require_writable(scene)
    seams = read_seams(pair)
    if fold and one_cloth(seams[index]):
        _weld_folds(seams[index], *pair_roles(scene, pair))
    seams[index]["fold_angle"] = float(fold)
    write_seams(pair, seams)
    invalidate_overlays()


def _allowance(seam, source, target, kind=None, width=None, on=None) -> None:
    """Set how the allowances of *seam* lie, or leave what is None as it is.
    *on* is the piece they lie on when they lie on one, or its side."""
    held = seam.get("allowance", {})
    kind = held.get("kind", "none") if kind is None else kind
    if kind != "none" and kind not in seam_layers.SEAMS:
        raise ValueError(iface_("The seam allowance must be one of: {kinds}").format(
            kinds=", ".join(["none", *seam_layers.SEAMS])))
    if kind == "none":
        if width is not None or on is not None:
            raise ValueError(iface_("This seam has no allowance; choose how it lies first"))
        seam.pop("allowance", None)
        return
    width = float(held.get("width", seam_layers.WIDTH) if width is None else width)
    if not 0.0 < width <= 1.0:
        raise ValueError(iface_("A seam allowance is up to 1 m wide"))
    if on is None:
        on = held.get("on", "a")
    elif on not in ("a", "b"):
        if on not in (source, target):
            raise ValueError(iface_("'{name}' is no piece of this seam").format(name=on.name))
        on = "a" if on == source else "b"
    seam["allowance"] = {"kind": kind, "width": width, "on": on}


def _show_allowance(scene) -> None:
    """Let the finished view show the layers along the seams as they are now."""
    from . import finished_ops

    finished_ops.update_look(scene)


def get_active_allowance(pair) -> dict:
    """``allowance`` of the selected seam of *pair*, empty without one."""
    seams = read_seams(pair)
    return seams[pair.seams_index].get("allowance", {}) if pair.seams_index < len(seams) else {}


def set_active_allowance(pair, **changes) -> None:
    """Change how the allowances of the selected seam of *pair* lie."""
    seams = read_seams(pair)
    if pair.seams_index < len(seams):
        _require_writable(pair.id_data)
        _allowance(seams[pair.seams_index], None, None, **changes)
        write_seams(pair, seams)
        _show_allowance(pair.id_data)


def seam_strips(scene) -> dict:
    """The strips of cloth that lie on others along the seams of *scene*, by the
    name of the piece: ``(edges, width, layers, held)`` as ``core/seam_layers``
    takes them."""
    strips = {}
    for pair in _state(scene).merge_pairs:
        for seam in read_seams(pair):
            if "allowance" not in seam:
                continue
            source, target = pair_roles(scene, pair)
            if source is None:
                break
            _validate_seam(seam, source, target)
            lies = seam["allowance"]
            layers, held = seam_layers.SEAMS[lies["kind"]]
            for side, piece in (("a", source), ("b", target)):
                count = layers[0 if side == lies["on"] else 1]
                if count > 1:
                    edges = np.stack([seam[side][:-1], seam[side][1:]], axis=1)
                    strips.setdefault(piece.name, []).append((edges, lies["width"], count, held))
    return strips


def get_active_fold(pair) -> float:
    """The fold of the selected seam of *pair* in degrees, 0 without one."""
    seams = read_seams(pair)
    return seams[pair.seams_index]["fold_angle"] if pair.seams_index < len(seams) else 0.0


def set_active_fold(pair, fold) -> None:
    """Set the fold of the selected seam of *pair* (the panel's **Fold**)."""
    if pair.seams_index < len(read_seams(pair)):
        _store_fold(pair.id_data, pair, pair.seams_index, fold)


def seam_fold_frame(seam, source, points):
    """``(point, away, front, radius)`` in the middle of *seam*, what
    ``seam_fold.mark`` draws its fold from, with *points* the vertices of side A
    in the world. None for a seam that cannot fold."""
    chain = seam["a"]
    if max(chain) >= len(points):
        return None
    faces, ways = seam_fold.beside(chain, *_corners(source), len(source.data.vertices))
    if not ways.all():
        return None
    k = len(faces) // 2
    step = chain[k:k + 2]
    _, away, front = seam_fold.frames(
        points, step, _centers(points, source, faces[k:k + 1]), ways[k:k + 1])
    length = seam_math.chain_length(points[chain])
    edge = length / len(faces)
    return points[step].mean(axis=0), away[0], front[0], max(edge, min(0.15 * length, 6.0 * edge))


def fold_mark(seam, source, points):
    """The line segments that show which way *seam* folds (``seam_fold.mark``),
    or None for a flat seam and one that cannot fold."""
    frame = seam_fold_frame(seam, source, points) if seam["fold_angle"] else None
    if frame is None:
        return None
    point, away, front, radius = frame
    return seam_fold.mark(point, away, front, seam["fold_angle"], radius)


def seam_issue(scene, pair, seam):
    """Why *seam* of *pair* cannot be built now (a piece is gone, not cloth,
    or its mesh changed), or None."""
    source, target = pair_roles(scene, pair)
    if source is None:
        return iface_("This pair cannot be sewn")
    return _mesh_issue(seam, source, target)


# The columns of a stitch row that name a vertex of side A, and of side B.
_SOURCE, _TARGET = slice(0, -3), slice(-3, None)


def _tied_places(world, ind, w, at) -> list:
    """Where the stitch rows ``ind, w`` hold the piece with its vertices at
    *world*; *at*: which of its columns are that piece's."""
    corners = np.array([row[at] for row in ind])
    weight = np.array([row[at] for row in w], dtype=np.float64)
    return (weight[:, :, None] * world[corners]).sum(axis=1).tolist()


def _seam_rows(seam, side_a, side_b):
    """The stitch rows of *seam*, each side given as ``(world, cut)``: matched
    along the cloth, with the tie points where the pieces are placed."""
    chain_a, chain_b, pa, pb, notches = _built(seam, side_a[0], side_b[0])
    source, segment, t = seam_math.match(
        side_a[1][chain_a], side_b[1][chain_b], notches=notches, stride=seam["stride"],
        ease=seam["ease"], power=seam["ease_power"], at=seam.get("at"),
    )
    ind, w = seam_math.stitch_rows(chain_a, chain_b, source, segment, t)
    src_points, tgt_points = (_tied_places(side[0], ind, w, at) for side, at in (
        (side_a, _SOURCE), (side_b, _TARGET)))
    over = (seam_math.layers(seam["at"], source, chain_b[0] == chain_b[-1]).tolist() if "at" in seam
            else [1] * len(ind))
    return ind, w, src_points, tgt_points, over


def _ties_itself(row_i, row_w) -> bool:
    """Whether a row of a seam within one mesh ties a vertex to itself, as at
    a dart's tip: the two sides already meet there."""
    return all(v == row_i[0] or w == 0.0 for v, w in zip(row_i[3:], row_w[3:]))


def _drop_stitch(pair):
    """Leave *pair* without a stitch, and the view without its lines."""
    from ..ui.dynamics.overlay import apply_object_overlays

    pair.cross_stitch_json = ""
    apply_object_overlays()


def _welded_rows(seam, side_a, side_b):
    """``_seam_rows`` of a welded *seam*: its two edges vertex by vertex.
    Raises ValueError when they are not divided alike."""
    if "at" in seam:
        raise ValueError(iface_("A pleated seam cannot be welded. Leave it stitched"))
    chain_a, chain_b, pa, pb, _notches = _built(seam, side_a[0], side_b[0])
    if len(chain_a) != len(chain_b):
        raise ValueError(iface_(
            "A welded seam needs both edges divided alike: one has {a} vertices and "
            "the other {b}. Give them the same number, or leave it stitched"
        ).format(a=len(chain_a), b=len(chain_b)))
    cut = [np.linalg.norm(np.diff(side[1][chain], axis=0), axis=1)
           for side, chain in ((side_a, chain_a), (side_b, chain_b))]
    if np.any(np.abs(cut[0] - cut[1]) > 0.1 * np.maximum(cut[0], cut[1])):
        raise ValueError(iface_(
            "A welded seam needs both edges divided alike, and their edge lengths "
            "differ. Space the vertices the same way, or leave it stitched"))
    return ([[a, a, a, b, b, b] for a, b in zip(map(int, chain_a), map(int, chain_b))],
            [[1.0, 0.0, 0.0, 1.0, 0.0, 0.0] for _ in chain_a],
            [point.tolist() for point in pa], [point.tolist() for point in pb], [1] * len(chain_a))


def rebuild_pair(scene, pair) -> None:
    """Rebuild ``pair.cross_stitch_json`` from all of its seams, from the
    pose the encoder ships. Raises ValueError, naming the seam, when one
    cannot be built."""
    seams = read_seams(pair)
    if not seams:
        _drop_stitch(pair)
        return
    source, target = pair_roles(scene, pair)
    if source is None or target is None:
        raise ValueError(iface_(
            "Seams join two cloth pieces; an object of this pair is missing "
            "or not in a Shell group"
        ))
    side_a = _piece_arrays(scene, source)
    side_b = _piece_arrays(scene, target)
    ind, w, src_points, tgt_points, over = [], [], [], [], []
    seen, welded, joined = set(), [], []
    for index, seam in enumerate(seams):
        try:
            _validate_seam(seam, source, target)
            if one_cloth(seam) and seam["fold_angle"]:
                _weld_folds(seam, source, target)
            rows = (_welded_rows if one_cloth(seam) else _seam_rows)(seam, side_a, side_b)
        except ValueError as exc:
            raise ValueError(iface_("Seam '{seam}': {why}").format(
                seam=seam["name"], why=exc)) from exc
        first = len(ind)
        for row_i, row_w, row_s, row_t, row_over in zip(*rows):
            if source == target and _ties_itself(row_i, row_w):
                continue
            key = (tuple(row_i), tuple(row_w))
            if key in seen:
                continue
            seen.add(key)
            if seam.get("welded"):
                welded.append(len(ind))
            ind.append(row_i)
            w.append(row_w)
            src_points.append(row_s)
            tgt_points.append(row_t)
            over.append(row_over)
        if seam.get("joins") and len(ind) > first:
            joined.append([index, list(range(first, len(ind)))])
    stitch = {
        "source_uuid": get_or_create_object_uuid(source),
        "target_uuid": get_or_create_object_uuid(target),
        "ind": ind,
        "w": w,
        "source_points": src_points,
        "target_points": tgt_points,
    }
    # Only a pleated seam stacks cloth over a tie; Post Snap Exactly reads it.
    if any(n > 1 for n in over):
        stitch["layers"] = over
    if welded:
        stitch["welded_rows"] = welded
    if joined:
        stitch["joined_rows"] = joined
    for uuid, key in ((pair.object_a_uuid, "a_vert_count"),
                      (pair.object_b_uuid, "b_vert_count")):
        obj = get_object_by_uuid(uuid)
        if obj is not None and obj.type == "MESH":
            stitch[key] = len(obj.data.vertices)
    _store_stitch(scene, pair, stitch)
    from ..ui.dynamics.overlay import apply_object_overlays

    apply_object_overlays()


def _store_stitch(scene, pair, stitch) -> None:
    text = drain(snap_ops._stitch_json_steps(stitch))
    facts = drain(stitch_cache.facts_steps(stitch))
    pair.cross_stitch_json = text
    stitch_cache.keep(stitch_cache.slot_of(scene, pair), text, facts)


def places_moved(scene, objects) -> None:
    """Write where the stitch points of every pair lie again, after *objects* were
    moved. What ties to what stays as it was."""
    from ..ui.dynamics.overlay import apply_object_overlays

    points = {get_or_create_object_uuid(obj): _world_array(scene, obj) for obj in objects}
    for pair in get_addon_data(scene).state.merge_pairs:
        if not pair.cross_stitch_json or not {pair.object_a_uuid, pair.object_b_uuid} & points.keys():
            continue
        stitch = json.loads(pair.cross_stitch_json)
        ind, w = stitch["ind"], stitch["w"]
        changed = False
        for side, key, at in (("source_uuid", "source_points", _SOURCE),
                              ("target_uuid", "target_points", _TARGET)):
            world = points.get(stitch.get(side))
            # A stitch from before a change of the mesh has to be built anew.
            if world is None or not stitch.get(key) or max(max(row[at]) for row in ind) >= len(world):
                continue
            stitch[key] = _tied_places(world, ind, w, at)
            changed = True
        if changed:
            _store_stitch(scene, pair, stitch)
    apply_object_overlays()


def _rebuild_or_restore(scene, pair, old_seams, old_stitch):
    try:
        rebuild_pair(scene, pair)
    except ValueError:
        pair.seams_json = old_seams
        pair.cross_stitch_json = old_stitch
        raise


def _default_name(seams) -> str:
    used = {s["name"] for s in seams}
    n = len(seams) + 1
    while f"Seam {n}" in used:
        n += 1
    return f"Seam {n}"


def _turn_pair(pair) -> None:
    """Exchange the two objects of a pair that holds no seam."""
    pair.object_a, pair.object_b = pair.object_b, pair.object_a
    pair.object_a_uuid, pair.object_b_uuid = pair.object_b_uuid, pair.object_a_uuid


def _drop_new_pair(state, index, old_active):
    """Take back the pair a failed sew just made."""
    state.merge_pairs.remove(index)
    state.merge_pairs_index = old_active


def _edges_of(chain) -> set:
    return {frozenset(edge) for edge in zip(chain, chain[1:])}


def _same_run(x, y) -> bool:
    return list(x) == list(y) or list(x) == list(y)[::-1]


def _refuse_pleated_extras(notches, reverse, ease, auto_notches):
    """A pleated seam takes its ties from where the pieces are placed, so
    nothing that spaces them along the seam applies."""
    if notches or auto_notches:
        raise ValueError(iface_("A pleated seam takes no notches: each vertex ties where it lies"))
    if reverse:
        raise ValueError(iface_("A pleated seam has no direction to reverse: each vertex ties where it lies"))
    if ease != "uniform":
        raise ValueError(iface_("A pleated seam takes no ease: each vertex ties where it lies"))


def _at_the_start(scene, *pieces) -> None:
    """Refuse to read where animated *pieces* lie on any frame but the
    starting one, whose pose is the one the solver starts from."""
    from ..core.encoder import resolve_start_frame
    from ..core.utils import has_animated_mesh_data

    start = resolve_start_frame(get_addon_data(scene).state)
    if scene.frame_current == start and scene.frame_subframe == 0.0:
        return
    for obj in pieces:
        held, moves = obj, has_animated_mesh_data(obj)
        while held is not None:
            moves = moves or held.animation_data is not None or bool(held.constraints)
            held = held.parent
        if moves:
            raise ValueError(iface_(
                "Go to frame {frame}: a pleated seam is tied where the pieces lie at the start"
            ).format(frame=start))


def _places(scene, source, target, chain_a, chain_b):
    """``(at, reverse)``: where on B each vertex of a pleated *chain_a* goes,
    and whether A runs against *chain_b*. *at* is measured along B turned
    to run with A, as every seam's B is read."""
    _at_the_start(scene, source, target)
    pa = _world_array(scene, source)
    pb = _world_array(scene, target)
    cut = _cut_array(scene, target, pb)
    at, reverse = seam_pick.pleated_places(pa[chain_a], pb[chain_b], cut[chain_b])
    return [float(v) for v in at], reverse


def add_seam(scene, obj_a, chain_a, obj_b, chain_b, *, name="", reverse=None,
             notches=(), stride=1, ease="uniform", ease_power=2.0,
             auto_notches=False, fold_angle=None, fold_side=None, pleated=False,
             allowance=None, allowance_width=None, allowance_on=None, welded=None,
             joins=None):
    """Sew the run *chain_a* of *obj_a* to the run *chain_b* of *obj_b*.

    Both must be meshes of Shell groups. A and B are given in the artist's
    order; a pair that already exists keeps its own order, and the chains are
    stored against it. *reverse* None picks the direction by where the ends
    are. Moves nothing. Sewing the same two runs again, from either end,
    replaces that seam, which keeps its name and fold. *ease*, *ease_power*: where the ease goes
    (``core.seam.EASE_MODES``). *auto_notches* adds a notch at each pair of
    corresponding corners when both runs have as many. *fold_angle*: the
    angle the seam rests at while the pair is welded, in degrees, toward the
    front of the pieces, or of the piece *fold_side* where their fronts look to
    opposite sides; None leaves a seam sewn again as it was, and a new one flat.
    *pleated*: A runs back and forth along B (pleats), and each of its vertices
    is tied to the point of B nearest to where it is placed now; the places
    are kept in the seam. A is then the side whose vertices are tied, so it
    cannot be B of an existing pair. *welded* joins the two edges vertex to
    vertex in the solve, *joins* once the seam has closed; None leaves a seam
    sewn again as it was. *allowance*,
    *allowance_width* and *allowance_on*: how the seam allowances lie
    (``core/seam_layers.SEAMS`` or "none"), how wide they are and on which
    piece, A unless it is given; None leaves a seam sewn again as it was.
    Returns ``(pair, index)``; raises
    ValueError with an artist-readable reason.
    """
    if ease not in seam_math.EASE_MODES:
        raise ValueError(iface_("The ease must be one of: {modes}").format(
            modes=", ".join(seam_math.EASE_MODES)))
    _require_writable(scene)
    state = _state(scene)
    if obj_a is None or obj_b is None:
        raise ValueError(iface_("Pick two pieces to sew"))
    for obj in (obj_a, obj_b):
        if obj.type != "MESH":
            raise ValueError(iface_("'{name}' is not a mesh").format(name=obj.name))
        if not _is_shell(scene, obj):
            raise ValueError(iface_(
                "Only cloth can be sewn: '{name}' is not in a Shell group. "
                "Put both pieces in a Shell group first"
            ).format(name=obj.name))
    chain_a = [int(v) for v in chain_a]
    chain_b = [int(v) for v in chain_b]
    if len(chain_a) < 2 or len(chain_b) < 2:
        raise ValueError(iface_("A seam needs at least one edge on each piece"))
    # Both runs on one piece is a dart or a tube's seam: the runs may meet at
    # their ends, and may not share an edge.
    one_piece = obj_a == obj_b
    if one_piece and _edges_of(chain_a) & _edges_of(chain_b):
        raise ValueError(iface_("The two runs share an edge; pick the two sides of the seam"))
    uuid_a = get_or_create_object_uuid(obj_a)
    uuid_b = get_or_create_object_uuid(obj_b)
    if not uuid_a or not uuid_b:
        raise ValueError(iface_("A piece is library-linked and cannot be written"))
    index = find_merge_pair_index(state.merge_pairs, uuid_a, uuid_b)
    created = index < 0
    if created:
        source, target = obj_a, obj_b
    else:
        pair = state.merge_pairs[index]
        source, target = pair_roles(scene, pair)
        if source is None:
            raise ValueError(iface_("This object pair does not support stitching"))
    notches = [(int(i), int(j)) for i, j in notches]
    turned = False
    if pleated:
        _refuse_pleated_extras(notches, reverse, ease, auto_notches)
        reverse = False
        if not one_piece and source is obj_b:
            if read_seams(pair):
                raise ValueError(iface_(
                    "The pair's seams tie '{tied}', and a pleated seam ties its own "
                    "side A. Remove them and sew the pleated seam of '{name}' first"
                ).format(tied=obj_b.name, name=obj_a.name))
            _turn_pair(pair)
            source, target, turned = obj_a, obj_b, True
    if not one_piece and source is obj_b:
        chain_a, chain_b = chain_b, chain_a
        notches = [(j, i) for i, j in notches]
    for chain, obj in ((chain_a, source), (chain_b, target)):
        _sync_edit(obj)
        _check_range(chain, len(obj.data.vertices), obj)
    # A stitch line drawn to the outline has put a vertex into the run.
    chain_a, at_a = stitch_lines.run_across_cuts(source.data, chain_a)
    chain_b, at_b = stitch_lines.run_across_cuts(target.data, chain_b)
    if any(not (0 <= i < len(at_a) and 0 <= j < len(at_b)) for i, j in notches):
        raise ValueError("a notch names a vertex outside its side")
    notches = [(at_a[i], at_b[j]) for i, j in notches]
    stored = [] if created else read_seams(pair)
    for chain, obj in ((chain_a, source), (chain_b, target)):
        if not seam_runs.is_held(chain, stored):
            _refuse_unjoined(chain, obj)
    pts_a = _world_array(scene, source)
    pts_b = _world_array(scene, target)
    if reverse is None:
        reverse = seam_math.should_reverse(pts_a[chain_a], pts_b[chain_b])
    if auto_notches and not notches:
        cut_a, cut_b = (_cut_array(scene, obj, pts)
                        for obj, pts in ((source, pts_a), (target, pts_b)))
        run_b = cut_b[chain_b[::-1] if reverse else chain_b]
        found = seam_math.auto_notches(cut_a[chain_a], run_b)
        last = len(chain_b) - 1
        notches = [(i, last - j if reverse else j) for i, j in found]
    folds = {}
    if pleated:
        folds["at"], reverse = _places(scene, source, target, chain_a, chain_b)
    if not created:
        for k, old in enumerate(read_seams(pair)):
            if not (_same_run(old["a"], chain_a) and _same_run(old["b"], chain_b)
                    or one_piece and _same_run(old["a"], chain_b) and _same_run(old["b"], chain_a)):
                continue
            changes = {"a": chain_a, "b": chain_b, "stride": stride, "ease": ease,
                       "ease_power": ease_power, "reverse": reverse, "notches": notches,
                       "a_count": len(source.data.vertices),
                       "b_count": len(target.data.vertices),
                       "pleated": bool(pleated)}
            if name.strip():
                changes["name"] = name
            if fold_angle is not None:
                changes.update(fold_angle=fold_angle, fold_side=fold_side)
            lies = {"allowance": allowance, "allowance_width": allowance_width, "allowance_on": allowance_on}
            if lies["allowance"] in seam_layers.SEAMS and allowance_on is None and "allowance" not in old:
                lies["allowance_on"] = obj_a
            changes.update({k: v for k, v in lies.items() if v is not None})
            changes.update({k: v for k, v in (("welded", welded), ("joins", joins)) if v is not None})
            if pleated:
                del changes["reverse"]  # Read with the places.
            update_seam(scene, pair, k, **changes)
            pair.seams_index = k
            return pair, k
    made = {
        "name": name.strip() or _default_name([] if created else read_seams(pair)),
        "a": chain_a,
        "b": chain_b,
        "reverse": bool(reverse),
        "notches": [[int(i), int(j)] for i, j in notches],
        "stride": max(1, int(stride)),
        "ease": ease,
        "ease_power": float(ease_power),
        "a_count": len(source.data.vertices),
        "b_count": len(target.data.vertices),
        **folds,
    }
    _set_weld(made, {"welded": welded, "joins": joins})
    made["fold_angle"] = _checked_fold(made, source, target, fold_angle or 0.0, fold_side)
    if allowance in seam_layers.SEAMS and allowance_on is None:
        allowance_on = obj_a
    _allowance(made, source, target, allowance, allowance_width, allowance_on)
    old_active = state.merge_pairs_index
    if created:
        pair = state.merge_pairs.add()
        pair.object_a, pair.object_b = obj_a.name, obj_b.name
        pair.object_a_uuid, pair.object_b_uuid = uuid_a, uuid_b
        index = len(state.merge_pairs) - 1
        state.merge_pairs_index = index
    old_seams, old_stitch = pair.seams_json, pair.cross_stitch_json
    seams = read_seams(pair)
    seams.append(made)
    write_seams(pair, seams)
    try:
        rebuild_pair(scene, pair)
    except ValueError:
        if created:
            _drop_new_pair(state, index, old_active)
        else:
            pair.seams_json = old_seams
            pair.cross_stitch_json = old_stitch
            if turned:
                _turn_pair(pair)
        raise
    pair.seams_index = len(seams) - 1
    return pair, len(seams) - 1


def remove_seam(scene, pair, index) -> None:
    """Remove seam *index* of *pair* and rebuild its stitch. The pair stays,
    with no stitch when it was the last seam, or when another seam of the pair
    cannot be built either (each can then still be removed)."""
    _require_writable(scene)
    seams = read_seams(pair)
    if not 0 <= index < len(seams):
        raise ValueError(iface_("No such seam"))
    old_seams, old_stitch = pair.seams_json, pair.cross_stitch_json
    broken = any(seam_issue(scene, pair, seam) for seam in seams)
    del seams[index]
    write_seams(pair, seams)
    if not broken:
        _rebuild_or_restore(scene, pair, old_seams, old_stitch)
        return
    try:
        rebuild_pair(scene, pair)
    except ValueError:
        # Another seam cannot be built either. Refusing would leave no way to
        # remove any of them, so the seam goes and the pair is left without a
        # stitch, which Transfer refuses until the rest are removed.
        _drop_stitch(pair)


def _set_weld(seam, changes) -> None:
    """Set when *seam* welds: from the start (``welded``), once it has closed
    (``joins``) or not at all. One takes the place of the other, and ``welded``
    False stitches the seam."""
    welded, joins = changes.get("welded"), changes.get("joins")
    if welded and joins:
        raise ValueError(iface_("A seam is welded from the start or once it has closed, not both"))
    if welded is not None or joins:
        seam.pop("welded", None)
        seam.pop("joins", None)
    if welded:
        seam["welded"] = True
    if joins:
        seam["joins"] = True
    elif joins is not None:
        seam.pop("joins", None)


def update_seam(scene, pair, index, **changes) -> None:
    """Change the runs ``a`` and ``b``, ``name``, ``reverse``, ``notches``, ``stride``, ``ease``,
    ``ease_power``, ``fold_angle`` (with ``fold_side``, see ``add_seam``),
    ``allowance``, ``allowance_width``, ``allowance_on`` or
    ``pleated`` of a seam and rebuild the pair's stitch; a change that cannot be
    built is undone and raises ValueError. ``pleated`` True reads the places
    again from where the pieces are now, and clears the notches, direction and
    ease."""
    _require_writable(scene)
    seams = read_seams(pair)
    if not 0 <= index < len(seams):
        raise ValueError(iface_("No such seam"))
    unknown = set(changes) - {
        "a", "b", "name", "reverse", "notches", "stride", "ease", "ease_power",
        "a_count", "b_count", "fold_angle", "fold_side", "pleated", "welded", "joins",
        "allowance", "allowance_width", "allowance_on"}
    if unknown:
        raise ValueError(iface_("A seam has no setting '{name}'").format(
            name=sorted(unknown)[0]))
    old_seams, old_stitch = pair.seams_json, pair.cross_stitch_json
    seam = seams[index]
    for key in ("a", "b"):
        if key in changes:
            seam[key] = [int(v) for v in changes[key]]
    for key in ("a_count", "b_count"):
        if key in changes:
            seam[key] = int(changes[key])
    if "name" in changes:
        seam["name"] = str(changes["name"]).strip()
        if not seam["name"]:
            raise ValueError(iface_("A seam's name cannot be blank"))
    if "reverse" in changes:
        seam["reverse"] = bool(changes["reverse"])
    if "notches" in changes:
        seam["notches"] = [[int(i), int(j)] for i, j in changes["notches"]]
    if "stride" in changes:
        seam["stride"] = max(1, int(changes["stride"]))
    if "ease" in changes:
        if changes["ease"] not in seam_math.EASE_MODES:
            raise ValueError(iface_("The ease must be one of: {modes}").format(
                modes=", ".join(seam_math.EASE_MODES)))
        seam["ease"] = changes["ease"]
    if "ease_power" in changes:
        seam["ease_power"] = max(1.0, float(changes["ease_power"]))
    _set_weld(seam, changes)
    if changes.get("pleated"):
        _refuse_pleated_extras(changes.get("notches"), changes.get("reverse"),
                              changes.get("ease", "uniform"), False)
        source, target = pair_roles(scene, pair)
        if source is None:
            raise ValueError(iface_("This pair cannot be sewn"))
        _validate_seam(seam, source, target)
        at, reverse = _places(scene, source, target, seam["a"], seam["b"])
        seam.update(notches=[], reverse=reverse, ease="uniform", at=at)
    elif "pleated" in changes:
        if seam.pop("at", None) is not None and "reverse" not in changes:
            source, target = pair_roles(scene, pair)
            if source is None:
                raise ValueError(iface_("This pair cannot be sewn"))
            _validate_seam(seam, source, target)
            seam["reverse"] = bool(seam_math.should_reverse(
                _world_array(scene, source)[seam["a"]], _world_array(scene, target)[seam["b"]]))
    elif "at" in seam:
        _refuse_pleated_extras(changes.get("notches"), "reverse" in changes,
                               changes.get("ease", "uniform"), False)
    lies = [changes.get(key) for key in ("allowance", "allowance_width", "allowance_on")]
    laid = any(value is not None for value in lies)
    if "fold_angle" in changes or laid:
        source, target = pair_roles(scene, pair)
        if source is None:
            raise ValueError(iface_("This pair cannot be sewn"))
        _validate_seam(seam, source, target)
    if "fold_angle" in changes:
        seam["fold_angle"] = _checked_fold(
            seam, source, target, changes["fold_angle"], changes.get("fold_side"))
    if laid:
        _allowance(seam, source, target, *lies)
    if seam["fold_angle"] and one_cloth(seam):
        _weld_folds(seam, *pair_roles(scene, pair))
    write_seams(pair, seams)
    # The ties depend on neither, so the stitch stays.
    if set(changes) <= {"fold_angle", "fold_side", "allowance", "allowance_width", "allowance_on"}:
        invalidate_overlays()
    else:
        _rebuild_or_restore(scene, pair, old_seams, old_stitch)
    if laid:
        _show_allowance(scene)


def seam_keep_gap(scene, pair) -> float:
    """The separation the solver wants between two sewn pieces at the start:
    the snap rule, the sum of both pieces' contact gap and offset times 1.1."""
    source, target = pair_roles(scene, pair)
    gap_a, gap_b = snap_ops._get_pair_contact_gaps(scene, source, target)
    return (gap_a + gap_b) * 1.1 + 1e-5


def ease_taken_up(scene, seam, *pieces) -> bool:
    """Whether something takes up the difference between the two runs of
    *seam*: pleats, an ease gathered at one place, or Ease In on the group of
    one of its *pieces*. Without any of them the longer run is spread over the
    whole seam and pulls."""
    from ..core.uuid_registry import get_object_uuid
    from ..models.material_maps import eases_in

    if "at" in seam or seam["ease"] != "uniform":
        return True
    uuids = {get_object_uuid(obj) for obj in pieces} - {""}
    return any(eases_in(group) for uid in uuids for group, _row in member_rows(scene, uid))


def seam_stats(scene, pair, index, arrays=None) -> dict:
    """``length_a``, ``length_b`` (world units, along the cloth: the flat
    pattern of a piece cut from one), ``ease_percent`` (how much longer A is
    than B), ``ease_level`` (matched, ease, heavy, mismatch), ``ease_taken_up``,
    ``ties`` (stitch rows) and ``notches`` of a seam, plus the start gap:
    ``gap`` (nearest tie to its target), ``keep_gap`` (the solver's keep-out)
    and ``gap_status`` (ok, too_close, far; a welded seam is never too close).

    A caller that reads several seams passes one dict as *arrays*, so each
    piece is read once; the scene must not change while it lives."""
    seams = read_seams(pair)
    if not 0 <= index < len(seams):
        raise ValueError(iface_("No such seam"))
    source, target = pair_roles(scene, pair)
    if source is None:
        raise ValueError(iface_("This pair cannot be sewn"))
    seam = seams[index]
    _validate_seam(seam, source, target)
    side_a = _arrays_of(scene, source, arrays)
    side_b = _arrays_of(scene, target, arrays)
    _, _, pa, pb, notches = _built(seam, side_a[1], side_b[1])
    _, _, src_points, tgt_points, _ = _seam_rows(seam, side_a, side_b)
    length_a = seam_math.chain_length(pa)
    length_b = seam_math.chain_length(pb)
    ease = seam_math.ease_percent(pa, pb)
    pleated = "at" in seam
    keep = seam_keep_gap(scene, pair)
    gaps = np.linalg.norm(np.array(src_points) - np.array(tgt_points), axis=1)
    status = seam_math.gap_status(src_points, tgt_points, keep, max(length_a, length_b))
    if status == "too_close" and pair.weld:
        status = "ok"       # a welded seam closes to one line, and Check takes it so
    return {
        "length_a": length_a,
        "length_b": length_b,
        "ease_percent": ease,
        # The longer run of a pleated seam is the folds, not ease.
        "ease_level": "pleated" if pleated else seam_math.ease_level(ease),
        "ease_taken_up": ease_taken_up(scene, seam, source, target),
        "pleated": pleated,
        "ties": len(src_points),
        "notches": len(notches),
        "ease": seam["ease"],
        "ease_power": seam["ease_power"],
        "gap": float(gaps.min()) if len(gaps) else 0.0,
        "keep_gap": float(keep),
        "gap_status": status,
    }


def auto_notch_seam(scene, pair, index, corner_deg=None) -> int:
    """Replace the notches of a seam by one at each pair of corresponding
    corners (both runs having as many). Returns how many; 0 leaves the seam
    as it was. Without *corner_deg* a corner turns by 35 degrees, and two runs
    that have none get one notch at the middle; a caller who gives the angle
    asked for corners and gets nothing else."""
    middle = corner_deg is None
    corner_deg = 35.0 if middle else corner_deg
    seams = read_seams(pair)
    if not 0 <= index < len(seams):
        raise ValueError(iface_("No such seam"))
    source, target = pair_roles(scene, pair)
    if source is None:
        raise ValueError(iface_("This pair cannot be sewn"))
    seam = seams[index]
    if "at" in seam:
        raise ValueError(iface_("A pleated seam takes no notches: each vertex ties where it lies"))
    _validate_seam(seam, source, target)
    _, _, pa, pb, _ = _built(
        seam, _piece_arrays(scene, source)[1], _piece_arrays(scene, target)[1])
    found = seam_math.auto_notches(pa, pb, corner_deg)
    if not found and middle and not (seam_math.corner_positions(pa, corner_deg) or seam_math.corner_positions(pb, corner_deg)):
        found = seam_math.middle_notch(pa, pb)
    if not found:
        return 0
    last = len(seam["b"]) - 1
    update_seam(scene, pair, index, notches=[
        (i, last - j if seam["reverse"] else j) for i, j in found])
    return len(found)


# What the last Bring Pieces Together came to, for the tool that pressed it:
# "done", or "refused" with the reason.
last_brought: dict = {}


def bring_pieces_together(scene, pair, index=None) -> dict:
    """:func:`bring_steps`, run to its end."""
    return drain(bring_steps(scene, pair, index))


def bring_steps(scene, pair, index=None, job=None):
    """Move piece A of *pair* so its seam *index* (the selected one when None)
    starts at the solver's safe gap from B: the snap rule, so a seam never
    starts inside the contact offsets. Where a Static object lies in the way,
    A and all that is sewn to it go round it instead (Arrange), and the
    ``translation`` is None. Undoable as one step of the calling operator.
    Returns ``{"moved": object name, "translation": [x, y, z], "keep_gap":
    float, "arranged": names of the pieces that went round}``. A generator of
    steps, which yields only on the way round."""
    _require_writable(scene)
    seams = read_seams(pair)
    if index is None:
        index = pair.seams_index
    if not 0 <= index < len(seams):
        raise ValueError(iface_("No such seam"))
    source, target = pair_roles(scene, pair)
    if source is None:
        raise ValueError(iface_("This pair cannot be sewn"))
    seam = seams[index]
    _validate_seam(seam, source, target)
    # As Snap: Blender does not evaluate such an object, so where it stands
    # cannot be read and the move would be measured from a stale pose.
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for obj in (source, target):
        if not obj.evaluated_get(depsgraph).is_evaluated:
            raise ValueError(iface_(
                "'{name}' is disabled in viewports or excluded from the view "
                "layer, so where it is cannot be read. Enable it first."
            ).format(name=obj.name))
    keep = seam_keep_gap(scene, pair)
    _, _, src_points, tgt_points, _ = _seam_rows(
        seam, _piece_arrays(scene, source), _piece_arrays(scene, target))
    move = seam_math.bring_translation(src_points, tgt_points, keep)
    from . import arrange_ops

    if arrange_ops.figure_in_the_way(bpy.context, source, move):
        from .finished_ops import sewn_garment

        garment = sewn_garment(scene, [source])
        done = yield from arrange_ops.arrange_scene_steps(bpy.context, job, garment)
        return {"moved": source.name, "translation": None, "keep_gap": float(keep), "arranged": garment,
                **{k: done[k] for k in ("stretched", "too_small", "patterns", "worst", "worst_percent",
                                          "too_small_percent", "worst_height", "small_spot", "crumpled",
                                          "crumpled_height", "starts_long")},
                "said": arrange_ops.summary(done, scene)}
    if np.linalg.norm(move) > 0.0:
        from mathutils import Vector  # pyright: ignore

        old_location = source.location.copy()
        snap_ops._apply_world_translation(source, Vector(move.tolist()))
        bpy.context.view_layer.update()
        try:
            rebuild_pair(scene, pair)
        except ValueError:
            source.location = old_location
            bpy.context.view_layer.update()
            raise
        # It may be sewn to more than this one.
        places_moved(scene, [source])
        if job is not None:
            job.wrote = True
    return {"moved": source.name, "translation": [float(v) for v in move],
            "keep_gap": float(keep), "arranged": []}


# --------------------------------------------------------------------------
# Find seams
# --------------------------------------------------------------------------


def _shell_pieces(scene) -> list:
    """Every mesh in a Shell group, in group order."""
    seen, out = set(), []
    for group in snap_ops.iterate_active_object_groups(scene):
        if group.object_type != "SHELL":
            continue
        for assigned in group.assigned_objects:
            obj = get_object_by_uuid(assigned.uuid)
            if obj is not None and obj.type == "MESH" and obj.name not in seen:
                seen.add(obj.name)
                out.append(obj)
    return out


def _boundary_edges(obj) -> list:
    """The edges of *obj* with at most one face, as vertex pairs."""
    with edit_sync.edited_mesh(obj) as mesh:
        loop_edges, pairs = loop_edge_indices(mesh), edge_vertex_indices(mesh)
    count = np.bincount(loop_edges, minlength=len(pairs))
    return [tuple(pair) for pair in pairs[count <= 1].tolist()]


@member_index()
def _sewn_edges(scene) -> dict:
    """Per object name, the edges some seam already uses."""
    out: dict = {}
    for pair in _state(scene).merge_pairs:
        seams = read_seams(pair)
        if not seams:
            continue
        source, target = pair_roles(scene, pair)
        if source is None:
            continue
        for seam in seams:
            for obj, chain in ((source, seam["a"]), (target, seam["b"])):
                out.setdefault(obj.name, set()).update(
                    frozenset(e) for e in seam_chain_edges(chain))
    return out


def suggest_seams(scene, objects=None, *, min_score=0.6, max_ease_percent=10.0,
                  corner_deg=35.0) -> list:
    """:func:`suggest_seams_steps` run to its end."""
    return stepped.drain(suggest_seams_steps(
        scene, objects, min_score=min_score, max_ease_percent=max_ease_percent, corner_deg=corner_deg))


def suggest_seams_steps(scene, objects=None, *, min_score=0.6, max_ease_percent=10.0,
                        corner_deg=35.0, job=None):
    """Find seams: matching boundary runs among *objects* (Shell meshes; every
    Shell piece when None or fewer than two), best first, as
    ``core.seam_suggest.suggest`` returns them. Runs a seam already uses are
    left out. Each suggestion is ready for ``add_seam``. ``through_body`` tells
    that its ties run through a body, as they do across a waist or a hem: an
    opening for the body, not a seam."""
    from ..core import seam_suggest

    rows, placed = yield from stepped.sliced(_runs_of_pieces(scene, objects, corner_deg), member_index)

    def shown(done):
        if job is not None:
            job.progress = done

    found = seam_suggest.suggest_steps(
        rows, min_score=min_score, max_ease_percent=max_ease_percent, corner_deg=corner_deg)
    if job is None:
        found = yield from found
    else:
        found = yield from stepped.steps_in_thread(found, shown)
    yield
    bodies = _body_trees(scene) if found else []
    for item in found:
        yield
        side_a, side_b = (
            placed[item[f"object_{side}"]][item[f"vertices_{side}"]]
            for side in "ab")
        item["through_body"] = _through_body(bodies, side_a, side_b[::-1] if item["reverse"] else side_b)
    return found


def _runs_of_pieces(scene, objects, corner_deg):
    """Steps that give what :func:`suggest_seams` compares, and where the vertices of each piece are."""
    from ..core import seam_suggest

    pieces = shells_among(scene, objects or [])
    if len(pieces) < 2:
        pieces = _shell_pieces(scene)
    if len(pieces) < 2:
        raise ValueError(iface_(
            "Find Seams needs two or more cloth pieces: put the meshes in a "
            "Shell group"))
    sewn = _sewn_edges(scene)
    rows, placed = [], {}
    for obj in pieces:
        world, cut = _piece_arrays(scene, obj)
        placed[obj.name] = world
        taken = sewn.get(obj.name, set())
        runs = []
        for run in seam_suggest.boundary_runs(_boundary_edges(obj), cut, corner_deg):
            if any(frozenset(e) in taken for e in seam_chain_edges(run["vertices"])):
                continue
            run["points"] = world[run["vertices"]]
            run["cut"] = cut[run["vertices"]]
            runs.append(run)
        rows.append({"name": obj.name, "runs": runs})
        yield
    return rows, placed


# A tie runs through a body when it passes this far below the skin, as a part
# of the body's size: 2.5 cm in a figure of 1.7 m. A shoulder seam that grazes
# the shoulder stays above it.
_DEEP = 0.015
# The part of a seam's ties through a body that makes it an opening. Two legs
# take up little of the hem of a wide skirt.
_OPENING = 0.08


def _body_trees(scene) -> list:
    """``(tree, side, size)`` of every included Static mesh as it stands now,
    in world space: *side* is -1 for a mirrored one, *size* its longest
    extent."""
    from mathutils.bvhtree import BVHTree  # pyright: ignore

    from ..core.uuid_registry import get_object_by_uuid
    from ..models.groups import iterate_active_object_groups

    depsgraph = bpy.context.evaluated_depsgraph_get()
    trees = []
    for group in iterate_active_object_groups(scene):
        if group.object_type != "STATIC":
            continue
        for row in group.assigned_objects:
            obj = get_object_by_uuid(row.uuid) if row.included and row.uuid else None
            if obj is None or obj.type != "MESH":
                continue
            posed = obj.evaluated_get(depsgraph)
            mesh = posed.to_mesh()
            try:
                world = [posed.matrix_world @ v.co for v in mesh.vertices]
                faces = [tuple(p.vertices) for p in mesh.polygons]
            finally:
                posed.to_mesh_clear()
            if faces:
                size = float(np.ptp(np.array(world), axis=0).max())
                side = -1.0 if posed.matrix_world.determinant() < 0.0 else 1.0
                trees.append((BVHTree.FromPolygons(world, faces), side, size))
    return trees


def _through_body(bodies, side_a, side_b, ties=48) -> bool:
    """Whether a good part of the straight ties from *side_a* to *side_b* run
    through one of *bodies*."""
    at = np.linspace(0.0, 1.0, ties)
    ends = [np.stack([np.interp(at, seam_math.arc_fractions(side), side[:, k]) for k in range(3)], axis=1)
            for side in (side_a, side_b)]
    through = 0
    for p, q in zip(*ends):
        through += any(_tie_is_deep(p, q, *body) for body in bodies)
        if through >= _OPENING * ties:
            return True
    return False


def _tie_is_deep(p, q, tree, side, size) -> bool:
    """Whether the straight line from *p* to *q* passes ``_DEEP`` below the
    skin of a body and comes out again. A line that starts or ends in there
    joins two pieces laid into the body, not two on its opposite sides."""
    from mathutils import Vector  # pyright: ignore

    need = _DEEP * size

    def deep(place):
        point = Vector(place)
        near, normal, _, distance = tree.find_nearest(point)
        return near is not None and distance > need and side * (point - near).dot(normal) < 0.0

    steps = min(200, int(np.linalg.norm(q - p) / need) + 1)
    first, *between, last = (p + (q - p) * np.linspace(0.0, 1.0, steps + 2)[:, None]).tolist()
    return any(map(deep, between)) and not deep(first) and not deep(last)


def sew_found(scene, found) -> tuple:
    """:func:`sew_found_steps` run to its end."""
    return stepped.drain(sew_found_steps(scene, found, stepped.Job("")))


def sew_found_steps(scene, found, job):
    """Steps that sew the seams *found* by :func:`suggest_seams`, one in each. Returns the
    ``(pair, index)`` of each one sewn and why the others were refused."""
    sewn, refused = [], []
    for k, item in enumerate(found):
        job.progress = k / len(found)
        try:
            with stepped.lent():                # it refuses to write under a run, this one too
                sewn.append(add_seam(
                    scene, scene.objects.get(item["object_a"]), item["vertices_a"],
                    scene.objects.get(item["object_b"]), item["vertices_b"]))
            job.wrote = True
        except ValueError as exc:
            refused.append(str(exc))
        yield
    return sewn, refused


# --------------------------------------------------------------------------
# Selection helpers
# --------------------------------------------------------------------------


def _selection_objects(context):
    """The meshes the artist is sewing: those in edit mode, else the selected
    meshes. The active one first."""
    objs = [o for o in selection.objects_in_mode(context) if o.type == "MESH"]
    if not objs:
        objs = [o for o in selected_objects(context) if o.type == "MESH"]
    active = selection.active_object(context)
    objs.sort(key=lambda o: o != active)
    return objs


def _selected_vertices(obj) -> list:
    import bmesh  # pyright: ignore

    if obj.mode == "EDIT":
        bm = bmesh.from_edit_mesh(obj.data)
        return [v.index for v in bm.verts if v.select]
    return [v.index for v in obj.data.vertices if v.select]


def _select_chain(obj, chain) -> None:
    select_edges(obj, seam_chain_edges(chain), chain)


def select_edges(obj, edges, vertices=()) -> None:
    """Select only *edges* ``(i, j)`` of mesh *obj*, and *vertices*."""
    if obj.mode != "EDIT":
        _select_stored(obj.data, edges, vertices)
        return
    import bmesh  # pyright: ignore

    bm = bmesh.from_edit_mesh(obj.data)
    for elems in (bm.verts, bm.edges, bm.faces):
        for e in elems:
            if e.select:
                e.select_set(False)
    bm.verts.ensure_lookup_table()
    chain_edges = {frozenset(e) for e in edges}
    for v in vertices:
        if v < len(bm.verts):
            bm.verts[v].select_set(True)
    # Only the edges at the ends of those asked for are looked at.
    bm.verts.index_update()
    for i in {i for e in chain_edges for i in e}:
        if i < len(bm.verts):
            for e in bm.verts[i].link_edges:
                if frozenset((e.verts[0].index, e.verts[1].index)) in chain_edges:
                    e.select_set(True)
    bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)


def _select_stored(mesh, edges, vertices) -> None:
    """:func:`select_edges` of the stored *mesh*. What is hidden stays out of the selection."""
    count = len(mesh.vertices)
    ends = edge_vertex_indices(mesh)
    keys = fold_lines.edge_keys([e for e in edges if max(e) < count], count)

    def select(domain, name, chosen):
        # As layers: the elements take a thousand times as long.
        hide = mesh.attributes.get(f".hide_{name}")
        if hide is not None:
            hidden = np.empty(len(chosen), dtype=bool)
            hide.data.foreach_get("value", hidden)
            chosen &= ~hidden
        layer = f".select_{name}"
        (mesh.attributes.get(layer) or mesh.attributes.new(layer, "BOOLEAN", domain)).data.foreach_set("value", chosen)

    points = np.zeros(count, dtype=bool)
    points[[v for v in vertices if v < count]] = True
    along = np.isin(fold_lines.edge_keys(ends, count), keys)
    select("EDGE", "edge", along)
    points[ends[along]] = True
    select("POINT", "vert", points)
    select("FACE", "poly", np.zeros(len(mesh.polygons), dtype=bool))
    mesh.update()


# --------------------------------------------------------------------------
# Operators
# --------------------------------------------------------------------------


def _poll(cls) -> bool:
    return not snap_ops._frame_job_running(cls)


def _resolve_target(op, context):
    """``(pair, seam_index)`` named by the operator's props, or reports and
    returns None."""
    state = _state(context.scene)
    pair_index = op.pair_index if op.pair_index >= 0 else state.merge_pairs_index
    if not 0 <= pair_index < len(state.merge_pairs):
        # [feature] msg:_resolve_target.no_merge_pair_selected
        told(op).report({"ERROR"}, iface_("No merge pair selected"))
        return None
    pair = state.merge_pairs[pair_index]
    seam_index = op.seam_index if op.seam_index >= 0 else pair.seams_index
    if not 0 <= seam_index < len(read_seams(pair)):
        # [feature] msg:_resolve_target.this_pair_has_no_seam_selected
        told(op).report({"ERROR"}, iface_("This pair has no seam selected"))
        return None
    return pair, seam_index


def _fail(op, exc):
    op.report({"ERROR"}, str(exc))
    return {"CANCELLED"}


def _ease_text(percent) -> str:
    return f"{percent:+.1f}%"


_EASE_ITEMS = (
    ("uniform", "Uniform", "Spread the ease evenly along the seam"),
    ("middle", "Middle", "Gather the ease at the middle of the seam"),
    ("start", "Start", "Gather the ease toward the start of the seam"),
    ("end", "End", "Gather the ease toward the end of the seam"),
)


def _warn_seam(op, stats, name):
    """Report what a pattern-maker must know about a seam just made: a heavy
    or mismatched ease, and pieces that start too close for the solver."""
    if stats["ease_level"] in ("heavy", "mismatch"):
        # [feature] msg:_warn_seam.seam_the_runs_differ_by_check
        # [feature] msg:_warn_seam.seam_the_runs_differ_by_check
        op.report({"WARNING"}, iface_(
            "Seam '{name}': the runs differ by {ease}; check that they are the "
            "same seam"
        ).format(name=name, ease=_ease_text(stats["ease_percent"])))
    if stats["gap_status"] == "too_close":
        # [feature] msg:_warn_seam.seam_starts_apart_closer_than_the
        # [feature] msg:_warn_seam.seam_starts_apart_closer_than_the
        op.report({"WARNING"}, iface_(
            "Seam '{name}' starts {gap:.4g} apart, closer than the solver keeps "
            "({keep:.4g}); press Bring Pieces Together"
        ).format(name=name, gap=stats["gap"], keep=stats["keep_gap"]))


# [node] seam
# [feature] op:object.tailor_sew_selected
@refuse_when_unavailable
class OBJECT_OT_TailorSewSelected(Operator):
    """Sew the selected run of edges of the active piece to the selected run of edges of the other piece"""

    bl_idname = "object.tailor_sew_selected"
    bl_label = "Sew Selected Edges"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_TailorSewSelected.stride
    stride: IntProperty(  # pyright: ignore
        name="Stride", default=1, min=1,
        description="Tie every n-th vertex of the active piece's run (the ends always)",
    )
    # [feature] prop:OBJECT_OT_TailorSewSelected.auto_direction
    auto_direction: BoolProperty(  # pyright: ignore
        name="Auto Direction", default=True,
        description="Run the second piece's edges the way that meets the ends of the first",
    )
    # [feature] prop:OBJECT_OT_TailorSewSelected.reverse
    reverse: BoolProperty(  # pyright: ignore
        name="Reverse", default=False,
        description="Run the second piece's edges against the first (used when Auto Direction is off)",
    )

    # [feature] prop:OBJECT_OT_TailorSewSelected.ease
    ease: EnumProperty(  # pyright: ignore
        name="Ease", items=_EASE_ITEMS, default="uniform",
        description="Where the extra length of the longer run is gathered",
    )
    # [feature] prop:OBJECT_OT_TailorSewSelected.auto_notches
    auto_notches: BoolProperty(  # pyright: ignore
        name="Notch Corners", default=False,
        description="Add a notch at each pair of corresponding corners when both runs have as many",
    )

    # [feature] prop:OBJECT_OT_TailorSewSelected.pleated
    pleated: BoolProperty(  # pyright: ignore
        name="Pleated", default=False,
        description="The first run is pleated: tie each vertex where it is placed now, not by its length along the seam",
    )

    @classmethod
    def poll(cls, context):
        return _poll(cls) and len(_selection_objects(context)) >= 1

    def execute(self, context):
        objs = _selection_objects(context)
        if len(objs) != 2:
            # [feature] msg:OBJECT_OT_TailorSewSelected.select_edges_on_exactly_two_meshes
            self.report({"ERROR"}, iface_(
                "Select edges on exactly two meshes (edit both in multi-object "
                "edit mode); {count} found"
            ).format(count=len(objs)))
            return {"CANCELLED"}
        picked = []
        for obj in objs:
            runs = chains_from_selection(obj)
            if len(runs) != 1:
                # [feature] msg:OBJECT_OT_TailorSewSelected.needs_exactly_one_run_of_selected
                self.report({"ERROR"}, iface_(
                    "'{name}' needs exactly one run of selected edges; {count} found"
                ).format(name=obj.name, count=len(runs)))
                return {"CANCELLED"}
            picked.append(runs[0])
        (verts_a, closed_a), (verts_b, closed_b) = picked
        if closed_a != closed_b:
            # [feature] msg:OBJECT_OT_TailorSewSelected.one_run_is_a_closed_loop
            self.report({"ERROR"}, iface_(
                "One run is a closed loop and the other is open; select two "
                "loops or two open runs"
            ))
            return {"CANCELLED"}
        try:
            with edit_sync.once():
                pair, index = add_seam(
                    context.scene, objs[0], seam_chain(verts_a, closed_a),
                    objs[1], seam_chain(verts_b, closed_b),
                    reverse=None if self.pleated or self.auto_direction else self.reverse,
                    stride=self.stride, ease=self.ease, auto_notches=self.auto_notches,
                    pleated=self.pleated,
                )
                stats = seam_stats(context.scene, pair, index)
        except ValueError as exc:
            return _fail(self, exc)
        # [feature] msg:OBJECT_OT_TailorSewSelected.sewed_to_ties_ease
        self.report({"INFO"}, iface_(
            "Sewed '{a}' to '{b}': {ties} ties, ease {ease}"
        ).format(a=objs[0].name, b=objs[1].name, ties=stats["ties"],
                 ease=_ease_text(stats["ease_percent"])))
        _warn_seam(self, stats, read_seams(pair)[index]["name"])
        return {"FINISHED"}


class _SeamOperator(Operator):
    """Base of the operators that act on one seam of a pair."""

    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:_SeamOperator.pair_index
    pair_index: IntProperty(  # pyright: ignore
        name="Pair", default=-1, options={"HIDDEN"},
        description="The merge pair; -1 for the selected one",
    )
    # [feature] prop:_SeamOperator.seam_index
    seam_index: IntProperty(  # pyright: ignore
        name="Seam", default=-1, options={"HIDDEN"},
        description="The seam; -1 for the selected one",
    )

    @classmethod
    def poll(cls, context):
        return _poll(cls)


# [node] seam
# [feature] op:object.tailor_remove_seam
@refuse_when_unavailable
class OBJECT_OT_TailorRemoveSeam(_SeamOperator):
    """Remove the seam; the pieces stay where they are"""

    bl_idname = "object.tailor_remove_seam"
    bl_label = "Remove Seam"

    def execute(self, context):
        found = _resolve_target(self, context)
        if found is None:
            return {"CANCELLED"}
        pair, index = found
        name = read_seams(pair)[index]["name"]
        try:
            remove_seam(context.scene, pair, index)
        except ValueError as exc:
            return _fail(self, exc)
        self.report({"INFO"}, iface_("Removed seam '{name}'").format(name=name))
        return {"FINISHED"}


# [node] seam.pleated
# [feature] op:object.tailor_set_pleated
@refuse_when_unavailable
class OBJECT_OT_TailorSetPleated(_SeamOperator):
    """Tie a pleated run where it is placed, or along its length. Turning it on clears notches, direction and ease"""

    bl_idname = "object.tailor_set_pleated"
    bl_label = "Pleated Seam"

    # [feature] prop:OBJECT_OT_TailorSetPleated.pleated
    pleated: BoolProperty(  # pyright: ignore
        name="Pleated", default=True,
        description="Tie each vertex of the first run where it is placed now",
    )

    def execute(self, context):
        found = _resolve_target(self, context)
        if found is None:
            return {"CANCELLED"}
        pair, index = found
        try:
            update_seam(context.scene, pair, index, pleated=self.pleated)
        except ValueError as exc:
            return _fail(self, exc)
        return {"FINISHED"}


# [node] seam.reverse
# [feature] op:object.tailor_reverse_seam
@refuse_when_unavailable
class OBJECT_OT_TailorReverseSeam(_SeamOperator):
    """Run the second piece's edges the other way along the seam. Notches are cleared"""

    bl_idname = "object.tailor_reverse_seam"
    bl_label = "Reverse Seam"

    def execute(self, context):
        found = _resolve_target(self, context)
        if found is None:
            return {"CANCELLED"}
        pair, index = found
        seam = read_seams(pair)[index]
        try:
            update_seam(context.scene, pair, index,
                        reverse=not seam["reverse"], notches=())
            stats = seam_stats(context.scene, pair, index)
        except ValueError as exc:
            return _fail(self, exc)
        ease = _ease_text(stats["ease_percent"])
        if seam["notches"]:
            # [feature] msg:OBJECT_OT_TailorReverseSeam.reversed_seam_ease_notches_cleared
            self.report({"INFO"}, iface_(
                "Reversed seam '{name}': ease {ease}; notches cleared"
            ).format(name=seam["name"], ease=ease))
            return {"FINISHED"}
        # [feature] msg:OBJECT_OT_TailorReverseSeam.reversed_seam_ease
        self.report({"INFO"}, iface_("Reversed seam '{name}': ease {ease}").format(
            name=seam["name"], ease=ease))
        return {"FINISHED"}


# [node] seam.notches
# [feature] op:object.tailor_add_notch
@refuse_when_unavailable
class OBJECT_OT_TailorAddNotch(_SeamOperator):
    """Pin the selected vertex of one piece to the selected vertex of the other along the seam"""

    bl_idname = "object.tailor_add_notch"
    bl_label = "Add Notch"

    def execute(self, context):
        found = _resolve_target(self, context)
        if found is None:
            return {"CANCELLED"}
        pair, index = found
        source, target = pair_roles(context.scene, pair)
        if source is None:
            # [feature] msg:OBJECT_OT_TailorAddNotch.this_pair_cannot_be_sewn
            self.report({"ERROR"}, iface_("This pair cannot be sewn"))
            return {"CANCELLED"}
        seam = read_seams(pair)[index]
        positions = []
        for obj, chain in ((source, seam["a"]), (target, seam["b"])):
            picked = _selected_vertices(obj)
            hits = [v for v in picked if v in chain]
            if len(picked) != 1 or len(hits) != 1:
                # [feature] msg:OBJECT_OT_TailorAddNotch.select_exactly_one_vertex_of_seam
                self.report({"ERROR"}, iface_(
                    "Select exactly one vertex of seam '{seam}' on '{name}'"
                ).format(seam=seam["name"], name=obj.name))
                return {"CANCELLED"}
            positions.append(chain.index(hits[0]))
        notches = [list(n) for n in seam["notches"]] + [positions]
        try:
            update_seam(context.scene, pair, index, notches=notches)
        except ValueError as exc:
            return _fail(self, exc)
        # [feature] msg:OBJECT_OT_TailorAddNotch.added_notch_to_seam
        self.report({"INFO"}, iface_("Added notch {count} to seam '{name}'").format(
            count=len(notches), name=seam["name"]))
        return {"FINISHED"}


# [node] seam.notches
# [feature] op:object.tailor_clear_notches
@refuse_when_unavailable
class OBJECT_OT_TailorClearNotches(_SeamOperator):
    """Remove every notch of the seam"""

    bl_idname = "object.tailor_clear_notches"
    bl_label = "Clear Notches"

    def execute(self, context):
        found = _resolve_target(self, context)
        if found is None:
            return {"CANCELLED"}
        pair, index = found
        try:
            update_seam(context.scene, pair, index, notches=())
        except ValueError as exc:
            return _fail(self, exc)
        # [feature] msg:OBJECT_OT_TailorClearNotches.cleared_the_notches_of_seam
        self.report({"INFO"}, iface_("Cleared the notches of seam '{name}'").format(
            name=read_seams(pair)[index]["name"]))
        return {"FINISHED"}


# [node] action.select_seam
# [feature] op:object.tailor_select_seam
@refuse_when_unavailable
class OBJECT_OT_TailorSelectSeam(_SeamOperator):
    """Select the edges of the seam on both pieces"""

    bl_idname = "object.tailor_select_seam"
    bl_label = "Select Seam"

    @classmethod
    def poll(cls, context):
        from .cleaning_ops import poll_mesh_edit

        # It writes the selection of both meshes, which a bake or a capture
        # reading them across timer ticks would record.
        return _poll(cls) and poll_mesh_edit(cls)

    def execute(self, context):
        found = _resolve_target(self, context)
        if found is None:
            return {"CANCELLED"}
        pair, index = found
        source, target = pair_roles(context.scene, pair)
        if source is None:
            # [feature] msg:OBJECT_OT_TailorSelectSeam.this_pair_cannot_be_sewn
            self.report({"ERROR"}, iface_("This pair cannot be sewn"))
            return {"CANCELLED"}
        seam = read_seams(pair)[index]
        try:
            _validate_seam(seam, source, target)
        except ValueError as exc:
            return _fail(self, exc)
        _select_chain(source, seam["a"])
        _select_chain(target, seam["b"])
        told(self).report({"INFO"}, iface_("Selected seam '{name}'").format(name=seam["name"]))
        return {"FINISHED"}


# Tooltip of each Set Ease button: the panel draws them as icons without words.
_EASE_TIPS = {
    "uniform": lambda: tip_("Ease Uniform: spread the extra length of the longer run evenly along the seam"),
    "middle": lambda: tip_("Ease Middle: gather the extra length at the middle of the seam"),
    "start": lambda: tip_("Ease Start: gather the extra length at the start of the seam"),
    "end": lambda: tip_("Ease End: gather the extra length at the end of the seam"),
}


# [node] seam.ease, seam.ease_power
# [feature] op:object.tailor_set_ease
@refuse_when_unavailable
class OBJECT_OT_TailorSetEase(_SeamOperator):
    """Choose where the extra length of the longer run is gathered along the seam"""

    bl_idname = "object.tailor_set_ease"
    bl_label = "Set Ease"

    @classmethod
    def description(cls, context, properties):
        return _EASE_TIPS.get(properties.ease, _EASE_TIPS["uniform"])()

    # [feature] prop:OBJECT_OT_TailorSetEase.ease
    ease: EnumProperty(  # pyright: ignore
        name="Ease", items=_EASE_ITEMS, default="uniform",
        description="Where the extra length of the longer run is gathered",
    )
    # [feature] prop:OBJECT_OT_TailorSetEase.power
    power: FloatProperty(  # pyright: ignore
        name="Strength", default=2.0, min=1.0, soft_max=6.0,
        description="How sharply the ease gathers; 1 is the same as Uniform",
    )

    def execute(self, context):
        found = _resolve_target(self, context)
        if found is None:
            return {"CANCELLED"}
        pair, index = found
        try:
            update_seam(context.scene, pair, index, ease=self.ease, ease_power=self.power)
        except ValueError as exc:
            return _fail(self, exc)
        # [feature] msg:OBJECT_OT_TailorSetEase.ease_of_seam_is_now
        self.report({"INFO"}, iface_("Ease of seam '{name}' is now {mode}").format(
            name=read_seams(pair)[index]["name"], mode=self.ease))
        return {"FINISHED"}


# [node] seam.auto_notches
# [feature] op:object.tailor_auto_notch
@refuse_when_unavailable
class OBJECT_OT_TailorAutoNotch(_SeamOperator):
    """Put a notch at each pair of corresponding corners of the seam's two runs, or at the middle when neither has a corner"""

    bl_idname = "object.tailor_auto_notch"
    bl_label = "Notch Corners"

    # [feature] prop:OBJECT_OT_TailorAutoNotch.corner_degrees
    corner_degrees: FloatProperty(  # pyright: ignore
        name="Corner Angle", default=35.0, min=5.0, max=170.0,
        description="A vertex where the edges turn by at least this many degrees is a corner",
    )

    def execute(self, context):
        found = _resolve_target(self, context)
        if found is None:
            return {"CANCELLED"}
        pair, index = found
        try:
            given = self.corner_degrees if self.properties.is_property_set("corner_degrees") else None
            count = auto_notch_seam(context.scene, pair, index, given)
        except ValueError as exc:
            return _fail(self, exc)
        if not count:
            # [feature] msg:OBJECT_OT_TailorAutoNotch.the_two_runs_do_not_have
            self.report({"WARNING"}, iface_(
                "The two runs do not have the same corners; no notch was added"
            ))
            return {"CANCELLED"}
        # [feature] msg:OBJECT_OT_TailorAutoNotch.notches_on_seam
        self.report({"INFO"}, iface_("{count} notches on seam '{name}'").format(
            count=count, name=read_seams(pair)[index]["name"]))
        return {"FINISHED"}


# [node] seam.fold_angle, seam.fold_side
# [feature] op:object.tailor_flip_fold
@refuse_when_unavailable
class OBJECT_OT_TailorFlipFold(_SeamOperator):
    """Fold the seam to the other side"""

    bl_idname = "object.tailor_flip_fold"
    bl_label = "Flip Fold"

    def execute(self, context):
        found = _resolve_target(self, context)
        if found is None:
            return {"CANCELLED"}
        pair, index = found
        try:
            flip_fold(context.scene, pair, index)
        except ValueError as exc:
            return _fail(self, exc)
        return {"FINISHED"}


_WELD_ITEMS = (
    ("STITCH", "Stitch", ""),
    ("START", "Weld", ""),
    ("CLOSED", "When Closed", ""),
)
_WELD_TIPS = {
    "STITCH": lambda: tip_("Sew this seam. The two edges can slide along each other by about the contact gap"),
    "START": lambda: tip_("Make the two edges one cloth from the start, so that they cannot slide. "
                          "They must be divided alike and start together"),
    "CLOSED": lambda: tip_("Sew this seam first, and make it one cloth once it has closed. "
                           "Both edges must be divided alike"),
}


# [node] seam.welded
# [feature] op:object.tailor_weld_seam
@refuse_when_unavailable
class OBJECT_OT_TailorWeldSeam(_SeamOperator):
    """How the solver holds the seam: stitched, welded from the start, or welded once it has closed"""

    bl_idname = "object.tailor_weld_seam"
    bl_label = "Weld"

    # [feature] prop:OBJECT_OT_TailorWeldSeam.when
    when: EnumProperty(  # pyright: ignore
        name="Weld", items=_WELD_ITEMS, default="START",
        description="When the two edges become one",
    )

    @classmethod
    def description(cls, context, properties):
        return _WELD_TIPS[properties.when]()

    def execute(self, context):
        found = _resolve_target(self, context)
        if found is None:
            return {"CANCELLED"}
        pair, index = found
        try:
            update_seam(context.scene, pair, index, welded=self.when == "START", joins=self.when == "CLOSED")
        except ValueError as exc:
            return _fail(self, exc)
        return {"FINISHED"}


def _fold_text(degrees) -> str:
    return f"{degrees:.0f}\u00b0"


# [node] seam.fold_angle
# [feature] op:object.tailor_fold_from_pose
@refuse_when_unavailable
class OBJECT_OT_TailorFoldFromPose(_SeamOperator):
    """Set Fold to the angle the two pieces have along the seam in the start pose"""

    bl_idname = "object.tailor_fold_from_pose"
    bl_label = "Fold from Start Pose"

    def execute(self, context):
        found = _resolve_target(self, context)
        if found is None:
            return {"CANCELLED"}
        pair, index = found
        try:
            fold, low, high = fold_from_pose(context.scene, pair, index)
        except ValueError as exc:
            return _fail(self, exc)
        name = read_seams(pair)[index]["name"]
        if fold_varies(fold, low, high):
            # [feature] msg:OBJECT_OT_TailorFoldFromPose.fold_of_seam_is_the_mean
            self.report({"WARNING"}, iface_(
                "Fold of seam '{name}' is {fold}, the mean: it goes from {low} to {high} along the seam"
            ).format(name=name, fold=_fold_text(fold), low=_fold_text(low), high=_fold_text(high)))
            return {"FINISHED"}
        # [feature] msg:OBJECT_OT_TailorFoldFromPose.fold_of_seam_is_now
        self.report({"INFO"}, iface_("Fold of seam '{name}' is now {fold}").format(
            name=name, fold=_fold_text(fold)))
        return {"FINISHED"}


# [node] action.bring_pieces_together
# [feature] op:object.tailor_bring_together
@refuse_when_unavailable
class OBJECT_OT_TailorBringTogether(SteppedOperator, _SeamOperator):
    """Move piece A so its seam starts at the solver's safe gap from piece B, round the figure when it lies between"""

    bl_idname = "object.tailor_bring_together"
    bl_label = "Bring Pieces Together"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        from .cleaning_ops import poll_mesh_edit

        # Round a figure it writes the vertices.
        return poll_mesh_edit(cls) and super().poll(context)

    def steps(self, context, job):
        last_brought.clear()
        found = _resolve_target(self, context)
        if found is None:
            return {"CANCELLED"}
        pair, index = found
        try:
            done = yield from bring_steps(context.scene, pair, index, job)
        except ValueError as exc:
            last_brought["refused"] = exc.args[0]
            return _fail(told(self), exc)
        last_brought["done"] = done
        if done["arranged"]:
            level = "WARNING" if done["worst"] or done["crumpled"] else "INFO"
            told(self).report({level}, done["said"])
            return {"FINISHED"}
        done["said"] = iface_("Moved '{name}' to a gap of {gap:.4g} from the seam").format(
            name=done["moved"], gap=done["keep_gap"])
        # [feature] msg:OBJECT_OT_TailorBringTogether.moved_to_a_gap_of_from
        told(self).report({"INFO"}, iface_("Moved '{name}' to a gap of {gap:.4g} from the seam").format(
            name=done["moved"], gap=done["keep_gap"]))
        return {"FINISHED"}


# [node] action.suggest_seams
# [feature] op:object.tailor_find_seams
@refuse_when_unavailable
class OBJECT_OT_TailorFindSeams(SteppedOperator, Operator):
    """Find the boundary runs of the cloth pieces that belong together, and sew them when asked"""

    bl_idname = "object.tailor_find_seams"
    bl_label = "Find Seams"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_TailorFindSeams.min_score
    min_score: FloatProperty(  # pyright: ignore
        name="Min Score", default=0.6, min=0.0, max=1.0,
        description="Lowest score, 0 to 1, of a seam to suggest",
    )
    # [feature] prop:OBJECT_OT_TailorFindSeams.max_ease_percent
    max_ease_percent: FloatProperty(  # pyright: ignore
        name="Max Ease %", default=10.0, min=0.0, soft_max=50.0,
        description="Longest difference, in percent, between the two runs of a seam",
    )
    # [feature] prop:OBJECT_OT_TailorFindSeams.sew
    sew: BoolProperty(  # pyright: ignore
        name="Sew", default=False,
        description="Sew every seam found but those whose ties run through a body; off only reports them",
    )

    @classmethod
    def poll(cls, context):
        return _poll(cls)

    def steps(self, context, job):
        try:
            found = yield from suggest_seams_steps(
                context.scene, _selection_objects(context),
                min_score=self.min_score, max_ease_percent=self.max_ease_percent, job=job)
        except ValueError as exc:
            return _fail(told(self), exc)
        if not found:
            # [feature] msg:OBJECT_OT_TailorFindSeams.no_matching_runs_found_lower_min
            told(self).report({"INFO"}, iface_("No matching runs found; lower Min Score or raise Max Ease %"))
            return {"FINISHED"}
        if not self.sew:
            # [feature] msg:OBJECT_OT_TailorFindSeams.found_seams_best_to_with_ease
            told(self).report({"INFO"}, iface_(
                "Found {count} seams, best '{a}' to '{b}' with ease {ease}; turn on Sew to sew them"
            ).format(count=len(found), a=found[0]["object_a"], b=found[0]["object_b"],
                     ease=_ease_text(found[0]["ease_percent"])))
            return {"FINISHED"}
        found = [item for item in found if not item["through_body"]]
        sewn, refused = yield from sew_found_steps(context.scene, found, job)
        for reason in refused:
            told(self).report({"WARNING"}, reason)
        # [feature] msg:OBJECT_OT_TailorFindSeams.sewed_of_found_seams
        told(self).report({"INFO"}, iface_("Sewed {sewn} of {count} found seams").format(
            sewn=len(sewn), count=len(found)))
        return {"FINISHED" if sewn else "CANCELLED"}


# [node] action.rebuild_seams
# [feature] op:object.tailor_rebuild_seams
@refuse_when_unavailable
class OBJECT_OT_TailorRebuildSeams(Operator):
    """Rebuild the stitch of the pair from its seams, after the pieces moved or changed shape"""

    bl_idname = "object.tailor_rebuild_seams"
    bl_label = "Rebuild Seams"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_TailorRebuildSeams.pair_index
    pair_index: IntProperty(  # pyright: ignore
        name="Pair", default=-1, options={"HIDDEN"},
        description="The merge pair; -1 for the selected one",
    )

    @classmethod
    def poll(cls, context):
        return _poll(cls)

    def execute(self, context):
        state = _state(context.scene)
        index = self.pair_index if self.pair_index >= 0 else state.merge_pairs_index
        if not 0 <= index < len(state.merge_pairs):
            # [feature] msg:OBJECT_OT_TailorRebuildSeams.no_merge_pair_selected
            self.report({"ERROR"}, iface_("No merge pair selected"))
            return {"CANCELLED"}
        pair = state.merge_pairs[index]
        if not read_seams(pair):
            # [feature] msg:OBJECT_OT_TailorRebuildSeams.this_pair_has_no_seams
            self.report({"ERROR"}, iface_("This pair has no seams"))
            return {"CANCELLED"}
        try:
            rebuild_pair(context.scene, pair)
        except ValueError as exc:
            return _fail(self, exc)
        self.report({"INFO"}, iface_("Rebuilt {count} seams").format(
            count=len(read_seams(pair))))
        return {"FINISHED"}


# [node] action.flatten_to_pattern
# [feature] op:object.tailor_flatten
@refuse_when_unavailable
class OBJECT_OT_TailorFlatten(SteppedOperator, Operator):
    """Lay the active piece flat with as little stretch as possible and write it to a UV map, for a flat pattern. The map is overwritten"""

    bl_idname = "object.tailor_flatten"
    bl_label = "Flatten to Pattern"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_TailorFlatten.uv_map
    uv_map: StringProperty(  # pyright: ignore
        name="UV Map", default="UVMap",
        description="The UV map to write, in meters",
    )

    @classmethod
    def poll(cls, context):
        from .flatten_ops import last_flattened

        return _poll(cls) and ("asked" in last_flattened or selection.active_object(context) is not None)

    def steps(self, context, job):
        from .flatten_ops import flatten_steps, last_flattened

        asked = last_flattened.get("asked")
        last_flattened.clear()
        obj = selection.active_object(context) if asked is None else bpy.data.objects.get(asked)
        try:
            worst = yield from flatten_steps(context.scene, obj, self.uv_map)
        except ValueError as exc:
            last_flattened["refused"] = exc.args[0]
            return _fail(told(self), exc)
        except Exception as exc:
            last_flattened["error"] = exc
            raise
        last_flattened["worst"] = worst
        # [feature] msg:OBJECT_OT_TailorFlatten.laid_flat_in_worst_stretch
        told(self).report({"INFO"}, iface_("Laid '{name}' flat in '{map}': worst stretch {worst}").format(
            name=obj.name, map=self.uv_map, worst=f"{worst:.1f}%"))
        return {"FINISHED"}


classes = (
    OBJECT_OT_TailorFlatten,
    OBJECT_OT_TailorSewSelected,
    OBJECT_OT_TailorRemoveSeam,
    OBJECT_OT_TailorReverseSeam,
    OBJECT_OT_TailorSetPleated,
    OBJECT_OT_TailorAddNotch,
    OBJECT_OT_TailorClearNotches,
    OBJECT_OT_TailorSelectSeam,
    OBJECT_OT_TailorRebuildSeams,
    OBJECT_OT_TailorSetEase,
    OBJECT_OT_TailorAutoNotch,
    OBJECT_OT_TailorFlipFold,
    OBJECT_OT_TailorWeldSeam,
    OBJECT_OT_TailorFoldFromPose,
    OBJECT_OT_TailorBringTogether,
    OBJECT_OT_TailorFindSeams,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    from ..ui.dynamics.utils import unregister_classes

    unregister_classes(classes)
