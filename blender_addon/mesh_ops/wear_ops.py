# File: mesh_ops/wear_ops.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# How worn the finished view is, for its materials to read. The measure is taken
# from the fetched frames (``core.wear``) on the pieces joined along their seams, so
# nothing has to be painted. It is kept on the mesh of the view and taken again only
# when the frames or the pieces are others. The setting only scales it.

import hashlib
import os

import bpy  # pyright: ignore
import numpy as np

from ..core import pc2, wear
from ..core.numpy_mesh_utils import unique_pairs
from ..i18n.text import iface_
from . import finished_ops, seam_ops

NAME = "Wear"
# What a material reads, on the points: from 1, pale, to -1, kept dark.
WEAR = "ppf_wear"
# On the view: which frames its measure is of, and why it has none.
_OF, _WHY = "ppf_wear_of", "ppf_wear_missing"
# At most so many frames, spread over all that are fetched.
_FRAMES = 60
# In meters: a frame counts from when most of the seams have closed to this.
_SHUT = 0.004
# Seams and cut edges are thicker and rub first: how much, and how near to one (as
# ``finished_ops.SEAM_NEAR`` tells it).
_EDGE, _BESIDE = 0.6, 0.8

# The last measures, ``{digest: values}``: a view made again has the same.
_last_measured: dict = {}


def wear_nodes():
    """The group that tells each point its wear, times the setting."""
    n = finished_ops._Nodes("Finished View Wear")
    whole = n.socket("INPUT").outputs[0]
    end = n.socket("OUTPUT")
    much = n.add("ShaderNodeValue")
    much.name = NAME
    near = n.math("MAXIMUM", *(n.named(name, "FLOAT") for name in (finished_ops.SEAM_NEAR, finished_ops.EDGE_NEAR)))
    value = n.math("ADD", n.named(finished_ops.WORN, "FLOAT"), n.times(_EDGE, n.ramp(near, _BESIDE, 1.0)))
    value = n.math("MAXIMUM", n.math("MINIMUM", value, 1.0), -1.0)
    n.group.links.new(n.store(whole, WEAR, n.times(value, much.outputs[0]), "FLOAT", "POINT"), end.inputs[0])
    return n.group


def _files(pieces) -> list:
    """The file with the frames of each of *pieces*, as ``(path, frames)``. Empty when one has none."""
    out = []
    for obj, points, _faces in pieces:
        key = pc2.object_pc2_key_readonly(obj) if obj is not None else ""
        path = pc2.get_pc2_path(key) if key else ""
        if not path or not os.path.exists(path) or pc2.read_pc2_n_verts(path) != points or len(obj.data.vertices) != points:
            return []
        out.append((path, pc2.read_pc2_frame_count(path)))
    return out if all(count for _path, count in out) else []


def _joined_cloth(pieces, flats, seam, inward):
    """``(cloth, one, count)``: the pieces joined at their seam points *seam*, and the
    joined point of each vertex. *inward*: the numbers of the pieces that look in."""
    start = np.cumsum([0] + [len(flat) for flat in flats])
    one = np.where(seam > 0, seam, seam.max() + 1 + np.arange(len(seam)))
    _all, one = np.unique(one, return_inverse=True)
    edges, lengths, triangles = [], [], []
    for k, ((obj, *_counts), flat) in enumerate(zip(pieces, flats)):
        mesh = obj.data
        pairs = np.empty(2 * len(mesh.edges), dtype=np.int32)
        mesh.edges.foreach_get("vertices", pairs)
        pairs = pairs.reshape(-1, 2)
        lengths.append(np.linalg.norm(flat[pairs[:, 0]] - flat[pairs[:, 1]], axis=1))
        edges.append(pairs + start[k])
        mesh.calc_loop_triangles()
        three = np.empty(3 * len(mesh.loop_triangles), dtype=np.int32)
        mesh.loop_triangles.foreach_get("vertices", three)
        triangles.append(three.reshape(-1, 3)[:, ::-1 if k in inward else 1] + start[k])
    edges, lengths = np.sort(one[np.concatenate(edges)], axis=1), np.concatenate(lengths)
    apart = edges[:, 0] != edges[:, 1]
    edges, first = unique_pairs(edges[apart], return_index=True)
    parts = np.zeros(one.max() + 1, dtype=int)
    parts[one] = np.repeat(np.arange(len(flats)), np.diff(start))
    return wear.Cloth(edges, lengths[apart][first], one[np.concatenate(triangles)], parts), one


def _measured(pieces, files, flats, seam, inward) -> np.ndarray:
    """The wear of each vertex of *pieces* by their frames, or nothing when the seams
    are open on all of them."""
    cloth, one = _joined_cloth(pieces, flats, seam, inward)
    count = np.bincount(one)
    sewn = count[one] > 1
    places = [np.array(obj.matrix_world, dtype=np.float32) for obj, *_counts in pieces]

    def heights():
        for frame in wear.chosen(min(frames for _path, frames in files), _FRAMES):
            points = np.concatenate([
                pc2.read_pc2_frame(path, int(frame), len(flat)) @ place[:3, :3].T + place[:3, 3]
                for (path, _frames), flat, place in zip(files, flats, places)])
            joined = np.stack([np.bincount(one, points[:, x]) / count for x in range(3)], axis=1)
            open_ = np.linalg.norm(points - joined[one], axis=1)[sewn] > _SHUT
            if not open_.size or open_.mean() < 0.1:
                yield wear.stands_out(cloth, joined)

    try:
        return wear.worn(heights())[one]
    except ValueError:
        return np.zeros(0, dtype=np.float32)


def kept(view) -> dict:
    """What *view* has measured, for the view made in its place (:func:`put_back`)."""
    if view is None or finished_ops.WORN not in view.data.attributes or not view.get(_OF):
        return {}
    values = np.empty(len(view.data.vertices), dtype=np.float32)
    view.data.attributes[finished_ops.WORN].data.foreach_get("value", values)
    pieces = finished_ops._viewed(view)
    ends = np.cumsum([points for _obj, points, _faces in pieces])
    return {obj: part for (obj, *_counts), part in zip(pieces, np.split(values, ends[:-1])) if obj is not None}


def put_back(view, values) -> None:
    """Give *view* the measure *values* of :func:`kept`, if it is of all its pieces."""
    pieces = finished_ops._viewed(view)
    if values and all(len(values.get(obj, ())) == points for obj, points, _faces in pieces):
        finished_ops._keep(view, finished_ops.WORN, [values[obj] for obj, *_counts in pieces])
        view[_OF] = "kept"


def renew(scene, view) -> None:
    """Take the measure of *view* if its frames are others than those it has. Without
    any frame it keeps the one it has, as after the animation was baked."""
    if finished_ops.WORN not in view.data.attributes:          # a view of an older version
        view[_WHY] = "old"
        return
    pieces = finished_ops._viewed(view)
    files = _files(pieces)
    if not files:
        if view.get(_OF, "") == "":
            view[_WHY] = "frames"
        return
    flats = [seam_ops._piece_arrays(scene, obj)[1] for obj, *_counts in pieces]
    seam = np.empty(len(view.data.vertices), dtype=np.int32)
    view.data.attributes[finished_ops._POINT].data.foreach_get("value", seam)
    inward = finished_ops.inward_pieces(view)
    stats = [(os.stat(path).st_size, os.stat(path).st_mtime_ns, frames) for path, frames in files]
    told = hashlib.blake2b(repr((inward, stats)).encode(), digest_size=16)
    for array in (seam, *flats, *(np.array(obj.matrix_world) for obj, *_counts in pieces)):
        told.update(np.ascontiguousarray(array))
    told = told.hexdigest()
    if view.get(_OF) == told:
        return
    if told not in _last_measured:
        while len(_last_measured) >= 4:
            del _last_measured[next(iter(_last_measured))]
        _last_measured[told] = _measured(pieces, files, flats, seam, inward)
    values = _last_measured[told]
    finished_ops._keep(view, finished_ops.WORN, [values if len(values) else np.zeros(len(seam))])
    view[_OF], view[_WHY] = told, "" if len(values) else "open"


def renew_all() -> None:
    """Take the measure anew of every view that shows wear, after a fetch."""
    for scene in bpy.data.scenes:
        for view in finished_ops.finished_views(scene):
            if view.library is None and view.ppf_finished.wear > 0.0:
                renew(scene, view)


def missing(view) -> str:
    """Why the wear of *view* shows no creases, or ""."""
    if view.ppf_finished.wear <= 0.0:
        return ""
    return {"frames": iface_("No frames yet: only the edges are worn"),
            "open": iface_("The seams are open on every frame: only the edges are worn"),
            "old": iface_("Make the finished view again to show wear")}.get(view.get(_WHY, ""), "")
