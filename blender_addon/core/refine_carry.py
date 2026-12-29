# File: refine_carry.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What a mesh holds, carried onto the mesh ``refine.refine`` made of it, and
# back: values of its elements, seams (``mesh_ops/seam_ops.py``) and the stored
# stitches of merge pairs. The vertices of the coarse mesh keep their numbers,
# so going back is leaving out what was added.
#
# numpy only, no Blender.

import io

import numpy as np

from . import refine
from .seam import _the_short_way

# A tie this near to the end of an edge is at the vertex there.
_AT_VERTEX = 1e-3
# Keys of a stored stitch that hold one entry a row.
_ROWS = ("ind", "w", "source_points", "target_points", "layers")


# --------------------------------------------------------------------------
# What the runs asked for
# --------------------------------------------------------------------------


def packed(face, weight, runs) -> bytes:
    """What a refined mesh keeps for the next refinement: the source triangle
    *face* and the place *weight* in it of each of its triangles, and the
    ``refine.Evidence`` of the *runs* so far."""
    rows = {"face": face, "weight": weight}
    for k, run in enumerate(runs):
        rows.update({f"face{k}": run.face, f"weight{k}": run.weight, f"area{k}": run.area, f"need{k}": run.need})
    out = io.BytesIO()
    np.savez_compressed(out, **{
        key: v.astype(np.int32 if key.startswith("face") else np.float32) for key, v in rows.items()})
    return out.getvalue()


def unpacked(held: bytes) -> tuple:
    """``(face, weight, runs)`` as :func:`packed` was given them."""
    with np.load(io.BytesIO(held), allow_pickle=False) as rows:
        def row(key):
            return rows[key].astype(np.int64 if key.startswith("face") else np.float64)

        count = sum(key.startswith("need") for key in rows.files)
        return row("face"), row("weight"), [
            refine.Evidence(row(f"face{k}"), row(f"weight{k}"), row(f"area{k}"), row(f"need{k}"))
            for k in range(count)]


def joined_runs(runs, first) -> list:
    """The runs of several pieces ``[[Evidence]]`` as runs of the joined mesh,
    where the triangles of each piece start at *first*. The latest go together:
    a piece may have been refined more often than another."""
    out = []
    for back in range(max(map(len, runs), default=0), 0, -1):
        found = [(own[-back], at) for own, at in zip(runs, first) if len(own) >= back]
        out.append(refine.Evidence(
            np.concatenate([run.face + at for run, at in found]),
            *(np.concatenate([getattr(run, key) for run, _ in found]) for key in ("weight", "area", "need"))))
    return out


def runs_on_piece(runs, face) -> list:
    """The part of each of *runs* on one piece, whose triangles are the range
    *face* of the joined mesh."""
    pieces = []
    for run in runs:
        on = (run.face >= face[0]) & (run.face < face[1])
        if on.any():
            pieces.append(refine.Evidence(run.face[on] - face[0], run.weight[on], run.area[on], run.need[on]))
    return pieces


# --------------------------------------------------------------------------
# Values of elements
# --------------------------------------------------------------------------


def _nearest(weight):
    return np.argmax(weight, axis=1)


def on_points(mesh, values, blend):
    """*values* of the source vertices for every vertex: mixed where *blend*,
    otherwise those of the vertex most of it comes from. A yes or no is yes
    only between vertices that all say yes."""
    values = np.asarray(values)
    if values.dtype == bool:
        return mesh.wholly_among(values)
    if blend:
        return mesh.on_vertices(values)
    pick = mesh.parent[np.arange(len(mesh.parent)), _nearest(mesh.weight)]
    return values[pick]


def on_corners(mesh, loops, values, blend):
    """*values* of the source face corners for the corners of the triangles, in
    turn. *loops* ``(m, 3)`` are the corners of each source triangle."""
    values = np.asarray(values)[loops]
    if blend and values.dtype != bool:
        return mesh.on_corners(values).reshape((-1,) + values.shape[2:])
    face = mesh.corner_face.ravel()
    return values[face, _nearest(mesh.corner_weight.reshape(-1, 3))]


def edge_sources(mesh, source_edges, edges):
    """The row of *source_edges* that each of *edges* lies on, or -1."""
    count = int(max(np.max(source_edges, initial=0), np.max(edges, initial=0), len(mesh.parent))) + 1
    out = np.full(len(edges), -1, dtype=np.int64)
    if not len(source_edges) or not len(edges):
        return out

    def key(pairs):
        pairs = np.asarray(pairs, dtype=np.int64)
        return pairs.min(axis=1) * count + pairs.max(axis=1)

    # An edge without a face is in no triangle and stays as it is.
    parts = np.concatenate((np.asarray(source_edges, dtype=np.int64), mesh.edge))
    held = key(np.concatenate((np.asarray(source_edges, dtype=np.int64), mesh.edge_source)))
    whole = key(source_edges)
    order = np.argsort(whole, kind="stable")
    at = np.minimum(np.searchsorted(whole[order], held), len(order) - 1)
    row = np.where(whole[order][at] == held, order[at], -1)
    parts, back = np.unique(key(parts), return_index=True)
    row = row[back]
    at = np.minimum(np.searchsorted(parts, key(edges)), len(parts) - 1)
    found = parts[at] == key(edges)
    out[found] = row[at[found]]
    return out


# --------------------------------------------------------------------------
# Seams
# --------------------------------------------------------------------------


def _along(mesh, run):
    """``(run, places, row, part)``: the vertices of *run* with the added ones
    between them, where each given one is now, and for every vertex after the
    first the edge of *run* it ends a part of and how far along that it is."""
    run = np.asarray(run, dtype=np.int64)
    pairs = np.stack((run[:-1], run[1:]), axis=1)
    edges, row = mesh.split_edges(pairs)
    held = np.bincount(row, minlength=len(pairs))
    if (held == 0).any():
        a, b = pairs[int(np.argmin(held))].tolist()
        raise ValueError(f"vertices {a} and {b} share no edge of the cloth")
    out = np.concatenate((run[:1], edges[:, 1]))
    places = np.concatenate(([0], np.cumsum(held)))
    end = pairs[row, 1][:, None]
    part = np.where(mesh.parent[edges[:, 1]] == end, mesh.weight[edges[:, 1]], 0.0).sum(axis=1)
    return out, places, row, part


def refined_seam(seam, mesh_a, mesh_b):
    """The stored *seam* on refined pieces; a piece that was not is None."""
    new = dict(seam)
    places = {}
    for side, mesh in (("a", mesh_a), ("b", mesh_b)):
        places[side] = np.arange(len(seam[side]))
        if mesh is None:
            continue
        run, places[side], row, part = _along(mesh, seam[side])
        new[side] = run.tolist()
        if f"{side}_count" in seam:
            new[f"{side}_count"] = len(mesh.parent)
        if side == "a" and "at" in seam:
            at = np.asarray(seam["at"], dtype=np.float64)
            closed = seam["b"][0] == seam["b"][-1]
            way = _the_short_way(at) if closed else at
            more = way[row] * (1.0 - part) + way[row + 1] * part
            if closed:
                more = more - np.floor(more)
            grown = np.concatenate((at[:1], more))
            grown[places["a"]] = at
            new["at"] = grown.tolist()
    new["notches"] = [[int(places["a"][i]), int(places["b"][j])] for i, j in seam["notches"]]
    return new


def coarse_seam(seam, count_a, count_b):
    """The stored *seam* on the coarse pieces, which have *count_a* and
    *count_b* vertices; None for a piece that stays as it is."""
    new = dict(seam)
    places = {}
    for side, count in (("a", count_a), ("b", count_b)):
        run = np.asarray(seam[side], dtype=np.int64)
        kept = np.ones(len(run), dtype=bool) if count is None else run < count
        if kept.sum() < 2 or not (kept[0] and kept[-1]):
            raise ValueError("it was sewn on vertices the original mesh does not have")
        places[side] = np.where(kept, np.cumsum(kept) - 1, -1)
        new[side] = run[kept].tolist()
        if count is not None and f"{side}_count" in seam:
            new[f"{side}_count"] = int(count)
        if side == "a" and "at" in seam:
            new["at"] = np.asarray(seam["at"], dtype=np.float64)[kept].tolist()
    notches = [[int(places["a"][i]), int(places["b"][j])] for i, j in seam["notches"]]
    if any(k < 0 for notch in notches for k in notch):
        raise ValueError("it has a notch at a vertex the original mesh does not have")
    new["notches"] = notches
    return new


def seam_rows(ind, w):
    """Rows of a stored stitch as ``refine.Seam`` reads them: a tie next to a
    vertex is at the vertex."""
    ind, w = np.asarray(ind, dtype=np.int64), np.asarray(w, dtype=np.float64)
    w = np.where(np.abs(w) < _AT_VERTEX, 0.0, w)
    return ind, w


# --------------------------------------------------------------------------
# Stored stitches
# --------------------------------------------------------------------------


def _sides(data):
    """How many columns of a row are the source's."""
    return len(data["ind"][0]) - 3


def grown_stitch(data, pairs, rows, weight):
    """The stored stitch *data* with a row for each of *pairs* ``(source vertex,
    target vertex)``, that lies between two of its *rows* with *weight*."""
    new = dict(data)
    if not len(pairs):
        return new
    side = _sides(data)
    new["ind"] = list(data["ind"]) + [[int(a)] * side + [int(b)] * 3 for a, b in pairs]
    one = [1.0] + [0.0] * (side - 1) + [1.0, 0.0, 0.0]
    new["w"] = list(data["w"]) + [list(one) for _ in pairs]
    for key in ("source_points", "target_points"):
        if data.get(key):
            points = np.asarray(data[key], dtype=np.float64)
            new[key] = list(data[key]) + np.einsum("rk,rki->ri", weight, points[rows]).tolist()
    if data.get("layers"):
        new["layers"] = list(data["layers"]) + [
            max(data["layers"][i], data["layers"][j]) for i, j in np.asarray(rows).tolist()]
    return new


def coarse_stitch(data, count_source, count_target):
    """The stored stitch *data* without the rows that name a vertex the coarse
    pieces do not have; None for a piece that stays as it is."""
    side = _sides(data)
    ind = np.asarray(data["ind"], dtype=np.int64)
    used = np.asarray(data["w"], dtype=np.float64) != 0.0
    kept = np.ones(len(ind), dtype=bool)
    for half, count in ((slice(0, side), count_source), (slice(side, None), count_target)):
        if count is not None:
            kept &= ~((ind[:, half] >= count) & used[:, half]).any(axis=1)
    if not kept.any():
        raise ValueError("it was snapped on vertices the original mesh does not have")
    new = dict(data)
    for key in _ROWS:
        if data.get(key):
            new[key] = [data[key][k] for k in np.flatnonzero(kept)]
    if data.get("welded_rows"):
        place = np.cumsum(kept) - 1
        new["welded_rows"] = [int(place[k]) for k in data["welded_rows"] if kept[k]]
    return new


def held_edges(edges, vertices, count):
    """Those of *edges* with both ends among *vertices*."""
    held = np.zeros(count, dtype=bool)
    held[np.asarray(vertices, dtype=np.int64)] = True
    return edges[held[edges].all(axis=1)]


def without(edges, others):
    """Those of the vertex pairs *edges* that are not among *others*, whichever
    way each is given."""
    edges = np.sort(np.asarray(edges, dtype=np.int64).reshape(-1, 2), axis=1)
    others = np.sort(np.asarray(others, dtype=np.int64).reshape(-1, 2), axis=1)
    if not len(edges) or not len(others):
        return edges
    size = int(max(edges.max(), others.max())) + 1
    return edges[~np.isin(edges @ (size, 1), others @ (size, 1))]


def triangle_edges(tri):
    return refine.edge_table(tri)[0]
