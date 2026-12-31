# File: stitch_lines.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Stitch Lines: lines of edges on a shell with a stiffness of their own, as a
# row of thread. Which edges a line runs along is held on the mesh, one line id
# an edge (``ATTRIBUTE``), so it follows the edges through later edits; the
# name and the values of each line are held on the object
# (``models/stitch_lines.py``).
#
# numpy only, no Blender.

import math

import numpy as np

from .numpy_mesh_utils import edge_vertex_indices

# The INT attribute of the mesh that holds, on each edge, its line id (0: none).
ATTRIBUTE = "ppf_stitch_line"
# Point attribute: 1 on a vertex that cutting a line added.
CUT = ".ppf_stitch_cut"

MAX_STIFFNESS = 1.0e9
MAX_SHORTEN = 0.5

# preset -> (label, stretch stiffness, bend stiffness, shortening), chosen by eye
# and by droop on a cloth of the default material.
LINE_PRESETS = {
    "TOPSTITCH": ("Topstitch", 10000.0, 10.0, 0.015),
    "GATHER": ("Gathering", 10000.0, 1.0, 0.2),
    "ELASTIC": ("Elastic", 500.0, 0.0, 0.3),
    "BONING": ("Stiffener", 10000.0, 1000.0, 0.0),
}

# Line colors, taken in turn.
COLORS = (
    (1.0, 0.35, 0.1),
    (0.1, 0.75, 1.0),
    (0.95, 0.85, 0.1),
    (0.85, 0.25, 0.9),
    (0.25, 0.9, 0.35),
    (1.0, 0.2, 0.4),
)


def checked_values(stretch, bend, shorten) -> tuple:
    """The three values of a line as floats, refused when out of range."""
    values = float(stretch), float(bend), float(shorten)
    for label, value, high in zip(
        ("stretch stiffness", "bend stiffness", "shortening"),
        values,
        (MAX_STIFFNESS, MAX_STIFFNESS, MAX_SHORTEN),
    ):
        if not (math.isfinite(value) and 0.0 <= value <= high):
            raise ValueError(f"The {label} is a number from 0 to {high:g}")
    return values


def parse_points(value) -> np.ndarray:
    """Points ``(N, 3)`` from a list of triples or from "x,y,z; x,y,z"."""
    if isinstance(value, str):
        value = [part.split(",") for part in value.replace("\n", ";").split(";") if part.strip()]
    try:
        points = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError('Points are triples, such as "0,0,0; 1,0,0"') from None
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2 or not np.isfinite(points).all():
        raise ValueError('A line needs at least two points, such as "0,0,0; 1,0,0"')
    return points


def parse_runs(value) -> list:
    """Runs of vertex numbers from a list of lists or from "0,1,2; 7,8"."""
    if isinstance(value, str):
        value = [[p for p in part.split(",") if p.strip()] for part in value.split(";") if part.strip()]
    try:
        runs = [[int(v) for v in run] for run in value]
    except (TypeError, ValueError):
        raise ValueError('Edges are runs of vertex numbers, such as "0,1,2; 7,8"') from None
    if not runs or any(len(run) < 2 for run in runs):
        raise ValueError("Each run needs at least two vertices")
    return runs


def across_cuts(mesh, edges) -> np.ndarray:
    """The edges ``(N, 2)`` with each one that a stitch line has cut across
    replaced by its parts. One that is no edge for another reason stays as it is."""
    if mesh.attributes.get(CUT) is None:
        return np.array(edges, dtype=np.int64).reshape(-1, 2)
    return np.array([part for path in _parts(mesh, edges) for part in zip(path, path[1:])],
                    dtype=np.int64).reshape(-1, 2)


def run_across_cuts(mesh, run) -> tuple:
    """``(run, places)``: the vertices of *run* with the ones a stitch line has
    added between them, and where in it each given vertex is now."""
    out, places = [int(run[0])], [0]
    for path in _parts(mesh, list(zip(run, run[1:]))):
        out += path[1:]
        places.append(len(out) - 1)
    return out, places


def _parts(mesh, edges) -> list:
    """For each edge the vertices from its one end to the other: more than two
    where a stitch line has cut it."""
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    whole = edges.tolist()
    mark = mesh.attributes.get(CUT)
    count = len(mesh.vertices)
    if mark is None or not whole or edges.min() < 0 or edges.max() >= count:
        return whole
    ends = edge_vertex_indices(mesh)
    keys = np.sort(ends, axis=1).astype(np.int64) @ (count, 1)
    known = np.isin(np.sort(edges, axis=1) @ (count, 1), keys)
    if known.all():
        return whole
    cut = np.empty(count, dtype=np.int32)
    mark.data.foreach_get("value", cut)
    beside: dict = {}
    for a, b in ends[(cut[ends] != 0).any(axis=1)].tolist():
        beside.setdefault(a, []).append(b)
        beside.setdefault(b, []).append(a)
    return [edge if there else _straight_path(mesh, beside, cut, *edge) or edge
            for edge, there in zip(whole, known.tolist())]


def _straight_path(mesh, beside, cut, a, b):
    """The vertices from *a* to *b* over cut ones that lie on the straight
    between them, or None."""
    start = np.array(mesh.vertices[a].co, dtype=np.float64)
    along = np.array(mesh.vertices[b].co, dtype=np.float64) - start
    size = float(along @ along)
    path, reached = [a], 0.0
    while size and path[-1] != b:
        best = None
        for v in beside.get(path[-1], ()):
            if v != b and not cut[v]:
                continue
            away = np.array(mesh.vertices[v].co, dtype=np.float64) - start
            t = float(away @ along) / size
            off = float(np.linalg.norm(away - t * along))
            if reached < t <= 1.0 + 1e-6 and off <= 5e-3 * size ** 0.5 and (best is None or t < best[0]):
                best = t, v
        if best is None:
            return None
        reached = best[0]
        path.append(best[1])
    return path if size else None


def thin_points(points, spacing) -> np.ndarray:
    """*points* of a densely sampled path, at least *spacing* apart, both ends kept."""
    keep = [points[0]]
    for p in points[1:-1]:
        if np.linalg.norm(p - keep[-1]) >= spacing:
            keep.append(p)
    if len(keep) > 1 and np.linalg.norm(points[-1] - keep[-1]) < 0.5 * spacing:
        keep.pop()
    keep.append(points[-1])
    return np.asarray(keep)
