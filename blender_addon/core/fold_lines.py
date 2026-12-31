# File: fold_lines.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Fold lines inside a piece: edges of its mesh that rest at an angle of their
# own, as a pleat, a pressed crease or a turned lapel. The angle is in degrees,
# 0 for no fold line, positive toward the side the face normals point to, as the
# fold of a seam (``seam_fold.py``). It is held on the mesh itself, one value an
# edge (``mesh_ops/fold_ops.py``), so it follows the edges when points are added
# or removed.
#
# numpy only, no Blender.

import numpy as np

from . import seam_fold
from .float_text import decimal_floats

# The attribute of the mesh that holds the angles, on its edges. The finished
# view reads it by this name.
ATTRIBUTE = "ppf_fold_angle"
LIMIT = seam_fold.LIMIT
# Why an edge cannot hold a fold line; 0 when it can.
OPEN, CROWDED, TURNED = 1, 2, 3


def edge_keys(edges, count):
    """One number for each of the edges ``(N, 2)``, whichever way it runs.
    *count* is how many vertices the mesh has."""
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    return edges.min(axis=1) * count + edges.max(axis=1)


def beside(edges, loop_points, following, face, count):
    """``(faces, ways, issue)`` of *edges* ``(N, 2)``.

    ``faces`` ``(N, 2)`` are the two faces at each edge, ``ways`` is 1 where
    the first of them goes round along the edge as given and -1 where against
    it. ``issue`` is 0 for an edge that can fold, ``OPEN`` for one with fewer
    than two faces, ``CROWDED`` for one with more, and ``TURNED`` where the two
    faces point to opposite sides. The first three arguments after the edges
    are those of ``seam_fold.next_corner``."""
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    loop_points = np.asarray(loop_points, dtype=np.int64)
    wanted = edge_keys(edges, count)
    # The corners whose side runs between two vertices of the edges: few of a mesh.
    near = np.zeros(count, dtype=bool)
    near[edges] = True
    order = np.flatnonzero(near[loop_points] & near[following])
    keys = edge_keys(np.stack([loop_points[order], following[order]], axis=1), count)
    ours = np.isin(keys, wanted)
    order, keys = order[ours], keys[ours]
    ranked = np.argsort(keys, kind="stable")
    order, held = order[ranked], keys[ranked]
    first = np.searchsorted(held, wanted, side="left")
    found = np.searchsorted(held, wanted, side="right") - first
    issue = np.select([found < 2, found > 2], [OPEN, CROWDED], 0)
    faces = np.full((len(edges), 2), -1, dtype=np.int64)
    ways = np.zeros(len(edges), dtype=np.int64)
    two = np.flatnonzero(found == 2)
    a, b = order[first[two]], order[first[two] + 1]
    faces[two] = np.stack([face[a], face[b]], axis=1)
    ways[two] = np.where(loop_points[a] == edges[two, 0], 1, -1)
    # Two faces that point one way go round their shared edge in opposite ways.
    issue[two[loop_points[a] == loop_points[b]]] = TURNED
    return faces, ways, issue


def lines(edges, angles) -> list:
    """The fold lines as ``[(vertices, angle), ...]``: runs of connected edges
    that rest at one angle, a closed run with its first vertex again at the end.
    An angle is the short decimal that is stored again as the same float."""
    from .seam import chains_from_edges

    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    angles = np.asarray(angles, dtype=np.float64)
    out = []
    for angle in np.unique(angles).tolist():
        for run, closed in chains_from_edges([tuple(e) for e in edges[angles == angle].tolist()]):
            out.append((list(run) + list(run[:1] if closed else ()), decimal_floats(angle)))
    return out


def run_edges(runs) -> list:
    """The edges ``(i, j)`` of *runs*, each a list of vertices in order."""
    return [(int(i), int(j)) for run in runs for i, j in zip(run[:-1], run[1:])]


def runs_text(runs) -> str:
    """*runs* as the text ``set_fold_lines`` takes: "0, 1, 2; 7, 8"."""
    return "; ".join(", ".join(map(str, run)) for run in runs)


def mark(points, run, centers, way, angle):
    """The arc that shows which way a line folds (``seam_fold.mark``), at the
    middle edge of *run*. *centers* are the middles of the two faces there and
    *way* is that of the first."""
    k = (len(run) - 1) // 2
    step = np.asarray(run[k:k + 2])
    _, away, front = seam_fold.frames(points, step, centers[:1], [way])
    lengths = np.linalg.norm(np.diff(points[np.asarray(run)], axis=0), axis=1)
    # Beside a narrow strip of cloth, as between two pleats, a small arc.
    wide = 2.0 * float(np.linalg.norm(centers - points[step].mean(axis=0), axis=1).max())
    radius = max(min(0.15 * float(lengths.sum()), 4.0 * wide), wide)
    return seam_fold.mark(points[step].mean(axis=0), away[0], front[0], angle, radius)
