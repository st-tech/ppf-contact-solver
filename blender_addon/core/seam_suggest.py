# File: seam_suggest.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Find seams: propose which boundary runs of which pieces belong together.
#
# A pattern-maker matches the edges of two panels by length (within the ease
# the cloth can take), by their shape (the same corners at the same places)
# and by where the panels lie. This scores every pair of boundary runs of
# different pieces that way and hands back the best, each run used once.
# Pure numpy, no Blender: mesh_ops/seam_ops.py reads the meshes and calls it.

from __future__ import annotations

import math

import numpy as np

from . import seam as _seam
from .stepped import drain

# Weights of the score; they sum to 1.
W_LENGTH = 0.55
W_SHAPE = 0.30
W_NEAR = 0.15
# An ease beyond this is no match at all.
MAX_EASE_PERCENT = 15.0


def boundary_runs(edges, positions, corner_deg=35.0):
    """The sewable runs of a piece: its boundary *edges* (vertex pairs)
    chained, then cut at every corner of *corner_deg* degrees or more, so a
    panel's sides come out one by one. *positions*: the piece's world vertex
    positions. Returns ``[{"vertices": [...], "length": float}, ...]``; a loop
    with no corner is left whole and flagged ``"closed": True``."""
    pos = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    out = []
    for verts, closed in _seam.chains_from_edges(edges):
        pts = pos[verts]
        if closed:
            # Turn the loop to start at a corner, so it can be cut there.
            ring = np.vstack([pts[-1:], pts, pts[:1]])
            corners = [p - 1 for p in _seam.corner_positions(ring, corner_deg)]
            if not corners:
                out.append({"vertices": [int(v) for v in verts], "closed": True,
                            "length": _seam.chain_length(np.vstack([pts, pts[:1]]))})
                continue
            k = corners[0]
            verts = verts[k:] + verts[:k] + [verts[k]]
            pts = pos[verts]
        cuts = [0] + _seam.corner_positions(pts, corner_deg) + [len(verts) - 1]
        for lo, hi in zip(cuts[:-1], cuts[1:]):
            if hi > lo:
                run = verts[lo:hi + 1]
                out.append({"vertices": [int(v) for v in run], "closed": False,
                            "length": _seam.chain_length(pos[run])})
    return out


class _Run:
    """What scoring needs of one run, read either way round, computed once.
    *cut* is the run on the flat pattern its piece is cut from, which gives the
    length and the corners; without one the placed *points* do."""

    def __init__(self, points, corner_deg, cut=None):
        self.points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        self.cut = (self.points if cut is None
                    else np.asarray(cut, dtype=np.float64).reshape(-1, 3))
        self.corner_deg = corner_deg
        self.length = _seam.chain_length(self.cut)
        self.ends = (self.points[0], self.points[-1]) if len(self.points) else ()
        self._ways: dict = {}

    def way(self, reverse):
        """``(points, length, corners, fractions)`` in that direction, the
        last three along the cut."""
        found = self._ways.get(reverse)
        if found is None:
            pts, cut = self.points, self.cut
            if reverse:
                pts, cut = pts[::-1], cut[::-1]
            found = self._ways[reverse] = (
                pts,
                _seam.chain_length(cut) if reverse else self.length,
                _seam.corner_positions(cut, self.corner_deg),
                _seam.arc_fractions(cut),
            )
        return found


def _shape_score(a, b):
    """1 when both runs have the same corners at the same fractions of their
    length (a straight pair counts as alike), falling to 0 as the corner
    counts or places differ. *a*, *b*: ``_Run.way`` results."""
    ca, cb = a[2], b[2]
    if not ca and not cb:
        return 1.0
    if len(ca) != len(cb):
        return 0.0
    return float(max(0.0, 1.0 - 4.0 * np.abs(a[3][ca] - b[3][cb]).max()))


def _length_between(a, b):
    """``np.linalg.norm(a - b)``, without what that looks at first."""
    d = a - b
    return math.sqrt(d.dot(d))


def _ease(run_a, run_b):
    """``(ease_percent, reverse, a, b, ends)``: B read in the direction that meets
    A's ends (``seam.should_reverse``), and how far apart they are then, added up."""
    (a0, a1), (b0, b1) = run_a.ends, run_b.ends
    ends, crossed = _length_between(a0, b0) + _length_between(a1, b1), _length_between(a0, b1) + _length_between(a1, b0)
    reverse = crossed < ends
    a, b = run_a.way(False), run_b.way(reverse)
    ease = 100.0 * (a[1] - b[1]) / b[1] if b[1] > 0.0 else 0.0
    return ease, reverse, a, b, crossed if reverse else ends


def _score(ease, a, b, ends):
    length = max(a[1], b[1], 1e-12)
    ends = ends / 2.0
    length_score = max(0.0, 1.0 - abs(ease) / MAX_EASE_PERCENT)
    near_score = float(1.0 / (1.0 + ends / length))
    score = (W_LENGTH * length_score + W_SHAPE * _shape_score(a, b)
             + W_NEAR * near_score)
    return float(score)


def score_pair(points_a, points_b, corner_deg=35.0, cut_a=None, cut_b=None):
    """Score two runs for sewing, ``(score, ease_percent, reverse)``. The
    score is 0 to 1; B is read in the direction that meets A's ends. *cut_a*
    and *cut_b* are the runs on the flat patterns the pieces are cut from, for
    their lengths and corners; the placed points otherwise."""
    ease, reverse, a, b, ends = _ease(
        _Run(points_a, corner_deg, cut_a), _Run(points_b, corner_deg, cut_b))
    return _score(ease, a, b, ends), float(ease), bool(reverse)


def suggest(pieces, min_score=0.6, max_ease_percent=10.0, min_length=0.0,
            corner_deg=35.0):
    """:func:`suggest_steps` run to its end."""
    return drain(suggest_steps(pieces, min_score, max_ease_percent, min_length, corner_deg))


def suggest_steps(pieces, min_score=0.6, max_ease_percent=10.0, min_length=0.0,
                  corner_deg=35.0):
    """The seams worth sewing among *pieces*.

    *pieces*: ``[{"name": str, "runs": [{"vertices": [...], "points": (n, 3),
    "closed": bool}, ...]}, ...]`` (runs as ``boundary_runs`` gives, plus their
    world ``points``, and ``cut``, the same vertices on the flat pattern, for a
    piece cut from one). Open runs of different pieces are paired when the ease
    is within *max_ease_percent* and the score reaches *min_score*; runs shorter
    than *min_length* are left out. Best first; each run is used by at most one
    suggestion. Returns ``[{"object_a", "vertices_a", "object_b",
    "vertices_b", "score", "ease_percent", "reverse", "length_a",
    "length_b"}, ...]``. It yields how much is done, from 0 to 1.
    """
    facts = [[_Run(r["points"], corner_deg, r.get("cut")) for r in p["runs"]]
             for p in pieces]
    cands = []
    for i, pa in enumerate(pieces):
        for j in range(i + 1, len(pieces)):
            yield (i + (j - i) / (len(pieces) - i)) / len(pieces)
            pb = pieces[j]
            for ia, ra in enumerate(pa["runs"]):
                for ib, rb in enumerate(pb["runs"]):
                    if ra.get("closed") or rb.get("closed"):
                        continue
                    run_a, run_b = facts[i][ia], facts[j][ib]
                    if len(run_a.points) < 2 or len(run_b.points) < 2:
                        continue
                    la, lb = run_a.length, run_b.length
                    if min(la, lb) <= 0.0 or min(la, lb) < min_length:
                        continue
                    ease, reverse, a, b, ends = _ease(run_a, run_b)
                    if abs(ease) > max_ease_percent:
                        continue
                    score = _score(ease, a, b, ends)
                    if score < min_score:
                        continue
                    cands.append((score, i, ia, j, ib, float(ease), bool(reverse), la, lb))
    cands.sort(key=lambda c: (-c[0], c[1], c[2], c[3], c[4]))
    used, out = set(), []
    for score, i, ia, j, ib, ease, reverse, la, lb in cands:
        if (i, ia) in used or (j, ib) in used:
            continue
        used.update(((i, ia), (j, ib)))
        out.append({
            "object_a": pieces[i]["name"],
            "vertices_a": [int(v) for v in pieces[i]["runs"][ia]["vertices"]],
            "object_b": pieces[j]["name"],
            "vertices_b": [int(v) for v in pieces[j]["runs"][ib]["vertices"]],
            "score": round(score, 4),
            "ease_percent": round(ease, 3),
            "reverse": reverse,
            "length_a": la,
            "length_b": lb,
        })
    return out
