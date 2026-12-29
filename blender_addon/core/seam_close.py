# File: seam_close.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# How a sewn seam is shown closed. The solver holds the two edges of a seam a
# contact distance apart, so a fetched frame has a slit along every seam. Moving
# one edge onto the other closes it, but takes the whole slit out of the row of
# cloth beside that edge, and a point where several pieces meet, each moved onto
# another's old place, stays open.
#
# Here both edges move, by the least total motion that brings every tie
# together: two vertices meet halfway, and all the vertices of one point meet in
# one place. The motion then fades out over a few rows of cloth, so no single
# row takes it. A facing or a hem is sewn to the edge it lies folded back
# behind: there the two pieces lie as close beside the seam as at it, and rows
# that followed would pass through each other, so only the edges move.
# numpy only, no Blender.

import numpy as np

from . import seam_clear

# Rows of cloth beside the seam that share its motion.
RINGS = 3
# A tie still this many times its contact distance apart is an open seam.
OPEN = 2.0
# Cosines of the angle between the two pieces of a seam: from the first on, the
# cloth beside it follows by less, and from the second on not at all.
_FOLDED = (0.5, 0.9)
_TOLERANCE = 1e-7
_MAX_STEPS = 500


def cloth_edges(face_edges, edges, count):
    """``(edges, border)``: the *edges* that have a face, and which of *count*
    vertices lie on the edge of the cloth. *face_edges* is the edge of every
    face corner, *edges* the ``(E, 2)`` vertices of the mesh's edges. An edge
    without a face is a thread, not cloth."""
    used = np.bincount(face_edges, minlength=len(edges))
    border = np.zeros(count, dtype=bool)
    border[edges[used == 1].ravel()] = True
    return edges[used > 0], border


def on_border(corners, weights, border):
    """Whether each point ``sum(weights * corners)`` lies on the border: every
    corner it uses does."""
    return (border[corners] | (np.abs(weights) < 1e-6)).all(axis=1)


def _tie_moves(points, sources, corners, weights, reach):
    """The least motion of *points* that closes the ties, as ``(N, 3)``.

    A tie up to *reach* apart closes. From there to ``OPEN * reach`` it closes
    by less and less, so that a seam that opens slowly is not seen to jump, and
    further apart it is left alone.
    """
    gap = points[sources] - (weights[:, :, None] * points[corners]).sum(axis=1)
    far = np.linalg.norm(gap, axis=1)
    left = np.clip((far / reach - 1.0) / (OPEN - 1.0), 0.0, 1.0)
    left = left * left * (3.0 - 2.0 * left)
    kept = left < 1.0
    gap, left = gap[kept], left[kept]
    index = np.concatenate([sources[kept, None], corners[kept]], axis=1)
    weight = np.concatenate([np.ones((len(gap), 1)), -weights[kept]], axis=1)
    # A tie of two vertices with softness s keeps s / (2 + s) of its gap.
    soft = (2.0 * left / (1.0 - left))[:, None]
    count, flat = len(points), index.ravel()

    def spread(pull):
        return np.stack(
            [np.bincount(flat, (weight * pull[:, axis:axis + 1]).ravel(), count)
             for axis in range(3)], axis=1)

    # Conjugate gradients. The ties can always all be closed at once (every
    # piece in one place closes them), so the repeated rows of a point that
    # several seams share do no harm.
    scale = 1.0 / ((weight * weight).sum(axis=1, keepdims=True) + soft)
    pull = np.zeros_like(gap)
    rest = gap.copy()
    ahead = scale * rest
    size = (rest * ahead).sum(axis=0)
    for _ in range(_MAX_STEPS):
        if np.abs(rest).max(initial=0.0) <= _TOLERANCE:
            break
        felt = (weight[:, :, None] * spread(ahead)[index]).sum(axis=1) + soft * ahead
        down = (ahead * felt).sum(axis=0)
        step = np.divide(size, down, out=np.zeros(3), where=down > 0.0)
        pull += step * ahead
        rest -= step * felt
        turned = scale * rest
        grown = (rest * turned).sum(axis=0)
        ahead = turned + np.divide(
            grown, size, out=np.zeros(3), where=size > 0.0) * ahead
        size = grown
    return -spread(pull)


def _following(points, seam, sources, corners, weights, edges):
    """How much the cloth beside each vertex of *seam* follows it, 1 to 0.

    It is 0 where the two pieces of a tie lie on the same side of the seam, one
    folded back behind the other. In between it changes steadily with the
    angle, so a seam that bends sharply for a while makes no jump."""
    away = np.zeros_like(points)
    both = np.concatenate([edges, edges[:, ::-1]])
    both = both[seam[both[:, 0]] & ~seam[both[:, 1]]]
    np.add.at(away, both[:, 0], points[both[:, 1]] - points[both[:, 0]])
    one = away[sources]
    two = (weights[:, :, None] * away[corners]).sum(axis=1)
    long = np.linalg.norm(one, axis=1) * np.linalg.norm(two, axis=1)
    alike = np.divide((one * two).sum(axis=1), long,
                      out=np.zeros(len(one)), where=long > 0.0)
    begin, end = _FOLDED
    back = np.clip((alike - begin) / (end - begin), 0.0, 1.0)
    share = 1.0 - back * back * (3.0 - 2.0 * back)
    follows = np.ones(len(points))
    np.minimum.at(follows, sources, share)
    used = np.abs(weights) >= 1e-6
    np.minimum.at(follows, corners[used], np.broadcast_to(
        share[:, None], corners.shape)[used])
    return follows


def _fade_out(moves, seam, follows, held, edges):
    """Add to *moves* those of the :data:`RINGS` rows of cloth beside the
    vertices *seam*: each row follows the one before it, by less, and the first
    one its seam vertex by the share *follows*. The *held* vertices stay, and
    nothing passes through them."""
    count = len(moves)
    row = np.where(seam, 0, -1)
    follow = np.where(seam[:, None], moves * follows[:, None], 0.0)
    both = np.concatenate([edges, edges[:, ::-1]])
    for ring in range(1, RINGS + 1):
        near = both[(row[both[:, 0]] == ring - 1) & (row[both[:, 1]] == -1)]
        near = near[~held[near[:, 1]]]
        if not len(near):
            break
        number = np.bincount(near[:, 1], minlength=count)
        total = np.stack(
            [np.bincount(near[:, 1], follow[near[:, 0], axis], count)
             for axis in range(3)], axis=1)
        new = number > 0
        follow[new] = total[new] / number[new, None]
        row[new] = ring
        moves[new] = follow[new] * (1.0 - ring / (RINGS + 1.0))


def close_seams(points, sources, corners, weights, reach, edges, held, tri):
    """*points* with the ties closed: ``(N, 3)`` positions of all the pieces,
    one after the other. Tie k holds the vertex ``sources[k]`` to the point
    ``sum(weights[k] * points[corners[k]])``, and *reach* is how far apart the
    solver holds it. *edges* are the edges of the cloth, and *held* marks the
    vertices that only their own ties may move. *tri* are the ``(T, 3)``
    triangles of all the cloth: where none cross in *points*, none do after."""
    moves = _tie_moves(points, sources, corners, weights, reach)
    seam = np.zeros(len(points), dtype=bool)
    seam[sources] = True
    seam[corners[np.abs(weights) >= 1e-6]] = True
    follows = _following(points, seam, sources, corners, weights, edges)
    _fade_out(moves, seam, follows, held, edges)
    gap = points[sources] - (weights[:, :, None] * points[corners]).sum(axis=1)
    shut = np.linalg.norm(gap, axis=1) < OPEN * reach
    ties = sources[shut], corners[shut], weights[shut]
    always = np.full(len(ties[0]), np.inf)

    def kept(change):
        return change + _tie_moves(change, *ties, always)

    return points + seam_clear.make_room(
        points, moves, tri, ties[0], ties[1], reach[shut], held, kept)
