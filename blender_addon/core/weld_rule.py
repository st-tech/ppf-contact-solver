# File: _weld_rule_.py
# Code: Claude Code
# License: GPL-3.0-or-later
#
# Which stitches can be welded, by where they start. The build refuses the
# others, and the add-on's Check Start Pose says so before it, so this file
# exists twice, identical but for the license line: `frontend/_weld_rule_.py`
# and `blender_addon/core/weld_rule.py` (the add-on ships without the
# frontend). `addon_host_tests/_weld_rule_copies_.py` compares them.

import numpy as np

# How far apart the two vertices of a stitch may start, as a fraction of the
# shortest triangle edge at either. Welding moves each to their middle, and the
# moved shape is the rest shape, so this bounds how far it changes a triangle.
WELD_REACH = 0.25


def shortest_edge(vert: np.ndarray, face: np.ndarray) -> np.ndarray:
    """Per vertex, the length of its shortest triangle edge; inf without one."""
    shortest = np.full(len(vert), np.inf)
    for a, b in ((0, 1), (1, 2), (2, 0)):
        i, j = face[:, a], face[:, b]
        length = np.linalg.norm(vert[i] - vert[j], axis=1)
        np.minimum.at(shortest, i, length)
        np.minimum.at(shortest, j, length)
    return shortest


def stitches_apart(p, p_edge, q, q_edge) -> tuple:
    """``(over, apart, edge)`` for stitches from ``p`` to ``q``: the rows too
    far apart to weld, and every row's distance and the shorter edge beside
    it."""
    apart = np.linalg.norm(p - q, axis=1)
    edge = np.minimum(p_edge, q_edge)
    return np.flatnonzero(apart > WELD_REACH * edge), apart, edge
