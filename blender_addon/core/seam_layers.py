# File: seam_layers.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The layers that lie along a seam or a turned edge, and what they make of the
# cloth there in the solve. They are no geometry: a strip of the piece gets as
# stiff as its layers together.
#
# In stretch the layers add up. In bending it matters more how they are held than
# how many they are, for layers that slide on each other bend one by one. The
# numbers below were measured in the solver: strips 10 mm wide of 2 to 4 layers,
# 0.5 mm apart, held by rows of thread, hang over an edge beside single layers of
# many stiffnesses. The one that hangs alike tells the stiffness.
#
# numpy only, no Blender.

import numpy as np

from .finished import _to_lines

# How many times as hard to bend as one layer 2, 3 and 4 layers are.
BENDING = {
    "SLIDE": (2.3, 3.9, 5.7),     # held by the thread of a seam only
    "FOLD": (3.0, 10.5, 27.0),    # locked at one edge, where the cloth is folded
    "BOTH": (3.3, 16.7, 51.3),    # locked at both edges
}

# What the tailor did with the seam allowances: the layers beside the seam on
# (the piece they lie on, the other one), and how they are held.
SEAMS = {
    "open": ((2, 2), "SLIDE"),
    "to_one_side": ((3, 1), "SLIDE"),
    "felled": ((4, 1), "BOTH"),
}
WIDTH = 0.01            # of a seam allowance, in meters


def bending(layers, held) -> float:
    """How many times as hard to bend as one layer *layers* of them are."""
    known = np.log([1.0, *BENDING[held]])
    at = np.log(np.arange(1.0, 5.0))
    here = float(np.log(max(float(layers), 1.0)))
    if here <= at[-1]:
        return float(np.exp(np.interp(here, at, known)))
    steep = (known[-1] - known[-2]) / (at[-1] - at[-2])
    return float(np.exp(known[-1] + steep * (here - at[-1])))


def cover(far, width, size) -> np.ndarray:
    """How much of a vertex a strip *width* wide covers, *far* from the edge it
    runs along, where the mesh has edges *size* long. A strip counts with its
    whole width on any mesh, also on one coarser than it."""
    size = np.maximum(size, 1e-12)
    whole = np.minimum(1.0, 2.0 * width / size)
    return whole * np.clip((np.maximum(width, 0.5 * size) - far) / size + 0.5, 0.0, 1.0)


def factors(flat, sides, islands, strips) -> tuple:
    """``(bending, stretch)``: the factor of each vertex of the pattern *flat*,
    in meters, with the edges *sides* and the loose parts *islands*. *strips* are
    ``(edges, width, layers, held)``, the edges as vertex pairs."""
    flat = np.asarray(flat, dtype=np.float64)
    long = np.linalg.norm(flat[sides[:, 0]] - flat[sides[:, 1]], axis=1)
    ends = np.asarray(sides).ravel()
    count = np.maximum(np.bincount(ends, minlength=len(flat)), 1)
    size = np.bincount(ends, weights=np.repeat(long, 2), minlength=len(flat)) / count
    kinds = {}
    for edges, width, layers, held in strips:
        if width > 0.0 and layers > 1.0 and len(edges):
            kinds.setdefault((round(float(width), 6), round(float(layers), 6), held), []).append(
                np.asarray(edges, dtype=np.int64).reshape(-1, 2))
    bend, stretch = np.ones(len(flat)), np.ones(len(flat))
    longest = float(size.max(initial=0.0))
    for (width, layers, held), edges in kinds.items():
        # From here on ``cover`` gives 0 to every vertex.
        cap = 1.001 * (max(width, 0.5 * longest) + 0.5 * longest)
        share = cover(_to_lines(flat, islands, np.concatenate(edges), cap), width, size)
        bend += share * (bending(layers, held) - 1.0)
        stretch += share * (layers - 1.0)
    return bend, stretch
