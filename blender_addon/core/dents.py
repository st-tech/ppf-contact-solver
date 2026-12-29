# File: core/dents.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The map of where rows of stitches draw the cloth in. A thread pulled tight
# presses a shallow furrow along the row and a small pit at each hole. Points of
# the cloth lie too far apart to show either, so a material reads them from an
# image. Its three colors are the depth for a row sewn by a machine, half by hand
# and all by hand, so the material can follow the look without a new image.

import numpy as np

# One pixel, in meters, and how much coarser when the map would be larger than CEILING.
PIXEL, COARSER, CEILING = 0.0003, 1.25, 4096
# How deep and how wide, in meters: the furrow, and the pit at a hole on top of it.
FURROW, WIDE, PIT, ROUND = 0.00012, 0.0008, 0.0002, 0.00035
DEEPEST = FURROW + PIT            # what the color 1 stands for
REACH = 2.2 * WIDE                # beyond, a furrow is less than a hundredth of its depth
HANDS = (0.0, 0.5, 1.0)


def segments(ends) -> tuple:
    """``(start, end, whether it has holes)`` of each stitch, whose *ends* are
    ``(M, 2, 2)`` in meters: the row as one line from hole to hole. The zigzag of a bar
    tack has no holes of its own, it is a furrow only."""
    ends = np.asarray(ends, dtype=np.float64).reshape(-1, 2, 2).copy()
    way = ends[:, 1] - ends[:, 0]
    size = np.maximum(np.linalg.norm(way, axis=1), 1e-12)
    way /= size[:, None]
    near = np.linalg.norm(ends[1:, 0] - ends[:-1, 1], axis=1) < 0.75 * size[:-1]
    back = near & ((way[1:] * way[:-1]).sum(axis=1) < 0.0)
    middle = (ends[1:, 0] + ends[:-1, 1]) / 2.0
    ends[1:, 0][near] = middle[near]
    ends[:-1, 1][near] = middle[near]
    zigzag = np.concatenate([[False], back]) | np.concatenate([back, [False]])
    return ends[:, 0], ends[:, 1], ~zigzag


def pack(sizes) -> tuple:
    """``(side, places)``: where rectangles of *sizes*, ``(width, height)`` in pixels,
    lie in a square image, in rows from the bottom. The first pixels stay empty."""
    area = sum((w + 1) * (h + 1) for w, h in sizes)
    side = max(int(np.ceil(np.sqrt(area))), max(w for w, _h in sizes) + 2)
    order = sorted(range(len(sizes)), key=lambda k: (-sizes[k][1], k))
    while True:
        places, x, y, tall = [(0, 0)] * len(sizes), 1, 1, 0
        for k in order:
            w, h = sizes[k]
            if x + w > side:
                x, y, tall = 1, y + tall + 1, 0
            places[k] = x, y
            x, tall = x + w + 1, max(tall, h)
        if y + tall <= side:
            return side, places
        side = int(side * 1.05) + 1


def layout(pieces) -> tuple:
    """``(pixel, side, rectangles)`` for *pieces*, each the points ``(M, 2)`` in meters
    it has to hold. A rectangle is ``(low, (width, height), place)``."""
    lows = [points.min(axis=0) - REACH for points in pieces]
    highs = [points.max(axis=0) + REACH for points in pieces]
    pixel = PIXEL
    while True:
        sizes = [tuple(int(np.ceil(x / pixel)) + 1 for x in high - low) for low, high in zip(lows, highs)]
        side, places = pack(sizes)
        if side <= CEILING:
            return pixel, side, list(zip(lows, sizes, places))
        pixel *= COARSER


def paint(picture, rectangle, pixel, hands) -> None:
    """Paint the rows of a piece into the part *rectangle* of *picture*,
    ``(side, side, 4)`` floats. *hands*: for each of ``HANDS`` what :func:`segments`
    returns of its stitches. The deepest of the stitches counts."""
    low, (width, height), (left, bottom) = rectangle
    for color, (start, end, holes) in enumerate(hands):
        way = end - start
        size = np.maximum(np.linalg.norm(way, axis=1), 1e-12)
        way /= size[:, None]
        half = np.ceil((0.5 * size + REACH) / pixel).astype(int) + 1
        part = np.zeros(height * width, dtype=np.float32)
        # The same window of pixels around the middle of each stitch, those of a size at once.
        for each in np.unique(half):
            pick = np.flatnonzero(half == each)
            steps = np.arange(-each, each + 1)
            i, j = (a.ravel() for a in np.meshgrid(steps, steps))
            at = np.floor((0.5 * (start[pick] + end[pick]) - low) / pixel).astype(int)
            i, j = at[:, :1] + i, at[:, 1:] + j
            x, y = (i + 0.5) * pixel + low[0] - start[pick, :1], (j + 0.5) * pixel + low[1] - start[pick, 1:]
            along = x * way[pick, :1] + y * way[pick, 1:]
            across = y * way[pick, :1] - x * way[pick, 1:]
            beyond = np.maximum(np.maximum(-along, along - size[pick, None]), 0.0)
            deep = FURROW * np.exp(-(across**2 + beyond**2) / WIDE**2)
            hole = np.minimum(np.abs(along), np.abs(along - size[pick, None]))
            deep += holes[pick, None] * PIT * np.exp(-(across**2 + hole**2) / ROUND**2)
            take = (np.hypot(across, beyond) < REACH) & (i >= 0) & (j >= 0) & (i < width) & (j < height)
            np.maximum.at(part, (j * width + i)[take], (deep[take] / DEEPEST).astype(np.float32))
        picture[bottom:bottom + height, left:left + width, color] = part.reshape(height, width)
