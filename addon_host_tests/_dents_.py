# File: addon_host_tests/_dents_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later

"""The map of where rows of stitches draw the cloth in (``core.dents``)."""

import importlib.util
import os
import time

import numpy as np

CORE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "blender_addon", "core")


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(CORE, name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dents, stitches = _load("dents"), _load("stitches")


def _ends(points):
    rings = points.reshape(len(points), len(stitches._ALONG), -1, 3)[..., :2].mean(axis=2)
    return rings[:, [0, -1]]


def _picture(hands):
    pixel, side, (rect,) = dents.layout([np.concatenate([np.concatenate(each[:2]) for each in hands])])
    picture = np.zeros((side, side, 4), dtype=np.float32)
    dents.paint(picture, rect, pixel, hands)

    def depth(spot, hand=0):
        x, y = (np.asarray(spot) - rect[0]) / pixel + rect[2]
        return picture[int(y), int(x), hand] * dents.DEEPEST

    return picture, depth


def test_a_row_is_a_furrow_with_a_pit_at_each_hole_and_moves_with_the_hand():
    line = np.array([[0.0, 0.0], [0.03, 0.0]])
    ends = _ends(stitches.threads(line, stitches.row(line, 0.003, 0.0002), 0.0004))
    told = [dents.segments(ends + np.array([0.0, 0.0008 * hand])) for hand in dents.HANDS]
    picture, depth = _picture(told)
    start, end, _holes = told[0]
    hole, middle = end[3], 0.5 * (start[3] + end[3])
    assert 0.7 * dents.DEEPEST < depth(hole) <= dents.DEEPEST
    assert 0.9 * dents.FURROW < depth(middle) < 1.1 * dents.FURROW
    assert depth(middle + [0.0, 0.0008]) < 0.5 * depth(middle)
    assert depth(middle + [0.0, 0.0008], 2) > 0.9 * dents.FURROW
    assert (picture[0] == 0.0).all() and (picture[:, 0] == 0.0).all()       # what no row is on reads this


def test_a_bar_tack_is_a_furrow_without_holes_and_a_corner_keeps_its_own():
    tack = stitches.zigzag((0.0, 0.0), (0.012, 0.0), 0.002, 0.0004)
    assert not dents.segments(_ends(stitches.threads(tack, stitches.parts(tack), 0.0004, True)))[2].any()
    line = np.array([[0.0, 0.0], [0.02, 0.0], [0.02, 0.02]])
    assert dents.segments(_ends(stitches.threads(line, stitches.row(line, 0.003, 0.0002), 0.0004)))[2].all()


def test_the_rectangles_do_not_meet_and_a_large_garment_gets_coarser_pixels():
    random = np.random.default_rng(3)
    points = [random.uniform(0.0, size, (50, 2)) + 5.0 for size in random.uniform(0.02, 0.9, (40, 2))]
    pixel, side, rects = dents.layout(points)
    assert pixel > dents.PIXEL and side <= dents.CEILING
    seen = np.zeros((side, side), dtype=int)
    for low, (w, h), (x, y) in rects:
        assert x >= 1 and y >= 1 and x + w <= side and y + h <= side
        seen[y:y + h, x:x + w] += 1
    assert seen.max() == 1
    assert dents.layout(points[:1])[0] == dents.PIXEL
