# File: _seam_fold_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# core/seam_fold.py, the fold of a welded seam: which side a positive angle
# closes, the angle read from a pose, and the angle of each stitch row.

import numpy as np
import pytest

from conftest import load_addon_module

F = load_addon_module("core.seam_fold")
S = load_addon_module("core.seam")

N = 5       # vertices along the seam


def _fold_piece(angle, flipped, side):
    """A strip one face wide beside the seam x = 0, which runs along y: at
    x < 0 for *side* -1, at x > 0 for 1, there turned up by *angle* degrees.
    ``(points, loop_points, following, face, run)``, facing up unless
    *flipped*."""
    y = np.linspace(0.0, 1.0, N)
    turn = np.radians(angle)
    far = np.array([np.cos(turn), 0.0, np.sin(turn)]) if side > 0 else np.array([-1.0, 0.0, 0.0])
    near = np.stack([0 * y, y, 0 * y], axis=1)
    points = np.vstack([near, near + 0.3 * far])
    quads = [(k, N + k, N + k + 1, k + 1) for k in range(N - 1)]     # up at x > 0
    if (side < 0) != flipped:
        quads = [q[::-1] for q in quads]
    loops = np.array(quads).ravel()
    following, face = F.next_corner(loops, np.arange(N - 1) * 4, np.full(N - 1, 4))
    return points, loops, following, face, list(range(N))


def _read(a, b):
    """``(angle toward the front of a, whether the fronts agree)``."""
    faces_a, ways_a = F.beside(a[4], *a[1:4], len(a[0]))
    faces_b, ways_b = F.beside(b[4], *b[1:4], len(b[0]))
    middle = lambda s, faces: s[0][s[1].reshape(-1, 4)[faces]].mean(axis=1)
    angles, sizes = F.pose_angles(
        a[0], a[4], middle(a, faces_a), ways_a, b[0], b[4], middle(b, faces_b), np.arange(N, dtype=float))
    mean, low, high = F.mean_angle(angles, sizes)
    assert high - low < 1e-6
    return mean, F.fronts_agree(ways_a, ways_b)


@pytest.mark.parametrize("angle", [0.0, 40.0, -40.0, 90.0, -90.0, 170.0, -170.0])
@pytest.mark.parametrize("swapped", [False, True])
@pytest.mark.parametrize("flip_held", [False, True])
@pytest.mark.parametrize("flip_free", [False, True])
def test_the_sign_is_the_front_of_side_a(angle, swapped, flip_held, flip_free):
    held, free = _fold_piece(0.0, flip_held, -1), _fold_piece(angle, flip_free, 1)
    a, b = (free, held) if swapped else (held, free)
    mean, agree = _read(a, b)
    a_is_flipped = flip_free if swapped else flip_held
    assert mean == pytest.approx(-angle if a_is_flipped else angle, abs=1e-6)
    assert agree == (flip_held == flip_free)


def test_a_run_that_is_no_cut_edge_has_no_face():
    points, loops, following, face, _run = _fold_piece(0.0, False, 1)
    faces, ways = F.beside([0, N, 2 * N - 1], loops, following, face, len(points))
    assert ways[0] != 0 and faces[0] == 0       # the end of the strip
    assert ways[1] == 0 and faces[1] == -1      # no such edge
    inside = F.beside([1, N + 1], loops, following, face, len(points))
    assert not inside[1].any()                  # two faces


def test_a_run_whose_faces_point_both_ways_has_no_front():
    assert F.one_way(np.array([1, 1, -1])) == 0
    assert F.one_way(np.array([-1, -1])) == -1


def test_the_mean_goes_round_the_circle():
    mean, low, high = F.mean_angle(np.array([170.0, -170.0]), np.ones(2))
    assert abs(mean) == pytest.approx(180.0)
    assert high - low == pytest.approx(20.0)
    assert F.mean_angle(np.array([30.0]), np.zeros(1)) is None


def _seam(a, b, fold):
    return {"a": a, "b": b, "fold_angle": fold}


def test_each_row_takes_the_fold_of_its_seam():
    seams = [_seam([0, 1, 2], [0, 1, 2], 180.0), _seam([5, 6], [7, 8], 0.0)]
    ind = [[0, 0, 0, 0, 1, 1], [1, 1, 1, 1, 2, 2], [5, 5, 5, 7, 8, 8], [6, 6, 6, 7, 8, 8]]
    w = [[1, 0, 0, 1, 0, 0], [1, 0, 0, 0.4, 0.6, 0], [1, 0, 0, 1, 0, 0], [1, 0, 0, 0, 1, 0]]
    assert F.row_folds(ind, w, seams).tolist() == [180.0, 180.0, 0.0, 0.0]


def test_a_row_two_seams_share_gets_their_mean():
    seams = [_seam([0, 1], [0, 1], 90.0), _seam([1, 2], [1, 2], 0.0)]
    ind = [[1, 1, 1, 1, 2, 2]]
    assert F.row_folds(ind, [[1, 0, 0, 1, 0, 0]], seams).tolist() == [45.0]


def test_a_row_of_no_seam_is_refused():
    with pytest.raises(ValueError):
        F.row_folds([[9, 9, 9, 0, 1, 1]], [[1, 0, 0, 1, 0, 0]], [_seam([0, 1], [0, 1], 90.0)])


def test_the_rows_the_seam_maths_writes_are_found():
    a, b = np.zeros((4, 3)), np.zeros((6, 3))
    a[:, 1], b[:, 1] = np.linspace(0, 1, 4), np.linspace(0, 1, 6)
    chain_a, chain_b = [3, 2, 1, 0], [0, 1, 2, 3, 4, 5]
    ties, segment, t = S.match(a, b)
    ind, w = S.stitch_rows(chain_a, chain_b, ties, segment, t)
    assert (F.row_folds(ind, w, [_seam(chain_a, chain_b, -30.0)]) == -30.0).all()


@pytest.mark.parametrize("angle", [30.0, -90.0, 180.0])
def test_the_arc_ends_where_b_rests(angle):
    away, front = np.array([-1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])
    lines = F.mark(np.zeros(3), away, front, angle, 2.0)
    turn = np.radians(angle)
    assert np.allclose(lines[0][0], [2.0, 0.0, 0.0])                            # flat
    assert np.allclose(lines[-1], [[0, 0, 0], [2 * np.cos(turn), 0, 2 * np.sin(turn)]])
    middle = lines[len(lines) // 2 - 2][0]
    assert middle[2] * angle > 0.0                                              # on its side


def test_a_leaf_that_leans_in_from_off_its_seam_keeps_its_side():
    found = (173.0, 171.0, 175.0)
    assert F.past_half_turn(found, -0.004) == (-180.0, -189.0, -185.0)
    assert F.past_half_turn(found, 0.004) == found
    assert F.past_half_turn((90.0, 90.0, 90.0), -0.004)[0] == 90.0
    a, b = _fold_piece(0.0, False, -1), _fold_piece(-187.0, False, 1)
    b = (b[0] - [0.0, 0.0, 0.05], *b[1:])
    side = {}
    for name, s in (("a", a), ("b", b)):
        faces, ways = F.beside(s[4], *s[1:4], len(s[0]))
        side[name] = (s[0], s[4], s[0][s[1].reshape(-1, 4)[faces]].mean(axis=1), ways)
    off = F.in_front(*side["a"], side["b"][2], np.arange(N, dtype=float), np.ones(N - 1))
    assert off < 0.0 and _read(a, b)[0] == pytest.approx(173.0)
