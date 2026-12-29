# File: _sewn_seams_close_halfway_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# core/seam_close.py: how a fetched frame shows a sewn seam closed. Both edges
# move halfway, all pieces of one point meet in one place, the rows beside the
# seam share the motion, an open seam is left as it is, and no layer is taken
# through the next one (core/seam_clear.py).

import numpy as np
import pytest

from conftest import load_addon_module

S = load_addon_module("core.seam_close")
C = load_addon_module("core.seam_clear")

REACH = 0.002
NO_FACES = np.empty((0, 3), dtype=np.int64)


def _cloth_piece(x0, step, columns=6, rows=5, height=0.01):
    """Points of a flat strip whose first column is x0, and its grid edges."""
    points = np.array([(x0 + i * step, j * height, 0.0)
                       for j in range(rows) for i in range(columns)])
    at = np.arange(rows * columns).reshape(rows, columns)
    edges = np.concatenate([
        np.stack([at[:, :-1].ravel(), at[:, 1:].ravel()], 1),
        np.stack([at[:-1].ravel(), at[1:].ravel()], 1)])
    return points, edges, at[:, 0]


def _sewn(gap, held=()):
    left, left_edges, left_run = _cloth_piece(0.0, -0.01)
    right, right_edges, right_run = _cloth_piece(gap, 0.01)
    points = np.concatenate([left, right])
    edges = np.concatenate([left_edges, right_edges + len(left)])
    onto = right_run + len(left)
    corners = np.stack([onto, onto, onto], 1)
    weights = np.tile([1.0, 0.0, 0.0], (len(onto), 1))
    mark = np.zeros(len(points), dtype=bool)
    mark[list(held)] = True
    closed = S.close_seams(points, left_run, corners, weights,
                           np.full(len(onto), REACH), edges, mark, NO_FACES)
    return points, closed, edges, left_run, onto


def _stretch(points, closed, edges):
    def length(x):
        return np.linalg.norm(x[edges[:, 0]] - x[edges[:, 1]], axis=1)
    return length(closed) / length(points)


def test_two_edges_meet_halfway_and_no_row_takes_the_gap():
    points, closed, edges, left, right = _sewn(REACH)
    assert np.allclose(closed[left], closed[right], atol=1e-6)
    assert np.allclose(closed[left, 0], 0.5 * REACH, atol=1e-6)
    # Moving one edge the whole way stretches its row by a fifth here.
    assert _stretch(points, closed, edges).max() < 1.0 + 0.2 / 2 / S.RINGS
    # Beyond the rows that share the motion nothing moves.
    far = np.abs(points[:, 0] - 0.5 * REACH) > 0.01 * (S.RINGS + 0.5) + REACH
    assert far.any() and np.array_equal(closed[far], points[far])


def test_an_open_seam_stays_and_closing_fades_without_a_jump():
    points, closed, *_ = _sewn(S.OPEN * REACH)
    assert np.array_equal(points, closed)
    left_open = []
    for gap in np.linspace(REACH, S.OPEN * REACH, 101):
        _, closed, _, left, right = _sewn(gap)
        left_open.append(np.linalg.norm(closed[left] - closed[right], axis=1).max())
    steps = np.diff(left_open)
    assert left_open[0] < 1e-6 and left_open[-1] == pytest.approx(S.OPEN * REACH)
    assert steps.min() > -1e-9 and steps.max() < 0.1 * REACH


def _bent(angle, gap=REACH):
    """A seam whose second piece leaves it *angle* degrees from the first, 0
    folded back behind it and 180 flat. ``(points, closed, seam vertices)``."""
    panel, panel_edges, run = _cloth_piece(0.0, -0.01)
    turn = np.radians(angle)
    along = -panel[:, 0]
    other = np.stack([-along * np.cos(turn), panel[:, 1], -along * np.sin(turn) - gap], 1)
    points = np.concatenate([panel, other])
    edges = np.concatenate([panel_edges, panel_edges + len(panel)])
    onto = run + len(panel)
    closed = S.close_seams(points, run, np.stack([onto] * 3, 1), np.tile([1.0, 0.0, 0.0], (len(run), 1)),
                           np.full(len(run), REACH), edges, np.zeros(len(points), dtype=bool), NO_FACES)
    assert np.allclose(closed[run], closed[onto], atol=1e-6)
    return points, closed, np.concatenate([run, onto])


def test_a_facing_folded_back_does_not_pass_through_its_panel():
    points, closed, seam = _bent(0.0)
    rest = np.setdiff1d(np.arange(len(points)), seam)
    assert np.array_equal(closed[rest], points[rest])


def test_a_seam_that_bends_sharply_makes_no_jump():
    moves = []
    for angle in np.linspace(180.0, 0.0, 361):
        points, closed, seam = _bent(angle)
        move = closed - points
        move[seam] = 0.0
        moves.append(move)
    # The rows go from following fully to not at all, a little at every step.
    first, last = (np.linalg.norm(m, axis=1).max() for m in (moves[0], moves[-1]))
    assert first > 0.3 * REACH and last == 0.0
    steps = [np.linalg.norm(b - a, axis=1).max() for a, b in zip(moves, moves[1:])]
    assert max(steps) < 0.05 * first


def test_the_pieces_of_one_point_meet_in_one_place():
    # Four corners of four pieces, each sewn to the next, the ring closed.
    points = 0.5 * REACH * np.array(
        [(-1.0, -1.0, 0.1), (1.0, -1.0, 0.0), (1.0, 1.0, 0.0), (-1.0, 1.0, 0.0)])
    onto = np.array([1, 2, 3, 0])
    closed = S.close_seams(
        points, np.arange(4), np.stack([onto] * 3, 1),
        np.tile([1.0, 0.0, 0.0], (4, 1)), np.full(4, REACH),
        np.empty((0, 2), int), np.zeros(4, bool), NO_FACES)
    assert np.allclose(closed, points.mean(axis=0), atol=1e-6)


def test_a_point_between_two_vertices_meets_the_edge():
    points = np.array([(0.0, 0.0, 0.0), (0.001, -0.004, 0.0), (0.001, 0.006, 0.0)])
    corners, weights = np.array([[1, 2, 2]]), np.array([[0.6, 0.4, 0.0]])
    closed = S.close_seams(points, np.array([0]), corners, weights,
                           np.array([REACH]), np.empty((0, 2), int), np.zeros(3, bool), NO_FACES)
    assert np.allclose(closed[0], 0.6 * closed[1] + 0.4 * closed[2], atol=1e-6)
    assert closed[0, 0] > 0.0 and (closed[1:, 0] < 0.001).all()


def test_a_held_vertex_beside_the_seam_does_not_move():
    beside = 1                     # next to the first tie of the left strip
    points, closed, *_ = _sewn(REACH)
    assert closed[beside, 0] != points[beside, 0]
    points, closed, _, left, right = _sewn(REACH, held=[beside])
    assert np.array_equal(closed[beside], points[beside])
    assert np.allclose(closed[left], closed[right], atol=1e-6)


def test_the_edge_of_the_cloth_is_told_from_its_inside():
    # Two triangles over a square, and a thread from the square to a fifth point.
    edges = np.array([[0, 1], [1, 2], [2, 3], [3, 0], [0, 2], [2, 4]])
    corners = np.array([0, 1, 4, 4, 2, 3])
    cloth, border = S.cloth_edges(corners, edges, 5)
    assert cloth.tolist() == edges[:5].tolist()
    assert border.tolist() == [True, True, True, True, False]
    fan = np.array([[0, 1], [1, 2], [2, 0], [0, 3], [1, 3], [2, 3]])
    _, border = S.cloth_edges(np.array([0, 4, 3, 1, 5, 4, 2, 3, 5]), fan, 4)
    assert border.tolist() == [True, True, True, False]
    at = S.on_border(np.array([[0, 1, 3], [0, 1, 3]]),
                     np.array([[0.5, 0.5, 0.0], [0.5, 0.4, 0.1]]), border)
    assert at.tolist() == [True, False]


def test_three_layers_of_a_pleat_meet_one_point_of_a_band():
    # Three edges stacked a contact distance apart over one band vertex.
    points = np.array([[0.0, 0.0, 0.0], [0.0, REACH, -0.001], [0.0, 2 * REACH, -0.002],
                       [0.0, 0.0, 0.5 * REACH]])
    sources = np.arange(3)
    closed = S.close_seams(
        points, sources, np.full((3, 3), 3), np.tile([1.0, 0.0, 0.0], (3, 1)),
        REACH * np.full(3, 3), np.empty((0, 2), dtype=np.int64), np.zeros(4, dtype=bool), NO_FACES)
    assert np.allclose(closed, closed[3], atol=1e-6)


def _layer(x, z, columns=6, rows=5):
    """A strip of cloth through the given ``(x, z)`` columns: points, triangles."""
    points = np.array([(x[i], 0.01 * j, z[i]) for j in range(rows) for i in range(columns)])
    at = np.arange(rows * columns).reshape(rows, columns)
    a, b, c, d = (p.ravel() for p in (at[:-1, :-1], at[:-1, 1:], at[1:, 1:], at[1:, :-1]))
    tri = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    return points, tri, at


def _crossing(points, tri):
    corner = points[tri]
    pairs = C._box_pairs(corner.min(axis=1), corner.max(axis=1), np.ones(len(tri), dtype=bool))
    shared = (tri[pairs[:, 0]][:, :, None] == tri[pairs[:, 1]][:, None, :]).any(axis=(1, 2))
    pairs = pairs[~shared]
    return int((C._depth(corner[pairs[:, 0]], corner[pairs[:, 1]]) > 0.02 * REACH).sum())


def _lapped(room, held_layer=False):
    """Two pieces a contact distance apart in height, sewn at x = 0, and a
    third layer *room* above the lower one that reaches in between their edges.
    ``(points, moves of the seam alone, closed, triangles, run, onto)``."""
    out = 0.01 * np.arange(6)
    low, low_tri, at = _layer(-out, np.zeros(6))
    high, high_tri, _ = _layer(out, np.full(6, REACH))
    # Its edge lies 2 mm outside the seam, over the lower piece.
    mid, mid_tri, _ = _layer(-0.002 - out, np.full(6, room))
    points = np.concatenate([low, high, mid])
    tri = np.concatenate([low_tri, high_tri + 30, mid_tri + 60])
    both = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    edges = np.unique(np.sort(both, axis=1), axis=0)
    run, onto = at[:, 0], at[:, 0] + 30
    held = np.zeros(90, dtype=bool)
    held[60:] = held_layer
    ties = run, np.stack([onto] * 3, 1), np.tile([1.0, 0.0, 0.0], (5, 1)), np.full(5, REACH)
    free = S.close_seams(points, *ties, edges, held, NO_FACES)
    return points, free, S.close_seams(points, *ties, edges, held, tri), tri, run, onto


@pytest.mark.parametrize("held", [False, True])
def test_a_seam_does_not_close_through_a_layer_that_lies_on_it(held):
    points, free, closed, tri, run, onto = _lapped(0.3 * REACH, held)
    assert _crossing(points, tri) == 0 and _crossing(free, tri) > 0
    assert _crossing(closed, tri) == 0
    # The layers make room: the seam is closed all the same.
    assert np.allclose(closed[run], closed[onto], atol=2e-5)
    assert np.linalg.norm(closed - free, axis=1).max() < REACH
    if held:
        assert np.array_equal(closed[60:], points[60:])


def test_layers_with_room_are_left_alone():
    points, free, closed, tri, *_ = _lapped(-3.0 * REACH)
    assert _crossing(free, tri) == 0
    assert np.array_equal(free, closed)


def test_a_seam_with_no_room_stays_open_there():
    # A held wall stands between the two edges.
    out = 0.01 * np.arange(6)
    left, left_tri, at = _layer(-out, np.zeros(6))
    right, right_tri, _ = _layer(REACH + out, np.zeros(6))
    wall, wall_tri, _ = _layer(np.full(6, 0.4 * REACH), 0.01 * (np.arange(6) - 2.5))
    points = np.concatenate([left, right, wall])
    tri = np.concatenate([left_tri, right_tri + 30, wall_tri + 60])
    run, onto = at[:, 0], at[:, 0] + 30
    held = np.arange(90) >= 60
    closed = S.close_seams(points, run, np.stack([onto] * 3, 1), np.tile([1.0, 0.0, 0.0], (5, 1)),
                           np.full(5, REACH), np.empty((0, 2), int), held, tri)
    assert _crossing(points, tri) == 0 and _crossing(closed, tri) == 0
    assert np.array_equal(closed[60:], points[60:])


def test_the_pairs_are_those_of_every_box_with_every_other():
    rng = np.random.default_rng(1)
    middle, size = rng.random((300, 3)), 0.08 * rng.random((300, 1)) ** 2
    size[:2] = 1.5
    low, high, moving = middle - size, middle + size, rng.random(300) < 0.3
    touch = ((low[:, None] <= high[None]) & (low[None] <= high[:, None])).all(axis=2)
    want = {(i, j) for i in range(300) for j in range(i) if touch[i, j] and (moving[i] or moving[j])}
    got = [(max(p), min(p)) for p in C._box_pairs(low, high, moving).tolist()]
    assert len(got) == len(set(got)) and set(got) == want


def test_the_push_begins_at_nothing_where_layers_begin_to_cross():
    pushes = []
    for room in np.linspace(0.75, 0.25, 101):
        _points, free, closed, tri, *_ = _lapped(room * REACH)
        assert _crossing(closed, tri) == 0
        pushes.append(closed - free)
    steps = [np.linalg.norm(b - a, axis=1).max() for a, b in zip(pushes, pushes[1:])]
    first = next(push for push in pushes if push.any())
    assert np.abs(first).max() < 0.05 * REACH and np.abs(pushes[-1]).max() > 0.1 * REACH
    assert max(steps) < 0.1 * REACH
