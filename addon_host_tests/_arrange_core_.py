# File: _arrange_core_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# core/arrange.py: flat sewn pieces brought round a figure to a clean start.
# The figure is a cylinder written as a formula, so no Blender is needed.

import json
import os
from dataclasses import replace

import numpy as np
import pytest

from conftest import load_addon_module

A = load_addon_module("core.arrange")
C = load_addon_module("core.start_check")

STEP = 0.02
RADIUS = 0.12
KEEP = 0.004


def _sheet(name, nx, ny, put, turn=False, **more):
    rest = np.array([(i * STEP, k * STEP, 0.0) for k in range(ny + 1) for i in range(nx + 1)])
    at = np.arange(len(rest)).reshape(ny + 1, nx + 1)
    a, b, c, d = at[:-1, :-1].ravel(), at[:-1, 1:].ravel(), at[1:, 1:].ravel(), at[1:, :-1].ravel()
    tri = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    points = np.array([put(u, v) for u, v, _ in rest], dtype=float)
    return A.Piece(name, points, tri[:, ::-1] if turn else tri, rest, 0.0, 0.001, **more), at


def _sewn(rows):
    """Ties of vertex to vertex: rows of (vertices, vertices)."""
    source = np.concatenate([a for a, _ in rows])
    onto = np.concatenate([b for _, b in rows])
    return A.Ties(source, np.stack([onto] * 3, 1), np.tile([1.0, 0.0, 0.0], (len(onto), 1)),
                  np.full(len(onto), KEEP))


def _cylinder(p):
    out = np.stack([p[:, 0], p[:, 1], np.zeros(len(p))], 1)
    out /= np.maximum(np.linalg.norm(out, axis=1), 1e-12)[:, None]
    near = RADIUS * out
    near[:, 2] = p[:, 2]
    return near, out


def _nothing(p):
    up = np.array([0.0, 1.0, 0.0])
    return p - up, np.tile(up, (len(p), 1))


def _run(pieces, ties, nearest, order=None):
    base = np.cumsum([0] + [len(q.points) for q in pieces])
    tri = np.concatenate([q.tri + b for q, b in zip(pieces, base)])
    none = np.zeros((3, 3)), np.zeros((0, 3), dtype=np.int64)
    return A.arrange(pieces, ties, nearest, A.Settings(), order,
                     lambda p: A.find_crossings(p, tri, *none)), tri


def _tube():
    n = round(np.pi * (RADIUS + 0.008) / STEP)
    front, at = _sheet("Front", n, 8, lambda u, v: (u - n * STEP / 2, -0.2, v))
    back, _ = _sheet("Back", n, 8, lambda u, v: (u - n * STEP / 2, 0.2, v), turn=True)
    off = len(front.points)
    return [front, back], _sewn([(at[:, 0], at[:, 0] + off), (at[:, -1], at[:, -1] + off)])


def test_two_flat_panels_close_round_a_body():
    pieces, ties = _tube()
    (places, rep), _ = _run(pieces, ties, _cylinder)
    p = np.concatenate(places)
    assert rep.crossing == 0 and rep.over == 0
    assert np.hypot(p[:, 0], p[:, 1]).min() > RADIUS + 0.003
    gap = np.linalg.norm(p[ties.source] - p[ties.corners[:, 0]], axis=1)
    assert 0.5 * KEEP < gap.min() and gap.max() < 2.0 * KEEP


def test_the_same_input_gives_the_same_bytes():
    runs = [np.concatenate(_run(*_tube(), _cylinder)[0][0]).tobytes() for _ in range(2)]
    assert runs[0] == runs[1]


def test_a_cut_square_makes_room_for_its_seam():
    left, at = _sheet("Left", 6, 8, lambda u, v: (u - 6 * STEP, v, 0.0))
    right, _ = _sheet("Right", 6, 8, lambda u, v: (u, v, 0.0))
    ties = _sewn([(at[:, -1], at[:, 0] + len(left.points))])
    (places, rep), _ = _run([left, right], ties, _nothing)
    gap = places[1][at[:, 0], 0] - places[0][at[:, -1], 0]
    assert rep.crossing == 0 and rep.over == 0
    assert gap.min() > 0.5 * KEEP


def test_welded_edges_end_in_one_place():
    pieces, ties = _tube()
    count = sum(len(q.points) for q in pieces)
    one = np.arange(count)
    one[ties.corners[:, 0]] = ties.source
    ties.welded, ties.keep = one, np.zeros(len(ties.source))
    base = np.cumsum([0] + [len(q.points) for q in pieces])
    tri = np.concatenate([q.tri + b for q, b in zip(pieces, base)])
    none = np.zeros((3, 3)), np.zeros((0, 3), dtype=np.int64)
    places, rep = A.arrange(pieces, ties, _cylinder, A.Settings(), None,
                            lambda p: A.find_crossings(p, tri, *none, welded=one))
    p = np.concatenate(places)
    assert rep.crossing == 0 and rep.over == 0
    assert np.array_equal(p[ties.source], p[ties.corners[:, 0]])
    # What lies at a welded edge crosses nothing for that, and to a second run it is a start.
    assert A.find_crossings(p, tri, *none, welded=one)[2] == 0
    for q, x in zip(pieces, places):
        q.points = x
    again, rep = A.arrange(pieces, ties, _cylinder, A.Settings(), None,
                           lambda p: A.find_crossings(p, tri, *none, welded=one))
    assert rep.rounds == 0 and np.array_equal(np.concatenate(again), p)


def _waved(wave=0.012):
    """A sleeve longer than what it hangs round, laid in waves, its seam a little open."""
    n = 44
    turn = 2.0 * np.pi - 0.05
    piece, at = _sheet("Sleeve", n, 8, lambda u, v: (u, v, 0.0), sound=True)
    a = turn * piece.rest[:, 0] / (n * STEP)
    r = RADIUS + 0.02 + wave * np.sin(8.0 * a)
    piece.points = np.stack([-r * np.sin(a), r * np.cos(a), piece.rest[:, 1]], axis=1)
    return piece, _sewn([(at[:, 0], at[:, -1])])


def test_a_clean_waved_sleeve_is_left_alone():
    sleeve, ties = _waved()
    (places, rep), _ = _run([sleeve], ties, _cylinder)
    assert rep.rounds == 0 and rep.sound
    assert np.array_equal(places[0], sleeve.points)
    sleeve.sound = False
    (places, rep), _ = _run([sleeve], ties, _cylinder)
    assert rep.rounds > 0


def test_a_clean_sleeve_keeps_its_waves_while_others_are_laid():
    sleeve, own = _waved()
    pieces, ties = _tube()
    # Beside it another garment that is not laid yet, round the same figure lower down.
    for q in pieces:
        q.points = q.points - np.array([0.0, 0.0, 0.4])
    count = sum(len(q.points) for q in pieces)
    both = A.Ties(np.concatenate([ties.source, own.source + count]),
                  np.concatenate([ties.corners, own.corners + count]),
                  np.concatenate([ties.weight, own.weight]), np.concatenate([ties.keep, own.keep]))
    (places, rep), _ = _run([*pieces, sleeve], both, _cylinder)
    assert rep.crossing == 0 and not rep.sound and rep.rounds > 0
    assert np.array_equal(places[2], sleeve.points)


def test_two_edges_too_close_are_moved_apart():
    # Two roofs, ridge over ridge and across: no corner is over a triangle that is near.
    need = 0.0012
    low, _ = _sheet("Low", 4, 4, lambda u, v: (u - 0.03, v - 0.03, -0.8 * abs(u - 0.04)))
    top, _ = _sheet("Top", 4, 4, lambda u, v: (u - 0.04, v - 0.045, 0.0004 + 0.8 * abs(v - 0.04)))
    low.offset = top.offset = 0.5 * need
    p = np.concatenate([low.points, top.points])
    tri = np.concatenate([low.tri, top.tri + len(low.points)])
    none = A.Ties(np.zeros(0, int), np.zeros((0, 3), int), np.zeros((0, 3)), np.zeros(0))
    cloth = A._Cloth([low, top], none)
    offset, one = np.full(len(tri), 0.5 * need), np.arange(len(p))
    pairs = C.pairs_within(p, tri, offset, one, 1.0)
    assert pairs.shape[1]
    q = A._give_room(cloth, p, tri, pairs)
    assert not C.pairs_within(q, tri, offset, one, 1.0).shape[1]
    assert np.linalg.norm(q - p, axis=1).max() < 2.0 * need


def test_a_clean_garment_with_an_open_weld_only_shuts_it():
    sleeve, ties = _waved()
    base = np.arange(len(sleeve.points))
    base[ties.corners[:, 0]] = ties.source
    ties.welded, ties.keep = base, np.zeros(len(ties.source))
    # The ends a third of an edge apart, as a start the check calls clean.
    onto = sleeve.points[ties.source]
    way = sleeve.points[ties.corners[:, 0]] - onto
    sleeve.points[ties.corners[:, 0]] = onto + 0.3 * STEP * way / np.linalg.norm(way, axis=1)[:, None]
    (places, rep), _ = _run([sleeve], ties, _cylinder)
    assert rep.sound and rep.rounds == 1
    assert np.array_equal(places[0][ties.source], places[0][ties.corners[:, 0]])
    assert np.linalg.norm(places[0] - sleeve.points, axis=1).max() < 0.2 * STEP


def _pocket():
    front, _ = _sheet("Front", 12, 12, lambda u, v: (u, v, 0.0))
    pocket, _ = _sheet("Pocket", 5, 5, lambda u, v: (u + 0.07, v + 0.07, 0.03 * (u - 0.05)))
    return [front, pocket], _sewn([(np.zeros(0, int), np.zeros(0, int))])


def test_told_layers_take_their_sides():
    (places, rep), _ = _run(*_pocket(), _nothing, order=[0, 1])
    assert rep.crossing == 0
    assert places[1][:, 2].min() > places[0][:, 2].max()


@pytest.mark.parametrize("shared, turned", ((0.4, False), (3.4, True)))
def test_the_told_order_counts_only_where_pieces_lie_on_each_other(shared, turned):
    # The other piece lies above, told to lie below: by its border alone, or by three rows.
    one, _ = _sheet("One", 8, 8, lambda u, v: (u, v, 0.0))
    other, _ = _sheet("Other", 8, 8, lambda u, v: (u + (8 - shared) * STEP, v, 0.004))
    cloth = A._Cloth([one, other], _sewn([(np.zeros(0, int), np.zeros(0, int))]))
    p = np.concatenate([one.points, other.points])
    layers = A._Layers(cloth, p, np.tile([0.0, 0.0, 1.0], (len(p), 1)), 0.01, [1, 0])
    i, _, _, _, _, height = layers.contacts(p, 0.01, np.full(len(p), -1))
    assert len(i)
    assert (height < 0).all() if turned else (height > 0).all()


def test_a_clean_start_is_left_alone():
    pieces, ties = _tube()
    (places, _), _ = _run(pieces, ties, _cylinder)
    for piece, new in zip(pieces, places):
        piece.points = new
    (again, rep), _ = _run(pieces, ties, _cylinder)
    assert rep.rounds == 0
    assert all(np.array_equal(a, b) for a, b in zip(places, again))


def test_held_vertices_stay():
    pieces, ties = _tube()
    held = np.zeros(len(pieces[0].points), dtype=bool)
    held[:3] = True
    pieces[0].held = held
    (places, _), _ = _run(pieces, ties, _cylinder)
    assert np.array_equal(places[0][:3], pieces[0].points[:3])


@pytest.mark.parametrize("through", (False, True))
def test_find_crossings(through):
    flat, _ = _sheet("Flat", 4, 4, lambda u, v: (u, v, 0.0))
    other, _ = _sheet("Other", 4, 4, lambda u, v: (u + 0.003, 0.043, v - (0.037 if through else -0.01)))
    p = np.concatenate([flat.points, other.points])
    tri = np.concatenate([flat.tri, other.tri + len(flat.points)])
    total = A.find_crossings(p, tri, np.zeros((3, 3)), np.zeros((0, 3), dtype=np.int64))[2]
    assert bool(total) is through


@pytest.mark.parametrize("a, b, crosses", [
    # Two pairs a build refused, that share a corner; and one that only touches there.
    ([(2.369, 8148.519, -1.15), (-6.973, 8117.728, 47.844), (26.5, 8164.152, 28.667)],
     [(44.456, 8109.794, -15.19), (26.5, 8164.152, 28.667), (-0.157, 8148.475, 18.035)], True),
    ([(7.053, 8082.57, -100.886), (-0.98, 8121.225, -162.348), (23.126, 8062.736, -136.661)],
     [(5.811, 8079.695, -173.258), (-0.98, 8121.225, -162.348), (-2.59, 8139.771, -113.943)], True),
    ([(0.0, 0.0, 0.0), (10.0, 0.0, 0.0), (0.0, 10.0, 0.0)],
     [(0.0, 0.0, 0.0), (-10.0, 0.0, 5.0), (0.0, -10.0, 5.0)], False),
])
def test_a_crossing_beside_a_shared_corner_counts(a, b, crosses):
    points, index = np.unique(np.array(a + b) * 1e-4, axis=0, return_inverse=True)
    assert len(points) == 5
    total = A.find_crossings(points, index.reshape(2, 3), np.zeros((3, 3)), np.zeros((0, 3), dtype=np.int64))[2]
    assert total == int(crosses)


def test_cloth_too_small_for_the_body_is_told():
    n = round(0.8 * np.pi * RADIUS / STEP)
    front, at = _sheet("Front", n, 8, lambda u, v: (u - n * STEP / 2, -0.2, v))
    back, _ = _sheet("Back", n, 8, lambda u, v: (u - n * STEP / 2, 0.2, v), turn=True)
    off = len(front.points)
    ties = _sewn([(at[:, 0], at[:, 0] + off), (at[:, -1], at[:, -1] + off)])
    (_, rep), _ = _run([front, back], ties, _cylinder)
    assert rep.crossing == 0
    assert (rep.large > 0).all()
    fits, _ = _run(*_tube(), _cylinder)
    assert not fits[1].large.any()


def _draped(name, first, last, wave=0.03, turn=False):
    """A piece of a flared skirt that hangs in folds already, and rests so."""
    def put(u, v):
        t = first + (last - first) * u / (14 * STEP)
        r = RADIUS + 0.012 + wave * (1.0 - v / (8 * STEP)) * (1.0 + np.sin(8.0 * t))
        return r * np.cos(t), r * np.sin(t), v
    piece, at = _sheet(name, 14, 8, put, turn)
    piece.rest = piece.points.copy()
    return piece, at


@pytest.mark.parametrize("gap", [0.02, 0.05])
def test_a_piece_that_lies_right_already_stays(gap):
    front, at = _draped("Front", -np.pi + gap, -gap)
    back, _ = _draped("Back", np.pi - gap, gap)
    off = len(front.points)
    ties = _sewn([(at[:, 0], at[:, 0] + off), (at[:, -1], at[:, -1] + off)])
    pieces = [front, back]
    (places, rep), _ = _run(pieces, ties, _cylinder)
    assert rep.crossing == 0
    p = np.concatenate(places)
    way = np.linalg.norm(p - np.concatenate([q.points for q in pieces]), axis=1)
    assert np.median(way) < 0.05 * np.ptp(front.points, axis=0).max()
    assert np.linalg.norm(p[ties.source] - p[ties.corners[:, 0]], axis=1).max() < 2.0 * KEEP


def test_the_cut_of_a_flat_piece_keeps_its_grain():
    P = load_addon_module("core.pattern")
    piece, _ = _sheet("Front", 5, 4, lambda u, v: (u, v, 0.3))
    turn = np.array([[np.cos(0.5), -np.sin(0.5)], [np.sin(0.5), np.cos(0.5)]])
    uv = (3.0 * piece.rest[:, :2] @ turn.T)[piece.tri]
    flat = P.flat_cut(piece.points, piece.tri, uv)
    assert np.allclose(flat - flat[0], piece.rest[:, :2] @ turn.T, atol=1e-9)
    upright = P.flat_cut(piece.points, piece.tri)
    # The warp runs up the piece.
    assert np.allclose(upright[:, 0], piece.rest[:, 1], atol=1e-9)
    assert np.allclose(upright[:, 1], piece.rest[:, 0].max() - piece.rest[:, 0], atol=1e-9)
    bent = piece.points.copy()
    bent[:, 2] += 4.0 * bent[:, 0] ** 2
    assert P.flat_cut(bent, piece.tri) is None
    folded = piece.points.copy()
    folded[:, 0] = np.abs(folded[:, 0] - 2 * STEP)
    assert P.flat_cut(folded, piece.tri) is None
    swirl = uv.copy()
    swirl[: len(uv) // 2] = swirl[: len(uv) // 2, :, ::-1]
    assert P.flat_cut(piece.points, piece.tri, swirl) is None


def test_over_the_rim_of_a_thin_layer_is_outside():
    # A plate 1 mm thick with one narrow side: its top at y = 0, the side looks along -x.
    points = np.array([[0, 0, 0], [0, 0, 1], [1, 0, 1], [1, 0, 0], [0.0005, -0.001, 0], [0.0005, -0.001, 1]], dtype=float)
    tri = np.array([[0, 1, 2], [0, 2, 3], [0, 4, 5], [0, 5, 1]])
    ways = A.surface_ways(points, tri)
    rim = np.array([[0.0, 0.0, 0.4]] * 2)
    above = np.array([0.001, 0.005, 0.0])
    for way in ways(rim, np.array([0, 3]), rim + above):
        assert way @ above > 0
    inside = ways(np.array([[0.5, 0.0, 0.4]]), np.array([0]), np.array([[0.5, 0.01, 0.4]]))[0]
    assert np.allclose(inside, [0, 1, 0])
    corner = ways(np.array([[0.0, 0.0, 0.0]]), np.array([2]), above[None])[0]
    assert corner @ above > 0 and abs(np.linalg.norm(corner) - 1) < 1e-9


@pytest.mark.parametrize("turned", (False, True))
def test_cloth_over_the_free_edge_of_a_collider_is_not_inside_it(turned):
    # A cuff that stands open: a sheet on edge, its rim at the top, with cloth over it.
    points = np.array([(x, 0.0, z) for z in (0.0, 0.02) for x in (0.0, 0.02, 0.04)])
    tri = np.array([[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]])
    ways = A.surface_ways(points, tri[:, ::-1] if turned else tri)

    def nearest(p):
        q = np.clip(p, (0.0, 0.0, 0.0), (0.04, 0.0, 0.02))
        inside = lambda x, z: [k for k, (u, v) in enumerate(((0, 1), (0, 0), (1, 1), (1, 0)))
                               if u == int(x > 0.02) and v == int(z < x % 0.0200001 - 1e-12)][0]
        return q, ways(q, np.array([inside(x, z) for x, _, z in q]), p)

    round_it = np.radians(np.linspace(-85.0, 85.0, 18))
    for x in (0.013, 0.027):
        over = np.stack([np.full(18, x), 0.005 * np.sin(round_it), 0.02 + 0.005 * np.cos(round_it)], axis=1)
        q, out = A._way_out(nearest)(over)
        # Away from the rim, all round it, so the cloth goes over it in one piece.
        assert np.allclose(out, (over - q) / 0.005)
        assert (out[1:] * out[:-1]).sum(axis=1).min() > 0.98


def _hooked(shift, one_plane=False):
    """A place of a jacket where two sewn ends lie across each other, hooked: at the
    end of a sleeve seam, cut out of the cloth, its rim held. Every point is moved by
    *shift* at random. The closing alone is run on it. Returns how long and how short
    the triangles are at the start and at the end, and what crosses or is too close."""
    with open(os.path.join(os.path.dirname(__file__), "_arrange_hook_.json"), encoding="utf-8") as file:
        data = json.load(file)
    some = np.random.default_rng(shift)
    pieces = []
    for q in data["pieces"]:
        points = np.array(q["points"])
        held = np.zeros(len(points), bool)
        held[q["held"]] = True
        rest = np.column_stack([np.array(q["rest"]), np.zeros(len(points))])
        pieces.append(A.Piece("", points + 1e-5 * some.standard_normal(points.shape), np.array(q["tri"]), rest,
                              0.0006, 0.002, limit=0.05, accept=0.5, held=held, pressed=rest))
    ties = A.Ties(*(np.array(data[k]) for k in ("source", "corners", "weight", "keep")))
    at, out = np.array(data["near"]), np.array(data["out"])
    if one_plane:
        at, out = at.mean(axis=0)[None], out.mean(axis=0)[None]
    out /= np.linalg.norm(out, axis=1)[:, None]

    def nearest(p):
        k = ((p[:, None] - at) ** 2).sum(axis=2).argmin(axis=1)
        return p - ((p - at[k]) * out[k]).sum(axis=1)[:, None] * out[k], out[k]

    base = np.cumsum([0] + [len(q.points) for q in pieces])
    tri = np.concatenate([q.tri + b for q, b in zip(pieces, base)])
    none = np.zeros((3, 3)), np.zeros((0, 3), dtype=np.int64)
    names, margin = np.arange(base[-1]), np.full(len(tri), 0.0006)

    def crossing(p):
        return A.find_crossings(p, tri, *none)

    def close(p, tri):
        return C.pairs_within(p, tri, margin, names, 1.02)

    closing = A.Settings(rounds=0, repairs=1, idle=1, most_repairs=1, cycles=1, most_places=0, settle=0)
    steps = A.arrange_steps(pieces, ties, nearest, closing, data["order"], crossing, None, close)
    while True:
        try:
            next(steps)
        except StopIteration as stop:
            places, _ = stop.value
            break
    p = np.concatenate(places)
    cloth = A._Cloth(pieces, ties)
    return cloth.strain(np.concatenate([q.points for q in pieces])), cloth.strain(p), \
        crossing(p)[2], close(p, tri).shape[1]


@pytest.mark.parametrize("shift", range(6))
def test_sewn_ends_hooked_across_each_other_come_free(shift):
    # Whether they do must not hang on a hundredth of a millimeter.
    before, after, crossing, close = _hooked(shift)
    assert before[:, 1].min() < 0.45
    assert crossing == 0 and close == 0
    assert after[:, 0].max() < 1.45 and after[:, 1].min() > 0.55


@pytest.mark.parametrize("shift", range(3))
def test_letting_through_leaves_no_triangle_longer_than_before(shift):
    # Against a flat wall the held rim has no room, and one triangle can only be drawn
    # out: then the cloth is left as it was.
    before, after, crossing, _ = _hooked(shift, one_plane=True)
    assert crossing == 0
    assert after[:, 0].max() <= max(before[:, 0].max(), 1.45) + 1e-9


def _over_a_hem(small, down, turn):
    """A tube that is held, open below, and one of two panels, *small* times as wide as
    it, worn over it and longer than it below, so that it is drawn in under its hem."""
    wide = RADIUS + 0.012
    n = 40

    def held(u, v):
        t = (2.0 * np.pi - 0.03) * u / (n * STEP) + turn
        return wide * np.cos(t), wide * np.sin(t), 0.1 + v

    shirt, _ = _sheet("Shirt", n, 8, held)
    shirt = replace(shirt, held=np.ones(len(shirt.points), bool))
    panels, m = [], 20
    for side in (0.0, np.pi):
        def worn(u, v, way=np.cos(side)):
            return way * (m * STEP / 2 - u), way * 0.2, 0.02 + v + down
        panel, at = _sheet(f"Panel {len(panels)}", m, 8, worn)
        rest = panel.rest * (small * np.pi * wide / (m * STEP), 1.0, 1.0)
        panels.append(replace(panel, rest=rest, limit=0.05, accept=0.5))
    one, two = len(shirt.points), len(shirt.points) + len(panels[0].points)
    return [shirt, *panels], _sewn([(at[:, -1] + one, at[:, 0] + two), (at[:, -1] + two, at[:, 0] + one)])


@pytest.mark.parametrize("small", (0.93, 1.0))
@pytest.mark.parametrize("down, turn", ((0.0, 0.0), (0.0, 0.02), (0.003, 0.01), (-0.007, 0.0)))
def test_cloth_does_not_slip_behind_the_hem_of_a_garment_that_stays(small, down, turn):
    pieces, ties = _over_a_hem(small, down, turn)
    (places, rep), tri = _run(pieces, ties, _cylinder)
    assert rep.crossing == 0
    assert np.array_equal(places[0], pieces[0].points)
    # Outside of it to its hem, and long only for as much as that takes.
    worn = np.concatenate(places[1:])
    over = worn[(worn[:, 2] > 0.1) & (worn[:, 2] < 0.25)]
    assert np.hypot(over[:, 0], over[:, 1]).min() > (RADIUS + 0.012) * np.cos(np.pi / 40)
    assert rep.longest.max() < 1.0 / small + 0.1
