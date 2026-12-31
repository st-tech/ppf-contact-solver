# File: _tailor_seam_maths_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# core/seam.py, the pure maths of tailoring: chains of edges, arclength
# matching with ease and notches, and the solver's stitch rows.

import numpy as np
import pytest

from conftest import load_addon_module

S = load_addon_module("core.seam")


def _line(n, length=1.0, y=0.0):
    x = np.linspace(0.0, length, n)
    return np.stack([x, np.full(n, y), np.zeros(n)], axis=1)


# ---- chains -----------------------------------------------------------

def test_open_chain_runs_from_its_smaller_end():
    assert S.chains_from_edges([(3, 2), (2, 1), (1, 0)]) == [([0, 1, 2, 3], False)]


def test_closed_chain_does_not_repeat_its_first_vertex():
    runs = S.chains_from_edges([(0, 1), (1, 2), (2, 3), (3, 0)])
    assert len(runs) == 1
    verts, closed = runs[0]
    assert closed and sorted(verts) == [0, 1, 2, 3] and len(verts) == 4


def test_fork_splits_into_runs_ending_at_the_fork():
    runs = S.chains_from_edges([(0, 1), (1, 2), (1, 3)])
    assert len(runs) == 3
    assert all(not c for _, c in runs)
    assert sorted(tuple(sorted(v)) for v, _ in runs) == [(0, 1), (1, 2), (1, 3)]


def test_two_separate_runs_are_ordered_by_smallest_vertex():
    runs = S.chains_from_edges([(10, 11), (0, 1), (1, 2)])
    assert [v for v, _ in runs] == [[0, 1, 2], [10, 11]]


def _runs_by_a_walk_of_all(edges):
    beside = {}
    for a, b in edges:
        if a != b:
            beside.setdefault(a, []).append(b)
            beside.setdefault(b, []).append(a)
    used, runs = set(), []
    starts = [(v, True) for v in sorted(beside) if len(beside[v]) != 2] + [(v, False) for v in sorted(beside)]
    for v, ends in starts:
        for n in sorted(beside[v]):
            if frozenset((v, n)) in used:
                continue
            run = [v, n]
            used.add(frozenset((v, n)))
            while len(beside[run[-1]]) == 2 and run[-1] != v:
                on = [m for m in beside[run[-1]] if frozenset((run[-1], m)) not in used]
                if not on:
                    break
                used.add(frozenset((run[-1], on[0])))
                run.append(on[0])
            closed = not ends and run[-1] == v
            runs.append((run[:-1] if closed else run, closed))
    return sorted(runs, key=lambda r: min(r[0]))


def test_the_runs_are_those_of_a_walk_over_every_edge():
    rng = np.random.default_rng(4)
    for k in range(400):
        edges = [tuple(e) for e in rng.integers(0, int(rng.integers(2, 14)), (int(rng.integers(0, 18)), 2)).tolist()]
        if k % 3 == 0:                  # long runs and a loop, joined or not
            at = rng.permutation(30).tolist()
            edges = list(zip(at[:9], at[1:9])) + list(zip(at[10:16], at[11:16] + [at[10]]))
            edges += [(at[3], at[12])] if k % 2 else []
        assert S.chains_from_edges(edges) == _runs_by_a_walk_of_all(edges), edges


def test_with_all_of_a_mesh_selected_almost_no_edge_is_walked(monkeypatch):
    walked, walk = [], S._walked
    monkeypatch.setattr(S, "_walked", lambda edges, forks: walked.append(len(edges)) or walk(edges, forks))
    at = np.arange(900).reshape(30, 30)
    edges = np.concatenate([np.stack([at[1:].ravel(), at[:-1].ravel()], axis=1),
                            np.stack([at[:, 1:].ravel(), at[:, :-1].ravel()], axis=1)])
    assert len(S.chains_from_edges(edges)) == len(edges) - 4
    assert walked == [8]                # the two at each corner


def test_self_edges_and_empty_input_are_ignored():
    assert S.chains_from_edges([]) == []
    assert S.chains_from_edges([(4, 4)]) == []


# ---- lengths, ease, direction -----------------------------------------

def test_arc_fractions_follow_length_not_count():
    pts = np.array([[0, 0, 0], [1, 0, 0], [4, 0, 0]], float)
    assert np.allclose(S.arc_fractions(pts), [0.0, 0.25, 1.0])


def test_arc_fractions_of_a_zero_length_run_are_even():
    assert np.allclose(S.arc_fractions(np.zeros((3, 3))), [0.0, 0.5, 1.0])


def test_ease_percent_sign():
    a, b = _line(5, 1.1), _line(5, 1.0)
    assert S.ease_percent(a, b) == pytest.approx(10.0)
    assert S.ease_percent(b, a) < 0.0
    assert S.ease_percent(a, a) == pytest.approx(0.0)
    assert S.ease_percent(a, np.zeros((1, 3))) == 0.0


def test_should_reverse_detects_opposed_chains():
    a = _line(5)
    assert not S.should_reverse(a, a + [0, 1, 0])
    assert S.should_reverse(a, (a + [0, 1, 0])[::-1])


# ---- match ------------------------------------------------------------

def test_equal_lengths_tie_vertex_to_vertex():
    a, b = _line(6), _line(6, y=0.5)
    src, seg, t = S.match(a, b)
    assert list(src) == list(range(6))
    pos = np.array([b[k] + u * (b[k + 1] - b[k]) for k, u in zip(seg, t)])
    assert np.allclose(pos[:, 0], a[:, 0])


def test_unequal_lengths_tie_by_fraction():
    a, b = _line(6, 1.1), _line(6, 1.0)
    src, seg, t = S.match(a, b)
    fa = S.arc_fractions(a)
    pos = np.array([b[k] + u * (b[k + 1] - b[k]) for k, u in zip(seg, t)])
    assert np.allclose(pos[:, 0] / 1.0, fa)
    assert np.allclose(pos[0], b[0]) and np.allclose(pos[-1], b[-1])


def test_different_vertex_counts_still_match_by_arclength():
    a, b = _line(5, 1.0), _line(9, 1.0)
    _, seg, t = S.match(a, b)
    xs = [np.linspace(0, 1, 9)[k] + u * 0.125 for k, u in zip(seg, t)]
    assert np.allclose(xs, np.linspace(0, 1, 5))


def test_match_ends_are_pinned_and_t_in_range():
    src, seg, t = S.match(_line(7, 1.3), _line(4, 0.9))
    assert seg[0] == 0 and t[0] == 0.0
    assert (seg[-1] == 2 and t[-1] == pytest.approx(1.0)) or (seg[-1] == 3)
    assert np.all((t >= 0) & (t <= 1)) and np.all(np.diff(seg) >= 0)


def test_stride_keeps_both_ends():
    src, _, _ = S.match(_line(8), _line(8), stride=3)
    assert list(src) == [0, 3, 6, 7]
    src, _, _ = S.match(_line(7), _line(7), stride=3)
    assert list(src) == [0, 3, 6]
    src, _, _ = S.match(_line(7), _line(7), stride=0)
    assert list(src) == list(range(7))


def test_notch_moves_the_ties_and_stays_monotone():
    a, b = _line(9), _line(9)
    plain = S.match(a, b)
    src, seg, t = S.match(a, b, notches=[(4, 6)])
    pos = seg + t
    assert pos[4] == pytest.approx(6.0)
    assert not np.allclose(pos, plain[1] + plain[2])
    assert np.all(np.diff(pos) > 0)
    assert pos[0] == 0.0 and pos[-1] == pytest.approx(8.0)


def test_two_notches_pin_both():
    pos = None
    src, seg, t = S.match(_line(11), _line(11), notches=[(7, 8), (3, 2)])
    pos = seg + t
    assert pos[3] == pytest.approx(2.0) and pos[7] == pytest.approx(8.0)
    assert np.all(np.diff(pos) > 0)


def test_notch_validation():
    a, b = _line(6), _line(6)
    with pytest.raises(ValueError):
        S.match(a, b, notches=[(1, 3), (2, 2)])      # crosses
    with pytest.raises(ValueError):
        S.match(a, b, notches=[(1, 3), (4, 3)])      # same target twice
    with pytest.raises(ValueError):
        S.match(a, b, notches=[(9, 1)])              # outside A
    with pytest.raises(ValueError):
        S.match(a, b, notches=[(1, 9)])              # outside B
    with pytest.raises(ValueError):
        S.match(a[:1], b)


def test_notch_at_an_end_is_harmless():
    src, seg, t = S.match(_line(6), _line(6), notches=[(0, 0), (5, 5)])
    assert np.allclose(seg + t, np.arange(6), atol=1e-9)


# ---- stitch rows ------------------------------------------------------

def test_rows_have_the_solver_layout_and_weights():
    ca, cb = [10, 11, 12], [20, 21, 22]
    ind, w = S.stitch_rows(ca, cb, np.array([0, 1, 2]), np.array([0, 0, 1]),
                           np.array([0.0, 0.5, 1.0]))
    assert ind[1] == [11, 11, 11, 20, 21, 21]
    assert w[1] == [1.0, 0.0, 0.0, 0.5, 0.5, 0.0]


def test_a_tie_at_a_vertex_names_that_vertex_alone():
    ind, w = S.stitch_rows([1, 2], [5, 6, 7], np.array([0, 1]), np.array([0, 1]),
                           np.array([0.0, 1.0]))
    assert ind[0] == [1, 1, 1, 5, 5, 5] and w[0] == [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    # the end of segment 1 is chain position 2
    assert ind[1] == [2, 2, 2, 7, 7, 7]


def test_end_collapse_for_a_full_match():
    a, b = _line(6, 1.1), _line(6, 1.0)
    src, seg, t = S.match(a, b)
    ind, w = S.stitch_rows(list(range(6)), list(range(100, 106)), src, seg, t)
    assert ind[0][3] == ind[0][4] == 100
    assert ind[-1][3] == ind[-1][4] == 105
    for row, wr in zip(ind, w):
        assert len(row) == 6 and wr[0] == 1.0 and wr[1] == wr[2] == 0.0
        assert wr[3] + wr[4] == pytest.approx(1.0)


# ---- pleated seams ----------------------------------------------------

def test_a_pleated_edge_ties_each_layer_where_it_lies():
    # A runs forward, back and forward again over the middle of the band.
    x = [0.0, 0.3, 0.6, 0.45, 0.3, 0.5, 0.7, 1.0]
    a = np.array([[v, 0.01, 0.0] for v in x])
    b = _line(11)
    at = S.lie_fractions(a, b)
    assert np.allclose(at, x)
    source, segment, t = S.match(a, b, at=at)
    ties = (segment + t) / 10.0
    assert source.tolist() == list(range(len(x)))
    assert np.allclose(ties, x)


# Pressed edges, as the places of their folds along the band in cm: the pleats of a
# panel that reach past its side seams are part of the edge.
PRESSED = {
    "knife": [0, 9, 4, 13, 8, 17, 12, 21, 16, 25, 20, 30],
    "box": [0, 10, 6, 15, 11, 20, 30],
    "kick at the start": [4, 0, 30],
    "kick at the end": [0, 30, 25],
}
RADIUS = 0.12


def _pressed(folds, step=0.01):
    """The places along the band of the vertices of a pressed edge, in meters, and how
    high each lies over the band."""
    along, high = [0.01 * folds[0]], [0.0]
    for k, (a, b) in enumerate(zip(folds, folds[1:])):
        many = round(abs(b - a) * 0.01 / step)
        along += list(0.01 * np.linspace(a, b, many + 1)[1:])
        high += [0.001 * (k % 3)] * many
    return np.array(along), np.array(high)


def _round_the_figure(along, high=0.0):
    """Points round a waist, *high* outside of the band."""
    angle = np.asarray(along) / RADIUS
    far = RADIUS + np.asarray(high)
    return np.stack([far * np.sin(angle), -far * np.cos(angle), np.full(len(angle), 1.0)], axis=1)


def _laid_flat(along, high, middle, turn=0.0):
    """The same edge in a panel that lies flat, its middle at *middle*."""
    x = along - 0.15
    c, s = np.cos(turn), np.sin(turn)
    return np.stack([c * x - s * high, s * x + c * high, np.zeros(len(x))], axis=1) + middle


@pytest.mark.parametrize("backward", (False, True))
@pytest.mark.parametrize("pleats", PRESSED)
def test_a_pleated_edge_ties_alike_wherever_the_panel_lies(pleats, backward):
    along, high = _pressed(PRESSED[pleats])
    band = _round_the_figure(np.linspace(0.0, 0.3, 21))
    at_the_band = _round_the_figure(along, 0.002 + high)
    # Where the band's stretch looks: its middle, and off the figure there.
    middle, face = _round_the_figure([0.15])[0], np.array([np.sin(1.25), -np.cos(1.25), 0.0])
    # The last one lies wholly past an end of the stretch.
    beside = middle + 0.1 * face + 0.6 * np.array([np.cos(1.25), np.sin(1.25), 0.0])
    places = [at_the_band, _laid_flat(along, high, beside, turn=1.25)] + [
        _laid_flat(along, high, middle + far * face + (0.0, 0.0, down), turn=1.25 + aslant)
        for far, down, aslant in ((0.03, 0.0, 0.0), (0.15, 0.0, 0.2), (0.3, 0.1, -0.3), (0.8, -0.9, 0.0))]
    for edge in places:
        if backward:
            edge = edge[::-1]
        at = S.lie_fractions(edge, band)
        told = (along / 0.3)[::-1] if backward else along / 0.3
        # Within a millimeter and a half on 30 cm, and never many vertices to one point.
        assert np.abs(at - told).max() < 0.005
        assert S.runs_against(at) == (told[-1] < told[0])


def test_a_pressed_edge_laid_away_needs_the_run_it_covers():
    along, high = _pressed(PRESSED["knife"])
    away = _laid_flat(along, high, np.array([0.1, -0.5, 1.0]))
    # The band laps over itself by 4 cm: with the lap, nothing says which end is which.
    with pytest.raises(S.NotOneLength) as said:
        S.lie_fractions(away, _round_the_figure(np.linspace(-0.04, 0.3, 35)))
    assert np.allclose([said.value.long_a, said.value.long_b], [0.3, 0.34], atol=1e-3)
    # At the band the places themselves say it.
    at = S.lie_fractions(_round_the_figure(along, 0.002 + high), _round_the_figure(np.linspace(-0.04, 0.3, 35)))
    assert np.abs(at - (along + 0.04) / 0.34).max() < 0.005


def test_a_pleated_edge_beside_a_straight_band_may_be_moved_along_it():
    along, high = _pressed(PRESSED["knife"])
    band = np.stack([np.linspace(0.0, 0.3, 21), np.zeros(21), np.zeros(21)], axis=1)
    for x, down in ((0.0, 0.002), (0.0, 0.4), (0.05, 0.4), (-0.2, 0.1)):
        at = S.lie_fractions(np.stack([along + x, high, np.full(len(along), -down)], axis=1), band)
        assert np.abs(at - along / 0.3).max() < 0.005


def test_an_edge_without_a_fold_ties_beside_a_straight_band_from_afar():
    edge = np.stack([np.linspace(0.0, 1.1, 6), np.full(6, -0.3), np.zeros(6)], axis=1)
    at = S.lie_fractions(edge, _line(8))
    assert np.allclose(at, np.minimum(edge[:, 0], 1.0))


def test_a_run_a_vertex_longer_than_the_edge_does_not_open_the_pleats():
    along, high = _pressed(PRESSED["box"])
    at = S.lie_fractions(_laid_flat(along, high, np.array([0.1, -0.5, 1.0])),
                         _round_the_figure(np.linspace(-0.01, 0.31, 33)))
    assert np.allclose(np.abs(np.diff(at)) * 0.32, np.abs(np.diff(along)), atol=3e-4)


def test_a_pleated_edge_goes_once_round_a_loop_from_where_it_lies():
    round_it = 2.0 * np.pi * RADIUS
    band = _round_the_figure(np.linspace(0.0, round_it, 61))
    band[-1] = band[0]
    folds = np.array([0.0, 0.3, 0.2, 0.5, 0.4, 1.0]) * 100.0 * round_it
    along, high = _pressed(folds)
    at = S.lie_fractions(_laid_flat(along, high, np.array([0.0, -0.9, 1.0])), band)
    step = np.diff(at)
    step -= np.round(step)
    assert np.allclose(np.abs(step) * round_it, np.abs(np.diff(along)), atol=2e-3)


def test_a_pleated_place_is_measured_on_the_cut_of_the_band():
    b = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    cut = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
    a = np.array([[0.5, 0.2, 0.0], [1.5, 0.2, 0.0]])
    assert np.allclose(S.lie_fractions(a, b, cut), [0.375, 0.875])


def test_a_pleated_match_needs_a_place_for_every_vertex():
    with pytest.raises(ValueError):
        S.match(_line(4), _line(4), at=[0.0, 1.0])


def test_the_layers_over_a_pleated_tie_are_counted():
    # Forward to 0.6, back to 0.3, forward to 1: three layers between those.
    at = [0.0, 0.2, 0.4, 0.6, 0.45, 0.3, 0.5, 0.7, 1.0]
    assert S.layers(at, range(len(at))).tolist() == [1, 1, 3, 2, 3, 2, 3, 1, 1]


def test_a_tie_takes_what_is_joined_to_its_vertex_but_not_the_band():
    from conftest import load_addon_module as load
    finished = load("core.finished")
    counts = {"cloth": 3, "side": 2, "band": 3}
    # Vertex 2 of the cloth is also sewn to the side piece and to the band's end.
    points = finished.seam_points(counts, [
        (("cloth", 2), ("side", 0), 0.0), (("cloth", 2), ("band", 2), 0.0)])
    ties = [(("cloth", 0), ("band", 0), ("band", 1), 0.25, 3),
            (("cloth", 2), ("band", 1), ("band", 2), 0.5, 1)]
    c, d, t, layers = finished.tie_table(counts, ties, points)
    assert c.tolist() == [5, -1, 6, 6, -1, -1, -1, -1]
    assert d.tolist() == [6, -1, 7, 7, -1, -1, -1, -1]
    assert np.allclose(t[[0, 2, 3]], [0.25, 0.5, 0.5]) and layers[0] == 3


def test_a_loop_of_a_band_has_one_layer_where_there_is_no_fold():
    at = [(0.5 + k / 24.0) % 1.0 for k in range(25)]
    assert S.layers(at, range(25), closed=True).tolist() == [1] * 25
    assert not S.runs_against(at, closed=True)
    assert S.runs_against(at[::-1], closed=True)


def test_a_pleated_edge_given_the_other_way_runs_against_the_band():
    at = [0.0, 0.6, 0.3, 1.0]
    assert not S.runs_against(at)
    assert S.runs_against([1.0 - v for v in at])
