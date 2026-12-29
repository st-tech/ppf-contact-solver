# File: _tailor_seam_suggest_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# core/seam_suggest.py and the ease modes, notch pairing, joins and gap rules
# of core/seam.py: the pure maths of the tailoring workflow.

import numpy as np
import pytest

from conftest import load_addon_module

S = load_addon_module("core.seam")
G = load_addon_module("core.seam_suggest")


def _line(n, length=1.0, y=0.0, x0=0.0):
    x = np.linspace(0.0, length, n) + x0
    return np.stack([x, np.full(n, y), np.zeros(n)], axis=1)


def _square(x0, size=1.0, n=5):
    """Vertices and boundary edges of an n x n grid square (ring only)."""
    pts, ring = [], []
    for i in range(n):
        pts.append((x0 + size * i / (n - 1), 0.0, 0.0))
    for k in range(1, n):
        pts.append((x0 + size, size * k / (n - 1), 0.0))
    for i in range(n - 2, -1, -1):
        pts.append((x0 + size * i / (n - 1), size, 0.0))
    for k in range(n - 2, 0, -1):
        pts.append((x0, size * k / (n - 1), 0.0))
    ids = list(range(len(pts)))
    edges = list(zip(ids, ids[1:] + ids[:1]))
    return np.array(pts), edges


# ---- ease modes ---------------------------------------------------------

@pytest.mark.parametrize("mode", S.EASE_MODES)
def test_ease_curve_is_increasing_with_fixed_ends(mode):
    u = np.linspace(0.0, 1.0, 41)
    g = S.ease_curve(u, mode, 3.0)
    assert g[0] == pytest.approx(0.0) and g[-1] == pytest.approx(1.0)
    assert np.all(np.diff(g) >= 0.0)


def test_unknown_ease_mode_is_refused():
    with pytest.raises(ValueError):
        S.ease_curve(0.5, "bunch")


def test_uniform_is_the_arclength_default():
    a, b = _line(6, 1.1), _line(8, 1.0, y=0.3)
    base = S.match(a, b)
    same = S.match(a, b, ease="uniform", power=5.0)
    for x, y in zip(base, same):
        assert np.allclose(x, y)


def _target_fraction(a, b, **kw):
    src, seg, t = S.match(a, b, **kw)
    fb = S.arc_fractions(b)
    return fb[seg] + t * (fb[seg + 1] - fb[seg])


def test_middle_gathers_the_excess_at_the_middle():
    a, b = _line(11, 1.2), _line(11, 1.0, y=0.3)
    uniform = _target_fraction(a, b)
    mid = _target_fraction(a, b, ease="middle", power=2.0)
    # Ties stay in order, ends hold, and the middle ties bunch together.
    assert np.all(np.diff(mid) >= 0.0)
    assert mid[0] == pytest.approx(0.0) and mid[-1] == pytest.approx(1.0)
    assert np.diff(mid)[4:6].sum() < np.diff(uniform)[4:6].sum()
    assert np.diff(mid)[0] > np.diff(uniform)[0]


def test_start_and_end_gather_at_their_end():
    a, b = _line(11, 1.2), _line(11, 1.0, y=0.3)
    uniform = np.diff(_target_fraction(a, b))
    start = np.diff(_target_fraction(a, b, ease="start", power=2.0))
    end = np.diff(_target_fraction(a, b, ease="end", power=2.0))
    assert start[0] < uniform[0] and start[-1] > uniform[-1]
    assert end[-1] < uniform[-1] and end[0] > uniform[0]


def test_ease_curve_works_between_notches():
    a, b = _line(11, 1.2), _line(11, 1.0, y=0.3)
    tf = _target_fraction(a, b, notches=[(5, 5)], ease="start", power=2.0)
    assert tf[5] == pytest.approx(0.5)            # the notch still holds
    assert np.all(np.diff(tf) >= 0.0)


def test_ease_levels():
    assert S.ease_level(0.2) == "matched"
    assert S.ease_level(-3.0) == "ease"
    assert S.ease_level(8.0) == "heavy"
    assert S.ease_level(-30.0) == "mismatch"


# ---- notch pairing, joins, gaps ----------------------------------------------

def _elbow(n=5, flip=False):
    leg = _line(n, 1.0)
    up = np.stack([np.full(n, 1.0), np.linspace(0.0, 1.0, n), np.zeros(n)], axis=1)[1:]
    pts = np.vstack([leg, up])
    return pts[::-1] if flip else pts


def test_corner_positions_and_auto_notches_pair_equal_counts():
    a, b = _elbow(5), _elbow(7) * 1.1
    assert S.corner_positions(a) == [4]
    assert S.auto_notches(a, b) == [(4, 6)]


def test_auto_notches_need_matching_counts():
    straight = _line(5)
    assert S.auto_notches(_elbow(5), straight) == []
    assert S.auto_notches(straight, straight) == []


def test_join_runs_around_a_corner():
    assert S.join_runs([[0, 1, 2], [2, 3, 4]]) == [0, 1, 2, 3, 4]
    assert S.join_runs([[0, 1, 2], [4, 3, 2]]) == [0, 1, 2, 3, 4]
    with pytest.raises(ValueError):
        S.join_runs([[0, 1], [5, 6]])


def test_bring_translation_leaves_the_keep_gap():
    src = _line(4, 1.0)
    tgt = _line(4, 1.0, y=2.0)
    move = S.bring_translation(src, tgt, 0.05)
    assert np.allclose(move, [0.0, 1.95, 0.0])
    assert np.allclose(S.bring_translation(src, src, 0.05), 0.0)
    # Eased seam: A is longer, the move still goes straight across.
    longer = _line(4, 1.2)
    assert np.allclose(S.bring_translation(longer, tgt, 0.05), [0.0, 1.95, 0.0])


def test_gap_status():
    src = _line(4, 1.0)
    assert S.gap_status(src, _line(4, 1.0, y=0.001), 0.01, 1.0) == "too_close"
    assert S.gap_status(src, _line(4, 1.0, y=0.5), 0.01, 1.0) == "ok"
    assert S.gap_status(src, _line(4, 1.0, y=5.0), 0.01, 1.0) == "far"


# ---- find seams -----------------------------------------------------------

def test_boundary_runs_cut_a_square_into_its_four_sides():
    pts, edges = _square(0.0)
    runs = G.boundary_runs(edges, pts)
    assert len(runs) == 4
    assert all(abs(r["length"] - 1.0) < 1e-9 and not r["closed"] for r in runs)
    # A loop with no corner stays whole.
    t = np.linspace(0, 2 * np.pi, 33)[:-1]
    ring = np.stack([np.cos(t), np.sin(t), np.zeros_like(t)], axis=1)
    loop = G.boundary_runs([(i, (i + 1) % 32) for i in range(32)], ring)
    assert len(loop) == 1 and loop[0]["closed"]


def _panel_mesh(name, x0, size=1.0, n=5):
    pts, edges = _square(x0, size, n)
    runs = G.boundary_runs(edges, pts)
    for r in runs:
        r["points"] = pts[r["vertices"]]
    return {"name": name, "runs": runs}


def test_suggest_pairs_the_facing_sides_once():
    out = G.suggest([_panel_mesh("Front", 0.0), _panel_mesh("Back", 1.2)], min_score=0.5)
    assert len(out) == 4          # every side has a twin, each run used once
    used_a = {tuple(s["vertices_a"]) for s in out}
    used_b = {tuple(s["vertices_b"]) for s in out}
    assert len(used_a) == 4 and len(used_b) == 4
    best = out[0]
    assert best["score"] >= out[-1]["score"] and abs(best["ease_percent"]) < 1e-6
    # The nearest sides (Front's right with Back's left) come first.
    assert out[0]["vertices_a"][0] in range(4, 9) and out[0]["vertices_b"][0] in (0, 16, 15, 14, 13, 12, 8, 9)


def test_suggest_rejects_mismatched_lengths():
    out = G.suggest([_panel_mesh("Big", 0.0, 1.0), _panel_mesh("Small", 3.0, 0.5)],
                    min_score=0.0, max_ease_percent=10.0)
    assert out == []
    some = G.suggest([_panel_mesh("Big", 0.0, 1.0), _panel_mesh("Small", 3.0, 0.5)],
                     min_score=0.0, max_ease_percent=150.0)
    assert len(some) == 4 and all(abs(s["ease_percent"] - 100.0) < 1e-6 for s in some)


def test_suggest_prefers_a_shape_match_and_skips_short_runs():
    elbow = {"name": "P", "runs": [{"vertices": list(range(9)), "closed": False,
                                    "points": _elbow(5)}]}
    bent = {"name": "Q", "runs": [{"vertices": list(range(9)), "closed": False,
                                   "points": _elbow(5) + [3.0, 0.0, 0.0]}]}
    straight = {"name": "R", "runs": [{"vertices": list(range(5)), "closed": False,
                                       "points": _line(5, 2.0, y=0.1)}]}
    out = G.suggest([elbow, bent, straight], min_score=0.5, max_ease_percent=50.0)
    assert (out[0]["object_a"], out[0]["object_b"]) == ("P", "Q")
    assert G.suggest([elbow, bent], min_length=10.0) == []


# ---- cost ---------------------------------------------------------------


def _corner_calls(monkeypatch, count):
    """Calls of ``corner_positions`` that suggesting *count* pieces makes."""
    pieces = [{"name": str(k), "runs": [
        {"vertices": list(range(5)), "closed": False, "points": _line(5, y=float(k))}
    ]} for k in range(count)]
    calls = []
    real = S.corner_positions
    with monkeypatch.context() as patch:
        patch.setattr(G._seam, "corner_positions",
                      lambda *a, **kw: calls.append(1) or real(*a, **kw))
        found = G.suggest(pieces, min_score=0.0)
    assert len(found) == count // 2
    return len(calls)


def test_suggest_reads_each_run_once_not_once_per_pair(monkeypatch):
    for count in (8, 16):
        assert _corner_calls(monkeypatch, count) <= 2 * count


def test_corner_positions_matches_the_vertex_by_vertex_rule():
    rng = np.random.default_rng(0)
    for trial in range(200):
        n = int(rng.integers(0, 12))
        # Integer points repeat, so zero-length steps are covered.
        pts = rng.integers(0, 3, (n, 3)).astype(float) if trial % 2 else rng.normal(size=(n, 3))
        for limit in (0.0, 35.0, 91.0):
            want = []
            for i in range(1, n - 1):
                u, v = pts[i] - pts[i - 1], pts[i + 1] - pts[i]
                nu, nv = np.linalg.norm(u), np.linalg.norm(v)
                if nu <= 0.0 or nv <= 0.0:
                    continue
                cos = float(np.clip((u @ v) / (nu * nv), -1.0, 1.0))
                if np.degrees(np.arccos(cos)) >= limit:
                    want.append(i)
            assert S.corner_positions(pts, limit) == want
