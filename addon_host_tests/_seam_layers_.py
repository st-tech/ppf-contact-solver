# File: _seam_layers_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# The layers along a seam (``core/seam_layers.py``): a strip counts with its width
# on any mesh, and layers that are held bend harder than layers that slide.

import importlib
import os
import sys
import types

import numpy as np

# The package of the core modules alone: the add-on's own needs Blender.
_alone = types.ModuleType("core_of_the_seam_layers")
_alone.__path__ = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "blender_addon", "core")]
sys.modules[_alone.__name__] = _alone
seam_layers = importlib.import_module(_alone.__name__ + ".seam_layers")


def _grid(step, size=0.2):
    n = round(size / step) + 1
    v = np.arange(n * n).reshape(n, n)              # the first index runs away from the edge
    flat = np.array([[i * step, j * step] for i in range(n) for j in range(n)])
    sides = np.concatenate([np.stack([v[:-1].ravel(), v[1:].ravel()], 1), np.stack([v[:, :-1].ravel(), v[:, 1:].ravel()], 1)])
    return flat, sides, np.stack([v[0, :-1], v[0, 1:]], 1), n


def test_a_strip_counts_with_its_width_on_any_mesh():
    for step in (0.002, 0.005, 0.01, 0.02, 0.04):
        flat, sides, edge, n = _grid(step)
        for width in (0.004, 0.01, 0.025):
            bend, stretch = seam_layers.factors(flat, sides, np.zeros(len(flat), int), [(edge, width, 3, "SLIDE")])
            across = stretch.reshape(n, n)[:, n // 2] - 1.0
            strip = float(((across[1:] + across[:-1]) * 0.5 * step).sum()) / 2.0
            assert abs(strip - width) < 1e-9, (step, width, strip)
            assert np.isclose((bend.max() - 1.0) / (stretch.max() - 1.0), (seam_layers.BENDING["SLIDE"][1] - 1.0) / 2.0)


def test_layers_that_are_held_bend_harder_and_one_layer_is_plain():
    for held in seam_layers.BENDING:
        assert seam_layers.bending(1, held) == 1.0
        steps = [seam_layers.bending(n, held) for n in np.linspace(1.0, 10.0, 40)]
        assert (np.diff(steps) > 0.0).all()
        assert np.allclose([seam_layers.bending(n, held) for n in (2, 3, 4)], seam_layers.BENDING[held])
    for n in (2, 3, 4):
        slide, fold, both = (seam_layers.bending(n, h) for h in ("SLIDE", "FOLD", "BOTH"))
        assert n <= slide < fold < both


def test_a_piece_without_layers_stays_as_it_is():
    flat, sides, edge, _n = _grid(0.02)
    for strips in ([], [(edge, 0.0, 3, "FOLD")], [(edge, 0.02, 1, "FOLD")]):
        bend, stretch = seam_layers.factors(flat, sides, np.zeros(len(flat), int), strips)
        assert (bend == 1.0).all() and (stretch == 1.0).all()


def test_the_strip_stays_on_its_part_of_the_piece():
    flat, sides, edge, n = _grid(0.02)
    both = np.concatenate([flat, flat])             # two parts that lie on one another in the pattern
    islands = np.repeat([0, 1], len(flat))
    bend, _ = seam_layers.factors(both, np.concatenate([sides, sides + len(flat)]), islands, [(edge, 0.02, 2, "FOLD")])
    assert bend[:len(flat)].max() > 1.0 and (bend[len(flat):] == 1.0).all()


def _to_lines_by_brute_force(flat, islands, edges):
    best = np.full(len(flat), 1.0)
    for i, part in enumerate(islands):
        for a, b in edges:
            if islands[a] == part:
                way = flat[b] - flat[a]
                t = min(max(((flat[i] - flat[a]) * way).sum() / max((way * way).sum(), 1e-30), 0.0), 1.0)
                best[i] = min(best[i], np.linalg.norm(flat[i] - flat[a] - t * way))
    return best


def test_the_distances_to_the_edges_are_those_to_every_edge():
    finished = importlib.import_module(_alone.__name__ + ".finished")
    rng = np.random.default_rng(3)
    for k in range(60):
        n = int(rng.integers(2, 250))
        flat = rng.random((n, 2 + k % 2)) * (0.05 if k % 3 else 3.0)
        islands = rng.integers(0, 1 + k % 3, n)
        edges = rng.integers(0, n, (int(rng.integers(0, 30)), 2))
        slow = _to_lines_by_brute_force(flat, islands, edges)
        assert np.allclose(finished._to_lines(flat, islands, edges), slow, rtol=0, atol=1e-12)
        near = finished._to_lines(flat, islands, edges, 0.01)
        assert np.allclose(np.minimum(near, 0.01), np.minimum(slow, 0.01), rtol=0, atol=1e-12)


def test_a_strip_is_not_measured_from_every_vertex_to_every_edge(monkeypatch):
    finished = importlib.import_module(_alone.__name__ + ".finished")
    measured = []

    class Counting:
        def __getattr__(self, name):
            return getattr(np, name)

        def clip(self, values, *args):
            measured.append(np.size(values))
            return np.clip(values, *args)

    monkeypatch.setattr(finished, "np", Counting())
    counts = []
    for step in (0.005, 0.00125):               # 41 and 161 vertices a side
        flat, sides, edge, _n = _grid(step)
        measured.clear()
        seam_layers.factors(flat, sides, np.zeros(len(flat), int), [(edge, 0.01, 3, "SLIDE")])
        counts.append(sum(measured))
        assert counts[-1] < len(flat) * len(edge) / 4, (counts, len(flat) * len(edge))
    # 15 times the vertices and 4 times the edges: all pairs would be 61 times as many.
    assert counts[1] < 25 * counts[0], counts
