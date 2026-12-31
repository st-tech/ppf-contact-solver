# File: _unique_pairs_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# core/numpy_mesh_utils.py: the different edges among pairs of vertex numbers are
# those numpy finds among rows, without a sort of rows.

import numpy as np

from conftest import load_addon_module

M = load_addon_module("core.numpy_mesh_utils")


def test_the_pairs_are_those_of_a_sort_of_rows():
    rng = np.random.default_rng(6)
    for k in range(200):
        pairs = rng.integers(0, 1 + k * 7, (int(rng.integers(0, 60)), 2)).astype(np.int32 if k % 2 else np.int64)
        got = M.unique_pairs(pairs)
        assert np.array_equal(got, np.unique(pairs, axis=0)) and got.dtype == pairs.dtype and got.shape[1:] == (2,)
        for asked in ({"return_counts": True}, {"return_index": True}, {"return_inverse": True, "return_counts": True}):
            found, *rest = M.unique_pairs(pairs, **asked)
            wanted, *others = np.unique(pairs, axis=0, **asked)
            assert np.array_equal(found, wanted) and len(rest) == len(others)
            assert all(np.array_equal(a.ravel(), b.ravel()) for a, b in zip(rest, others))


def test_large_vertex_numbers_do_not_run_over():
    top = 2**31 - 1
    pairs = np.array([[top, 0], [0, top], [top, top], [top, 0]], dtype=np.int32)
    assert M.unique_pairs(pairs).tolist() == [[0, top], [top, 0], [top, top]]


def test_a_flattened_piece_sorts_no_rows(monkeypatch):
    flatten = load_addon_module("core.flatten")
    at = np.arange(144).reshape(12, 12)
    tri = np.concatenate([np.stack([at[:-1, :-1], at[:-1, 1:], at[1:, 1:]], axis=2).reshape(-1, 3),
                          np.stack([at[:-1, :-1], at[1:, 1:], at[1:, :-1]], axis=2).reshape(-1, 3)])
    by_rows, unique = [], np.unique
    monkeypatch.setattr(np, "unique", lambda *a, **k: by_rows.append(k.get("axis")) or unique(*a, **k))
    assert len(flatten._boundary_ring(tri, 144)) == 44
    assert by_rows and set(by_rows) == {None}
