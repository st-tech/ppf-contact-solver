"""Wear: a strip with a known ridge pales on it and stays dark beside it, whatever the mesh."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_PATH = Path(__file__).resolve().parents[1] / "blender_addon" / "core" / "wear.py"
_SPEC = importlib.util.spec_from_file_location("wear", _PATH)
wear = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(wear)


def _ruled_strip(cell, long=0.3, wide=0.1):
    """A flat strip of triangles: its points, and the cloth."""
    a, b = int(round(long / cell)) + 1, int(round(wide / cell)) + 1
    x, y = np.meshgrid(np.arange(a) * cell, np.arange(b) * cell, indexing="ij")
    flat = np.stack([x.ravel(), y.ravel()], axis=1)
    at = np.arange(a * b).reshape(a, b)
    p, q, r, s = at[:-1, :-1].ravel(), at[1:, :-1].ravel(), at[1:, 1:].ravel(), at[:-1, 1:].ravel()
    triangles = np.concatenate([np.stack([p, q, r], 1), np.stack([p, r, s], 1)])
    edges = np.unique(np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1), axis=0)
    lengths = np.linalg.norm(flat[edges[:, 0]] - flat[edges[:, 1]], axis=1)
    return flat, wear.Cloth(edges, lengths, triangles, np.zeros(len(flat), dtype=int))


def _creased(flat, deep, at=0.15, width=0.012):
    return np.column_stack([flat, deep * np.exp(-((flat[:, 0] - at) / width) ** 2)])


def _row(flat, value, x):
    return value[(np.abs(flat[:, 0] - x) < 1e-6) & (np.abs(flat[:, 1] - 0.05) < 0.02)].mean()


def test_a_ridge_pales_and_a_valley_stays_dark():
    flat, cloth = _ruled_strip(0.005)
    out = wear.worn([wear.stands_out(cloth, _creased(flat, 0.012))])
    assert _row(flat, out, 0.15) > 0.8
    assert abs(_row(flat, out, 0.05)) < 0.02                      # far from it nothing happens
    back = wear.worn([wear.stands_out(cloth, _creased(flat, -0.012))])
    assert _row(flat, back, 0.15) < -0.8


def test_the_mesh_does_not_matter():
    high = []
    for cell in (0.01, 0.005, 0.0025):
        flat, cloth = _ruled_strip(cell)
        high.append(_row(flat, wear.stands_out(cloth, _creased(flat, 0.012)), 0.15))
    assert max(high) - min(high) < 0.12 * max(high), high


def test_smoothing_is_the_heat_equation():
    flat, cloth = _ruled_strip(0.005, 0.4, 0.2)
    size = 0.012
    bump = np.exp(-((flat - [0.2, 0.1]) ** 2).sum(axis=1) / (2 * size * size))[:, None].astype(np.float32)
    middle = np.argmax(bump)
    for spread, got in zip((wear.FINE, wear.WIDE), cloth.smoothed(bump)):
        assert got[middle, 0] == pytest.approx(size**2 / (size**2 + spread**2), rel=0.08)      # the diagonals of the mesh all run one way


def test_flat_and_moved_cloth_does_not_wear():
    flat, cloth = _ruled_strip(0.005)
    turn = np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))[0]
    placed = np.column_stack([flat, np.zeros(len(flat))]) @ turn.T + [1.0, -2.0, 30.0]
    assert np.abs(wear.worn([wear.stands_out(cloth, placed)])).max() < 0.02


def test_a_deep_crouch_outweighs_many_frames_at_rest():
    flat, cloth = _ruled_strip(0.005)
    rest, deep = (wear.stands_out(cloth, _creased(flat, d)) for d in (0.0, 0.02))
    mixed = wear.worn([rest] * 9 + [deep])
    assert _row(flat, mixed, 0.15) > 0.3


def test_the_frames_are_spread_over_all():
    assert wear.chosen(5, 60).tolist() == [0, 1, 2, 3, 4]
    some = wear.chosen(301, 61)
    assert len(some) == 61 and some[0] == 0 and some[-1] == 300 and (np.diff(some) == 5).all()
    assert len(wear.chosen(0, 60)) == 0


def test_no_frame_says_so():
    with pytest.raises(ValueError):
        wear.worn([])
