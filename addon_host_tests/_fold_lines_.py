# File: _fold_lines_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# The maths of the fold lines inside a piece (``core/fold_lines.py``).

import importlib
import sys
import types
from pathlib import Path

import numpy as np
import pytest

CORE = Path(__file__).resolve().parents[1] / "blender_addon" / "core"


@pytest.fixture(scope="module")
def fl():
    package = types.ModuleType("_fold_lines_core")
    package.__path__ = [str(CORE)]
    sys.modules[package.__name__] = package
    yield importlib.import_module(package.__name__ + ".fold_lines")
    for name in [n for n in sys.modules if n.startswith(package.__name__)]:
        del sys.modules[name]


def corners(faces):
    """``(loop_points, following, face)`` of *faces*."""
    points = np.concatenate(faces)
    after = np.concatenate([np.roll(f, -1) for f in faces])
    return points, after, np.repeat(np.arange(len(faces)), [len(f) for f in faces])


# Two squares side by side in the plane z = 0, front up, sharing the edge 1-4.
POINTS = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0], [1, 1, 0], [2, 1, 0]], float)
FACES = [[0, 1, 4, 3], [1, 2, 5, 4]]


def test_an_inner_edge_has_two_faces_and_a_cut_edge_has_not(fl):
    faces, ways, issue = fl.beside([(1, 4), (4, 1), (0, 1)], *corners(FACES), 6)
    assert issue.tolist() == [0, 0, fl.OPEN]
    assert sorted(faces[0].tolist()) == [0, 1]
    assert ways[0] == -ways[1] != 0


def test_faces_that_disagree_and_a_crowded_edge_are_told(fl):
    turned = [FACES[0], FACES[1][::-1]]
    assert fl.beside([(1, 4)], *corners(turned), 6)[2].tolist() == [fl.TURNED]
    assert fl.beside([(1, 4)], *corners([*FACES, [4, 1, 6]]), 7)[2].tolist() == [fl.CROWDED]


def test_only_the_corners_at_the_edges_are_searched(fl, monkeypatch):
    n = 60
    at = np.arange(n * n).reshape(n, n)
    faces = np.stack([at[:-1, :-1], at[:-1, 1:], at[1:, 1:], at[1:, :-1]], axis=2).reshape(-1, 4).tolist()
    run = at[30]
    searched = []

    class Counting:
        def __getattr__(self, name):
            return getattr(np, name)

        def isin(self, values, among):
            searched.append(len(values))
            return np.isin(values, among)

    monkeypatch.setattr(fl, "np", Counting())
    found, _ways, issue = fl.beside(np.stack([run[:-1], run[1:]], axis=1), *corners(faces), n * n)
    # The rows of faces above and below, one square apart.
    assert not issue.any() and (np.abs(found[:, 0] - found[:, 1]) == n - 1).all()
    assert 0 < sum(searched) <= 4 * n


def test_lines_join_edges_of_one_angle_and_close_a_loop(fl):
    edges = [(3, 2), (1, 2), (3, 4), (7, 8), (8, 9), (9, 7)]
    found = fl.lines(edges, [90, 90, -90, 30, 30, 30])
    assert found == [([3, 4], -90.0), ([7, 8, 9, 7], 30.0), ([1, 2, 3], 90.0)]
    assert sorted(map(sorted, fl.run_edges(run for run, _ in found))) == sorted(map(sorted, edges))


def test_an_angle_is_the_stored_one_in_short(fl):
    """Neither rounded nor joined with one that is nearly the same."""
    stored = np.array([33.3, 33.33333, 33.33349], dtype=np.float32)
    found = [angle for _, angle in fl.lines([(0, 1), (1, 2), (2, 3)], stored)]
    assert found[0] == 33.3
    assert np.array(found, dtype=np.float32).tolist() == stored.tolist()


def test_the_text_of_runs(fl):
    assert fl.runs_text([[0, 1, 2], [7, 8]]) == "0, 1, 2; 7, 8"


@pytest.mark.parametrize("run", [[1, 4], [4, 1]])
@pytest.mark.parametrize("angle", [90.0, -90.0])
def test_the_arc_goes_to_the_side_of_its_sign(fl, run, angle):
    """Its last segment is the line of the folded cloth: straight up from the
    edge at 90 degrees, whichever way the run is given."""
    faces, ways, _ = fl.beside([run], *corners(FACES), 6)
    centers = np.array([POINTS[FACES[f]].mean(axis=0) for f in faces[0]])
    start, tip = fl.mark(POINTS, run, centers, ways[0], angle)[-1]
    assert np.allclose(start, [1, 0.5, 0])
    out = (tip - start) / np.linalg.norm(tip - start)
    assert np.allclose(out, [0, 0, np.sign(angle)], atol=1e-9)
