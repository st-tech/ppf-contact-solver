"""TriMesh.triangulate follows drawn lines: mesh edges run along each one."""

import numpy as np
import pytest

from frontend import _mesh_


def _square(cache_dir):
    points = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
    segments = np.array([[0, 1], [1, 2], [2, 3], [3, 0]])
    return _mesh_.TriMesh.create(points, segments, cache_dir)


def _edge_pairs(tri):
    return {tuple(sorted((int(f[i]), int(f[(i + 1) % 3])))) for f in tri for i in range(3)}


def _check(mesh, chain, line):
    edges = _edge_pairs(mesh[1])
    for a, b in zip(chain, chain[1:]):
        assert tuple(sorted((int(a), int(b)))) in edges
    assert np.allclose(mesh[0][chain[0], :2], line[0])
    assert np.allclose(mesh[0][chain[-1], :2], line[-1])


def test_edges_run_along_bent_and_crossing_lines(tmp_path):
    bent = np.array([[-0.8, -0.3], [0.1, 0.35], [0.8, -0.3]])
    # Crosses the first line and starts on the outline.
    cross = np.array([[0.0, -1.0], [0.0, 0.8]])
    mesh = _square(str(tmp_path)).triangulate(target=200, lines=[bent, cross])
    assert len(mesh.stitch_lines) == 2
    _check(mesh, mesh.stitch_lines[0], bent)
    _check(mesh, mesh.stitch_lines[1], cross)
    assert set(mesh.stitch_lines[0]) & set(mesh.stitch_lines[1]), "the lines cross at a vertex"
    again = _square(str(tmp_path)).triangulate(target=200, lines=[bent, cross])
    assert [c.tolist() for c in again.stitch_lines] == [c.tolist() for c in mesh.stitch_lines]


def test_without_lines_there_are_none(tmp_path):
    assert _square(str(tmp_path)).triangulate(target=100).stitch_lines == ()


@pytest.mark.parametrize(
    "line", [[[0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [3.0, 0.0]]]
)
def test_a_line_that_cannot_be_followed_is_refused(tmp_path, line):
    with pytest.raises(ValueError):
        _square(str(tmp_path)).triangulate(target=100, lines=[line])
