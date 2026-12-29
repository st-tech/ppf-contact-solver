# File: _refine_carry_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# core/refine_carry.py: what a mesh holds, on its refined mesh and back. No
# Blender needed. The meshes themselves are the rig's to check
# (bl_refine_shells).

from pathlib import Path

import numpy as np
import pytest

from conftest import load_addon_module

ROOT = Path(__file__).resolve().parents[1]
carry = load_addon_module("core.refine_carry")
refine = load_addon_module("core.refine")


def test_the_add_on_and_the_frontend_refine_alike():
    """The two copies differ in the license line alone."""
    ours = (ROOT / "blender_addon" / "core" / "refine.py").read_text().splitlines()
    theirs = (ROOT / "frontend" / "_refine_.py").read_text().splitlines()
    differs = [(a, b) for a, b in zip(ours, theirs) if a != b]
    assert len(ours) == len(theirs)
    assert differs == [("# License: GPL-3.0-or-later", "# License: Apache v2.0")]


def sheet(n=6):
    x, y = np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, n + 1), indexing="ij")
    at = np.arange((n + 1) ** 2).reshape(n + 1, n + 1)
    a, b, c, d = at[:-1, :-1].ravel(), at[1:, :-1].ravel(), at[1:, 1:].ravel(), at[:-1, 1:].ravel()
    tri = np.concatenate((np.stack((a, b, c), 1), np.stack((a, c, d), 1)))
    return np.stack((x.ravel(), y.ravel(), 0 * x.ravel()), 1), tri, at


@pytest.fixture(scope="module")
def folded():
    rest, tri, at = sheet()
    # Waves along y, so the sides x = 0 and x = 1 are cut. The far vertex is
    # of no triangle.
    rest = np.concatenate((rest, [[5.0, 5.0, 5.0]]))
    wave = rest.copy()
    wave[:, 2] = 0.06 * np.sin(16.0 * rest[:, 1])
    run = refine.evidence(rest, tri, refine.measure(rest, tri, [rest, wave]))
    mesh = refine.refine(rest, tri, [run], 6 * len(tri))
    assert mesh.added > 20
    return rest, tri, at, mesh


def seam(grid, **more):
    return {"a": grid[0].tolist(), "b": grid[-1].tolist(), "notches": [[2, 3]], "a_count": 50, "b_count": 50, **more}


def test_what_the_runs_asked_for_is_kept_a_piece_at_a_time(folded):
    rest, tri, _at, mesh = folded
    x = mesh.on_vertices(rest)
    bent = x + np.stack((0 * x[:, 0], 0 * x[:, 0], 0.02 * np.sin(9 * x[:, 0])), axis=1)
    first = refine.evidence(rest, tri, refine.measure(rest, tri, [x[:len(rest)], bent[:len(rest)]]))
    second = refine.evidence(x, mesh.tri, refine.measure(x, mesh.tri, [x, bent]), mesh)
    held = carry.packed(mesh.face_source, mesh.corner_weight.mean(axis=1), [first, second])
    face, weight, runs = carry.unpacked(held)
    assert (face == mesh.face_source).all() and np.allclose(weight, mesh.corner_weight.mean(axis=1), atol=1e-6)
    # Another piece, refined once, joins at the latest run and comes out again.
    joined = carry.joined_runs([runs, [first]], [0, len(tri)])
    assert [len(run.face) for run in joined] == [len(tri), len(mesh.tri) + len(tri)]
    mine, other = (carry.runs_on_piece(joined, (k * len(tri), (k + 1) * len(tri))) for k in (0, 1))
    assert len(mine) == 2 and len(other) == 1
    for a, b in ((mine[0], first), (mine[1], second), (other[0], first)):
        for key in ("face", "weight", "area", "need"):
            assert np.allclose(getattr(a, key), getattr(b, key), rtol=1e-5, atol=1e-6)


def test_values_are_mixed_or_taken_whole(folded):
    rest, _tri, _at, mesh = folded
    assert np.allclose(carry.on_points(mesh, rest, True)[:len(rest)], rest)
    names = np.arange(len(rest), dtype=np.int32)
    taken = carry.on_points(mesh, names, False)
    assert taken.dtype == np.int32 and (mesh.parent == taken[:, None]).any(axis=1).all()
    left = rest[:, 0] < 0.4
    assert (carry.on_points(mesh, rest, True)[carry.on_points(mesh, left, False), 0] < 0.4).all()


def test_an_edge_knows_the_edge_it_lies_on(folded):
    rest, tri, _at, mesh = folded
    whole = np.concatenate((refine.edge_table(tri)[0], [[0, len(rest) - 1]]))
    of = carry.edge_sources(mesh, whole, np.concatenate((mesh.edge[:, ::-1], [[0, len(rest) - 1], [0, 2]])))
    held = np.sort(mesh.edge_source, axis=1)
    assert (np.sort(whole[of[:len(held)]], axis=1) == held).all()
    assert of[-2] == len(whole) - 1 and of[-1] == -1


def test_a_seam_goes_there_and_back(folded):
    rest, _tri, at, mesh = folded
    old = seam(at, at=np.linspace(0, 1, 7).tolist())
    new = carry.refined_seam(old, mesh, None)
    assert len(new["a"]) > 7 and new["b"] == old["b"] and new["a_count"] == len(mesh.parent) and new["b_count"] == 50
    along = mesh.on_vertices(rest)[new["a"]]
    assert np.allclose(along[:, 0], 0.0) and (np.diff(along[:, 1]) > 0).all()
    assert np.allclose(new["at"], along[:, 1])
    i, j = new["notches"][0]
    assert new["a"][i] == old["a"][2] and j == 3
    assert carry.coarse_seam(new, len(rest), None) == {**old, "a_count": len(rest)}


def test_a_seam_round_a_closed_edge_keeps_the_short_way(folded):
    _rest, _tri, at, mesh = folded
    loop = at[-1].tolist() + [int(at[-1][0])]
    places = [0.8, 0.9, 0.0, 0.1, 0.2, 0.3, 0.4]
    new = carry.refined_seam({**seam(at, at=places), "b": loop}, mesh, None)
    steps = np.diff(np.array(new["at"]))
    steps -= np.round(steps)
    assert (steps > 0).all() and steps.max() <= 0.1 + 1e-9 and np.isclose(steps.sum(), 0.6)


def test_a_seam_on_no_edge_of_the_cloth_is_refused(folded):
    _rest, _tri, at, mesh = folded
    with pytest.raises(ValueError, match="share no edge"):
        carry.refined_seam({**seam(at), "a": [0, 2]}, mesh, None)


def test_a_seam_sewn_after_refining_does_not_go_back(folded):
    rest, _tri, at, _mesh = folded
    with pytest.raises(ValueError, match="sewn on vertices"):
        carry.coarse_seam({**seam(at), "a": [0, len(rest) + 3]}, len(rest), None)
    with pytest.raises(ValueError, match="notch"):
        carry.coarse_seam({**seam(at), "a": [0, len(rest) + 3, 1], "notches": [[1, 0]]}, len(rest), None)


@pytest.mark.parametrize("width", [4, 6])
def test_a_stored_stitch_goes_there_and_back(width):
    side = width - 3
    row = lambda a, b: [a] * side + [b, b, b]
    ones = [1.0] + [0.0] * (side - 1) + [1.0, 0.0, 0.0]
    old = {"ind": [row(0, 5), row(1, 6)], "w": [ones, ones], "source_points": [[0.0, 0, 0], [1.0, 0, 0]],
           "target_points": [[0.0, 1, 0], [1.0, 1, 0]], "layers": [0, 0], "welded_rows": [0]}
    new = carry.grown_stitch(old, np.array([[50, 60]]), np.array([[0, 1]]), np.array([[0.25, 0.75]]))
    assert new["ind"][2] == row(50, 60) and new["w"][2] == ones and new["source_points"][2] == [0.75, 0.0, 0.0]
    assert carry.coarse_stitch(new, 50, None) == old and carry.coarse_stitch(new, None, 60) == old
    with pytest.raises(ValueError, match="snapped on vertices"):
        carry.coarse_stitch(old, 0, None)


