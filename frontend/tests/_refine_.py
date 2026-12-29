# File: frontend/tests/_refine_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# Refining a cloth mesh where a run folded, and carrying a scene over to it.
#
#   * Compressed cloth is cut where it is compressed, a crease along the crease,
#     and a flat cloth or a smoothly rolled one not at all or evenly.
#   * The refined mesh bends as stiffly as a regular one, in every direction.
#   * A later run takes triangles away again where they were not needed.
#   * Vertices of the source stay in place, the surface is the same surface, and
#     weights, corners and split edges read back the values of the source.
#   * Two linked edges are cut together; a fixed one is not; the triangle limit
#     and the shortest edge hold.
#   * `Scene.refine` carries pins, their moves, maps, UVs, seams within an object
#     and between objects, fold lines and stitch lines, over two passes, and the
#     refined scene builds without a violation.

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from frontend import _refine_ as R
    from frontend._asset_ import AssetManager
    from frontend._multipass_ import run_passes
    from frontend._scene_ import Scene
except ImportError:
    pytest.skip(
        "frontend._rust extension not built; run `cargo build --release` first",
        allow_module_level=True,
    )


def grid(n, size=1.0, jitter=0.0):
    g = np.linspace(0.0, size, n)
    x, y = np.meshgrid(g, g, indexing="ij")
    V = np.stack((x.ravel(), y.ravel(), 0.0 * x.ravel()), axis=1)
    if jitter:
        inner = ((V[:, :2] > 0) & (V[:, :2] < size)).all(axis=1, keepdims=True)
        V[:, :2] += np.random.default_rng(0).uniform(-jitter, jitter, (len(V), 2)) * inner
    i = np.arange(n * n).reshape(n, n)
    a, b, c, d = (q.ravel() for q in (i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]))
    return V, np.concatenate((np.stack((a, b, c), 1), np.stack((a, c, d), 1)))


def rolled(V, radius):
    t = V[:, 0] / radius
    return np.stack((radius * np.sin(t), V[:, 1], radius * (1 - np.cos(t))), axis=1)


def area(V, F):
    return np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])[:, 2] / 2


def pressed(V, middle=0.25, width=0.1, by=0.1):
    """Compressed along x, in the plane, around x = middle."""
    X = V.copy()
    X[:, 0] -= by * width * np.tanh((V[:, 0] - middle) / width)
    return X


def asked(X, T, *shapes, **more):
    return R.evidence(X, T, R.measure(X, T, shapes, **more))


def middles(V, F):
    return V[F].mean(axis=1)


def test_compressed_cloth_is_cut_where_it_is_compressed():
    X, T = grid(21, jitter=0.005)
    r = R.refine(X, T, [asked(X, T, pressed(X))], 3000)
    Y = r.on_vertices(X)
    x = middles(Y, r.tri)[:, 0]
    near, far = (np.abs(x - 0.25) < 0.1).sum() / 0.2, (x > 0.6).sum() / 0.4
    assert 2990 <= len(r.tri) <= 3000 and near > 4 * far


def test_the_energy_is_that_of_the_solver():
    X, T = grid(21)
    e = R.measure(X, T, [X * [0.98, 1.0, 1.0]], young=500.0, density=0.2)
    assert e.total == pytest.approx(0.5 * 500 * 0.2 * 0.02**2) and e.share == pytest.approx(1.0)
    # Stretched cloth and smoothly rolled cloth are resolved.
    assert R.measure(X, T, [X * [1.02, 1.0, 1.0]]).share < 1e-9
    fine, F = grid(81)
    bent = R.measure(fine, F, [rolled(fine, 0.2)], young=1e-6)
    crease = fine.copy()
    crease[:, 2] = np.maximum(fine[:, 0] - 0.5, 0.0)
    sharp = R.measure(fine, F, [crease], young=1e-6)
    assert bent.share < 0.25 and sharp.share > 0.3
    middle = np.abs(middles(fine, F)[:, 0] - 0.5) < 0.03
    assert sharp.wrong[middle].sum() > 0.99 * sharp.wrong.sum()


def test_flat_cloth_asks_for_nothing_whichever_way_it_is_turned():
    X, T = grid(11, jitter=0.02)
    turn = np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))[0]
    turn *= np.sign(np.linalg.det(turn))
    same = R.refine(X, T, [asked(X, T, X, (X @ turn.T + 3.0).astype(np.float32))], 5000)
    assert same.added == 0 and np.array_equal(same.tri, T)


def test_the_refined_mesh_bends_as_a_regular_one():
    def energy(V, F, angle):
        c, s = np.cos(angle), np.sin(angle)
        turn = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])
        shape = rolled(V @ turn.T, 0.3) @ turn
        return R.measure(V, F, [shape], young=1e-9).total

    X, T = grid(17)
    slanted = X.copy()  # a fold that follows no edge of the mesh
    t = X[:, :2] @ [0.8, 0.6]
    slanted[:, :2] -= 0.01 * np.tanh((t[:, None] - 0.7) / 0.05) * [0.8, 0.6]
    r = R.refine(X, T, [asked(X, T, slanted)], 4000)
    angles = np.arange(6) * np.pi / 6
    # The hinges of a grid whose diagonals all run one way are 0.59 to 1.74
    # times as stiff as their mean, by the way it bends. The refined mesh keeps
    # inside that; one of slanted triangles was up to 19 times too stiff.
    right = np.array([energy(*grid(65), a) for a in angles])
    have = np.array([energy(r.on_vertices(X), r.tri, a) for a in angles])
    assert right.min() < have.min() and have.max() < right.max()


def test_triangles_go_away_where_later_runs_do_not_need_them():
    X, T = grid(17)
    first = asked(X, T, pressed(X, 0.2))
    r = R.refine(X, T, [first], 2000)

    def left(mesh):
        return (middles(mesh.on_vertices(X), mesh.tri)[:, 0] < 0.35).sum()

    Y, runs = r.on_vertices(X), [first]
    for _ in range(3):
        runs.append(R.evidence(Y, r.tri, R.measure(Y, r.tri, [pressed(Y, 0.8)]), r))
        now = R.refine(X, T, runs, 2000)
        Y, r = now.on_vertices(X), now
    assert left(r) < 0.6 * left(R.refine(X, T, [first], 2000))


@pytest.mark.parametrize("limit", [900, 1500, 6000])
def test_the_surface_and_everything_on_it_stays(limit):
    X, T = grid(21, jitter=0.012)
    r = R.refine(X, T, [asked(X, T, pressed(X))], limit)
    Y = r.on_vertices(X)
    assert np.array_equal(Y[: len(X)], X) and r.added > 20
    assert 0.98 * limit <= len(r.tri) <= limit
    assert area(Y, r.tri).min() > 0 and area(Y, r.tri).sum() == pytest.approx(1.0)
    assert np.allclose(r.weight.sum(axis=1), 1.0) and r.weight.min() >= 0.0
    assert np.allclose(r.on_corners(X[T]), Y[r.tri])
    assert np.allclose(np.bincount(r.face_source, area(Y, r.tri)), area(X, T))
    edges, of = R.edge_table(r.tri)
    assert np.bincount(of.ravel()).max() == 2
    # Nothing hangs: the open edges are those of the source, divided.
    rim = edges[np.bincount(of.ravel()) == 1]
    assert np.linalg.norm(Y[rim[:, 1]] - Y[rim[:, 0]], axis=1).sum() == pytest.approx(4.0)
    source, _ = R.edge_table(T)
    _, row = r.split_edges(source)
    assert len(np.unique(row)) == len(source)


def test_the_shortest_edge_holds():
    X, T = grid(9)
    r = R.refine(X, T, [asked(X, T, pressed(X))], 100000, min_edge=0.03)
    Y = r.on_vertices(X)
    edges, _ = R.edge_table(r.tri)
    assert r.added and np.linalg.norm(Y[edges[:, 1]] - Y[edges[:, 0]], axis=1).min() > 0.7 * 0.03


def test_split_edges_run_as_they_were_given():
    X, T = grid(9)
    r = R.refine(X, T, [asked(X, T, X * [0.95, 1.0, 1.0])], 512)
    pairs = np.array([[0, 9], [18, 9], [0, 1]])
    edges, row = r.split_edges(pairs)
    Y = r.on_vertices(X)
    assert row.tolist() == [0, 0, 1, 1, 2, 2]
    step = Y[edges[:, 1]] - Y[edges[:, 0]]
    assert (step[:2, 0] > 0).all() and (step[2:4, 0] < 0).all()
    assert edges[0, 1] == edges[1, 0] and edges[0, 0] == 0 and edges[1, 1] == 9


def test_linked_edges_are_cut_together_and_fixed_ones_never():
    X, T = grid(9)
    B = X + [2.0, 0.0, 0.0]
    both, tri = np.concatenate((X, B)), np.concatenate((T, T + len(X)))
    shape = np.concatenate((X * [0.95, 0.95, 1.0], B))  # only the first is compressed
    side = np.arange(8) + 72
    link = np.stack((np.stack((side, side + 1), 1), np.stack((side - 72 + 81, side - 71 + 81), 1)), 1)
    runs = [asked(both, tri, shape)]
    r = R.refine(both, tri, runs, 1500, link=link)
    Y = r.on_vertices(both)
    assert len(r.link) >= 16
    assert np.allclose(Y[r.link[:, 0]][..., 1], Y[r.link[:, 1]][..., 1])
    r = R.refine(both, tri, runs, 1500, fixed=link[:, 0])
    assert r.added and (r.split_edges(link[:, 0])[0] == link[:, 0]).all()
    # Nor does a triangle go flat against one.
    corner = r.on_vertices(both)[r.tri]
    legs = np.sort(np.linalg.norm(corner - np.roll(corner, 1, axis=1), axis=2), axis=1)
    assert np.allclose(legs[:, 2], 2**0.5 * legs[:, 0])
    # A fixed partner holds its edge too.
    r = R.refine(both, tri, runs, 1500, link=link, fixed=link[:, 1])
    assert len(r.link) == 8


def test_the_edges_at_the_tip_of_a_dart_are_cut_alike_or_not_at_all():
    """Legs 2-1-0 and 4-3-0 of a slit in a fan around its tip 0."""
    from frontend._refine_ import Seam

    edges = np.array([[0, 1], [0, 3], [0, 5], [1, 2], [1, 5], [2, 5], [3, 4], [3, 5], [4, 5]])
    for pairs, linked, whole in (
        ([(1, 3), (2, 4)], 1, [[0, 1], [0, 3]]),
        ([(0, 0), (1, 3), (2, 4)], 2, []),
    ):
        seam = Seam([[a, a, a, b, b, b] for a, b in pairs], [[1, 0, 0, 1, 0, 0]] * len(pairs), edges)
        assert len(seam.link) == linked
        assert sorted(e for e in seam.fixed.tolist() if 5 not in e) == whole


def test_no_triangles_come_too_close_beside_a_fold_or_a_weld():
    """A sheet folded back on itself, whole or in two pieces that meet at the
    fold, 3 degrees open."""
    X, T = grid(11, size=0.4)
    side = X[:, 0] - 0.2
    start = np.stack((np.abs(side), X[:, 1], np.where(side > 0, np.sin(np.radians(3)) * side, 0.0)), axis=1)
    X, start = X[T].reshape(-1, 3), start[T].reshape(-1, 3)
    left = (X.reshape(-1, 3, 3)[:, :, 0].mean(axis=1) < 0.2).repeat(3)
    for cut in (0.0, 1.0):
        # One vertex for each place, and for each piece where there are two.
        _, one, back = np.unique(
            np.round(np.column_stack((X, cut * left)), 9), axis=0, return_index=True, return_inverse=True)
        rest, begin, tri = X[one], start[one], back.reshape(-1, 3)
        need = np.where(np.abs(rest[tri].mean(axis=1)[:, 0] - 0.2) < 0.06, 20.0, 1.0)
        size = np.full(len(tri), 0.04**2 / 2)
        run = SimpleNamespace(face=np.arange(len(tri)), weight=np.full((len(tri), 3), 1 / 3), area=size, need=need)

        def close(offset):
            r = R.refine(rest, tri, [run], 1200, start=begin, offset=offset)
            at = r.on_vertices(begin)[r.tri]
            i, j = np.triu_indices(len(at), 1)
            near = ((at[i].min(1) <= at[j].max(1) + 1e-3) & (at[j].min(1) <= at[i].max(1) + 1e-3)).all(axis=1)
            i, j = i[near], j[near]
            apart = np.linalg.norm(at[i][:, :, None] - at[j][:, None], axis=3).min(axis=(1, 2)) > 1e-9
            corner = r.on_vertices(rest)[r.tri]
            legs = np.sort(np.linalg.norm(corner - np.roll(corner, 1, axis=1), axis=2), axis=1)
            assert len(r.tri) >= 1190 and np.allclose(legs[:, 2], 2**0.5 * legs[:, 0])  # none goes thin
            return int((R._triangle_gap(at[i[apart]], at[j[apart]]) < 1e-3**2).sum())

        assert close(0.0) > 0 and close(0.0005) == 0


def test_wrong_input_is_refused_by_name():
    X, T = grid(5)
    runs = [asked(X, T, X)]
    with pytest.raises(ValueError, match="no edge of the mesh"):
        R.refine(X, T, runs, 100, fixed=[[0, 24]])
    with pytest.raises(ValueError, match="at most 3 triangles"):
        R.refine(X, T, runs, 3)
    with pytest.raises(ValueError, match="no run"):
        R.refine(X, T, [], 100)
    with pytest.raises(ValueError, match="another source mesh"):
        R.refine(X, T[:4], runs, 100)
    with pytest.raises(ValueError, match="frame 1"):
        R.measure(X, T, [X, X[:-1]])
    with pytest.raises(ValueError, match="density"):
        R.measure(X, T, [X], density=-1.0)


# ---- a scene ----------------------------------------------------------------


def fake_run(fixed, shapes):
    """A finished run of *fixed* whose frames are *shapes*, by object name."""
    count = max(int(np.max(v)) for v in fixed._map_by_name.values()) + 1
    frames = []
    for shape in shapes:
        x = np.zeros((count, 3), dtype=np.float32)
        for name, v in shape.items():
            x[np.asarray(fixed._map_by_name[name])] = v
        frames.append(x)
    get = SimpleNamespace(
        latest_frame=lambda: len(frames) - 1, vertex=lambda k: (frames[k], k)
    )
    return SimpleNamespace(fixed_scene=fixed, get=get)


def two_panels():
    X, T = grid(9)
    asset = AssetManager()
    asset.add.tri("a", X, T)
    asset.add.tri("b", X + [1.01, 0.0, 0.0], T)
    # Rows from a vertex to a vertex: the sides of a tuck within "a".
    asset.add.stitch("tuck", (
        np.array([[k, 18 + k, 18 + k, 18 + k] for k in range(9)]),
        np.tile([1.0, 1.0, 0.0, 0.0], (9, 1)),
    ))
    scene = Scene("s", None, asset)
    a = scene.add("a").at(0.0, 0.0, 0.25)
    scene.add("b").at(0.0, 0.0, 0.25)
    row = np.arange(9)
    scene.cross_stitch(
        "a", "b",
        np.stack((row + 72,) * 3 + (row,) * 3, axis=1),
        np.tile([1.0, 0, 0, 1.0, 0, 0], (9, 1)),
        rest_length=0.01 + 0.001 * row, bend=True, bend_angle=10.0 * row,
    )
    a.stitch("tuck", rest_length="initial")
    hem = np.arange(9) * 9
    delta = np.zeros((9, 3))
    delta[:, 0] = np.linspace(0.0, 1.0, 9)
    a.pin(hem.tolist()).move_by(delta)
    a.set_param_spatial("bend", X[:, 0], 9.0)
    a.set_param_scale("young-mod", 1.0 + X[:, 0])
    a.set_uv(list(2.0 * X[T][..., :2]))
    a.set_fold_lines([[36, 37], [37, 38]], [30.0, 60.0])
    a.set_stitch_lines([[37, 46]], 4, stretch=3.0)
    return scene, X, T


def test_a_scene_carries_over():
    scene, X, T = two_panels()
    fixed = scene.build(quiet=True)
    start = {name: scene.select(name).vertex(True) for name in ("a", "b")}
    small = {name: x * [0.95, 0.95, 1.0] for name, x in start.items()}
    finer = scene.refine(fake_run(fixed, [start, small]), 2.5)
    # Twice: the second time from the first mesh again.
    again = {name: finer.select(name).vertex(True) for name in ("a", "b")}
    small = {name: x * [0.95, 0.95, 1.0] for name, x in again.items()}
    finer.select("a").param.set("bend", 7.0)
    finer = finer.refine(fake_run(finer.build(quiet=True), [again, small]), 6.0)
    count = sum(len(finer.select(name).get("F")) for name in ("a", "b"))
    assert 1500 <= count <= 1536 and finer._passes.scene is scene
    assert finer.select("a").param.get("bend") == 7.0
    old, new = scene.select("a"), finer.select("a")
    V, F = new.get("V"), new.get("F")
    n = len(X)
    assert len(V) > n and np.array_equal(V[:n], old.get("V"))
    assert len(scene.select("a").get("V")) == n

    pin = new.pin_list[0]
    assert set(pin.index) == set(np.flatnonzero(V[:, 1] == 0.0))
    assert len(pin.index) > 9
    assert np.allclose(pin.operations[0].delta[:, 0], V[pin.index, 0])
    assert len(old.pin_list[0].index) == 9

    assert np.allclose(new.param_spatial["bend"][0][0], V[:, 0])
    assert np.allclose(new._param_scale["young-mod"], 1.0 + V[:, 0])
    assert np.allclose(np.asarray(new.uv_coords), 2.0 * V[F][..., :2])

    for edges, count in ((new._fold_edge, 2), (new._line_edge, 1)):
        have, _ = R.edge_table(F)
        assert len(edges) >= count and (R._edge_ids(have, edges) >= 0).all()
    assert set(new._fold_angle) == {30.0, 60.0} and set(new._line_id) == {4}

    cs = finer._cross_stitch[0]
    A, B = V[cs["ind"][:, 0]], finer.select("b").get("V")[cs["ind"][:, 3]]
    assert len(cs["ind"]) > 9 and np.allclose(A[:, 1], B[:, 1]) and np.allclose(B[:, 0], 1.01)
    assert np.allclose(cs["rest_length"], 0.01 + 0.008 * A[:, 1])
    assert np.allclose(cs["bend_angle"], 80.0 * A[:, 1])
    ind, _ = new._stitch
    assert len(ind) > 9
    assert np.allclose(V[ind[:, 0]] + [0.25, 0, 0], V[ind[:, 1]])

    assert not finer.build(quiet=True).has_violations
    assert old.param.get("bend") != 7.0


def test_the_pose_a_run_starts_in_asks_for_nothing():
    scene, _, _ = two_panels()
    fixed = scene.build(quiet=True)
    start = {name: scene.select(name).vertex(True) for name in ("a", "b")}
    small = {name: x * [0.95, 0.95, 1.0] for name, x in start.items()}
    placed = scene.refine(fake_run(fixed, [small, start]), 2.5)
    assert sum(len(placed.select(name).get("F")) for name in ("a", "b")) == 256


def test_a_run_of_another_scene_and_a_scene_without_cloth_are_refused():
    scene, X, _ = two_panels()
    fixed = scene.build(quiet=True)
    start = {name: scene.select(name).vertex(True) for name in ("a", "b")}
    finer = scene.refine(fake_run(fixed, [start, {k: 0.95 * x for k, x in start.items()}]))
    with pytest.raises(ValueError, match="this very scene"):
        finer.refine(fake_run(fixed, [start, start]))
    finer.add("a", "late")
    with pytest.raises(ValueError, match="'late' was added after"):
        finer.refine(fake_run(fixed, [start, start]))
    with pytest.raises(ValueError, match="no frame yet"):
        scene.refine(fake_run(fixed, [start]))
    still = Scene("t", None, scene.asset_manager)
    still.add("a").pin()
    still.build(quiet=True)
    with pytest.raises(ValueError, match="no cloth"):
        still.refine(fake_run(fixed, [start, start]))
    with pytest.raises(ValueError, match="at least one pass"):
        run_passes(None, scene, 0, None, "x", 3.0)
    with pytest.raises(ValueError, match="increase must be at least 1"):
        run_passes(None, scene, 2, None, "x", 0.5)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
