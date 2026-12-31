# File: _finished_view_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# core/finished.py: which vertices a seam makes one point, and which corners of
# the cut stay corners. No Blender needed.

import sys

import numpy as np

from conftest import load_addon_module

finished, seam = load_addon_module("core.finished"), load_addon_module("core.seam")


def test_equal_runs_meet_vertex_to_vertex():
    a = np.array([(0.0, y, 0.0) for y in range(5)])
    ties = seam.match(a, a + (0.1, 0.0, 0.0))
    assert finished.partners(*ties, a) == [(i, i, 0.0) for i in range(5)]


def test_every_vertex_of_unequal_runs_has_a_partner():
    for na, nb in ((4, 9), (9, 4), (2, 7), (7, 2)):
        a = np.array([(0.0, y, 0.0) for y in np.linspace(0, 1, na)])
        b = np.array([(0.1, y, 0.0) for y in np.linspace(0, 1, nb)])
        rows = finished.partners(*seam.match(a, b), b)
        got = [row[:2] for row in rows]
        # Half a step of the coarser run at most, and nothing where they start.
        assert max(row[2] for row in rows) <= 0.5 / (min(na, nb) - 1) + 1e-9
        assert rows[0] == (0, 0, 0.0)
        assert {i for i, _ in got} == set(range(na)) and {j for _, j in got} == set(range(nb))
        assert (0, 0) in got and (na - 1, nb - 1) in got
        assert all(j2 >= j1 for (i1, j1) in got for (i2, j2) in got if i2 > i1)      # the runs do not cross


def test_seams_that_share_a_corner_make_one_point():
    out = finished.seam_points({"A": 3, "B": 3, "C": 2}, [
        (("A", 0), ("B", 0), 0.1), (("B", 0), ("C", 1), 0.2), (("A", 2), ("B", 2), 0.0)])
    slack = {k: v[1] for k, v in out.items()}
    out = {k: v[0] for k, v in out.items()}
    assert np.allclose(slack["C"], [0.0, 0.3]) and slack["A"][2] == 0.0
    assert out["A"][0] == out["B"][0] == out["C"][1] != 0
    assert out["A"][2] == out["B"][2] not in (0, out["A"][0])
    assert out["A"][1] == out["B"][1] == out["C"][0] == 0


def test_a_seam_ends_where_no_other_goes_on():
    # A dart in A up to vertex 2, which both its sides share. B's seam goes on as C's at
    # the points 5 = 5, and crosses nothing. The last run is a ring.
    points = {"A": np.array([1, 2, 3, 2, 1, 0]), "B": np.array([4, 5, 0]), "C": np.array([5, 6]), "D": np.array([7, 8, 9])}
    runs = [(("A", [0, 1, 2]), ("A", [4, 3, 2])), (("B", [0, 1]), ("B", [0, 1])), (("C", [0, 1]), ("C", [0, 1])),
            (("D", [0, 1, 2, 0]), ("D", [0, 1, 2, 0]))]
    out = finished.seam_ends(points, runs)
    assert out["A"].tolist() == [True, False, True, False, True, False]
    assert out["B"].tolist() == [True, False, False] and out["C"].tolist() == [False, True]
    assert not out["D"].any()


def test_nearness_is_measured_on_the_cloth_not_by_the_mesh():
    # A: a strip 40 mm wide, sewn at x = 0; B: another. Uneven columns.
    x = np.array([0.0, 0.003, 0.012, 0.025, 0.04])
    flat = np.array([(u, 0.5 * v, 0.0) for v in range(3) for u in x])
    left, right = [0, 5, 10], [4, 9, 14]
    rim = {(a, b) for side in (left, right) for a, b in zip(side, side[1:])}
    points = np.zeros(15, dtype=np.int32)
    points[left] = (1, 2, 3)
    out = finished.nearness({"A": flat, "B": flat}, {"A": np.zeros(15, int), "B": np.zeros(15, int)},
                            {"A": rim, "B": rim}, [(("A", left), ("B", left))], {"A": points, "B": points},
                            {"A": [(1, 6), (6, 11)], "B": []})
    first, number, second, none, edge = out["A"]
    assert np.allclose(first, np.tile(x, 3)) and (number == 1).all()
    assert (second == finished.FAR).all() and (none == 0).all()
    assert np.allclose(out["B"][4][5:10], [0.003, 0.037, 0.028, 0.015, 0.0])     # the seam point takes the least
    assert np.allclose(edge[5:10], [0.003, 0.0, 0.009, 0.015, 0.0])               # A is folded over at 3 mm


def test_parts_that_overlap_in_the_pattern_do_not_see_each_other():
    line = np.array([(0.0, 0.0, 0.0), (0.0, 1.0, 0.0)])
    flat = np.concatenate([line, line + (0.001, 0.0, 0.0)])
    out = finished.nearness({"A": flat}, {"A": np.array([0, 0, 2, 2])}, {"A": {(0, 1)}}, [], {"A": np.zeros(4, int)}, {"A": []})
    assert out["A"][4].tolist() == [0.0, 0.0, finished.FAR, finished.FAR]


def test_the_edge_of_a_painted_group_is_evened():
    # A sheet of 40 x 40 squares of 10 mm, painted up to x = 0.2 in steps of one or two squares.
    n = 41
    x, y = (0.01 * a.ravel() for a in np.meshgrid(np.arange(n), np.arange(n)))
    k = np.arange(n * n).reshape(n, n)
    a, b, c, d = (s.ravel() for s in (k[:-1, :-1], k[:-1, 1:], k[1:, 1:], k[1:, :-1]))
    tri = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    flat = np.stack([x, y, 0.0 * x], axis=1)
    painted = (x < 0.2 + 0.01 * (np.rint(y / 0.01) % 2)).astype(float)
    out = finished.evened(flat, tri, painted).reshape(n, n)
    half = [np.interp(-0.5, -row, 0.01 * np.arange(n)) for row in out]
    assert np.ptp(half) < 0.0005 and abs(np.mean(half) - 0.205) < 0.001            # painted, it steps by 10 mm
    assert (finished.evened(flat, tri, np.ones(n * n)) == 1.0).all()
    narrow = finished.evened(flat, tri, (x < 0.015).astype(float)).reshape(n, n)
    assert abs(np.median([np.interp(-0.5, -row, 0.01 * np.arange(n)) for row in narrow]) - 0.015) < 0.001


def test_a_run_on_the_face_is_not_a_cut_edge():
    # Two quads side by side: 1-4 is inside, the rest is the cut edge.
    edges = [(0, 1), (1, 4), (4, 3), (3, 0), (1, 2), (2, 5), (5, 4)]
    border, steps = finished.boundary(edges, [0, 1, 2, 3, 4, 5, 6, 1], [0, 1, 4, 3, 1, 2, 5, 4])
    assert border == {(0, 1), (3, 4), (0, 3), (1, 2), (2, 5), (4, 5)}
    assert steps == {(0, 1), (4, 3), (3, 0), (1, 2), (2, 5), (5, 4)}
    assert finished.run_way([0, 1, 2], steps) == 1 and finished.run_way([2, 1, 0], steps) == -1
    assert finished.on_cut_edge([0, 1, 2], border)
    assert not finished.on_cut_edge([1, 4], border)
    assert not finished.on_cut_edge([1], border)


def test_corners_of_the_cut_are_found():
    flat = [(0, 0), (1, 0), (2, 0), (2, 1), (1, 1), (0, 1)]
    border = {(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 5)}
    assert finished.cut_corners(flat, border).tolist() == [1, 0, 1, 1, 0, 1]


def test_a_point_where_seams_meet_has_no_number():
    points = {"A": np.array([1, 2, 3, 0]), "B": np.array([1, 2, 0]), "C": np.array([3, 1])}
    runs = [(("A", np.array([0, 1])), ("B", np.array([0, 1]))), (("A", np.array([2, 0])), ("C", np.array([0, 1])))]
    got = finished.seam_numbers(points, runs)
    assert {k: v.tolist() for k, v in got.items()} == {"A": [0, 1, 2, 0], "B": [0, 1, 0], "C": [2, 0]}
    nothing = np.array([], dtype=np.int64)
    got = finished.seam_numbers({"A": np.array([0, 5]), "B": nothing}, [])
    assert {k: v.tolist() for k, v in got.items()} == {"A": [0, 0], "B": []}


def test_a_gathered_run_gives_way_by_degrees():
    def run(length):
        return np.array([(0.0, y, 0.0) for y in np.linspace(0.0, length, 9)])
    assert finished.shares(run(1.0), run(1.04)) == (1.0, 1.0)
    assert finished.shares(run(1.6), run(1.0)) == (finished.LEAST_SHARE, 1.0)
    assert finished.shares(run(1.0), run(1.6)) == (1.0, finished.LEAST_SHARE)
    some = [finished.shares(run(1.0), run(1.0 + e))[1] for e in (0.06, 0.1, 0.15, 0.2, 0.24)]
    assert some == sorted(some, reverse=True) and abs(some[2] - 0.5) < 1e-6


def test_a_garment_is_all_that_is_sewn_together():
    pairs = [("A", "B"), ("C", "D"), ("B", "E"), ("D", "D")]
    assert finished.connected(pairs, ["E"]) == ["A", "B", "E"]
    assert finished.connected(pairs, ["D", "Lamp"]) == ["C", "D"]
    assert finished.connected(pairs, []) == finished.connected(pairs, ["Lamp"]) == ["A", "B", "C", "D", "E"]
    assert finished.connected([], ["A"]) == []


def test_a_large_garment_is_walked_once():
    pairs = [(f"P{k}", f"P{k + 1}") for k in reversed(range(400))]
    calls = [0]

    def count(_frame, event, _arg):
        calls[0] += event == "c_call"
    sys.setprofile(count)
    try:
        found = finished.connected(pairs, ["P0"])
    finally:
        sys.setprofile(None)
    assert len(found) == 401
    assert calls[0] < 20 * len(pairs)       # it looked at every pair for every piece: 160,000


def test_the_smaller_part_is_turned():
    # B shows its other side to A and to C; D stands alone; E only has a dart.
    sizes = {"A": 10, "B": 30, "C": 10, "D": 5, "E": 5}
    facing = [("A", "B", False), ("B", "C", False), ("E", "E", True)]
    assert finished.inside_out(sizes, facing) == {"A", "C"}
    assert finished.inside_out(dict(sizes, B=5), facing) == {"B"}
    assert finished.inside_out(sizes, [("A", "B", True), ("B", "C", True)]) == set()
    # Of two equal parts the first piece keeps its side.
    assert finished.inside_out({"A": 5, "B": 5}, [("A", "B", False)]) == {"B"}


def test_a_facing_ends_at_one_distance_from_the_cut_edge():
    rng = np.random.default_rng(3)
    n, h = 41, 0.01
    y, x = (a.ravel().astype(float) * h for a in np.mgrid[:n, :n])
    inner = (x > 0) & (x < (n - 1) * h) & (y > 0) & (y < (n - 1) * h)
    x, y = x + inner * rng.uniform(-0.3, 0.3, n * n) * h, y + inner * rng.uniform(-0.3, 0.3, n * n) * h
    flat, cell = np.stack([x, y, 0 * x], axis=1), np.arange(n * n).reshape(n, n)
    a, b, c, d = (s.ravel() for s in (cell[:-1, :-1], cell[:-1, 1:], cell[1:, 1:], cell[1:, :-1]))
    tri = np.concatenate([np.stack([a, b, c], axis=1), np.stack([a, c, d], axis=1)])
    hem = np.stack([cell[0, :-1], cell[0, 1:]], axis=1)
    part = np.zeros(n * n, dtype=int)

    def ends(value):
        """How high the value is a half, on every edge it is crossed on."""
        e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
        e = e[(value[e[:, 0]] > 0.5) != (value[e[:, 1]] > 0.5)]
        t = (0.5 - value[e[:, 0]]) / (value[e[:, 1]] - value[e[:, 0]])
        return y[e[:, 0]] + t * (y[e[:, 1]] - y[e[:, 0]])

    painted = (y < 0.075).astype(float)
    evened = finished.evened(flat, tri, painted)
    line = ends(finished.along_edges(flat, tri, part, hem, painted, evened))
    assert np.ptp(line) < 0.35 * np.ptp(ends(evened)) and abs(line.mean() - 0.075) < 0.2 * h
    # An edge that runs across the cloth keeps its own way.
    slanted = (y < 0.05 + 0.6 * x).astype(float)
    evened = finished.evened(flat, tri, slanted)
    assert np.allclose(finished.along_edges(flat, tri, part, hem, slanted, evened), evened, atol=0.05)
    assert (finished.along_edges(flat, tri, part, hem[:0], painted, evened) == evened).all()


def test_a_facing_goes_with_the_edge_it_covers_and_not_with_a_hole_in_it():
    n, h = 61, 0.01
    y, x = (a.ravel().astype(float) * h for a in np.mgrid[:n, :n])
    cell = np.arange(n * n).reshape(n, n)
    a, b, c, d = (s.ravel() for s in (cell[:-1, :-1], cell[:-1, 1:], cell[1:, 1:], cell[1:, :-1]))
    whole = np.concatenate([np.stack([a, b, c], axis=1), np.stack([a, c, d], axis=1)])
    every = np.stack([x, y, 0 * x], axis=1)
    five = [0.08 + 0.1 * i for i in range(5)]
    neck = lambda p: np.hypot(p[:, 0] - 0.3, p[:, 1] - 0.3) < 0.14
    cases = {        # the holes, the edge the facing is on and how wide it is
        "neckline": ([(0.3, 0.3, 0.12)], neck, 0.065),
        "a bag's top with eyelets": ([(t, 0.06, 0.011) for t in five], lambda p: p[:, 1] < 1e-9, 0.075),
        "a front with buttonholes": ([(k, t, 0.011) for t in five for k in (0.03, 0.04)], lambda p: p[:, 0] < 1e-9, 0.075),
        "a hole larger than it is wide": ([(0.3, 0.11, 0.07)], lambda p: p[:, 1] < 1e-9, 0.065)}
    for name, (holes, on_edge, wide) in cases.items():
        middle = every[whole].mean(axis=1)
        gone = np.any([np.hypot(middle[:, 0] - u, middle[:, 1] - v) < r for u, v, r in holes], axis=0)
        used, tri = np.unique(whole[~gone], return_inverse=True)
        flat, tri, part = every[used], tri.reshape(-1, 3), np.zeros(len(used), dtype=int)
        e, count = np.unique(np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1), axis=0,
                             return_counts=True)
        cut = e[count == 1]
        edge = cut[on_edge(flat[cut].mean(axis=1))]
        far = finished._to_lines(flat, part, edge)
        painted = (far < wide).astype(float)
        got = finished.along_edges(flat, tri, part, cut, painted, finished.evened(flat, tri, painted))
        off = np.abs(got - np.clip(0.5 + (wide - far) / (4 * h), 0.0, 1.0))[np.abs(far - wide) < 4 * h]
        assert np.percentile(off, 99) < 0.2 and got[np.unique(edge)].min() > 0.9, (name, np.percentile(off, 99))


def test_a_turned_edge_keeps_its_end_at_a_seam():
    # Vertices 1 and 3 are one seam point, and so are 4 and 5; 0 and 2 are on none.
    points = np.array([0, 7, 0, 7, 2, 2])
    far = np.array([0.0, 0.0, finished.FAR, finished.FAR, 0.002, 0.002])
    wide, layers = np.array([0.03, 0.03, 0, 0, 0.01, 0.02]), np.array([2.0, 2.0, 1, 1, 2, -3])
    got = finished.one_each(points, (far, wide, layers))
    assert got[0].tolist() == [0.0, 0.0, finished.FAR, 0.0, 0.002, 0.002]
    assert got[1].tolist() == [0.03, 0.03, 0, 0.03, 0.02, 0.02] and got[2].tolist() == [2.0, 2.0, 1, 2.0, -3, -3]


def test_a_hem_wins_on_its_edge_and_a_seam_starts_a_step_away():
    hem = np.array([0.0, 0.01, 0.05]), np.full(3, 0.03), np.full(3, 2.0)
    seam = np.zeros(3), np.full(3, 0.01), np.full(3, 4.0)
    far, _wide, layers = finished.with_seams(hem, seam, 0.002)
    assert layers.tolist() == [2.0, 2.0, 4.0] and far.tolist() == [0.0, 0.01, 0.002]


def test_a_flap_caught_in_a_seam_is_a_layer_of_its_own():
    one = lambda *ids: np.array(ids, dtype=np.int32)
    joints = [("Front", "Sleeve"), ("Front", "Flap"), ("Flap", "Flap lining")]
    points = {"Front": one(1, 2, 3, 0), "Sleeve": one(1, 2, 3), "Flap": one(2, 3, 4), "Flap lining": one(4, 0)}
    # What is sewn to the flap goes with it.
    assert finished.caught_layers(points, {"Flap", "Flap lining"}, joints) == {"Flap", "Flap lining"}
    # A yoke turned back at the cut edge of one piece is the cloth going on.
    assert finished.caught_layers({"Front": one(1, 2), "Yoke": one(1, 2)}, {"Yoke"}, [("Front", "Yoke")]) == set()
    assert finished.caught_layers({"Front": one(0, 0)}, set(), []) == set()


def test_a_turned_edge_changes_sides_without_a_step():
    # A front edge, x = 0, turned over above y = 0.3 as a lapel, on a fine and a
    # coarse mesh. The narrow end beside it is turned the one way only.
    for cell in (0.003, 0.006, 0.02):
        nx, ny = round(0.12 / cell) + 1, round(0.6 / cell) + 1
        flat = np.array([(i * 0.12 / (nx - 1), j * 0.6 / (ny - 1)) for j in range(ny) for i in range(nx)])
        islands = np.zeros(len(flat), dtype=np.int64)
        front = np.array([(nx * j, nx * (j + 1)) for j in range(ny - 1)])
        back = front + nx - 1
        over = flat[front].mean(axis=1)[:, 1] > 0.3
        edges, layers = np.concatenate([front, back]), np.concatenate([np.where(over, -1.7, 1.7), np.full(len(back), 1.7)])
        far, wide, count, side = finished.turned(flat, islands, edges, np.full(len(edges), 0.006), layers)
        assert (count == 1.7).all() and (wide == 0.006).all()       # as thick all along
        edge = side[flat[:, 0] == 0.0]
        y = flat[flat[:, 0] == 0.0, 1]
        assert (edge[y < 0.284] == 1.0).all() and (edge[y > 0.316] == -1.0).all()
        assert np.abs(np.diff(edge)).max() <= 2.0 * cell / finished.CHANGES + 1e-9 and (np.diff(edge) <= 1e-9).all()
        near = far < 0.006
        across = np.abs(np.diff(side.reshape(ny, nx), axis=0))[near.reshape(ny, nx)[1:] & near.reshape(ny, nx)[:-1]]
        assert across.max() <= 2.0 * cell / finished.CHANGES + 1e-9
        assert (side[flat[:, 0] > 0.061] == 1.0).all()              # the other edge keeps its side


def test_the_layers_of_a_hem_end_in_a_line_on_coarse_cloth():
    # Cells of 20 mm, a hem of 6 mm turned twice at y = 0, and a wide one at y = 0.2.
    nx, ny, cell = 6, 11, 0.02
    flat = np.array([(i * cell, j * cell) for j in range(ny) for i in range(nx)])
    row = lambda j: np.array([(nx * j + i, nx * j + i + 1) for i in range(nx - 1)])
    edges = np.concatenate([row(0), row(ny - 1)])
    wide, layers = np.repeat([0.006, 0.05], nx - 1), np.repeat([3.0, -2.0], nx - 1)
    depth, count = finished.strips(flat, np.zeros(len(flat), dtype=np.int64), edges, wide, layers)
    # What a material finds between two points, where both values change evenly.
    y, column = flat[::nx, 1], slice(0, None, nx)
    at = lambda place: (float(np.interp(place, y, depth[column])), float(np.interp(place, y, count[column])))
    lie = lambda place: at(place)[1] if at(place)[0] > 0.0 else 1.0
    assert [round(lie(place), 6) for place in (0.0, 0.005, 0.0059)] == [3.0] * 3
    assert [lie(place) for place in (0.0061, 0.007, 0.1, 0.149)] == [1.0] * 4
    assert [round(lie(place), 6) for place in (0.151, 0.19, 0.2)] == [2.0] * 3
    # Beside a narrow strip the point still lies in the wide one.
    depth, count = finished.strips(flat, np.zeros(len(flat), dtype=np.int64), np.concatenate([row(0), row(1)]),
                                   np.repeat([0.05, 0.001], nx - 1), np.repeat([2.0, 4.0], nx - 1))
    assert count[2 * nx] == 2.0 and round(depth[2 * nx], 6) == 0.01
    none = finished.strips(flat, np.zeros(len(flat), dtype=np.int64), np.empty((0, 2), dtype=np.int64), np.empty(0), np.empty(0))
    assert (none[0] < 0.0).all() and (none[1] == 1.0).all()


def test_the_cloth_round_the_ends_of_a_seam():
    # Two strips of two squares, cut into triangles or not, side by side and sewn at
    # the lower two of three points: the seam runs out at the edge below, and a slit
    # begins above.
    flat = np.array([(i, j) for j in range(3) for i in range(2)], dtype=np.float64)
    squares = np.array([(0, 1, 3, 2), (2, 3, 5, 4)])
    halves = np.array([(0, 1, 3), (0, 3, 2), (2, 3, 5), (2, 5, 4)])
    for one, two in ((squares, squares), (halves, squares[:, ::-1])):
        faces = [(f.ravel(), np.arange(len(f)) * f.shape[1]) for f in (one, two)]
        left, right = finished.cloth_around([flat, flat * [-1.0, 1.0]], faces, [np.array([0, 1, 0, 2, 0, 0]), np.array([1, 0, 2, 0, 0, 0])])
        assert np.allclose(left, [0.25, 0.5, 0.5, 1.0, 0.25, 0.25]) and np.allclose(right, [0.5, 0.25, 1.0, 0.5, 0.25, 0.25])


def test_a_turn_ends_in_a_line_at_a_seam():
    # A band with its top edge turned, and trousers sewn to its foot: points 2 and 3 are one.
    far, width, layers = np.array([0.0, 0.03, 0.038, finished.FAR, finished.FAR]), np.array([0.034] * 3 + [0.0] * 2), np.array([2.0] * 3 + [1.0] * 2)
    for turn in (slice(None), slice(None, None, -1)):
        got = finished.one_each(np.array([0, 0, 7, 7, 0])[turn], (far[turn], width[turn], layers[turn]))
        assert [list(np.round(x[turn], 3)) for x in got] == [
            [0.0, 0.03, 0.038, 0.038, finished.FAR], [0.034] * 4 + [0.0], [2.0] * 4 + [1.0]]
    # Nothing is sewn, or nothing turned.
    for points in (np.zeros(5, int), np.array([0, 0, 1, 2, 0])):
        assert all(np.array_equal(a, b) for a, b in zip(finished.one_each(points, (far, width, layers)), (far, width, layers)))
