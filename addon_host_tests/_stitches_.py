# File: _stitches_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# core/stitches.py: a row of stitches on a flat pattern. No Blender needed.

import ast
import importlib.util
import os

import numpy as np

CORE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "blender_addon", "core")
spec = importlib.util.spec_from_file_location("stitches", os.path.join(CORE, "stitches.py"))
stitches = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stitches)

SQUARE = np.array([[0.0, 0.0], [0.1, 0.0], [0.1, 0.05], [0.0, 0.05]])


def test_a_row_is_cut_where_it_turns_a_corner():
    lines = stitches.beside(SQUARE, 0.002)
    assert np.allclose(lines[0], [[0.0, 0.002], [0.098, 0.002]]) and np.allclose(lines[1], [[0.098, 0.002], [0.098, 0.048]])
    assert len(lines) == 3 and len(stitches.beside(SQUARE, 0.002, closed=True)) == 4


def test_a_row_farther_in_than_its_edges_are_long_does_not_double_back():
    t = np.linspace(0.0, 1.0, 21)[:-1, None]
    fine = np.concatenate([a + t * (b - a) for a, b in zip(SQUARE, np.roll(SQUARE, -1, axis=0))])
    for path in (fine, np.roll(fine, 7, axis=0)):
        sizes = sorted(np.linalg.norm(np.diff(line, axis=0), axis=1).sum() for line in stitches.beside(path, 0.01, closed=True))
        assert np.allclose(sizes, [0.03, 0.03, 0.08, 0.08])


def test_outside_a_corner_the_rows_go_on_until_they_meet():
    lines = stitches.beside(SQUARE, -0.01, closed=True)
    assert np.allclose(lines[0], [[-0.01, -0.01], [0.0, -0.01], [0.1, -0.01], [0.11, -0.01]])
    assert all(np.allclose(a[-1], b[0]) for a, b in zip(lines, lines[1:] + lines[:1]))


def test_a_curve_is_one_line_at_an_even_distance():
    t = np.linspace(0.0, np.pi, 60)
    path = 0.1 * np.stack([np.cos(t), np.sin(t)], axis=1)
    (line,) = stitches.beside(path, 0.005)
    assert np.allclose(np.linalg.norm(line, axis=1), 0.095, atol=2e-5)


def test_a_row_beside_a_round_corner_is_round():
    # The corner of a pocket: a quarter of a circle in three steps of 30 degrees.
    t = np.linspace(0.0, 0.5 * np.pi, 4)
    path = 0.02 * np.concatenate([[[1.0, -2.0], [1.0, -1.0]], np.stack([np.cos(t), np.sin(t)], axis=1), [[-1.0, 1.0], [-2.0, 1.0]]])
    round_ = stitches.rounded(path)
    way = np.diff(round_, axis=0)
    way /= np.linalg.norm(way, axis=1)[:, None]
    assert np.degrees(np.arccos((way[:-1] * way[1:]).sum(axis=1))).max() < 5.0
    assert (round_[[0, -1]] == path[[0, -1]]).all() and len(stitches.beside(round_, 0.002)) == 1
    # A square keeps its corners, open and closed.
    for closed in (False, True):
        got = stitches.rounded(SQUARE, closed)
        assert all(np.linalg.norm(got - corner, axis=1).min() < 1e-12 for corner in SQUARE)
        assert len(stitches.beside(got, 0.002, closed)) == (4 if closed else 3)


def test_a_stitch_in_a_curve_is_straight():
    t = np.linspace(0.0, np.pi, 90)
    line = 0.005 * np.stack([np.cos(t), np.sin(t)], axis=1)
    drawn = stitches.threads(line, stitches.row(line, 0.003, 0.0002), 0.0004)
    middle = drawn.reshape(len(drawn), len(stitches._ALONG), -1, 3)[..., :2].mean(axis=2)
    first, last = middle[:, 0], middle[:, -1]
    way = (last - first) / np.linalg.norm(last - first, axis=1)[:, None]
    off = middle - first[:, None]
    assert np.abs(off[..., 0] * way[:, None, 1] - off[..., 1] * way[:, None, 0]).max() < 1e-9
    # Its ends dive in within a radius of the thread, however long it is.
    assert np.allclose(np.linalg.norm(middle[:, 1] - first, axis=1), 0.0002)


def test_a_row_sewn_by_hand():
    line = np.array([[0.0, 0.0], [0.3, 0.0]])
    ends = stitches.row(line, 0.003, 0.0002)
    rest = stitches.threads(line, ends, 0.0004)
    move = stitches.by_hand(rest, 7)
    assert (move == stitches.by_hand(rest, 7)).all() and not np.allclose(move, stitches.by_hand(rest, 8))
    for strength in (0.25, 1.0):
        rings = (rest + strength * move).reshape(len(rest), len(stitches._ALONG), -1, 3)[..., :2].mean(axis=2)
        way = rings[:, -1] - rings[:, 0]
        size, angle = np.linalg.norm(way, axis=1), np.degrees(np.arctan2(way[:, 1], way[:, 0]))
        assert 0.05 * strength < size.std() / size.mean() < 0.12 * strength
        assert 2.0 * strength < angle.std() < 8.0 * strength
        # Most of it is a slow drift: from hole to hole a row moves little of what it moves in all.
        aside = rings[1:, 0, 1]
        assert np.diff(aside).std() < 0.75 * aside.std()
        # Two neighbours share a hole: the gap between them stays, whatever they do.
        gap = np.linalg.norm(rings[1:, 0] - rings[:-1, -1], axis=1)
        assert np.allclose(gap, 0.0002, atol=1e-9) and np.abs(rings[..., 1]).max() < 0.002 * strength
    assert (move[:, :, 2] <= 0.0).all() and move[:, :, 2].min() >= -0.4 * 0.0002 - 1e-9     # it only sinks
    # Half of a thread stands out of the cloth, and a bar tack stands higher.
    assert np.isclose(rest[..., 2].max(), 0.0002) and np.isclose(stitches.threads(line, ends, 0.0004, True)[..., 2].max(), 0.0003)
    # A hole that is held stays, and the stitches at it still keep their gap.
    loose = np.ones(len(rest) - 1)
    loose[10] = 0.0
    held = (rest + stitches.by_hand(rest, 7, loose)).reshape(len(rest), len(stitches._ALONG), -1, 3)[..., :2].mean(axis=2)
    assert np.allclose([held[10, -1, 0], held[11, 0, 0]], [ends[10, 1], ends[11, 0]]) and np.allclose([held[10, -1, 1], held[11, 0, 1]], 0.0)
    # The ends of the row stay, and a bar tack stays as it is.
    assert np.allclose(move[0].reshape(len(stitches._ALONG), -1, 3)[0, :, :2].mean(axis=0), 0.0)
    tack = stitches.zigzag((0.0, 0.0), (0.01, 0.0), 0.002, 0.0004)
    assert np.allclose(stitches.by_hand(stitches.threads(tack, stitches.parts(tack), 0.0004), 7), 0.0)


def test_whole_stitches_fill_the_row():
    line = np.array([[0.0, 0.0], [0.1, 0.0]])
    row = stitches.row(line, 0.003, 0.001)
    assert row[0, 0] == 0.0 and np.isclose(row[-1, 1], 0.1)
    assert np.allclose(row[1:, 0] - row[:-1, 1], 0.001) and np.allclose(row[:, 1] - row[:, 0], 0.003, atol=1e-4)
    assert len(stitches.row(line[:, :] * 0.01, 0.003, 0.001)) == 0


def test_a_thread_is_round_and_half_of_it_is_in_the_cloth():
    line = np.array([[0.0, 0.0], [0.05, 0.05]])
    row = stitches.row(line, 0.003, 0.001)
    drawn = stitches.threads(line, row, 0.0004)
    rings = drawn.reshape(len(row), len(stitches._ALONG), -1, 3)
    # The middle stands half out, both its sides reach the cloth, the ends are in it.
    middle = rings[:, 2:4, :, 2]
    assert np.allclose(middle.max(axis=2), 0.0002) and (middle[:, :, [0, -1]] < 0.0).all()
    assert (rings[:, [0, -1], :, 2] < 0.0).all()
    # The faces look away from the middle of the thread.
    points = drawn.reshape(-1, 3)
    axis = np.repeat(rings.mean(axis=2, keepdims=True), rings.shape[2], axis=2).reshape(-1, 3)
    corner = [stitches.faces(len(row))[:, k] for k in range(4)]
    a, b, c = (points[k] for k in corner[:3])
    out = np.mean([points[k] - axis[k] for k in corner], axis=0)
    assert (np.einsum("ij,ij->i", np.cross(b - a, c - a), out) > 0.0).all()


def test_a_bar_tack_goes_from_side_to_side_and_covers_the_cloth():
    line = stitches.zigzag((0.0, 0.0), (0.01, 0.0), 0.002, 0.0004)
    legs = stitches.parts(line)
    assert len(legs) == 25 and np.allclose(line[[0, -1], 0], [0.0, 0.01])
    assert np.allclose(np.abs(line[:, 1]), 0.001) and (np.sign(line[1:, 1]) == -np.sign(line[:-1, 1])).all()
    points = stitches.threads(line, legs, 0.0004)
    assert np.isclose(np.ptp(points[..., 1]), 0.002, atol=1e-4)
    assert np.allclose(points[..., 2].max(axis=1), points[..., 2].max())    # each part is a thread of its own


def test_sizes_outside_the_limits_are_refused():
    stitches.check_sizes(thread=float(np.float32(0.00005)), length=0.003, gap=0.0, width=1.0, offset=-0.002)
    for name, value in (("thread", 0.0), ("thread", -0.0004), ("length", 0.0), ("length", -0.003), ("gap", -0.001),
                        ("width", 2.0), ("width", 0.0), ("offset", float("nan")), ("thread", float("inf"))):
        try:
            stitches.check_sizes(**{name: value})
        except ValueError as exc:
            assert str(exc).startswith(name)
        else:
            raise AssertionError(f"{name}={value} was taken")


def test_every_size_that_is_taken_is_checked_and_a_button_has_the_same_limits():
    path = os.path.join(os.path.dirname(CORE), "mesh_ops", "stitch_ops.py")
    with open(path, encoding="utf-8") as file:
        tree = ast.parse(file.read())
    consts = {t.id: ast.literal_eval(v) for n in tree.body if isinstance(n, ast.Assign) for t, v in
              zip(getattr(n.targets[0], "elts", n.targets), getattr(n.value, "elts", [n.value]))
              if isinstance(t, ast.Name) and isinstance(v, ast.Constant)}
    laid = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in ("topstitch", "bar_tack", "buttonhole"):
            call = next(c for c in ast.walk(node) if isinstance(c, ast.Call) and getattr(c.func, "attr", "") == "check_sizes")
            checked = {k.arg for k in call.keywords if k.arg}
            assert {a.arg for a in node.args.args} & set(stitches.SIZES) - {"offset"} <= checked, node.name
            laid.append(node.name)
        if isinstance(node, ast.ClassDef):
            for prop in node.body:
                if isinstance(prop, ast.AnnAssign) and prop.target.id in stitches.SIZES and prop.target.id != "offset":
                    keys = {k.arg: k.value for k in prop.annotation.keywords}
                    low, high = stitches.SIZES[prop.target.id]
                    value = keys["min"]
                    assert (consts[value.id] if isinstance(value, ast.Name) else value.value) == low, (node.name, prop.target.id)
                    assert ("max" in keys) == np.isfinite(high) and ("max" not in keys or keys["max"].value == high)
    assert sorted(laid) == ["bar_tack", "buttonhole", "topstitch"]
