# File: _fluid_view_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""What the Flow View draws, as arrays: each kind lies where the air is, on the
plane asked for, along the air, in the colors the legend gives.

Run with: python3 -m pytest addon_host_tests/_fluid_view_.py
"""

import gc
import weakref

import numpy as np
import pytest

from conftest import load_addon_module

ff = load_addon_module("core.fluid_frame")
fv = load_addon_module("core.fluid_view")
cut = load_addon_module("core.fluid_cut")
synthetic = load_addon_module("debug.synthetic_fluid")


@pytest.fixture(scope="module")
def ring():
    frame = synthetic.vortex_ring(ff, 0.2, cell=0.04, half_blocks=2)
    return frame, frame.bounds()


def blender_box(box):
    ends = ff.solver_to_blender_axes(np.array(box))
    return ends.min(axis=0), ends.max(axis=0)


@pytest.mark.parametrize("kind", ["STREAMLINES", "ARROWS", "SLICE", "CELLS"])
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_every_kind_stays_with_the_air(ring, kind, axis):
    frame, box = ring
    view = fv.View(kind=kind, axis=axis, position=0.4)
    d = fv.draw(frame, box, view, 2.0)
    assert len(d.lines) or len(d.tris)
    assert len(d.lines) == len(d.line_colors) and len(d.tris) == len(d.tri_colors)
    corners = d.tris if d.tri_index is None else d.tris[d.tri_index].reshape(-1, 3)
    assert len(d.lines) % 2 == 0 and len(corners) % 3 == 0
    lower, upper = blender_box(box)
    room = 0.05 * (upper - lower).max()
    for points, colors in ((d.lines, d.line_colors), (d.tris, d.tri_colors)):
        if len(points):
            assert np.isfinite(points).all()
            assert (points >= lower - room).all() and (points <= upper + room).all()
            assert colors.min() >= 0.0 and colors.max() <= 1.0
    if kind == "STREAMLINES":
        assert d.plane is None
    else:
        at = lower[axis] + 0.4 * (upper[axis] - lower[axis])
        assert abs(d.plane - at) < 1e-6
        if kind in ("SLICE", "CELLS"):
            flat = d.tris if kind == "SLICE" else d.lines
            assert np.abs(flat[:, axis] - at).max() < 1e-5


def test_arrows_point_along_the_air(ring):
    frame, box = ring
    d = fv.draw(frame, box, fv.View(kind="ARROWS", axis=1), 2.0)
    ends = d.lines.reshape(-1, 2, 3)
    way = ends[:, 1] - ends[:, 0]
    air = ff.solver_to_blender_axes(frame.sample(ff.blender_to_solver_axes(ends[:, 0]), "velocity"))
    cosine = (way * air).sum(1) / np.linalg.norm(way, axis=1) / np.linalg.norm(air, axis=1)
    assert np.median(cosine) > 0.95


def test_cells_name_their_sizes(ring):
    frame, box = ring
    d = fv.draw(frame, box, fv.View(kind="CELLS", axis=1), 1.0)
    assert [round(size, 6) for size, _, _ in d.sizes] == [0.04, 0.08]


def test_density_draws_more(ring):
    frame, box = ring
    few, many = (len(fv.draw(frame, box, fv.View(density=k), 2.0).lines) for k in (0.3, 2.0))
    assert many > 2 * few


def test_the_ramps_get_lighter_and_pressure_is_even():
    def luminance(rgb):
        return np.asarray(rgb) @ (0.2126, 0.7152, 0.0722)

    for name in fv.RAMPS:
        t = np.linspace(-1.0 if name == "pressure" else 0.0, 1.0, 41)
        lum = luminance(fv.color(name, t, 1.0))
        if name == "pressure":
            assert np.argmax(lum) in range(16, 26)
        else:
            assert (np.diff(lum) > 0).all(), name


def test_the_automatic_range_covers_the_run(ring):
    frame, _ = ring
    assert fv.automatic_top("speed", [frame], [{"speed": 0.83}, {"speed": 1.7}]) == 2.0
    assert fv.automatic_top("pressure", [frame], [{"pressure": 0.0}]) == 1.0
    assert fv.automatic_top("vorticity", [frame], []) > 1.0
    for value in (0.011, 1.0, 1.4, 6.8, 9.9, 730.0):
        assert value <= fv.nice(value) <= 1.7 * value


def test_an_empty_frame_draws_nothing(ring):
    frame, box = ring
    empty = frame.take(np.zeros(len(frame.blocks), dtype=bool))
    for kind in ("STREAMLINES", "ARROWS", "SLICE", "CELLS"):
        d = fv.draw(empty, box, fv.View(kind=kind), 1.0)
        assert not len(d.lines) and not len(d.tris)


def area(points):
    a, b, c = (points.reshape(-1, 3, 3)[:, k] for k in range(3))
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_colors_cover_the_whole_slice_once(ring, axis):
    """Blocks missing from the file, in the middle and at the rim, are drawn
    too, as air that moves with the wind."""
    frame, box = ring
    keep = np.random.default_rng(axis).random(len(frame.blocks)) > 0.2
    holed = frame.take(np.flatnonzero(keep))
    for f in (frame, holed):
        d = fv.draw(f, box, fv.View(kind="SLICE", axis=axis, position=0.45), 2.0)
        size = np.ptp(np.array(box), axis=0)[[0, 2, 1]]
        whole = np.prod(np.delete(size, axis))
        assert abs(area(d.tris[d.tri_index]).sum() / whole - 1.0) < 1e-6
        assert d.tri_colors[:, 3].min() == 1.0


def test_colors_are_the_frames_values_at_every_cell(ring):
    frame, box = ring
    d = fv.draw(frame, box, fv.View(kind="SLICE", axis=1, position=0.5), 2.0)
    at = ff.blender_to_solver_axes(d.tris)
    speed = np.linalg.norm(frame.sample(at, "velocity"), axis=1)
    assert np.allclose(d.tri_colors[:, :3], fv.color("speed", speed, 2.0), atol=2e-3)
    # Two points a cell each way in the finest blocks.
    edge = np.linalg.norm(np.diff(d.tris[d.tri_index[:, :2]], axis=1), axis=2)
    assert abs(edge.min() - frame.cell / 2) < 1e-9


def test_opacity_is_the_colors_own(ring):
    frame, box = ring
    d = fv.draw(frame, box, fv.View(kind="SLICE", opacity=0.3), 2.0)
    assert np.allclose(d.tri_colors[:, 3], 0.3)


def ball(radius=0.3, center=(0.0, 0.0, 0.0), rows=24):
    """A closed sphere of triangles."""
    a = np.pi * np.arange(1, rows) / rows
    b = 2 * np.pi * np.arange(2 * rows) / (2 * rows)
    A, B = np.meshgrid(a, b, indexing="ij")
    points = np.stack([np.sin(A) * np.cos(B), np.sin(A) * np.sin(B), np.cos(A)], -1).reshape(-1, 3)
    points = np.concatenate([points, [(0, 0, 1), (0, 0, -1)]]) * radius + center
    n, tris = 2 * rows, []
    for j in range(n):
        k = (j + 1) % n
        tris += [(len(points) - 2, j, k), (len(points) - 1, (rows - 2) * n + k, (rows - 2) * n + j)]
        for i in range(rows - 2):
            p, q = i * n, (i + 1) * n
            tris += [(p + j, q + j, q + k), (p + j, q + k, p + k)]
    return points, np.array(tris)


def sheet():
    x, y = np.meshgrid(np.linspace(-0.5, 0.5, 9), np.linspace(-0.5, 0.5, 9), indexing="ij")
    k = np.arange(81).reshape(9, 9)
    a, b, c, d = (q.ravel() for q in (k[:-1, :-1], k[1:, :-1], k[1:, 1:], k[:-1, 1:]))
    return (np.stack([x, y, 0.2 * x], -1).reshape(-1, 3),
            np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)]))


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_a_slice_cuts_a_ball_in_a_circle_and_fills_it(axis):
    points, tris = ball()
    got = cut.cut([cut.Surface(points, tris, solid=True)], axis, 0.1)
    round_ = np.sqrt(0.3 ** 2 - 0.1 ** 2)
    far = np.linalg.norm(np.delete(got.lines, axis, axis=2), axis=2)
    assert np.allclose(got.lines[..., axis], 0.1) and abs(far - round_).max() < 0.004
    filled = cut.fill(got.solids[0], axis)
    assert abs(area(filled).sum() / (np.pi * round_ ** 2) - 1.0) < 0.02
    inside = np.zeros((2, 3))
    inside[:, axis], inside[1, (axis + 1) % 3] = 0.1, 0.29
    assert cut.holds(got.solids[0], inside, axis).tolist() == [True, False]


def test_only_solids_are_filled():
    """Cloth, a balloon, a mesh with a hole and a room with the ball in it are
    outlined and hold air."""
    points, tris = ball()
    room = cut.Surface(points * 3.0, tris, solid=True)
    solid = cut.Surface(points, tris, solid=True)
    got = cut.cut([room, solid, cut.Surface(*sheet())], 1, 0.05)
    assert len(got.solids) == 1 and abs(got.solids[0]).max() < 0.31
    for surface in (cut.Surface(points, tris), cut.Surface(points, tris[5:], solid=True),
                    cut.Surface(*sheet(), solid=True)):
        got = cut.cut([surface], 1, 0.05)
        assert len(got.lines) and not got.solids
    assert not len(cut.cut([solid], 0, 0.5).lines)


def test_no_arrow_is_drawn_inside_a_solid(ring):
    frame, box = ring
    view = fv.View(kind="ARROWS", axis=1, position=0.5)
    surface = cut.Surface(*ball(0.25), solid=True)
    solids = fv.cut_objects([surface], box, view).solids
    start = [fv.draw(frame, box, view, 2.0, s).lines.reshape(-1, 2, 3).mean(1) for s in ((), solids)]
    inside = [(np.linalg.norm(p, axis=1) < 0.2).sum() for p in start]
    assert inside[0] > 5 and inside[1] == 0 and len(start[1]) < len(start[0])


def test_a_setting_changed_reads_the_coarse_frame_once(monkeypatch):
    """A slider drag builds the drawing again from the same frame: the merge to
    the drawn size and what samples it are made once, and not kept past it."""
    frame = synthetic.vortex_ring(ff, 0.2, cell=0.04, half_blocks=2)
    box = frame.bounds()
    monkeypatch.setattr(fv, "_LINE_BLOCKS", len(frame.blocks) // 2)
    made = []
    merge, sampler = ff._merge_finest, ff._Sampler
    monkeypatch.setattr(ff, "_merge_finest", lambda f: made.append("merge") or merge(f))
    monkeypatch.setattr(ff, "_Sampler", lambda f, name: made.append(name) or sampler(f, name))

    def build(density):
        top = fv.automatic_top("vorticity", [frame], [{}])
        return top, fv.draw(frame, box, fv.View(density=density), 2.0).lines

    top, lines = build(1.0)
    first = list(made)
    assert "merge" in first and "vorticity" in first
    assert build(0.5)[0] == top
    np.testing.assert_array_equal(build(1.0)[1], lines)
    assert made == first
    # Another size asked is another merge.
    assert len(ff.coarsened(frame, 1).blocks) < len(ff.coarsened(frame, fv._LINE_BLOCKS).blocks)
    assert len(made) > len(first)
    gone = weakref.ref(ff.coarsened(frame, fv._LINE_BLOCKS))
    gc.disable()
    try:
        del frame
        assert gone() is None
    finally:
        gc.enable()


def test_the_cells_merged_for_a_coarser_drawing_are_their_mean_to_the_bit():
    rng = np.random.default_rng(3)
    v = (rng.normal(size=(40, 3, 8, 8, 8)) * np.exp(3 * rng.normal(size=(40, 3, 8, 8, 8)))
         ).astype(np.float32)
    expected = v.reshape(40, 3, 4, 2, 4, 2, 4, 2).mean(axis=(3, 5, 7))
    got = ff._halved(v)
    assert got.dtype == np.float32 and np.array_equal(got, expected)
