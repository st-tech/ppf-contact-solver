# File: _fluid_grid_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""The grid Show Grid draws is the one the solver starts with, and a cell size
taken from the triangles keeps both of its limits.

Run with: python3 -m pytest addon_host_tests/_fluid_grid_.py
"""

import json
import pathlib

import numpy as np
import pytest

from conftest import load_addon_module

fg = load_addon_module("core.fluid_grid")
fv = load_addon_module("core.fluid_view")

GRIDS = json.loads((pathlib.Path(__file__).parents[1] / "crates/ppf-cts-solver/testdata/fluid_sim"
                    / "starting_grids.json").read_text())
NONE = np.zeros((0, 3, 3), dtype=np.float32)


def sheet(side: int, wave: float = 0.1) -> np.ndarray:
    """2 m across, ``2 * side**2`` triangles."""
    u = np.linspace(-1.0, 1.0, side + 1)
    x, z = np.meshgrid(u, u)
    p = np.stack([x, wave * np.sin(6 * x) * np.cos(5 * z), z], -1).reshape(-1, 3)
    k = np.arange((side + 1) ** 2).reshape(side + 1, side + 1)
    a, b, c, d = (q.ravel() for q in (k[:-1, :-1], k[:-1, 1:], k[1:, 1:], k[1:, :-1]))
    return p[np.concatenate([np.c_[a, b, c], np.c_[a, c, d]])].astype(np.float32)


@pytest.mark.parametrize("case", GRIDS, ids=[c["name"] for c in GRIDS])
def test_the_grid_is_the_one_the_solver_built(case):
    corners = np.array(case["corners"], dtype=np.float32).reshape(-1, 3, 3)
    grid = fg.build(corners, case["cell"], case["max_cells"], case["surface_cells"], case["levels"],
                    walls=case["walls"])
    ours = sorted(map(tuple, grid.blocks[:, [3, 2, 1, 0]].tolist()))
    assert ours == list(map(tuple, case["level_z_y_x"]))
    assert grid.rough == case["rough"] and grid.fits
    assert grid.cells == 512 * len(ours) <= case["max_cells"]


def test_the_cases_cover_the_rules():
    sizes = {c["name"]: {row[0] for row in c["level_z_y_x"]} for c in GRIDS}
    assert max(sizes["ball, few sizes"]) == 3 < max(sizes["ball"])
    assert next(c for c in GRIDS if c["name"] == "sheet, few cells")["rough"] > 0


def test_touching_blocks_differ_by_one_size():
    grid = fg.build(sheet(12), 0.01, 4_000_000)
    side = 1 << grid.top
    home = {tuple(row) for row in grid.blocks.tolist()}
    assert sum(8 ** row[3] for row in home) == side ** 3
    # The block that holds each finest place just past a corner, an edge or a face.
    for *at, lv in sorted(home)[::5]:
        for step in ((1, 0, 0), (0, -1, 0), (0, 0, 1), (1, 1, 0), (-1, 1, 1), (-1, -1, -1)):
            past = [{-1: (a << lv) - 1, 0: a << lv, 1: (a + 1) << lv}[s] for a, s in zip(at, step)]
            if all(0 <= p < side for p in past):
                there, = [k for k in range(grid.top + 1) if (*(p >> k for p in past), k) in home]
                assert abs(there - lv) <= 1


def test_nothing_gives_no_grid():
    assert fg.build(NONE, 0.02, 4_000_000) is None
    assert fg.choose_cell(NONE, sheet(2), 1.0, 0.005, 0.33, 4_000_000) is None


def test_a_budget_too_small_for_any_grid_is_said():
    assert not fg.build(sheet(4), 0.02, 7 * 512).fits


def choose(surfaces, per_edge=1.0, smallest=0.005, share=0.33, most=4_000_000, walls=None):
    return fg.choose_cell(surfaces, NONE, per_edge, smallest, share, most, walls=walls)


def test_the_triangles_set_the_cell():
    found = choose(sheet(20))
    edge = fg.triangle_size(sheet(20))
    assert found.rule == "TRIANGLE" and edge <= found.cell <= 1.01 * edge
    assert choose(sheet(20), per_edge=2.0).cell == pytest.approx(0.5 * edge, rel=0.01)


def test_one_sliver_changes_nothing():
    sliver = np.array([[[0, 0, 0], [1e-6, 0, 0], [0, 0, 1e-3]]], dtype=np.float32)
    plain, slivered = choose(sheet(20)), choose(np.concatenate([sheet(20), sliver]))
    assert (slivered.cell, slivered.rule) == (plain.cell, "TRIANGLE")


def test_the_smallest_cell_holds():
    found = choose(sheet(20), smallest=0.2)
    assert (found.cell, found.rule) == (0.2, "SMALLEST_CELL")


@pytest.mark.parametrize("smallest", [0.005, 1e-5])
def test_a_million_triangles_stay_within_both_limits(smallest):
    dense = sheet(708)
    assert len(dense) > 1_000_000
    found = choose(dense, smallest=smallest)
    assert found.rule == "MAX_CELLS" and found.cell > smallest
    assert 0.5 * 0.33 * 4_000_000 < found.grid.cells <= 0.33 * 4_000_000
    assert found.grid.rough == 0


def test_the_drawing_shows_the_sizes_with_all_their_cells():
    grid = fg.build(sheet(12), 0.02, 4_000_000)
    lower, upper = np.array([-1.0, -0.2, -1.0]), np.array([1.0, 0.2, 1.0])
    drawing = fv.draw_grid(grid, (lower, upper), 1, 0.5)
    assert len(drawing.lines) == len(drawing.line_colors) > 0
    assert len(drawing.sizes) >= 3
    assert sum(cells for _, _, cells in drawing.sizes) == grid.cells


def test_the_memory_counts_the_triangles():
    few, many = (fg.build(sheet(n), 0.0538, 4_000_000) for n in (4, 40))
    assert few.cells == many.cells
    assert many.bytes - few.bytes == (3200 - 32) * fg.BYTES_PER_TRIANGLE
    # What the solver was measured to hold for this sheet, in bytes.
    assert many.bytes == pytest.approx(124.1e6, rel=0.15)


def test_static_objects_at_rest_take_larger_cells():
    floor = np.array([[[-4, 0, -4], [4, 0.3, 4], [4, 0.3, -4]], [[-4, 0, -4], [-4, 0, 4], [4, 0.3, 4]]],
                     dtype=np.float32)
    alone = fg.build(NONE, 0.05, 4_000_000, walls=floor)
    assert alone.by_level[:2].sum() == 0 < alone.by_level[2]
    # It does not set the cell size.
    with_floor = choose(sheet(20), walls=floor)
    assert with_floor.cell == choose(sheet(20)).cell and with_floor.rule == "TRIANGLE"
    assert choose(NONE, walls=floor) is None


def _by_one(corners, side, block, margin):
    """The blocks near each triangle, one triangle after the other."""
    found = set()
    for t in corners:
        low = np.floor((t.min(axis=0) - margin) / block)
        high = np.floor((t.max(axis=0) + margin) / block)
        if (high < 0).any() or (low >= side).any():
            continue
        low, high = np.maximum(low, 0).astype(np.int64), np.minimum(high, side - 1).astype(np.int64)
        found |= set(fg._asked_by_one(t, low, high - low + 1, block, margin).tolist())
    return np.array(sorted(found), dtype=np.int64)


def test_many_small_triangles_find_the_blocks_each_of_them_does(monkeypatch):
    # The first ones find most, and the rest is asked only where a block is missing.
    monkeypatch.setattr(fg, "_SEEN_FIRST", 50)
    rng = np.random.default_rng(3)
    small = sheet(20) * 50.0 + 80.0
    lone = small[:30] + rng.uniform(-60, 60, (30, 1, 3)).astype(np.float32)
    large = rng.uniform(-20, 180, (5, 3, 3)).astype(np.float32)
    for corners in (small, np.concatenate([small, lone, large]), np.concatenate([large, small[::-1], lone])):
        got = fg._asked(corners, 16, 8.0, 4.0)
        assert np.array_equal(got, _by_one(corners, 16, 8.0, 4.0))


def test_the_blocks_looked_at_do_not_grow_with_the_triangles(monkeypatch):
    # Every triangle looked at each block of its box: 0.1 s in the viewport's
    # draw for a cloth of 100000 triangles that found 4000 blocks.
    looked = [0]
    real = fg._meets

    def counted(corners, owner, *rest):
        looked[0] += len(owner)
        return real(corners, owner, *rest)

    monkeypatch.setattr(fg, "_meets", counted)
    counts = []
    for n in (60, 180):
        looked[0] = 0
        fg.build(sheet(n), 0.02, 50_000_000)
        counts.append(looked[0])
    assert counts[1] < 3 * counts[0]


def test_the_boxes_sorted_do_not_grow_with_the_triangles(monkeypatch):
    # Neighbors in a mesh mostly share their box of blocks, and each triangle's
    # was sorted.
    sorted_ = [0]
    real = np.lexsort

    def counted(keys, *rest, **named):
        sorted_[0] += len(keys[0])
        return real(keys, *rest, **named)

    monkeypatch.setattr(fg.np, "lexsort", counted)
    counts = []
    for n in (120, 480):
        sorted_[0] = 0
        fg._asked(sheet(n) * 100.0 + 128.0, 64, 8.0, 4.0)
        counts.append(sorted_[0])
    # 16 times the triangles; the runs of equal boxes grow with the rows.
    assert 0 < counts[1] < 8 * counts[0]
