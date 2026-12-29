#!/usr/bin/env python3
# File: _fluid_frame_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""The Fluid Simulator's frame file in the add-on: the format byte by byte,
what is refused, and reading the air between cells, across a change of level
and at the edge of the blocks.

Run with: python3 -m pytest addon_host_tests/_fluid_frame_.py
"""

import importlib.util
import struct
import sys
from pathlib import Path

import numpy as np

ADDON = Path(__file__).resolve().parent.parent / "blender_addon"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(spec)
    sys.modules[name] = loaded
    spec.loader.exec_module(loaded)
    return loaded


ff = load("ppf_fluid_frame", ADDON / "core" / "fluid_frame.py")
synthetic = load("ppf_synthetic_fluid", ADDON / "debug" / "synthetic_fluid.py")

_CENTERS = np.stack(np.meshgrid(*[np.arange(8) + 0.5] * 3, indexing="ij"), -1)


def graded_blocks():
    """Leaves of three levels, faces, edges and corners one level apart, with
    a hole: 6 x 6 x 6 blocks of level 2, split toward one of them."""
    leaves = {(x, y, z, 2) for x in range(6) for y in range(6) for z in range(6)}

    def split(b):
        leaves.remove(b)
        x, y, z, lv = b
        for d in range(8):
            leaves.add((2 * x + (d & 1), 2 * y + (d >> 1 & 1), 2 * z + (d >> 2), lv - 1))

    for b in [(x, y, z, 2) for x in (2, 3) for y in (2, 3) for z in (2, 3)]:
        split(b)
    for b in [(x, y, z, 1) for x in (5, 6) for y in (5, 6) for z in (5, 6)]:
        split(b)
    leaves.discard((1, 1, 1, 2))
    return np.array(sorted(leaves), dtype=np.int32)


def physical(blocks, origin, cell, fn):
    """``fn(points)`` at every cell center, indexed block, z, y, x."""
    h = (cell * np.exp2(blocks[:, 3]))[:, None, None, None, None]
    p = origin + (blocks[:, None, None, None, :3] * 8 + _CENTERS) * h   # b, x, y, z
    return np.moveaxis(fn(p.reshape(-1, 3)).reshape(p.shape[:4] + (-1,)), (1, 3), (3, 1))


def make(blocks, fn, vec, origin=(0.3, -0.2, 0.1), cell=0.05, wind=(0.5, 0.0, -0.25)):
    origin = np.array(origin)
    s = physical(blocks, origin, cell, fn)[..., 0]
    v = np.moveaxis(physical(blocks, origin, cell, vec), -1, 1)
    return ff.make_frame(3, blocks, origin, cell, 0.5, wind, v, s)


def refused(blob, words):
    try:
        ff.decode(blob, "fluid_7.bin")
    except ff.FluidFrameError as e:
        assert words in str(e) and "fluid_7.bin" in str(e), str(e)
        return
    raise AssertionError(f"not refused: {words}")


def test_format_follows_the_contract():
    f = synthetic.vortex_ring(ff, 0.1, half_blocks=2)
    blob = ff.encode([f, f_with(f, 5)])
    n = len(f.blocks)
    assert struct.unpack_from("<8sII", blob) == (b"PPFFLUID", 2, 2)
    head = struct.unpack_from("<IIQ3ddd3f2f2f7I", blob, 16)
    assert head[:3] == (0, n, 16 + 2 * 112), head[:3]
    assert head[-7:] == (0,) * 7
    second = struct.unpack_from("<IIQ", blob, 16 + 112)
    assert second == (5, n, 16 + 224 + n * (16 + 8 * 512)), second
    # One cell by hand: block 3, cell x=5 y=2 z=7, of every channel.
    at, b, k = head[2], 3, 5 + 8 * (2 + 8 * 7)
    assert struct.unpack_from("<4i", blob, at + 16 * b) == tuple(f.blocks[b])
    at += 16 * n
    half = lambda offset: struct.unpack_from("<e", blob, at + 2 * offset)[0]  # noqa: E731
    for axis in range(3):
        assert half(512 * (3 * b + axis) + k) == f.velocity[b, axis, 7, 2, 5]
    assert half(512 * (3 * n + b) + k) == f.pressure[b, 7, 2, 5]
    assert len(blob) == 16 + 224 + 2 * n * (16 + 8 * 512)
    back = ff.decode(blob)
    assert [s.sim_index for s in back] == [0, 5]
    for name in ("blocks", "velocity", "pressure", "wind", "origin"):
        assert np.array_equal(getattr(back[0], name), getattr(f, name)), name
    assert back[0].cell == f.cell and back[0].time == f.time
    order = f.blocks[:, [3, 2, 1, 0]].tolist()
    assert order == sorted(order), "blocks are sorted by level, z, y, x"
    refused(b"", "truncated")
    refused(b"x" * 64, "not a Fluid Simulator frame")
    refused(blob[:-1], "truncated in simulator 5")
    refused(blob[:100], "truncated")
    refused(blob[:8] + struct.pack("<I", 1) + blob[12:], "version 1")
    refused(ff.encode([f, f]), "listed twice")
    bad = bytearray(blob)
    struct.pack_into("<d", bad, 16 + 16 + 24, float("nan"))
    refused(bytes(bad), "not finite")
    bad = bytearray(blob)
    struct.pack_into("<i", bad, head[2] + 12, -1)
    refused(bytes(bad), "out of range")
    empty = ff.make_frame(0, np.zeros((0, 4)), (0, 0, 0), 0.1, 0.0, (1, 2, 3),
                          np.zeros((0, 3, 8, 8, 8)),
                          np.zeros((0, 8, 8, 8)))
    empty = ff.decode(ff.encode([empty]))[0]
    assert empty.bounds() is None
    assert np.allclose(empty.sample([[0, 0, 0]], "velocity"), (1, 2, 3))
    assert np.array_equal(empty.sample([[0, 0, 0]], "vorticity"), [[0, 0, 0]])
    assert len(ff.seed_points(empty, 50)) == 0
    assert len(ff.streamlines(empty, np.zeros((0, 3)), 1.0)[0]) == 0


def f_with(f, index):
    import dataclasses
    return dataclasses.replace(f, sim_index=index, _samplers={}, _tree=None)


def test_heads_alone_say_the_same(tmp_path):
    f = synthetic.vortex_ring(ff, 0.1, half_blocks=2)
    path = tmp_path / "fluid_1.bin"
    path.write_bytes(ff.encode([f] + [f_with(f, k) for k in range(1, 40)]))
    heads = ff.read_heads(str(path))
    assert len(heads) == 40 and heads[39].sim_index == 39
    assert np.array_equal(heads[39].blocks, f.blocks)
    assert np.allclose(heads[0].bounds(), f.bounds())
    assert np.isclose(heads[0].max_speed, f.max_speed)


def test_a_linear_field_is_read_exactly():
    blocks = graded_blocks()
    a = np.array([0.7, -1.3, 0.4])
    m = np.array([[0.2, 1.0, 0.0], [-0.5, 0.1, 0.3], [0.0, 0.6, -0.4]])
    f = make(blocks, lambda p: p @ a + 2.0, lambda p: p @ m.T)
    rng = np.random.default_rng(1)
    lo, hi = f.bounds()
    p = lo + rng.random((40000, 3)) * (hi - lo)
    # Away from places without a block, where the air at rest takes over.
    size = 8 * f.cell * 4
    hole = f.origin + size, f.origin + 2 * size
    far = ((p > lo + 0.21) & (p < hi - 0.21)).all(axis=1) & ~(
        (p > hole[0] - 0.21) & (p < hole[1] + 0.21)).all(axis=1)
    p = p[far]
    levels = np.bincount(ff.leaf_level(f, p))
    assert len(levels) == 3 and levels.min() > 50, levels
    top = np.abs(p @ a + 2.0).max()
    off = np.abs(f.sample(p, "pressure") - (p @ a + 2.0)).max()
    assert off < 3e-3 * top, off
    off = np.abs(f.sample(p, "velocity") - p @ m.T).max()
    assert off < 3e-3 * np.abs(p @ m.T).max(), off
    # Its curl is a constant, taken from half floats over 2 cells.
    curl = np.array([m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]])
    inner = ((p > lo + 0.45) & (p < hi - 0.45)).all(axis=1) & ~(
        (p > hole[0] - 0.45) & (p < hole[1] + 0.45)).all(axis=1)
    off = np.abs(f.sample(p[inner], "vorticity") - curl).max()
    assert off < 0.05, off


def test_the_read_is_continuous_everywhere():
    """Noise in the cells, the hardest field: the value a hair to either side
    of any face of any block is the same, whatever lies there."""
    blocks = graded_blocks()
    rng = np.random.default_rng(2)
    n = len(blocks)
    f = ff.make_frame(0, blocks, (0, 0, 0), 0.05, 0.0, (0.5, 0.0, -0.25),
                      rng.normal(size=(n, 3, 8, 8, 8)), rng.random((n, 8, 8, 8)))
    lo, size = f.block_lower(), f.block_size()
    eps = 1e-7
    kinds = set()
    for axis in range(3):
        for side in (0.0, 1.0):
            pick = np.repeat(np.arange(n), 200)
            p = lo[pick] + rng.random((len(pick), 3)) * size[pick, None]
            p[:, axis] = lo[pick, axis] + side * size[pick]
            a, b = p.copy(), p.copy()
            a[:, axis] -= eps
            b[:, axis] += eps
            la, lb = ff.leaf_level(f, a), ff.leaf_level(f, b)
            kinds |= set(zip(la.tolist(), lb.tolist(), strict=True))
            for name in ("velocity", "pressure", "vorticity"):
                va, vb = f.sample(a, name), f.sample(b, name)
                top = np.abs(va).max()
                jump = np.abs(va - vb).max() / top
                assert jump < 2e-4, (name, axis, side, jump)
    assert {(0, 1), (1, 0), (1, 2), (2, 1), (-1, 2), (2, -1), (0, 0)} <= kinds, kinds
    # Inside too: a fine walk along lines never steps more than its slope.
    a = rng.random((300, 1, 3)) * 9.6
    t = np.linspace(0, 1, 2001)[None, :, None]
    line = a + t * (rng.random((300, 1, 3)) * 9.6 - a)
    v = f.sample(line.reshape(-1, 3), "pressure").reshape(300, -1)
    step = np.linalg.norm(line[:, 1] - line[:, 0], axis=1)[:, None]
    assert (np.abs(np.diff(v, axis=1)) / step).max() < 200.0
    outside = f.sample([[-1.0, 0, 0], [1e9, 0, 0], [np.nan, 0, 0]], "velocity")
    assert np.allclose(outside, f.wind)


def test_axes_turn_and_turn_back():
    v = np.array([[1.0, 2.0, 3.0]])
    assert ff.blender_to_solver_axes(v).tolist() == [[1.0, 3.0, -2.0]]
    assert np.array_equal(ff.solver_to_blender_axes(ff.blender_to_solver_axes(v)), v)


def test_slices_lie_on_their_plane():
    p = ff.slice_points((0, 0, 0), (2, 1, 4), 1, 0.25, 100)
    assert p.shape == (100, 50, 3) and (p[..., 1] == 0.25).all()
    assert p[0, 0].tolist() == [0, 0.25, 0] and p[-1, -1].tolist() == [2, 0.25, 4]
    f = synthetic.vortex_ring(ff, 0.0, half_blocks=2)
    cut = ff.cut_blocks(f, 1, 0.01)
    lo, size = f.block_lower()[cut, 1], f.block_size()[cut]
    assert len(cut) and (lo <= 0.01).all() and (0.01 < lo + size).all()


def test_lines_follow_the_flow():
    """Solid rotation: every streamline is a circle, and a path over several
    frames turns by the angle the rotation gives."""
    blocks = graded_blocks()
    middle = np.array([4.8, 4.8, 4.8])
    spin = lambda p: np.stack(  # noqa: E731
        [-(p[:, 1] - middle[1]), p[:, 0] - middle[0], 0 * p[:, 0]], axis=1)
    f = make(blocks, lambda p: 0 * p[:, 0], spin, origin=(0, 0, 0), wind=(0, 0, 0))
    seeds = middle + np.array([[1.5, 0, 0], [0, 2.0, 0.5], [-1.0, 1.0, 1.0]])
    points, speed, valid = ff.streamlines(f, seeds, 6.0, 128)
    assert valid.all()
    r = np.linalg.norm((points - middle)[..., :2], axis=-1)
    assert np.abs(r - r[:, 64:65]).max() < 2e-3, np.abs(r - r[:, 64:65]).max()
    assert np.allclose(speed, r, rtol=5e-3)
    along = np.linalg.norm(np.diff(points, axis=1), axis=-1).sum(axis=1)
    assert np.allclose(along, 6.0, rtol=2e-3), along
    # In the direction of the flow.
    step = points[:, 1:] - points[:, :-1]
    assert (np.einsum("ijk,ijk->ij", step, spin(points[:, :-1].reshape(-1, 3))
                      .reshape(step.shape)) > 0).all()
    import dataclasses
    frames = [dataclasses.replace(f, time=0.1 * k) for k in range(11)]
    path = ff.pathlines(frames, seeds)
    turned = np.array([[np.cos(1), -np.sin(1), 0], [np.sin(1), np.cos(1), 0], [0, 0, 1]])
    assert np.allclose(path[-1] - middle, (seeds - middle) @ turned.T, atol=4e-3)
    # A line leaving the blocks ends there.
    f = make(blocks, lambda p: 0 * p[:, 0], lambda p: 0 * p + (1.0, 0, 0),
             origin=(0, 0, 0), wind=(1, 0, 0))
    points, _, valid = ff.streamlines(f, [[9.0, 5.0, 5.0]], 4.0, 40)
    assert valid[0, 0] and not valid[0, -1]
    assert points[0][valid[0]][:, 0].max() <= 9.6


def test_seeds_find_the_ring():
    f = synthetic.vortex_ring(ff, 0.0, half_blocks=3)
    seeds = ff.seed_points(f, 500)
    assert seeds.shape == (500, 3)
    assert np.array_equal(seeds, ff.seed_points(f, 500)), "the same frame, the same lines"
    gap = np.hypot(np.hypot(seeds[:, 0], seeds[:, 2]) - 0.35, seeds[:, 1])
    assert np.median(gap) < 0.4, np.median(gap)
    assert ff.covered(f, seeds).all()
    points, _, valid = ff.streamlines(f, seeds, 0.5)
    keep = ff.thin_lines(points, valid, 0.08)
    assert 20 < keep.sum() < 450, keep.sum()
    assert keep[0]


def test_a_slice_needs_only_the_blocks_near_it():
    blocks = graded_blocks()
    rng = np.random.default_rng(3)
    n = len(blocks)
    f = ff.make_frame(0, blocks, (0, 0, 0), 0.05, 0.0, (0.5, 0.0, 0.0),
                      rng.normal(size=(n, 3, 8, 8, 8)), rng.normal(size=(n, 8, 8, 8)))
    lo, hi = f.bounds()
    fewer = 0
    for axis in range(3):
        for position in (0.01, 1.6, 3.2001, 4.4, 4.79, 9.59):
            p = ff.slice_points(lo, hi, axis, position, 90)
            near = ff.near_plane(f, axis, position)
            fewer += len(near.blocks) < n
            for name in ("velocity", "pressure", "vorticity"):
                assert np.array_equal(near.sample(p, name), f.sample(p, name)), (axis, position, name)
    assert fewer == 18


def test_coarsening_keeps_the_mean_and_the_grading():
    f = synthetic.vortex_ring(ff, 0.0, half_blocks=3, wind=(0.4, 0.0, 0.0))
    g = ff.coarsened(f, 400)
    assert len(g.blocks) <= 400 < len(f.blocks)

    def total(h, name):
        size = h.block_size() ** 3 / 512
        v = h.channel(name)
        return np.tensordot(size, v.reshape(len(v), -1).sum(axis=1), 1)

    for name in ("pressure", "velocity"):
        assert np.allclose(total(f, name), total(g, name), rtol=1e-3), name
    assert np.allclose(f.bounds(), g.bounds())
    assert ff.coarsened(f, 10 ** 6) is f
    # Where one of eight is not in the file, its part is the air at rest.
    b = np.array([[0, 0, 0, 0], [1, 0, 0, 0]])
    one = np.ones((2, 8, 8, 8))
    h = ff.make_frame(0, b, (0, 0, 0), 1.0, 0.0, (2, 0, 0),
                      np.ones((2, 3, 8, 8, 8)), one)
    h = ff.coarsened(h, 1)
    assert h.blocks.tolist() == [[0, 0, 0, 1]]
    assert (h.pressure[0, :4, :4] == 1).all() and (h.pressure[0, 4:] == 0).all()
    assert h.velocity[0, :, 0, 0, 0].tolist() == [1, 1, 1]
    assert h.velocity[0, :, 7, 0, 0].tolist() == [2, 0, 0]
    # Three levels: neighbors stay at most one level apart.
    n = len(graded_blocks())
    z = np.zeros((n, 8, 8, 8))
    k = ff.coarsened(ff.make_frame(0, graded_blocks(), (0, 0, 0), 0.05, 0, (0, 0, 0),
                                   np.zeros((n, 3, 8, 8, 8)), z), 300)
    lo, size = k.block_lower(), k.block_size()
    for i in range(len(k.blocks)):
        touch = ((lo <= lo[i] + size[i] + 1e-9) & (lo + size[:, None] >= lo[i] - 1e-9)).all(axis=1)
        assert abs(k.blocks[touch, 3] - k.blocks[i, 3]).max() <= 1


def test_a_frame_is_freed_with_its_last_user():
    """Without the search for circles, which arrays do not set off: a run of
    frames looked at one after another must not pile up."""
    import gc
    import weakref

    gc.disable()
    try:
        frame = synthetic.vortex_ring(ff, 0.1, cell=0.05, half_blocks=2)
        frame.sample(np.zeros((1, 3)), "velocity")
        frame.sample(np.zeros((1, 3)), "vorticity")
        gone = weakref.ref(frame), weakref.ref(frame.tree()), weakref.ref(frame.sampler("velocity"))
        del frame
        assert [g() for g in gone] == [None, None, None]
    finally:
        gc.enable()
