# File: fluid_frame.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""The Fluid Simulator's frame file, and reading the air at any point of it.

No ``bpy`` here: the fetch worker, the overlay and the host tests share this
module.

One file holds one video frame of every simulator of the scene. A simulator's
air is a set of BLOCKS of 8 x 8 x 8 cells; a block of level L has cells of
``cell * 2**L``. The blocks are the leaves of an octree, so they never overlap,
and two that touch differ by at most one level. Where no block lies the air is
at rest against the background wind, with no pressure.

Everything in this module is in the SOLVER's axes (Y up) and scene units.
``solver_to_blender_axes`` and ``blender_to_solver_axes`` turn points and directions.
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass, field, replace
from typing import NamedTuple

import numpy as np

MAGIC = b"PPFFLUID"
VERSION = 2
SIDE = 8
CELLS = SIDE ** 3

_FILE_HEAD = struct.Struct("<8sII")
_SIM_HEAD = struct.Struct("<IIQ3ddd3f2f2f2I2f2If")
assert _SIM_HEAD.size == 112

# Bytes of one block: its place, then three velocities and the pressure.
_BLOCK_BYTES = 16 + CELLS * 2 * 4

# Channels a sampler answers for, and how many numbers each holds per cell.
CHANNELS = {"pressure": 1, "velocity": 3, "vorticity": 3}

# The place of a block packed into one integer, 20 bits an axis.
_BIAS = 1 << 19
MAX_LEVEL = 24


class FluidFrameError(ValueError):
    """A frame file that does not follow the format, named by what is wrong."""


class Work(NamedTuple):
    """What the steps since the frame before took. Zeros in a file from before
    it was kept."""

    last_iterations: int = 0
    most_iterations: int = 0
    last_residual: float = 0.0
    most_residual: float = 0.0
    cut_short: int = 0      # pressure solves that ran out of iterations
    blocks: int = 0         # of the whole grid, still air included
    seconds: float = 0.0    # a step, in the mean


@dataclass
class SimFrame:
    """One simulator's air in one frame. The channel arrays keep the file's
    half floats; :meth:`channel` gives physical values."""

    sim_index: int
    blocks: np.ndarray          # (n, 4) int32: x, y, z, level
    origin: np.ndarray          # (3,) float64
    cell: float                 # finest cell edge
    time: float
    wind: np.ndarray            # (3,) float32
    velocity: np.ndarray        # (n, 3, 8, 8, 8) float16, indexed z, y, x
    pressure: np.ndarray        # (n, 8, 8, 8)
    max_speed: float = 0.0
    max_abs_pressure: float = 0.0
    scale_velocity: float = 1.0
    scale_pressure: float = 1.0
    work: Work = Work()
    _samplers: dict = field(default_factory=dict, repr=False, compare=False)
    _tree: object = field(default=None, repr=False, compare=False)
    # The last (axis, position, blocks) of `near_plane`, with what was read of it.
    _near: object = field(default=None, repr=False, compare=False)
    # The last (max_blocks, frame) of `coarsened`, with what was read of it.
    _coarse: object = field(default=None, init=False, repr=False, compare=False)

    def channel(self, name: str) -> np.ndarray:
        """*name* as float32 in its unit, shaped as the file holds it."""
        raw = getattr(self, name).astype(np.float32)
        raw *= np.float32(getattr(self, "scale_" + name))
        return raw

    def block_size(self) -> np.ndarray:
        """Edge of each block, scene units."""
        return SIDE * self.cell * np.exp2(self.blocks[:, 3].astype(np.float64))

    def block_lower(self) -> np.ndarray:
        """Lower corner of each block."""
        return self.origin + self.blocks[:, :3] * self.block_size()[:, None]

    def bounds(self):
        """``(lower, upper)`` over every block, or None with no block."""
        if not len(self.blocks):
            return None
        lower = self.block_lower()
        return lower.min(axis=0), (lower + self.block_size()[:, None]).max(axis=0)

    def take(self, rows) -> "SimFrame":
        """The same frame with only the blocks *rows* (indices)."""
        return replace(
            self, blocks=self.blocks[rows], velocity=self.velocity[rows],
            pressure=self.pressure[rows], _samplers={}, _tree=None, _near=None)

    def tree(self) -> "_Tree":
        if self._tree is None:
            self._tree = _Tree(self)
        return self._tree

    def sampler(self, name: str) -> "_Sampler":
        """What :meth:`sample` reads *name* through, built on first use."""
        found = self._samplers.get(name)
        if found is None:
            found = self._samplers[name] = _Sampler(self, name)
        return found

    def sample(self, points, name: str) -> np.ndarray:
        """*name* at solver-space *points*: ``(M,)``, or ``(M, 3)`` for a
        vector. Trilinear inside a level, and continuous everywhere, a change
        of level and the edge of the blocks included."""
        return self.sampler(name)(points)


def solver_to_blender_axes(v) -> np.ndarray:
    """Solver axes (Y up) to Blender's (Z up), for points and directions."""
    v = np.asarray(v)
    return np.stack([v[..., 0], -v[..., 2], v[..., 1]], axis=-1)


def blender_to_solver_axes(v) -> np.ndarray:
    """Blender's axes (Z up) to the solver's (Y up)."""
    v = np.asarray(v)
    return np.stack([v[..., 0], v[..., 2], -v[..., 1]], axis=-1)


# ---------------------------------------------------------------------------
# File
# ---------------------------------------------------------------------------


@dataclass
class SimHead:
    """A simulator's header, read without its cells."""

    sim_index: int
    n_blocks: int
    offset: int
    origin: np.ndarray
    cell: float
    time: float
    wind: np.ndarray
    max_speed: float
    max_abs_pressure: float
    scales: tuple
    blocks: np.ndarray
    work: Work = Work()

    def bounds(self):
        if not self.n_blocks:
            return None
        size = SIDE * self.cell * np.exp2(self.blocks[:, 3].astype(np.float64))[:, None]
        lower = self.origin + self.blocks[:, :3] * size
        return lower.min(axis=0), (lower + size).max(axis=0)


def _parse_heads(head: bytes, size: int, block_bytes, what: str) -> list[SimHead]:
    """The headers of *head*, the file's first bytes; *size* is the file's
    whole length and ``block_bytes(offset, count)`` reads from it."""
    if len(head) < _FILE_HEAD.size:
        raise FluidFrameError(f"{what}: the file is truncated")
    magic, version, n_sims = _FILE_HEAD.unpack_from(head)
    if magic != MAGIC:
        raise FluidFrameError(f"{what}: not a Fluid Simulator frame")
    if version != VERSION:
        raise FluidFrameError(
            f"{what}: frame version {version}, and this add-on reads {VERSION}. "
            "Run the simulation again")
    end = _FILE_HEAD.size + n_sims * _SIM_HEAD.size
    if size < end:
        raise FluidFrameError(f"{what}: the file is truncated")
    if len(head) < end:
        head = block_bytes(0, end)
    heads = []
    for k in range(n_sims):
        v = _SIM_HEAD.unpack_from(head, _FILE_HEAD.size + k * _SIM_HEAD.size)
        sim, n_blocks, offset = v[:3]
        numbers = np.array(v[3:], dtype=np.float64)
        if not np.isfinite(numbers).all():
            raise FluidFrameError(f"{what}: simulator {sim} has a value that is not finite")
        cell = v[6]
        if not cell > 0.0:
            raise FluidFrameError(f"{what}: simulator {sim} has a cell size of {cell}")
        if offset < end or offset + n_blocks * _BLOCK_BYTES > size:
            raise FluidFrameError(f"{what}: the file is truncated in simulator {sim}")
        blocks = np.frombuffer(
            block_bytes(offset, n_blocks * 16), dtype="<i4").reshape(-1, 4)
        if n_blocks and (blocks[:, 3].min() < 0 or blocks[:, 3].max() > MAX_LEVEL
                         or np.abs(blocks[:, :3]).max() >= _BIAS - 2):
            raise FluidFrameError(f"{what}: simulator {sim} has a block out of range")
        heads.append(SimHead(
            sim_index=sim, n_blocks=n_blocks, offset=offset,
            origin=np.array(v[3:6], dtype=np.float64), cell=cell, time=v[7],
            wind=np.array(v[8:11], dtype=np.float32),
            max_speed=v[11], max_abs_pressure=v[12], scales=v[13:15], blocks=blocks,
            work=Work(*v[15:])))
    if len({h.sim_index for h in heads}) != len(heads):
        raise FluidFrameError(f"{what}: a simulator is listed twice")
    return heads


def decode(blob: bytes, what: str = "fluid frame") -> list[SimFrame]:
    """The simulators of a frame file's bytes. The arrays are views of *blob*."""
    view = memoryview(blob)
    heads = _parse_heads(
        blob[:4096], len(blob), lambda at, n: view[at:at + n], what)
    frames = []
    for h in heads:
        at = h.offset + h.n_blocks * 16
        channels = []
        for shape in ((3,), ()):
            shape = (h.n_blocks, *shape, SIDE, SIDE, SIDE)
            count = int(np.prod(shape))
            channels.append(np.frombuffer(
                blob, dtype="<f2", count=count, offset=at).reshape(shape))
            at += count * 2
        velocity, pressure = channels
        frames.append(SimFrame(
            sim_index=h.sim_index, blocks=h.blocks, origin=h.origin, cell=h.cell,
            time=h.time, wind=h.wind, velocity=velocity, pressure=pressure,
            max_speed=h.max_speed, max_abs_pressure=h.max_abs_pressure,
            scale_velocity=h.scales[0], scale_pressure=h.scales[1], work=h.work))
    return frames


def read(path: str) -> list[SimFrame]:
    with open(path, "rb") as file:
        return decode(file.read(), os.path.basename(path))


def read_heads(path: str) -> list[SimHead]:
    """The headers and block places of a file, without its cells."""
    with open(path, "rb") as file:
        size = os.fstat(file.fileno()).st_size

        def part(at, n):
            file.seek(at)
            return file.read(n)

        return _parse_heads(part(0, 4096), size, part, os.path.basename(path))


def encode(frames: list[SimFrame]) -> bytes:
    """The bytes of a frame file holding *frames*."""
    offset = _FILE_HEAD.size + len(frames) * _SIM_HEAD.size
    heads, bodies = [_FILE_HEAD.pack(MAGIC, VERSION, len(frames))], []
    for f in frames:
        heads.append(_SIM_HEAD.pack(
            f.sim_index, len(f.blocks), offset, *map(float, f.origin), f.cell,
            f.time, *map(float, f.wind), f.max_speed, f.max_abs_pressure,
            f.scale_velocity, f.scale_pressure, *f.work))
        bodies.append(np.ascontiguousarray(f.blocks, dtype="<i4").tobytes())
        for name in ("velocity", "pressure"):
            bodies.append(np.ascontiguousarray(getattr(f, name), dtype="<f2").tobytes())
        offset += len(f.blocks) * _BLOCK_BYTES
    return b"".join(heads + bodies)


def make_frame(sim_index, blocks, origin, cell, time, wind,
               velocity, pressure) -> SimFrame:
    """A frame from physical values: sorts the blocks as the format asks,
    takes the maxima, and scales each channel into a half float."""
    blocks = np.asarray(blocks, dtype=np.int32).reshape(-1, 4)
    order = np.lexsort((blocks[:, 0], blocks[:, 1], blocks[:, 2], blocks[:, 3]))
    values, scales = {}, {}
    for name, v in (("velocity", velocity), ("pressure", pressure)):
        v = np.asarray(v, dtype=np.float32)[order]
        top = float(np.abs(v).max()) if v.size else 0.0
        scales[name] = top if top > 0.0 else 1.0
        values[name] = (v / np.float32(scales[name])).astype(np.float16)
    speed = np.linalg.norm(np.asarray(velocity, dtype=np.float32), axis=1)

    def largest(v):
        return float(np.max(v)) if np.size(v) else 0.0

    return SimFrame(
        sim_index=sim_index, blocks=blocks[order],
        origin=np.asarray(origin, dtype=np.float64), cell=float(cell),
        time=float(time), wind=np.asarray(wind, dtype=np.float32), **values,
        max_speed=largest(speed), max_abs_pressure=largest(np.abs(pressure)),
        **{"scale_" + k: s for k, s in scales.items()})


# ---------------------------------------------------------------------------
# Finding a block
# ---------------------------------------------------------------------------


def _pack(places: np.ndarray) -> np.ndarray:
    p = places.astype(np.int64) + _BIAS
    return (p[..., 0] << 40) | (p[..., 1] << 20) | p[..., 2]


# The 26 blocks around one, and where the padded array takes each one's cells.
_AROUND = [(x, y, z) for z in (-1, 0, 1) for y in (-1, 0, 1) for x in (-1, 0, 1)
           if (x, y, z) != (0, 0, 0)]
_PAD = SIDE + 2


def _shell(d):
    """Cells of a padded block lying in the neighbor at *d*, in local cell
    coordinates -1..8."""
    axes = [np.array([-1]) if s < 0 else np.array([SIDE]) if s > 0
            else np.arange(SIDE) for s in d]
    x, y, z = np.meshgrid(*axes, indexing="ij")
    return np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1)


_SHELLS = [_shell(d) for d in _AROUND]


class _Tree:
    """Which block holds a place, and which blocks touch which."""

    # Neither this nor a sampler keeps the frame, which keeps them: a circle is
    # freed only when Python looks for one, and hundreds of MB hang on it.

    def __init__(self, frame: SimFrame):
        self.blocks = blocks = frame.blocks
        self.levels: dict = {}      # level -> (sorted keys, block index)
        for level in np.unique(blocks[:, 3]) if len(blocks) else ():
            rows = np.flatnonzero(blocks[:, 3] == level)
            keys = _pack(blocks[rows, :3])
            order = np.argsort(keys)
            self.levels[int(level)] = (keys[order], rows[order])
        # Block index of each neighbor of the SAME level, -1 where there is none.
        self.around = np.full((len(blocks), len(_AROUND)), -1, dtype=np.int64)
        offsets = np.array(_AROUND, dtype=np.int64)
        for level, (_keys, rows) in self.levels.items():
            near = blocks[rows, None, :3].astype(np.int64) + offsets
            self.around[rows] = self.find(level, near)
        # Of every padded cell: 0 same level or finer, 1 coarser, 2 no block.
        n = len(blocks)
        self.kind = np.zeros((n, _PAD, _PAD, _PAD), dtype=np.uint8)
        # The cells whose value does not come from a block of the same level:
        # (block, local cell), for the channels to fill.
        odd_block, odd_cell = [], []
        for k, shell in enumerate(_SHELLS):
            rows = np.flatnonzero(self.around[:, k] < 0)
            if len(rows):
                odd_block.append(np.repeat(rows, len(shell)))
                odd_cell.append(np.tile(shell, (len(rows), 1)))
        self.odd_block = (np.concatenate(odd_block) if odd_block
                          else np.zeros(0, dtype=np.int64))
        self.odd_cell = (np.concatenate(odd_cell) if odd_cell
                         else np.zeros((0, 3), dtype=np.int64))
        self._classify_odd()

    def find(self, level: int, places) -> np.ndarray:
        """Index of the block of *level* at each of *places*, or -1."""
        places = np.asarray(places, dtype=np.int64)
        out = np.full(places.shape[:-1], -1, dtype=np.int64)
        entry = self.levels.get(level)
        if entry is None:
            return out
        keys, rows = entry
        key = _pack(places)
        at = np.minimum(np.searchsorted(keys, key), len(keys) - 1)
        hit = keys[at] == key
        out[hit] = rows[at[hit]]
        return out

    def _classify_odd(self):
        """Fill ``kind``, and for each odd cell its place at its own level."""
        blocks = self.blocks
        row, cell = self.odd_block, self.odd_cell
        level = blocks[row, 3]
        self.odd_level = level
        self.odd_place = blocks[row, :3].astype(np.int64) * SIDE + cell
        kind = np.full(len(row), 2, dtype=np.uint8)
        for lv in np.unique(level):
            m = np.flatnonzero(level == lv)
            place = self.odd_place[m]
            coarse = self.find(int(lv) + 1, (place >> 1) // SIDE) >= 0
            fine = np.ones(len(m), dtype=bool)
            for child in _CHILDREN:
                fine &= self.find(int(lv) - 1, (place * 2 + child) // SIDE) >= 0
            kind[m] = np.where(coarse, 1, np.where(fine, 0, 2))
        self.odd_kind = kind
        c = cell + 1
        self.kind[row, c[:, 2], c[:, 1], c[:, 0]] = kind
        # Per block, whether it touches a coarser one, or a place with none.
        n = len(blocks)
        self.by_coarse = np.zeros(n, dtype=bool)
        self.by_coarse[row[kind == 1]] = True
        self.by_none = np.zeros(n, dtype=bool)
        self.by_none[row[kind == 2]] = True


_CHILDREN = np.array([(x, y, z) for z in (0, 1) for y in (0, 1) for x in (0, 1)],
                     dtype=np.int64)
_CORNERS = _CHILDREN


def _nodes(kind_is: np.ndarray) -> np.ndarray:
    """Per corner of a cell, whether any of the cells meeting there is marked:
    ``(n, s, s, s)`` cells to ``(n, s-1, s-1, s-1)`` corners."""
    out = kind_is
    out = out[:, 1:] | out[:, :-1]
    out = out[:, :, 1:] | out[:, :, :-1]
    return out[:, :, :, 1:] | out[:, :, :, :-1]


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------


def _gather(array, block, base):
    """The eight entries around lower index *base* (x, y, z) of *block*:
    ``(8, M, C)`` for ``(n, z, y, x, C)``."""
    flat = array.reshape(-1, *array.shape[4:])
    _, sz, sy, sx = array.shape[:4]
    at = ((block * sz + base[:, 2]) * sy + base[:, 1]) * sx + base[:, 0]
    steps = _CORNERS[:, 0] + sx * (_CORNERS[:, 1] + sy * _CORNERS[:, 2])
    return flat[at + steps[:, None]]


def _weights(t):
    """Trilinear weights ``(8, M)`` of fractions *t* ``(M, 3)``."""
    w = np.ones((8, len(t)), dtype=np.float32)
    for axis in range(3):
        w *= np.where(_CORNERS[:, axis, None] == 1, t[:, axis], 1.0 - t[:, axis])
    return w


class _Sampler:
    """One channel, ready to be read at points.

    Every block keeps its cells with one layer of its neighbors' around them
    (``padded``), which makes a trilinear read continuous across blocks of one
    level: both sides read the same eight numbers. Two things differ at a
    change of level, and a read crossing it would jump:

    - A block beside a COARSER one reads, at their common face, what the
      coarser one reads there. ``w`` is 1 at the corners of cells that touch
      a coarser cell and 0 at the others, interpolated in between, so the
      read goes over to the coarse level within one cell of the face.
    - Beside a place with no block the read goes over to the air at rest in
      the same way, which is what is read beyond the face.
    """

    def __init__(self, frame: SimFrame, name: str):
        if name not in CHANNELS:
            raise KeyError(name)
        self.origin, self.cell = frame.origin, frame.cell
        self.tree = tree = frame.tree()
        self.width = CHANNELS[name]
        self.rest = (np.asarray(frame.wind, dtype=np.float32)
                     if name == "velocity" else np.zeros(self.width, dtype=np.float32))
        if name == "vorticity":
            own = _curl(frame)
        elif self.width == 3:
            own = np.moveaxis(frame.channel(name), 1, -1)
        else:
            own = frame.channel(name)[..., None]
        self.own = own
        n = len(own)
        pad = np.empty((n, _PAD, _PAD, _PAD, self.width), dtype=np.float32)
        pad[:, 1:-1, 1:-1, 1:-1] = own
        for k, d in enumerate(_AROUND):
            near = tree.around[:, k]
            rows = np.flatnonzero(near >= 0)
            if not len(rows):
                continue
            to = tuple(slice(0, 1) if s < 0 else slice(-1, None) if s > 0
                       else slice(1, -1) for s in reversed(d))
            src = tuple(slice(-1, None) if s < 0 else slice(0, 1) if s > 0
                        else slice(None) for s in reversed(d))
            if len(rows) == n:
                pad[(slice(None), *to)] = own[near][(slice(None), *src)]
            else:
                pad[(rows, *to)] = own[(near[rows], *src)]
        self.padded = pad
        self._build_coarse()
        self._fill_odd()

    # -- cells at any level --

    def _cells(self, level: int, places: np.ndarray, deeper: int = 2) -> np.ndarray:
        """The value of cells of *level* at integer *places*: a leaf's own, the
        mean of the eight inside where the air there is finer, the coarser
        cell's where it is coarser, and the air at rest where there is none."""
        out = np.broadcast_to(self.rest, (len(places), self.width)).copy()
        tree = self.tree
        left = np.arange(len(places))
        for step in (0, 1):
            p = places[left] >> step
            block = tree.find(level + step, p // SIDE)
            hit = block >= 0
            if hit.any():
                c = p[hit] % SIDE
                out[left[hit]] = self.own[block[hit], c[:, 2], c[:, 1], c[:, 0]]
                left = left[~hit]
            if not len(left):
                return out
        if deeper and any(lv < level for lv in tree.levels):
            p = places[left]
            some = np.zeros(len(p), dtype=bool)
            for d in range(1, deeper + 1):
                for child in _CHILDREN * ((1 << d) - 1):
                    some |= tree.find(level - d, ((p << d) + child) // SIDE) >= 0
            left, p = left[some], p[some]
            if len(left):
                inside = (p[:, None] * 2 + _CHILDREN).reshape(-1, 3)
                out[left] = self._cells(level - 1, inside, deeper - 1).reshape(
                    len(left), 8, self.width).mean(axis=1)
        return out

    def _build_coarse(self):
        """For each block beside a coarser one, the same region at the coarser
        level: 4 x 4 x 4 cells with one layer around them."""
        tree, blocks = self.tree, self.tree.blocks
        rows = np.flatnonzero(tree.by_coarse)
        self.coarse_of = np.full(len(blocks), -1, dtype=np.int64)
        self.coarse_of[rows] = np.arange(len(rows))
        half = SIDE // 2 + 2
        self.coarse = np.empty((len(rows), half, half, half, self.width), np.float32)
        none = np.zeros((len(rows), half, half, half), dtype=bool)
        if len(rows):
            z, y, x = np.meshgrid(*[np.arange(-1, half - 1)] * 3, indexing="ij")
            local = np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1)
            for lv in np.unique(blocks[rows, 3]):
                m = np.flatnonzero(blocks[rows, 3] == lv)
                place = (blocks[rows[m], None, :3].astype(np.int64)
                         * (SIDE // 2) + local).reshape(-1, 3)
                self.coarse[m] = self._cells(int(lv) + 1, place).reshape(
                    len(m), half, half, half, self.width)
                none[m] = self._is_none(int(lv) + 1, place).reshape(
                    len(m), half, half, half)
        self.coarse_none = _nodes(none)

    def _is_none(self, level, places) -> np.ndarray:
        """Whether part of a cell of *level* lies in no block."""
        tree = self.tree
        none = np.ones(len(places), dtype=bool)
        for step in (0, 1):
            none &= tree.find(level + step, (places >> step) // SIDE) < 0
        left = np.flatnonzero(none)
        if len(left) and any(lv < level for lv in tree.levels):
            covered = np.ones(len(left), dtype=bool)
            for child in _CHILDREN:
                inside = places[left] * 2 + child
                found = tree.find(level - 1, inside // SIDE) >= 0
                miss = np.flatnonzero(~found & covered)
                if len(miss):
                    ok = np.ones(len(miss), dtype=bool)
                    for c in _CHILDREN:
                        ok &= tree.find(level - 2, (inside[miss] * 2 + c) // SIDE) >= 0
                    covered[miss] = ok
            none[left[covered]] = False
        return none

    def _fill_odd(self):
        """The padding cells no block of the same level holds."""
        tree = self.tree
        values = np.empty((len(tree.odd_block), self.width), dtype=np.float32)
        coarse = tree.odd_kind == 1
        for lv in np.unique(tree.odd_level):
            m = np.flatnonzero((tree.odd_level == lv) & ~coarse)
            values[m] = self._cells(int(lv), tree.odd_place[m])
        m = np.flatnonzero(coarse)
        if len(m):
            # Read off the coarse cells, so a linear field stays linear.
            block = self.coarse_of[tree.odd_block[m]]
            at = (tree.odd_cell[m] + 0.5) * 0.5 + 0.5
            base = np.floor(at).astype(np.int64)
            values[m] = np.einsum("km,kmc->mc", _weights((at - base).astype(np.float32)),
                                  _gather(self.coarse, block, base))
        c = tree.odd_cell + 1
        self.padded[tree.odd_block, c[:, 2], c[:, 1], c[:, 0]] = values
        self.node_coarse = _nodes(tree.kind == 1)
        self.node_none = _nodes(tree.kind == 2)

    # -- points --

    def __call__(self, points) -> np.ndarray:
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        tree = self.tree
        out = np.broadcast_to(self.rest, (len(points), self.width)).copy()
        grid = (points - self.origin) / self.cell
        # A number that is not finite, or past the format's range, is outside.
        ok = np.isfinite(grid).all(axis=1) & (np.abs(grid) < 2.0 ** 40).all(axis=1)
        left = np.flatnonzero(ok)
        for level in sorted(tree.levels):
            if not len(left):
                break
            at = grid[left] / (1 << level)
            place = np.floor(at / SIDE).astype(np.int64)
            inside = (np.abs(place) < _BIAS - 2).all(axis=1)
            block = np.full(len(left), -1, dtype=np.int64)
            block[inside] = tree.find(level, place[inside])
            hit = block >= 0
            if hit.any():
                out[left[hit]] = self._inside(
                    block[hit], at[hit] - place[hit] * SIDE)
                left = left[~hit]
        return out[:, 0] if self.width == 1 else out

    def _inside(self, block, at):
        """Values at local cell coordinates *at* (0..8) of blocks *block*."""
        value = _trilinear(self.padded, block, at)
        near = np.flatnonzero(self.tree.by_coarse[block])
        if len(near):
            b, p = block[near], at[near]
            w = _node_weight(self.node_coarse, b, p)
            m = w > 0.0
            if m.any():
                b, p, w, near = b[m], p[m], w[m], near[m]
                k = self.coarse_of[b]
                coarse = _trilinear(self.coarse, k, p * 0.5)
                none = _node_weight(self.coarse_none, k, p * 0.5)
                coarse += none[:, None] * (self.rest - coarse)
                own = self._fade(value[near], b, p)
                value[near] = own + w[:, None] * (coarse - own)
                done = np.zeros(len(block), dtype=bool)
                done[near] = True
                rest = np.flatnonzero(~done & self.tree.by_none[block])
                if len(rest):
                    value[rest] = self._fade(value[rest], block[rest], at[rest])
                return value
        rest = np.flatnonzero(self.tree.by_none[block])
        if len(rest):
            value[rest] = self._fade(value[rest], block[rest], at[rest])
        return value

    def _fade(self, value, block, at):
        """*value* going over to the air at rest beside a place with no block."""
        w = _node_weight(self.node_none, block, at)
        return value + w[:, None] * (self.rest - value)


def _trilinear(padded, block, at):
    """Cell-centered values of *padded* (one layer around) at cell
    coordinates *at*."""
    p = at + 0.5
    base = np.clip(np.floor(p).astype(np.int64), 0, padded.shape[1] - 2)
    return np.einsum("km,kmc->mc", _weights((p - base).astype(np.float32)),
                     _gather(padded, block, base))


def _node_weight(nodes, block, at):
    """Corner marks interpolated at cell coordinates *at*."""
    base = np.clip(np.floor(at).astype(np.int64), 0, nodes.shape[1] - 2)
    marks = _gather(nodes, block, base)
    return np.einsum("km,km->m", _weights((at - base).astype(np.float32)),
                     marks.astype(np.float32))


def _curl(frame: SimFrame) -> np.ndarray:
    """Vorticity (1/s) at the cell centers, ``(n, 8, 8, 8, 3)``."""
    v = frame.sampler("velocity").padded
    h = (frame.cell * np.exp2(frame.blocks[:, 3])).astype(np.float32)
    s = 0.5 / h[:, None, None, None]
    inner = slice(1, -1)

    def d(component, axis):      # axis: 0 x, 1 y, 2 z
        hi = [slice(None), inner, inner, inner]
        lo = list(hi)
        hi[3 - axis], lo[3 - axis] = slice(2, None), slice(None, -2)
        return (v[(*hi, component)] - v[(*lo, component)]) * s

    return np.stack([d(2, 1) - d(1, 2), d(0, 2) - d(2, 0), d(1, 0) - d(0, 1)], axis=-1)


def coarsened(frame: SimFrame, max_blocks: int) -> SimFrame:
    """*frame* with at most *max_blocks* blocks where its depth allows it: the
    finest level is averaged into the next one until the rest is few enough.

    For what draws the flow at the size of the whole view, where the finest
    cells are smaller than a pixel and reading them all would hold the
    interface. The last answer is kept: a setting that changes builds the
    drawing again from the same frame.
    """
    if len(frame.blocks) <= max_blocks:
        return frame        # kept, it would hold itself
    if frame._coarse is not None and frame._coarse[0] == max_blocks:
        return frame._coarse[1]
    source = frame
    while len(frame.blocks) > max_blocks:
        fewer = _merge_finest(frame)
        if len(fewer.blocks) == len(frame.blocks):
            break       # no two of them share a parent any more
        frame = fewer
    if frame is not source:
        source._coarse = (max_blocks, frame)
    return frame


def _halved(v: np.ndarray) -> np.ndarray:
    """The mean of each eight neighbors of the last three axes: what
    ``mean(axis=(3, 5, 7))`` of the pairs gives, to the bit, in a fifth of its
    time. The Flow View asks at each new frame, inside a redraw."""
    total = None
    for z in (0, 1):
        for y in (0, 1):
            row = v[..., z::2, y::2, :]
            pair = row[..., 0::2] + row[..., 1::2]
            total = pair if total is None else np.add(total, pair, out=total)
    total /= 8
    return total


def _merge_finest(frame: SimFrame) -> SimFrame:
    """*frame* with its finest level averaged into the next one. Eight blocks
    that share a parent become one; where one of them is not in the file, its
    part is the air at rest."""
    blocks = frame.blocks
    finest = blocks[:, 3].min()
    fine = blocks[:, 3] == finest
    parent, at = np.unique(blocks[fine, :3] >> 1, axis=0, return_inverse=True)
    at = at.reshape(-1)
    half = blocks[fine, :3] & 1
    values = {}
    for k in ("velocity", "pressure"):
        v = frame.channel(k)
        wide = k == "velocity"
        small = _halved(v[fine].reshape(-1, 3 if wide else 1, SIDE, SIDE, SIDE))
        merged = np.zeros((len(parent), small.shape[1], SIDE, SIDE, SIDE), np.float32)
        if wide:
            merged += frame.wind[None, :, None, None, None]
        for c in _CHILDREN:     # each child fills one eighth of its parent
            m = (half == c).all(axis=1)
            x, y, z = (slice(4 * int(i), 4 * int(i) + 4) for i in c)
            merged[at[m], :, z, y, x] = small[m]
        values[k] = np.concatenate([merged if wide else merged[:, 0], v[~fine]])
    blocks = np.concatenate([
        np.c_[parent, np.full(len(parent), finest + 1)], blocks[~fine]]).astype(np.int32)
    return replace(
        frame, blocks=blocks, **values, scale_velocity=1.0, scale_pressure=1.0, _samplers={}, _tree=None, _near=None)


# ---------------------------------------------------------------------------
# Slices
# ---------------------------------------------------------------------------


def covered(frame: SimFrame, points) -> np.ndarray:
    """Whether a block holds each solver-space point."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return leaf_level(frame, points) >= 0


def leaf_level(frame: SimFrame, points) -> np.ndarray:
    """Level of the block holding each solver-space point, -1 for none."""
    grid = (np.asarray(points, dtype=np.float64).reshape(-1, 3) - frame.origin) / frame.cell
    out = np.full(len(grid), -1, dtype=np.int64)
    tree = frame.tree()
    for level in tree.levels:
        place = np.floor(grid / (SIDE << level)).astype(np.int64)
        out[tree.find(level, place) >= 0] = level
    return out


def slice_points(lower, upper, axis: int, position: float, longest: int):
    """A grid of points on the plane ``axis = position`` over the box, evenly
    spaced with *longest* points along its longer side: ``(rows, cols, 3)``.
    The two free axes run in increasing order, the later one by rows."""
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    free = [a for a in range(3) if a != axis]
    span = upper[free] - lower[free]
    count = np.maximum(2, np.round(longest * span / max(span.max(), 1e-30))).astype(int)
    u = np.linspace(lower[free[0]], upper[free[0]], count[0])
    v = np.linspace(lower[free[1]], upper[free[1]], count[1])
    points = np.empty((count[1], count[0], 3))
    points[..., axis] = position
    points[..., free[0]] = u
    points[..., free[1]] = v[:, None]
    return points


def near_plane(frame: SimFrame, axis: int, position: float) -> SimFrame:
    """The blocks a read on the solver-space plane ``axis = position`` needs:
    those it cuts, and those whose cells it interpolates between, which lie
    within four of their own cells of it."""
    if not len(frame.blocks):
        return frame
    if frame._near is not None and frame._near[:2] == (axis, position):
        return frame._near[2]
    size = frame.block_size()
    lower = frame.block_lower()[:, axis] - 0.5 * size
    upper = lower + 2.0 * size
    rows = np.flatnonzero((lower <= position) & (position <= upper))
    if len(rows) == len(frame.blocks):
        return frame
    frame._near = (axis, position, frame.take(rows))
    return frame._near[2]


def cut_blocks(frame: SimFrame, axis: int, position: float) -> np.ndarray:
    """Indices of the blocks the solver-space plane ``axis = position`` cuts."""
    lower = frame.block_lower()[:, axis]
    return np.flatnonzero((lower <= position) & (position < lower + frame.block_size()))


# ---------------------------------------------------------------------------
# Lines through the flow
# ---------------------------------------------------------------------------


def seed_points(frame: SimFrame, count: int, seed: int = 0) -> np.ndarray:
    """*count* places to start a line from, drawn where the air moves against
    the background wind, more often the faster it does. The same frame gives
    the same places."""
    if not len(frame.blocks) or count <= 0:
        return np.zeros((0, 3))
    v = frame.channel("velocity") - frame.wind[None, :, None, None, None]
    # Averaged over 2 x 2 x 2 cells: a place to start needs no finer choice.
    v = v.reshape(len(v), 3, 4, 2, 4, 2, 4, 2).mean(axis=(3, 5, 7))
    speed = np.linalg.norm(v, axis=1).reshape(-1)
    size = np.repeat(frame.block_size() / 4, 64)
    weight = np.where(speed > 0.03 * speed.max(), speed, 0.0) * size ** 2
    total = weight.sum()
    if not total > 0.0:
        return np.zeros((0, 3))
    rng = np.random.default_rng(seed)
    # One draw in each of `count` equal shares, so no region is left out.
    at = (np.arange(count) + rng.random(count)) / count * total
    pick = np.minimum(np.searchsorted(np.cumsum(weight), at), len(weight) - 1)
    block, local = np.divmod(pick, 64)
    cell = np.stack([local % 4, local // 4 % 4, local // 16], axis=1)
    points = frame.block_lower()[block] + (cell + rng.random((count, 3))) * size[pick, None]
    return points[rng.permutation(count)]


def _direction(frame, points, slowest):
    v = frame.sample(points, "velocity")
    speed = np.linalg.norm(v, axis=1)
    moving = speed > slowest
    return np.where(moving[:, None], v / np.maximum(speed, 1e-30)[:, None], 0.0), speed


def streamlines(frame: SimFrame, seeds, length: float, steps: int = 64,
                slowest: float | None = None):
    """Lines along the frozen flow of one frame, through *seeds*.

    Each runs *length* in all, half against the flow and half along it, by
    fourth-order Runge-Kutta steps of equal length, and stops where it leaves
    the blocks or the air is slower than *slowest* (a thousandth of the frame's
    fastest when not given).

    Returns ``(points (S, steps+1, 3), speed (S, steps+1), valid (S, steps+1))``
    in the direction of the flow; the valid points of a line are contiguous.
    """
    seeds = np.asarray(seeds, dtype=np.float64).reshape(-1, 3)
    if slowest is None:
        slowest = 1e-3 * frame.max_speed
    half = max(1, steps // 2)
    n = 2 * half + 1
    points = np.repeat(seeds[:, None], n, axis=1)
    speed = np.zeros((len(seeds), n), dtype=np.float32)
    valid = np.zeros((len(seeds), n), dtype=bool)
    step = length / (2 * half)
    first, fast = _direction(frame, seeds, slowest)
    speed[:, half] = fast
    valid[:, half] = (fast > slowest) & covered(frame, seeds)
    for sign in (-1, 1):
        live = np.flatnonzero(valid[:, half])
        p, k1 = seeds[live], first[live]
        h = sign * step
        for i in range(1, half + 1):
            if not len(live):
                break
            k2, _ = _direction(frame, p + 0.5 * h * k1, slowest)
            k3, _ = _direction(frame, p + 0.5 * h * k2, slowest)
            k4, _ = _direction(frame, p + h * k3, slowest)
            p = p + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
            k1, fast = _direction(frame, p, slowest)
            keep = (fast > slowest) & covered(frame, p)
            live, p, k1, fast = live[keep], p[keep], k1[keep], fast[keep]
            points[live, half + sign * i] = p
            speed[live, half + sign * i] = fast
            valid[live, half + sign * i] = True
    return points, speed, valid


def thin_lines(points, valid, spacing: float) -> np.ndarray:
    """Which lines to keep so that they lie about *spacing* apart: a line is
    dropped when more than half of it runs through cells of that size an
    earlier one already took."""
    keep = np.zeros(len(points), dtype=bool)
    if not len(points):
        return keep
    place = np.floor(points / spacing).astype(np.int64)
    place -= place.min(axis=(0, 1))
    span = place.max(axis=(0, 1)) + 1
    key = (place[..., 0] * span[1] + place[..., 1]) * span[2] + place[..., 2]
    taken: set = set()
    for i, (row, ok) in enumerate(zip(key, valid, strict=True)):
        cells = set(row[ok].tolist())
        if len(cells) and 2 * len(cells & taken) <= len(cells):
            keep[i] = True
            taken |= cells
    return keep


def pathlines(frames: list[SimFrame], seeds, substeps: int = 4) -> np.ndarray:
    """Where points let go at *seeds* in the first of *frames* are carried, at
    each frame's time: ``(len(frames), S, 3)``. Between two frames the flow is
    interpolated in time; fourth-order Runge-Kutta, *substeps* a frame."""
    p = np.asarray(seeds, dtype=np.float64).reshape(-1, 3)
    out = [p]
    for a, b in zip(frames[:-1], frames[1:], strict=True):
        span = b.time - a.time
        if not span > 0.0:
            raise FluidFrameError("the frames of a path must be in order of time")
        h = span / substeps

        def flow(q, s, a=a, b=b):
            return (1.0 - s) * a.sample(q, "velocity") + s * b.sample(q, "velocity")

        for i in range(substeps):
            s = i / substeps
            mid, end = s + 0.5 / substeps, s + 1.0 / substeps
            k1 = flow(p, s)
            k2 = flow(p + 0.5 * h * k1, mid)
            k3 = flow(p + 0.5 * h * k2, mid)
            k4 = flow(p + h * k3, end)
            p = p + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        out.append(p)
    return np.stack(out)
