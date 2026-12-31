# File: fluid_grid.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""The grid the Fluid Simulator starts with, worked out without the solver.

No ``bpy`` here. It follows the rules of the solver's ``driver/fluid_sim/air.rs``
(where the domain lies, which blocks the surfaces ask for, what gives way when the
cells run out) and ``tree.rs`` (blocks that touch differ by one size at most), in
the solver's axes and single precision. ``addon_host_tests/_fluid_grid_.py``
compares it with grids the solver built.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .fluid_frame import CELLS, SIDE

TOP_LIMIT = 10
# What the cut and a trace beside a sheet read past the sheet, in cells.
_BESIDE = 2.0
# Graphics memory of one cell with everything the solver keeps for it, and of its
# share of the blocks' tables: measured over runs of the solver.
BYTES_PER_CELL = 215
# The same of a triangle.
BYTES_PER_TRIANGLE = 960
# A collider at rest asks for cells of this level, or of a coarser one where its
# area would take more than the share of Max Cells.
_WALL_LEVEL = 2
_WALL_SHARE = 0.125
# The longest edge of a collider the solver cuts with, in finest cells.
_WALL_EDGE = 64.0
# Candidates tested at once, which bounds the memory a huge mesh takes.
_CHUNK = 1 << 18
# Triangles that look for blocks before the others, and the largest box, in
# blocks, that is held against what they found.
_SEEN_FIRST = 4096
_BOX = 64


@dataclass
class Grid:
    """The blocks of a starting grid."""

    origin: np.ndarray                  # lower corner of the domain
    cell: float                         # finest cell asked for
    top: int                            # the domain is one block of this level
    blocks: np.ndarray                  # (n, 4) int64: x, y, z, level
    rough: int = 0                      # levels the surfaces are coarser than asked
    fits: bool = True
    triangles: int = 0
    # Blocks of each level, from 0 to top.
    by_level: np.ndarray = field(default_factory=lambda: np.zeros(1, dtype=np.int64))

    @property
    def cells(self) -> int:
        return int(self.by_level.sum()) * CELLS

    @property
    def bytes(self) -> int:
        return self.bytes_with(self.cells)

    def bytes_with(self, cells: int) -> int:
        """The memory once the grid has grown to *cells*."""
        return cells * BYTES_PER_CELL + self.triangles * BYTES_PER_TRIANGLE

    # What `fluid_frame.cut_blocks` and the Cells drawing read.
    def block_size(self) -> np.ndarray:
        return SIDE * self.cell * np.exp2(self.blocks[:, 3].astype(np.float64))

    def block_lower(self) -> np.ndarray:
        return self.origin + self.blocks[:, :3] * self.block_size()[:, None]


def box_of(triangles):
    """The lower and upper corner of ``(n, 3, 3)`` triangles."""
    # One axis at a time: reducing two axes at once takes ten times as long.
    points = np.ascontiguousarray(triangles.reshape(-1, 3).T)
    return points.min(axis=1), points.max(axis=1)


def domain(lower, upper, cell: float, walls=()):
    """``(origin, top)`` of the cube the grid fills: sixteen times the scene a
    side, or what holds the *walls*, as far as the blocks' numbers reach."""
    lower, upper = np.float32(lower), np.float32(upper)
    block = np.float32(8.0) * np.float32(cell)
    wide = np.float32(16.0) * np.float32((upper - lower).max())
    if len(walls):
        away = np.abs(walls - np.float32(0.5) * (lower + upper)).max()
        wide = max(wide, np.float32(2.0) * away + np.float32(4.0) * block)
    wanted = max(float(wide / block), 8.0)
    top = min(math.ceil(math.log2(wanted)), TOP_LIMIT)
    half = np.float32(0.5) * block * np.float32(1 << top)
    return np.float32(0.5) * (lower + upper) - half, top


def _pack(at: np.ndarray) -> np.ndarray:
    return (at[..., 2] << 40) | (at[..., 1] << 20) | at[..., 0]


def _unpack(key: np.ndarray) -> np.ndarray:
    mask = (1 << 20) - 1
    return np.stack([key & mask, key >> 20 & mask, key >> 40], axis=-1)


def _asked(corners: np.ndarray, side: int, block: float, margin: float) -> np.ndarray:
    """The blocks near triangles: *corners* ``(n, 3, 3)`` float32 in finest cells
    from the domain's corner, *side* blocks of *block* cells across it."""
    low, span = (np.empty((len(corners), 3), dtype=np.int64) for _ in range(2))
    inside = np.ones(len(corners), dtype=bool)
    # One axis at a time, which halves the time a large mesh takes.
    for axis in range(3):
        a, b, c = corners[:, 0, axis], corners[:, 1, axis], corners[:, 2, axis]
        first = np.floor((np.minimum(np.minimum(a, b), c) - margin) / block)
        last = np.floor((np.maximum(np.maximum(a, b), c) + margin) / block)
        inside &= (last >= 0) & (first < side)
        low[:, axis] = np.maximum(first, 0)
        span[:, axis] = np.minimum(last, side - 1)
    span += 1 - low
    if not inside.all():
        corners, low, span = corners[inside], low[inside], span[inside]
    if len(corners) <= 2 * _SEEN_FIRST:
        return _near(corners, low, span, block, margin)
    # Triangles far smaller than a block find the same few blocks over and over:
    # some of them go first, and of the others only those are looked at whose box
    # still holds a block that is not found.
    found = _near(*(v[::len(corners) // _SEEN_FIRST] for v in (corners, low, span)), block, margin)
    left = ~_all_found(found, low, span)
    return np.union1d(found, _near(corners[left], low[left], span[left], block, margin))


def _all_found(found, low, span) -> np.ndarray:
    """Whether every block of each box is one of *found*, sorted."""
    # Boxes by their two corners, 20 bits a number. Neighbors in a mesh mostly
    # share one, so of each run of equal boxes only the first is sorted.
    ends = _pack(low), _pack(low + span)
    starts = _differs(*ends)
    at_start = np.flatnonzero(starts)
    order = at_start[np.lexsort((ends[1][at_start], ends[0][at_start]))]
    new = _differs(ends[0][order], ends[1][order])
    first = order[new]
    small = span[first].prod(axis=1) <= _BOX
    full = np.zeros(len(first), dtype=bool)
    owner, at = _boxes(low[first[small]], span[first[small]])
    held = np.ones(int(small.sum()), dtype=bool)
    held[owner[~np.isin(_pack(at), found)]] = False
    full[small] = held
    out = np.empty(len(low), dtype=bool)
    out[order] = full[np.cumsum(new) - 1]
    return out[at_start][np.cumsum(starts) - 1]


def _differs(a, b) -> np.ndarray:
    """Where the pair (*a*, *b*) is another one than just before."""
    return np.r_[True, (a[1:] != a[:-1]) | (b[1:] != b[:-1])]


def _boxes(low, span):
    """``(owner, at)`` of every block of the boxes at *low* of *span* blocks."""
    n = span.prod(axis=1)
    owner = np.repeat(np.arange(len(n)), n)
    step = np.arange(len(owner)) - np.repeat(np.cumsum(n) - n, n)
    s = span[owner]
    return owner, low[owner] + np.stack(
        [step % s[:, 0], step // s[:, 0] % s[:, 1], step // (s[:, 0] * s[:, 1])], axis=1)


def _near(corners, low, span, block, margin) -> np.ndarray:
    """The blocks of each triangle's box that are near its plane, once each."""
    count = span.prod(axis=1)
    found = [np.zeros(0, dtype=np.int64)]
    ends = np.cumsum(count)
    first = 0
    while first < len(count):
        base = ends[first - 1] if first else 0
        last = max(int(np.searchsorted(ends, base + _CHUNK, side="right")), first + 1)
        if count[first] > _CHUNK:
            found.append(_asked_by_one(corners[first], low[first], span[first], block, margin))
            last = first + 1
        else:
            owner, at = _boxes(low[first:last], span[first:last])
            near = _meets(corners[first:last], owner, at, block, margin)
            found.append(np.unique(_pack(at[near])))
        first = last
    return np.unique(np.concatenate(found))


def _asked_by_one(corners, low, span, block, margin) -> np.ndarray:
    """The blocks near one large triangle, a layer of its box at a time."""
    found = []
    y, x = np.meshgrid(np.arange(span[1]), np.arange(span[0]), indexing="ij")
    for z in range(span[2]):
        at = low + np.stack([x.ravel(), y.ravel(), np.full(x.size, z)], axis=1)
        near = _meets(corners[None], np.zeros(len(at), dtype=np.int64), at, block, margin)
        found.append(_pack(at[near]))
    return np.concatenate(found)


def _meets(corners, owner, at, block, margin) -> np.ndarray:
    """Whether the block *at* is near its triangle's plane. Leaves out most of a
    large slanted triangle's box."""
    a = corners[:, 0]
    normal = np.cross(corners[:, 1] - a, corners[:, 2] - a)
    reach = np.float32(1.0001) * np.float32(0.5 * block + margin) * np.abs(normal).sum(axis=1)
    offset = np.einsum("ij,ij->i", normal, a)
    middle = np.float32(block) * (at.astype(np.float32) + np.float32(0.5))
    apart = offset[owner] - np.einsum("ij,ij->i", normal[owner], middle)
    return np.abs(apart) <= reach[owner]


def _above(keys: np.ndarray, side: int) -> np.ndarray:
    """The parents of the blocks *keys* and of all blocks that touch them, among
    *side* blocks across: what has to be split for those to exist."""
    at = _unpack(keys)
    parent = at >> 1
    # A block touches one more parent an axis, on the side it lies on.
    other = np.where(at & 1, np.minimum(at + 1, side - 1), np.maximum(at - 1, 0)) >> 1
    both = np.stack([parent, other], axis=1)
    out = [np.stack([both[:, x, 0], both[:, y, 1], both[:, z, 2]], axis=1)
           for x in (0, 1) for y in (0, 1) for z in (0, 1)]
    return np.unique(_pack(np.concatenate(out)))


def _splits(requests: dict, top: int) -> list:
    """The blocks to split at each level, index 0 empty, for the coarsest tree
    with a block at every place asked for."""
    empty = np.zeros(0, dtype=np.int64)
    split = [empty]
    for level in range(1, top + 1):
        parts = [empty]
        if level - 1 in requests:
            parts.append(_pack(_unpack(requests[level - 1]) >> 1))
        if len(split[level - 1]):
            parts.append(_above(split[level - 1], 1 << (top - level + 1)))
        split.append(np.unique(np.concatenate(parts)))
    return split


def _counts(split: list, top: int) -> np.ndarray:
    held = np.array([len(s) for s in split] + [0], dtype=np.int64)
    counts = 8 * held[1:] - held[:-1]
    counts[top] = 1 - held[top]
    return counts


def _tree_blocks(split: list, top: int) -> np.ndarray:
    corner = np.array([(k & 1, k >> 1 & 1, k >> 2) for k in range(8)])
    out = []
    for level in range(top + 1):
        if level == top:
            here = np.zeros(1, dtype=np.int64)
        else:
            here = _pack((2 * _unpack(split[level + 1])[:, None] + corner).reshape(-1, 3))
        here = here[~np.isin(here, split[level])]
        out.append(np.c_[_unpack(here), np.full(len(here), level)])
    return np.concatenate(out)


def _split(corners: np.ndarray, side: float) -> np.ndarray:
    """Triangles with their long edges halved, in finest cells from the corner of
    a domain *side* cells across. Outside of it an edge may be as long as its
    distance from it."""
    done = [corners[:0]]
    while len(corners):
        ends = np.roll(corners, -1, axis=1)
        length = np.linalg.norm(ends - corners, axis=2)
        middle = 0.5 * (corners + ends)
        away = np.linalg.norm(np.maximum(np.maximum(-middle, middle - side), 0.0), axis=2)
        over = np.where(length > np.maximum(_WALL_EDGE, away), length, 0.0)
        long = over.max(axis=1) > 0.0
        done.append(corners[~long])
        corners, over = corners[long], over[long]
        at = np.arange(len(corners))
        k = over.argmax(axis=1)
        a, b, c = corners[at, k], corners[at, (k + 1) % 3], corners[at, (k + 2) % 3]
        half = 0.5 * (a + b)
        corners = np.concatenate([np.stack([a, half, c], 1), np.stack([half, b, c], 1)])
    return np.concatenate(done)


def _wall_blocks(corners: np.ndarray, top: int, limit: int):
    """The level the colliders at rest ask for and their blocks of it."""
    side = SIDE * float(1 << top)
    middle = corners.mean(axis=1)
    inside = np.all((middle >= 0.0) & (middle <= side), axis=1)
    t = corners[inside]
    area = 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum()
    level = _WALL_LEVEL
    while level < top and 2.0 * area / (SIDE << level) ** 2 > _WALL_SHARE * limit:
        level += 1
    level = min(level, top)
    size = float(1 << level)
    return level, _asked(corners, 1 << (top - level), SIDE * size, size)


def build(surfaces, cell: float, max_cells: int, surface_cells: int = 4,
          levels: int = TOP_LIMIT + 1, bounds=None, roughen: bool = True,
          walls=None) -> Grid | None:
    """The grid for *surfaces*, triangles as ``(n, 3, 3)`` corners, and for
    *walls*, those of the static objects at rest, which take larger cells.
    *bounds* is the box of everything else in the simulator over the run, that
    of the surfaces when None. None with nothing to build a grid around.
    *roughen* off keeps the cells asked for where they do not fit."""
    surfaces = np.asarray(surfaces, dtype=np.float32).reshape(-1, 3, 3)
    walls = np.asarray(surfaces[:0] if walls is None else walls, dtype=np.float32).reshape(-1, 3, 3)
    if bounds is None:
        within = surfaces if len(surfaces) else walls
        if not len(within):
            return None
        bounds = box_of(within)
    origin, top = domain(*bounds, cell, walls)
    corners = (surfaces - origin) / np.float32(cell)
    limit = max(int(max_cells) // CELLS, 1)
    walls = _split((walls - origin) / np.float32(cell), SIDE * float(1 << top))
    wall_level, wall_keys = _wall_blocks(walls, top, limit)
    coarsest = min(max(int(levels), 1) - 1, top)
    while coarsest < top and 1 << (3 * (top - coarsest)) > limit // 2:
        coarsest += 1
    # The surfaces take finest cells, or all of them the next size when these do
    # not fit, as in the solver.
    for rough in range(max(top, 1)):
        size = float(1 << rough)
        requests = {rough: _asked(corners, 1 << (top - rough), SIDE * size,
                                  max(float(surface_cells), _BESIDE) * size)}
        even = max(coarsest, rough)
        if even < top:
            # Every block of the coarsest size allowed.
            n = np.arange(1 << (top - even))
            z, y, x = np.meshgrid(n, n, n, indexing="ij")
            every = np.unique(_pack(np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1)))
            requests[even] = np.union1d(requests.get(even, every[:0]), every)
        if len(wall_keys):
            level = max(wall_level, rough)
            keys = _pack(_unpack(wall_keys) >> (level - wall_level))
            requests[level] = np.union1d(requests.get(level, keys[:0]), keys)
        split = _splits(requests, top)
        counts = _counts(split, top)
        if counts.sum() <= limit or not roughen:
            break
    return Grid(origin=origin.astype(np.float64), cell=float(cell), top=top,
                blocks=_tree_blocks(split, top), rough=rough, fits=bool(counts.sum() <= limit),
                by_level=counts, triangles=len(surfaces) + len(walls))


# ---------------------------------------------------------------------------
# The cell size taken from the triangles
# ---------------------------------------------------------------------------

# The share of the surface that may lie in smaller triangles than the one the
# cells are taken from. A sliver has next to no area, so it never counts.
_SMALLEST_SHARE = 0.01
# Triangles the first search for a size that fits looks at.
_SEARCHED = 40_000


def triangle_size(surfaces) -> float:
    """The edge of an even triangle as large as the smallest ones of
    *surfaces* that matter: those the smallest hundredth of its area lies in.
    0 for no area."""
    t = np.asarray(surfaces, dtype=np.float64).reshape(-1, 3, 3)
    area = 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    area = np.sort(area[area > 0.0])
    if not len(area):
        return 0.0
    held = np.cumsum(area)
    at = np.searchsorted(held, _SMALLEST_SHARE * held[-1])
    return float(np.sqrt(4.0 / np.sqrt(3.0) * area[at]))


@dataclass
class Choice:
    """A cell size taken from the triangles, and which rule decided it."""

    cell: float
    rule: str           # TRIANGLE, SMALLEST_CELL or MAX_CELLS
    grid: Grid


def _round_up(value: float) -> float:
    """*value* to three digits, never below it."""
    unit = 10.0 ** (math.floor(math.log10(value)) - 2)
    return float(f"{math.ceil(value / unit - 1e-9) * unit:.3g}")


def choose_cell(influenced, emitters, cells_per_edge: float, smallest_cell: float,
                object_share: float, max_cells: int, surface_cells: int = 4,
                levels: int = TOP_LIMIT + 1, walls=None) -> Choice | None:
    """The cell size from the triangles of the *influenced* objects, made
    larger until both limits hold, that of the *walls* at rest included: it is never below *smallest_cell*, and the
    starting grid never takes more than *object_share* of *max_cells*. The rest
    is for the flow, whose wake makes the grid two to three times as large.
    None without a triangle to take it from."""
    size = triangle_size(influenced)
    if not size > 0.0:
        return None
    everything = np.concatenate([np.asarray(influenced, dtype=np.float32).reshape(-1, 3, 3),
                                 np.asarray(emitters, dtype=np.float32).reshape(-1, 3, 3)])
    bounds = box_of(everything)
    extent = float((bounds[1] - bounds[0]).max())
    cell, rule = size / cells_per_edge, "TRIANGLE"
    if cell < smallest_cell:
        cell, rule = smallest_cell, "SMALLEST_CELL"
    cell = _round_up(cell)
    limit = object_share * max_cells
    # Where the triangles are far smaller than a block, some of them find nearly
    # all the blocks, so the search is done on those and ended on all.
    sparse = everything[::len(everything) // _SEARCHED + 1]
    for part in (sparse, everything):
        while True:
            grid = build(part, cell, max_cells, surface_cells, levels, bounds, roughen=False,
                         walls=walls)
            if grid.cells <= limit or cell >= extent:
                break
            # Cells along a surface go with the square of their size. Blocks
            # between two sizes do not shrink with it, so this comes up to the
            # limit from above and does not pass it by much.
            cell, rule = _round_up(cell * max(1.02, math.sqrt(grid.cells / limit))), "MAX_CELLS"
    return Choice(cell, rule, grid)
