# File: fluid_view.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""What the Flow View draws for one frame of the Fluid Simulator, as arrays.

No ``bpy`` or ``gpu`` here. Points come out in Blender's axes, colors as they
appear on screen. ``ui/dynamics/overlay_geometry/flow_view.py`` puts the arrays
on the graphics card.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import fluid_cut
from .fluid_frame import (
    SIDE,
    SimFrame,
    coarsened,
    cut_blocks,
    leaf_level,
    near_plane,
    seed_points,
    slice_points,
    solver_to_blender_axes,
    streamlines,
    thin_lines,
)

# Color ramps, low to high, each getting lighter all the way so that the order
# reads without the legend and for a reader who does not tell the hues apart.
# Pressure has a middle: gray at the pressure of the still air, and as dark to
# either side.
RAMPS = {
    "speed": ((0.20, 0.27, 0.62), (0.13, 0.52, 0.78), (0.22, 0.75, 0.66),
              (0.78, 0.87, 0.35), (1.00, 0.96, 0.72)),
    "pressure": ((0.10, 0.40, 0.86), (0.42, 0.62, 0.86), (0.62, 0.62, 0.62),
                 (0.88, 0.52, 0.42), (0.82, 0.18, 0.16)),
    "vorticity": ((0.17, 0.12, 0.38), (0.50, 0.21, 0.56), (0.86, 0.35, 0.47),
                  (0.99, 0.68, 0.45), (1.00, 0.95, 0.78)),
}
UNITS = {"speed": "m/s", "pressure": "Pa", "vorticity": "1/s"}
# One color per size of cell, the finest first.
LEVEL_COLORS = ((1.00, 0.80, 0.32), (0.36, 0.80, 0.62), (0.36, 0.62, 0.95),
                (0.70, 0.52, 0.92), (0.90, 0.48, 0.62), (0.93, 0.62, 0.42),
                (0.55, 0.72, 0.30), (0.30, 0.70, 0.78), (0.78, 0.68, 0.52),
                (0.80, 0.80, 0.80), (0.55, 0.55, 0.55))

# The inside of a solid the slice cuts, and the outline of every object it cuts.
SOLID_COLOR = (0.16, 0.16, 0.18, 1.0)
OUTLINE_COLOR = (1.0, 1.0, 1.0, 1.0)

# Blocks the streamlines are traced through, triangles a slice is made of, and
# points a line is made of. They bound what one frame change costs.
_LINE_BLOCKS = 2000
_SLICE_TRIS = 1_000_000
_LINE_STEPS = 48
_LINES = 900
_ARROWS = 40


@dataclass
class View:
    """What to draw, as the settings say it."""

    kind: str = "STREAMLINES"       # STREAMLINES, ARROWS, SLICE, CELLS
    quantity: str = "speed"         # a key of RAMPS, for SLICE
    axis: int = 1                   # the slice's normal, a Blender axis
    position: float = 0.5           # 0..1 across the box of the air
    density: float = 1.0
    opacity: float = 1.0            # of the colors of SLICE
    top: float | None = None        # the value of the last color, or automatic


@dataclass
class Drawing:
    """Arrays for the graphics card, and what the legend says of them."""

    lines: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    line_colors: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))
    tris: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    tri_colors: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))
    # The corners of each triangle in ``tris``, or None when they lie in order.
    tri_index: np.ndarray | None = None
    # The plane's place along its axis, where the view has one.
    plane: float | None = None
    # (cell edge, color, cells) of each size in the whole grid, for CELLS.
    sizes: list = field(default_factory=list)


def color(quantity: str, values, top: float) -> np.ndarray:
    """RGB of *values*, ``top`` at the last color. Pressure runs from ``-top``."""
    ramp = np.array(RAMPS[quantity], dtype=np.float32)
    t = np.asarray(values, dtype=np.float32) / max(top, 1e-30)
    if quantity == "pressure":
        t = 0.5 + 0.5 * t
    t = np.clip(t, 0.0, 1.0) * (len(ramp) - 1)
    k = np.minimum(t.astype(int), len(ramp) - 2)
    f = (t - k)[..., None]
    return ramp[k] * (1.0 - f) + ramp[k + 1] * f


def scalar(frame: SimFrame, quantity: str, points) -> np.ndarray:
    """*quantity* at solver-space points, in its unit."""
    name = "velocity" if quantity == "speed" else quantity
    v = frame.sample(points, name)
    return np.linalg.norm(v, axis=1) if v.ndim == 2 else v


def nice(value: float) -> float:
    """*value* rounded up to 1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6 or 8 times a power of ten."""
    if not value > 0.0:
        return 1.0
    power = 10.0 ** np.floor(np.log10(value))
    for step in (1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0):
        if value <= step * power * (1 + 1e-6):
            return float(step * power)
    raise AssertionError(value)


def automatic_top(quantity: str, frames, tops) -> float:
    """The value the last color stands for when the artist sets none: the
    largest over every fetched frame (*tops*, from the files' headers), so the
    colors mean the same all along the timeline. The files say nothing of
    vorticity, whose largest is taken over *frames*, the ones drawn, less the
    few cells above all others."""
    if quantity != "vorticity":
        return nice(max((t.get(quantity, 0.0) for t in tops), default=0.0))
    top = 0.0
    for f in frames:
        if len(f.blocks):
            w = np.linalg.norm(coarsened(f, _LINE_BLOCKS).sampler("vorticity").own, axis=-1)
            top = max(top, float(np.quantile(w, 0.999)))
    return nice(top)


def solver_plane(lower, upper, axis: int, position: float):
    """The plane at *position* (0..1) along Blender's *axis* over the
    solver-space box: ``(solver axis, solver coordinate, Blender coordinate)``."""
    if axis == 1:       # Blender's Y runs against the solver's Z
        at = -upper[2] + position * (upper[2] - lower[2])
        return 2, -at, at
    k = 0 if axis == 0 else 1
    at = lower[k] + position * (upper[k] - lower[k])
    return k, at, at


def cut_objects(surfaces, box, view: View) -> fluid_cut.Cut:
    """Where the plane of *view* cuts the ``fluid_cut.Surface`` of the objects
    in the air of the solver-space *box*."""
    return fluid_cut.cut(surfaces, view.axis, solver_plane(*box, view.axis, view.position)[2])


def draw(frame: SimFrame, box, view: View, top: float, solids=()) -> Drawing:
    """The drawing of one simulator's *frame*. *box* is the solver-space
    ``(lower, upper)`` of its air over the whole run, which the slice's
    position is taken across so that it stays put; *top* is the value of the
    last color. No arrow is drawn inside *solids*, those of `cut_objects`."""
    if box is None or not len(frame.blocks):
        return Drawing()
    if view.kind == "STREAMLINES":
        return _streamlines(frame, box, view, top)
    axis, at, plane = solver_plane(*box, view.axis, view.position)
    drawing = {"ARROWS": _arrows, "SLICE": _slice, "CELLS": _cells}[view.kind](
        frame, box, view, top, axis, at, solids)
    drawing.plane = plane
    return drawing


def _streamlines(frame, box, view, top) -> Drawing:
    frame = coarsened(frame, _LINE_BLOCKS)
    extent = float((box[1] - box[0]).max())
    count = max(1, int(_LINES * view.density))
    seeds = seed_points(frame, count)
    if not len(seeds):
        return Drawing()
    points, speed, valid = streamlines(
        frame, seeds, 0.16 * extent, _LINE_STEPS, slowest=0.02 * top)
    keep = thin_lines(points, valid, extent * 0.016 / np.sqrt(max(view.density, 1e-3)))
    points, speed, valid = points[keep], speed[keep], valid[keep]
    if not len(points):
        return Drawing()
    rgb = color("speed", speed, top)
    # Each line fades in from its tail, so which way the air goes can be seen.
    first = np.argmax(valid, axis=1)
    last = valid.shape[1] - 1 - np.argmax(valid[:, ::-1], axis=1)
    along = (np.arange(valid.shape[1]) - first[:, None]) / np.maximum(last - first, 1)[:, None]
    alpha = 0.05 + 0.95 * np.clip(along, 0.0, 1.0) ** 1.3
    rgba = np.concatenate([rgb, alpha[..., None]], axis=-1)
    both = valid[:, :-1] & valid[:, 1:]
    where = solver_to_blender_axes(points)
    lines = np.stack([where[:, :-1][both], where[:, 1:][both]], axis=1).reshape(-1, 3)
    colors = np.stack([rgba[:, :-1][both], rgba[:, 1:][both]], axis=1).reshape(-1, 4)
    row = np.arange(len(points))
    long = last - first >= 4
    tip = where[row, last][long]
    back = where[row, np.maximum(last - 2, 0)][long]
    size = extent * 0.007
    tris, tri_colors = _cones(tip, tip - back, size, 0.36 * size,
                              rgb[row, last][long])
    return Drawing(lines=lines, line_colors=colors, tris=tris, tri_colors=tri_colors)


def _cones(tip, direction, length, radius, rgb):
    """Four-sided arrow heads ending *length* beyond *tip*."""
    norm = np.linalg.norm(direction, axis=1)
    ok = norm > 0.0
    tip, rgb = tip[ok], rgb[ok]
    d = direction[ok] / norm[ok, None]
    other = np.where(np.abs(d[:, 2:3]) < 0.9, (0.0, 0.0, 1.0), (1.0, 0.0, 0.0))
    u = np.cross(d, other)
    u /= np.linalg.norm(u, axis=1)[:, None]
    v = np.cross(d, u)
    length = np.broadcast_to(length, len(ok))[ok, None]
    radius = np.broadcast_to(radius, len(ok))[ok, None]
    ring = [tip + radius * w for w in (u, v, -u, -v)]
    top = tip + d * length
    corners = []
    for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
        corners += [ring[a], ring[b], top]
    corners += [ring[0], ring[1], ring[2], ring[0], ring[2], ring[3]]
    tris = np.stack(corners, axis=1).reshape(-1, 3)
    rgba = np.concatenate([rgb, np.ones((len(rgb), 1))], axis=1)
    return tris, np.repeat(rgba, len(corners), axis=0)


def _slice(frame, box, view, top, axis, at, _solids) -> Drawing:
    """Colors at the cells of the blocks the plane cuts, two points a cell each
    way, so that they show all the frame holds and no more."""
    near = near_plane(frame, axis, at)
    rows = cut_blocks(near, axis, at)
    lower, size = near.block_lower()[rows], near.block_size()[rows]
    steps = 2 * SIDE
    while steps > 1 and 2 * steps * steps * len(rows) > _SLICE_TRIS:
        steps //= 2
    points, index = _tiles(lower, size, steps, axis, at)
    rgb = color(view.quantity, scalar(near, view.quantity, points), top)
    # Where there is no block the air moves with the wind.
    corner, edge = _no_blocks(frame, box, axis, at)
    rest, more = _tiles(corner, edge, 1, axis, at)
    rest = np.clip(rest, *box)
    calm = float(np.linalg.norm(frame.wind)) if view.quantity == "speed" else 0.0
    rgb = np.concatenate([rgb, color(view.quantity, np.full(len(rest), calm), top)])
    index = np.concatenate([index, more + len(points)])
    points = np.concatenate([points, rest])
    rgba = np.concatenate([rgb, np.full((len(rgb), 1), view.opacity)], axis=1)
    return Drawing(tris=solver_to_blender_axes(points), tri_colors=rgba, tri_index=index)


def _tiles(lower, size, steps: int, axis: int, at: float):
    """Squares on the plane, one a row of *lower* and *size*, each a grid of
    *steps* by *steps*: ``(points, triangles)``."""
    free = [a for a in range(3) if a != axis]
    side = steps + 1
    k = np.arange(side * side).reshape(side, side)
    points = np.empty((len(size), side * side, 3))
    points[..., axis] = at
    for a, number in zip(free, (k % side, k // side), strict=True):
        points[..., a] = lower[:, a, None] + size[:, None] * (number.ravel() / steps)
    a, b, c, d = (q.ravel() for q in (k[:-1, :-1], k[:-1, 1:], k[1:, 1:], k[1:, :-1]))
    one = np.stack([a, b, c, a, c, d], axis=1).reshape(-1, 3)
    index = (one + side * side * np.arange(len(size))[:, None, None]).reshape(-1, 3)
    return points.reshape(-1, 3), index


def _no_blocks(frame, box, axis, at):
    """The parts of the plane in *box* that no block covers, as squares:
    ``(lower corners, edges)``."""
    level = int(frame.blocks[:, 3].max())
    rows = cut_blocks(frame, axis, at)
    held = frame.blocks[rows].astype(np.int64)
    free = [a for a in range(3) if a != axis]
    size = SIDE * frame.cell * 2.0 ** level
    first, last = (np.floor((np.asarray(b) - frame.origin) / size + shift).astype(np.int64)
                   for b, shift in zip(box, (1e-6, -1e-6), strict=True))
    u, v = np.meshgrid(*(np.arange(first[a], last[a] + 1) for a in free), indexing="ij")
    places = np.stack([u.ravel(), v.ravel()], axis=1)
    corners, edges = [np.zeros((0, 3))], [np.zeros(0)]
    while len(places):
        size = SIDE * frame.cell * 2.0 ** level
        # A place holds a block, or finer ones, or neither.
        finer = held[held[:, 3] <= level]
        above = finer[:, free] >> (level - finer[:, 3])[:, None]
        leaf = finer[:, 3] == level
        key = _key(places)
        taken = np.isin(key, _key(above[leaf]))
        split = np.isin(key, _key(above[~leaf])) & ~taken
        empty = places[~taken & ~split]
        corner = np.zeros((len(empty), 3))
        corner[:, free] = empty * size
        corners.append(corner + frame.origin)
        edges.append(np.full(len(empty), size))
        places = (places[split][:, None] * 2
                  + np.array([(0, 0), (1, 0), (0, 1), (1, 1)])).reshape(-1, 2)
        level -= 1
    return np.concatenate(corners), np.concatenate(edges)


def _key(places) -> np.ndarray:
    return (places[:, 0] << 32) + places[:, 1]


def _arrows(frame, box, view, top, axis, at, solids) -> Drawing:
    near = near_plane(frame, axis, at)
    count = max(4, int(round(_ARROWS * np.sqrt(view.density))))
    grid = slice_points(*box, axis, at, count)
    spacing = float(np.linalg.norm(grid[0, 1] - grid[0, 0]))
    points = grid.reshape(-1, 3)
    v = near.sample(points, "velocity")
    speed = np.linalg.norm(v, axis=1)
    shown = (leaf_level(near, points) >= 0) & (speed > 0.02 * top)
    for solid in solids:
        shown &= ~fluid_cut.holds(solid, solver_to_blender_axes(points), view.axis)
    if not shown.any():
        return Drawing()
    v, speed = v[shown], speed[shown]
    # The square root keeps the slow air visible beside the fast.
    length = spacing * 1.5 * np.sqrt(np.clip(speed / top, 0.06, 1.0))
    unit = solver_to_blender_axes(v / speed[:, None])
    start = solver_to_blender_axes(points[shown]) - 0.5 * unit * length[:, None]
    head = 0.42 * length
    neck = start + unit * (length - head)[:, None]
    rgb = color("speed", speed, top)
    tris, colors = _cones(neck, unit, head, 0.42 * head, rgb)
    rgba = np.concatenate([rgb, np.ones((len(rgb), 1))], axis=1)
    return Drawing(lines=np.stack([start, neck], axis=1).reshape(-1, 3),
                   line_colors=np.repeat(rgba, 2, axis=0), tris=tris, tri_colors=colors)


def _cells(frame, box, view, top, axis, at, _solids=()) -> Drawing:
    rows = cut_blocks(frame, axis, at)
    if not len(rows):
        return Drawing()
    lower, size = frame.block_lower()[rows], frame.block_size()[rows]
    free = [a for a in range(3) if a != axis]
    level = frame.blocks[rows, 3]
    lines, colors = [], []
    palette = np.array(LEVEL_COLORS)
    rgb = palette[np.minimum(level, len(palette) - 1)]
    for along, across in (free, free[::-1]):
        for k in range(SIDE + 1):
            a = lower.copy()
            a[:, axis] = at
            a[:, across] += size * k / SIDE
            b = a.copy()
            b[:, along] += size
            lines.append(np.stack([a, b], axis=1))
            alpha = 0.85 if k in (0, SIDE) else 0.2
            colors.append(np.c_[rgb, np.full(len(rgb), alpha)])
    lines = solver_to_blender_axes(np.concatenate(lines).reshape(-1, 3))
    colors = np.repeat(np.concatenate(colors), 2, axis=0)
    sizes = [(frame.cell * 2.0 ** int(lv), tuple(palette[min(int(lv), len(palette) - 1)]),
              int(n) * SIDE ** 3)
             for lv, n in zip(*np.unique(frame.blocks[:, 3], return_counts=True))]
    return Drawing(lines=lines, line_colors=colors, sizes=sizes)


def draw_grid(grid, box, axis: int, position: float) -> Drawing:
    """The cells of a ``fluid_grid.Grid`` on the plane at *position* across
    *box*, as CELLS draws those of a frame."""
    k, at, plane = solver_plane(*box, axis, position)
    drawing = _cells(grid, box, None, None, k, at)
    drawing.plane = plane
    return drawing
