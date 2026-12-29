# File: synthetic_fluid.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""Fluid Simulator frames made without the solver, for the tests of the reader
and the Flow View: a vortex ring rising along the solver's Y axis,
on fine blocks around the ring and coarse ones farther out."""

from __future__ import annotations

import numpy as np

SEGMENTS = 96


def _ring_table(radius, core, strength, r, y):
    """Velocity (radial, axial) of a smoothed circular vortex filament on the
    grid *r* x *y*, by the Biot-Savart sum over its segments."""
    a = (np.arange(SEGMENTS) + 0.5) * 2.0 * np.pi / SEGMENTS
    dl = 2.0 * np.pi * radius / SEGMENTS
    R, Y = np.meshgrid(r, y, indexing="ij")
    ur, uy = np.zeros_like(R), np.zeros_like(R)
    for c, s in zip(np.cos(a), np.sin(a), strict=True):
        dx, dz = R - radius * c, -radius * s
        d = (dx * dx + dz * dz + Y * Y + core * core) ** -1.5
        ur += Y * c * d
        uy += (radius - R * c) * d
    k = strength * dl / (4.0 * np.pi)
    return ur * k, uy * k


def _lookup(table, r, y, step, y0):
    i, j = r / step, (y - y0) / step
    i0 = np.clip(i.astype(int), 0, table.shape[0] - 2)
    j0 = np.clip(j.astype(int), 0, table.shape[1] - 2)
    f, g = i - i0, j - j0
    return ((1 - f) * (1 - g) * table[i0, j0] + f * (1 - g) * table[i0 + 1, j0]
            + (1 - f) * g * table[i0, j0 + 1] + f * g * table[i0 + 1, j0 + 1])


def vortex_ring(ff, time=0.0, *, cell=0.02, half_blocks=4, radius=0.35, core=0.07,
                strength=1.2, rise=0.8, wind=(0.0, 0.0, 0.0), sim_index=0,
                center=(0.0, 0.0, 0.0), refine=0.22):
    """One frame of the ring at *time*. *ff* is the ``fluid_frame`` module.

    The box is ``2 * half_blocks`` coarse blocks wide and deep and half as
    many again tall; a coarse block within *refine* of the ring is split.
    """
    center = np.asarray(center, dtype=float)
    height = 3 * half_blocks
    edge = 2 * ff.SIDE * cell
    origin = center - np.array([half_blocks, half_blocks, half_blocks]) * edge
    ring_y = rise * time
    ring_r = radius * (1.0 + 0.25 * time)
    b = np.stack(np.meshgrid(np.arange(2 * half_blocks), np.arange(height),
                             np.arange(2 * half_blocks), indexing="ij"), -1).reshape(-1, 3)
    mid = origin + (b + 0.5) * edge - center
    gap = np.hypot(np.hypot(mid[:, 0], mid[:, 2]) - ring_r, mid[:, 1] - ring_y)
    fine = gap < refine + 0.5 * edge
    children = np.array([(x, y, z) for z in (0, 1) for y in (0, 1) for x in (0, 1)])
    blocks = np.concatenate([
        np.c_[b[~fine], np.ones((~fine).sum(), int)],
        np.c_[(b[fine][:, None] * 2 + children).reshape(-1, 3),
              np.zeros(8 * fine.sum(), int)],
    ]).astype(np.int32)

    h = cell * np.exp2(blocks[:, 3])
    c = np.arange(ff.SIDE) + 0.5
    z, y, x = np.meshgrid(c, c, c, indexing="ij")
    local = np.stack([x, y, z])                                   # 3, z, y, x
    p = (origin - center)[None, :, None, None, None] + (
        blocks[:, :3, None, None, None] * ff.SIDE + local[None]) * h[:, None, None, None, None]
    px, py, pz = p[:, 0], p[:, 1] - ring_y, p[:, 2]
    r = np.hypot(px, pz)
    step = 0.5 * cell
    y0 = float(py.min()) - step
    ur, uy = _ring_table(ring_r, core, strength,
                         np.arange(0.0, r.max() + 2 * step, step),
                         np.arange(y0, py.max() + 2 * step, step))
    vr, vy = _lookup(ur, r, py, step, y0), _lookup(uy, r, py, step, y0)
    out = np.maximum(r, 1e-9)
    velocity = np.stack([vr * px / out, vy, vr * pz / out], axis=1)
    velocity += np.asarray(wind, dtype=float)[None, :, None, None, None]

    speed2 = (velocity ** 2).sum(axis=1)
    pressure = -0.5 * 1.2 * speed2 + 0.4 * np.exp(-((r / 0.2) ** 2 + (py - 0.15) ** 2 / 0.02))
    return ff.make_frame(sim_index, blocks, origin, cell, time, wind,
                         velocity, pressure)


def session_toml(names=("Air",), cell=0.02, density=1.2) -> bytes:
    """The scene file of a run with these simulators, as the frontend writes it."""
    text = "version = 2\nvertex_sim = \"vertex_sim.bin\"\n"
    text += "collision_vertex_sim = \"collision_vertex_sim.bin\"\n"
    for name in names:
        text += (f"\n[[sim]]\nname = \"{name}\"\ncell_size = {cell}\nmax_cells = 4000000\n"
                 f"air_density = {density}\nwind = [0.0, 0.0, 0.0]\nvorticity = 0.0\n"
                 "detail = 1.0\nsurface_cells = 4\nlevels = 11\nrebuild_every = 4\n"
                 "max_iterations = 200\nresidual = 0.0001\nresidual_speed = 0.0\nsweeps = 2\n"
                 "stop_unsolved = false\ntwo_way = true\n")
    return text.encode()
