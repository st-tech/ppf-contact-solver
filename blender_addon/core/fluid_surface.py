# File: fluid_surface.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""The surfaces that block the air of a Fluid Simulator, as the solver had them.

A frame of the air does not say which cells a sheet runs between, so whatever
follows the air needs the surface itself. The session holds it: the solver's
triangles, the simulator of each vertex, and the colliders at rest. A collider
that moves is among the solver's own vertices. This keeps what blocks some air,
in one file a run (:func:`collect`), and the place of its vertices in one small
file a frame (:meth:`Surfaces.frame_bytes`).

Solver axes and scene units, as the frames. No Blender in this module.
"""

from __future__ import annotations

import io
import tomllib
import zipfile
from dataclasses import dataclass, fields
from functools import cached_property

import numpy as np

# Of a vertex no simulator influences.
NO_SIM = 0xFFFFFFFF


class FluidSurfaceError(ValueError):
    """Surface files that do not fit each other or the frame."""


@dataclass
class Surfaces:
    """The blocking triangles of a run. Those of ``triangles`` index
    ``vertices``, which are solver vertices and move; the others never do."""

    vertices: np.ndarray            # (k,) int64, solver vertices
    triangles: np.ndarray           # (m, 3) int64, into vertices
    sim: np.ndarray                 # (m,) int64, simulator of each triangle
    still_points: np.ndarray        # (j, 3) float64
    still_triangles: np.ndarray     # (l, 3) int64, into still_points
    still_sim: np.ndarray           # (l,) int64

    @cached_property
    def encoded(self) -> bytes:
        """The file of the run, the same bytes for the same surfaces."""
        out = io.BytesIO()
        np.savez(out, **{f.name: getattr(self, f.name) for f in fields(self)})
        return out.getvalue()

    def frame_bytes(self, vert: np.ndarray, what: str) -> bytes:
        """What a frame file holds of all solver vertices *vert*."""
        if len(self.vertices) and self.vertices[-1] >= len(vert):
            raise FluidSurfaceError(
                f"{what} holds {len(vert)} vertices, and the surfaces use vertex {self.vertices[-1]}")
        return np.ascontiguousarray(vert[self.vertices], dtype="<f4").tobytes()

    def points(self, blob: bytes, what: str) -> np.ndarray:
        """The place of ``vertices`` in a frame file."""
        if len(blob) != 12 * len(self.vertices):
            raise FluidSurfaceError(
                f"{what} holds {len(blob)} bytes, expected {12 * len(self.vertices)}")
        points = np.frombuffer(blob, dtype="<f4").reshape(-1, 3).astype(np.float64)
        if not np.isfinite(points).all():
            raise FluidSurfaceError(f"{what} has a vertex that is not finite")
        return points

    def of_sim(self, sim: int):
        """``(moving triangles, still triangles)`` of one simulator."""
        return self.triangles[self.sim == sim], self.still_triangles[self.still_sim == sim]


def decode(blob: bytes, what: str) -> Surfaces:
    try:
        with np.load(io.BytesIO(blob), allow_pickle=False) as file:
            return Surfaces(**{f.name: file[f.name] for f in fields(Surfaces)})
    except (ValueError, KeyError, OSError, zipfile.BadZipFile) as e:
        raise FluidSurfaceError(f"{what} cannot be read: {e}") from e


def _array(blob: bytes, dtype: str, width: int, what: str) -> np.ndarray:
    size = np.dtype(dtype).itemsize * width
    if len(blob) % size:
        raise FluidSurfaceError(f"{what} holds {len(blob)} bytes, not a multiple of {size}")
    out = np.frombuffer(blob, dtype=dtype)
    return out.reshape(-1, width) if width > 1 else out


def _blocking(triangles, vertex_sim, what):
    """The triangles with a simulator, on the vertices they use:
    ``(vertices, triangles, sim)``."""
    if len(triangles) and triangles.max() >= len(vertex_sim):
        raise FluidSurfaceError(f"{what} uses vertex {triangles.max()} of {len(vertex_sim)}")
    of = vertex_sim[triangles].astype(np.int64)
    # All three corners are of one simulator: the frontend refuses a mesh that
    # takes part only in places.
    keep = of[:, 0] != NO_SIM
    vertices, index = np.unique(triangles[keep], return_inverse=True)
    return vertices.astype(np.int64), index.reshape(-1, 3).astype(np.int64), of[keep, 0]


def collect(scene: bytes, read) -> Surfaces:
    """The surfaces of the session whose ``fluid_sim.toml`` is *scene*.
    *read* gives the bytes of a file of the session's ``bin`` folder, named by
    its parts, or None for one the session does not have."""

    def need(*name):
        blob = read(*name)
        if blob is None:
            raise FluidSurfaceError(f"the session has no {name[-1]}")
        return blob

    names = tomllib.loads(scene.decode("utf-8"))
    vertex_sim, still_sim = (
        _array(need("fluid_sim", names[key]), "<u4", 1, key)
        for key in ("vertex_sim", "collision_vertex_sim"))
    # A scene with no triangle, or no collider at rest, has no such file.
    tri = read("tri.bin")
    vertices, triangles, sim = _blocking(
        _array(tri or b"", "<u8", 3, "tri.bin").astype(np.int64), vertex_sim, "tri.bin")
    points = np.zeros((0, 3))
    still_triangles = np.zeros((0, 3), dtype=np.int64)
    if len(still_sim):
        points = _array(need("static_vert.bin"), "<f8", 3, "static_vert.bin")
        group = _array(need("static_vert_dmap.bin"), "<u4", 1, "static_vert_dmap.bin")
        offset = _array(need("displacement.bin"), "<f8", 3, "displacement.bin")
        if not len(points) == len(group) == len(still_sim):
            raise FluidSurfaceError(
                f"the colliders at rest have {len(points)} places, {len(group)} groups "
                f"and {len(still_sim)} simulators")
        points = points + offset[group]
        still_triangles = _array(need("static_tri.bin"), "<u8", 3, "static_tri.bin").astype(np.int64)
    used, still_triangles, of = _blocking(still_triangles, still_sim, "static_tri.bin")
    return Surfaces(vertices=vertices, triangles=triangles, sim=sim,
                    still_points=points[used], still_triangles=still_triangles, still_sim=of)
