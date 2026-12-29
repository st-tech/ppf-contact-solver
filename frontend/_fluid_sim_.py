# File: _fluid_sim_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0

"""The Fluid Simulator: its scene API, session writer and frame reader.

A fluid sim is a volume of moving air on an adaptive octree. It is coupled
both ways with the objects it influences: the air pushes them and they move
the air. A scene may hold several sims, which do not see
each other. This is not the one-way Fluid Flow force field
(:class:`FluidVolume`), which replays a volume computed elsewhere.

Lengths are scene units, the axes are the solver's (Y up), and the units SI.
"""

import json
import os
import struct
import tomllib

from typing import Any, NamedTuple, Optional

import numpy as np

from . import _disk_

SIM_DIR = os.path.join("bin", "fluid_sim")
MANIFEST = "fluid_sim.toml"
MANIFEST_VERSION = 2
#: The sim index of a vertex that takes part in no sim.
NO_SIM = 0xFFFFFFFF
#: Cells along the edge of a block, and in a block.
BLOCK = 8
BLOCK_CELLS = BLOCK**3
#: `max_cells` is held between one block and what a 32-bit index can count.
MAX_CELLS_LIMIT = 2_000_000_000
#: Cell sizes the solver's grid can hold.
MAX_LEVELS = 11
#: The diameter of a strand of a rod by default, a hair's, in meters.
STRAND_DIAMETER = 8.0e-5
#: What hair and most fibers weigh, in kg/m^3, as ``hair.rs`` in the solver has it.
FIBER_DENSITY = 1300.0

_F32_MAX = float(np.finfo(np.float32).max)
_F32_TINY = float(np.finfo(np.float32).tiny)


# --- checks -----------------------------------------------------------------


def _finite_in_range(what: str, value, low=None, high=None, above=None) -> float:
    """``value`` as a finite float in range, or a ValueError naming ``what``."""
    if isinstance(value, (bool, np.bool_, str)):
        raise ValueError(f"{what} must be a number, got {value!r}")
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{what} must be a number, got {value!r}") from None
    if not np.isfinite(out):
        raise ValueError(f"{what} is {out}, which is not finite")
    if abs(out) > _F32_MAX:
        raise ValueError(f"{what} is {out}, past what single precision holds")
    if above is not None and not out > above:
        raise ValueError(f"{what} is {out}; it must be greater than {above:g}")
    if low is not None and out < low:
        raise ValueError(f"{what} is {out}; it must be at least {low:g}")
    if high is not None and out > high:
        raise ValueError(f"{what} is {out}; it must be at most {high:g}")
    return out


def _positive(what: str, value) -> float:
    out = _finite_in_range(what, value, above=0.0)
    if out < _F32_TINY:
        raise ValueError(f"{what} is {out}, too small for single precision")
    return out


def _vector(what: str, value) -> tuple:
    try:
        parts = list(value)
    except TypeError:
        raise ValueError(f"{what} must be three numbers, got {value!r}") from None
    if len(parts) != 3:
        raise ValueError(f"{what} must be three numbers, got {len(parts)}")
    return tuple(_finite_in_range(f"{what}[{i}]", v) for i, v in enumerate(parts))


def _integer(what: str, value, low: int, high: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{what} must be a whole number, got {value!r}")
    if not low <= int(value) <= high:
        raise ValueError(f"{what} is {int(value)}; it must be from {low} to {high}")
    return int(value)


def _switch(what: str, value) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{what} must be True or False, got {value!r}")
    return bool(value)


def _name(what: str, value) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{what} must be a non-empty name, got {value!r}")
    return value


def _f32_array(what: str, value, tail: tuple) -> np.ndarray:
    """``value`` as float32 of shape ``(n, *tail)``, every entry finite."""
    try:
        given = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError(f"{what} is not an array of numbers") from None
    if given.ndim != 1 + len(tail) or given.shape[1:] != tail or len(given) == 0:
        shape = ", ".join(["N", *map(str, tail)])
        raise ValueError(f"{what} has shape {given.shape}; expected ({shape}) with N > 0")
    if not np.all(np.isfinite(given)) or np.abs(given).max() > _F32_MAX:
        raise ValueError(f"{what} holds a value that is not finite in single precision")
    return np.ascontiguousarray(given, dtype="<f4")


def _closed_faces(what: str, face, n_vert: int) -> np.ndarray:
    """``face`` as uint32 ``(n, 3)``, checked to be a closed, oriented surface.

    Closed means every edge is walked as often one way as the other. That is
    what makes "inside" well defined by the winding number.
    """
    given = np.asarray(face)
    if given.ndim != 2 or given.shape[1] != 3 or len(given) == 0:
        raise ValueError(f"{what}: the faces have shape {given.shape}; expected (N, 3) with N > 0")
    if not np.issubdtype(given.dtype, np.integer):
        raise ValueError(f"{what}: the faces must be vertex indices, got {given.dtype} values")
    tri = given.astype(np.int64)
    if tri.min() < 0 or tri.max() >= n_vert:
        raise ValueError(f"{what}: a face names a vertex outside its {n_vert} vertices")
    if np.any((tri[:, 0] == tri[:, 1]) | (tri[:, 1] == tri[:, 2]) | (tri[:, 2] == tri[:, 0])):
        raise ValueError(f"{what}: a face names one vertex twice")
    edges = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    forward = edges[:, 0] < edges[:, 1]
    key = edges.min(axis=1) * n_vert + edges.max(axis=1)
    unique, index = np.unique(key, return_inverse=True)
    index = index.reshape(-1)
    uses = np.bincount(index, minlength=len(unique))
    balance = np.bincount(index, weights=np.where(forward, 1.0, -1.0), minlength=len(unique))
    open_edges = int(np.count_nonzero(uses % 2))
    if open_edges:
        raise ValueError(
            f"{what} is not closed: {open_edges} of its edges border an open side. "
            "An emitter blows the air inside its surface, so the surface must be closed"
        )
    flipped = int(np.count_nonzero(balance))
    if flipped:
        raise ValueError(
            f"{what} has faces turned against each other at {flipped} edges, so it has "
            "no inside; recalculate its normals"
        )
    return np.ascontiguousarray(tri, dtype="<u4")


def strands_of(density: float, diameter: float) -> float:
    """How many strands of ``diameter`` a rod of ``density`` kg/m stands for: its
    mass over a fiber's, and at least one."""
    return max(1.0, density / (FIBER_DENSITY * 0.25 * np.pi * diameter**2))


# --- the scene API ----------------------------------------------------------


# [feature] frontend:FluidSim
class FluidSim:
    """One sim of the Fluid Simulator, as ``scene.fluid_sim.add`` returns it.

    Example:
        Air blown upward from a ball-shaped source pushes a sheet::

            sim = scene.fluid_sim.add("air", cell_size=0.02)
            sim.influence("sheet")
            V, F = app.mesh.icosphere(r=0.1, subdiv_count=3)
            sim.emitter(V, F, velocity=(0, 3, 0), end=2.0)
    """

    def __init__(self, manager: "FluidSimManager", settings: dict):
        self._manager = manager
        self._settings = settings
        self._objects: list = []
        self._emitters: list = []
        self._strand_diameter: dict = {}

    # [feature] frontend:FluidSim.name
    @property
    def name(self) -> str:
        """The name the sim was added under."""
        return self._settings["name"]

    # [feature] frontend:FluidSim.settings
    @property
    def settings(self) -> dict:
        """The checked settings, keyed as the arguments of
        :meth:`FluidSimManager.add`."""
        return dict(self._settings)

    # [feature] frontend:FluidSim.objects
    @property
    def objects(self) -> list:
        """The names of the objects this sim influences."""
        return list(self._objects)

    # [feature] frontend:FluidSim.emitters
    @property
    def emitters(self) -> list:
        """The emitter records, one dict each."""
        return list(self._emitters)

    # [feature] frontend:FluidSim.influence
    def influence(self, *names: str, strand_diameter: Optional[float] = None) -> "FluidSim":
        """Couple scene objects with this sim, both ways.

        Shells, solids, rigid bodies and static objects take part with their
        surface. A rod takes part by the drag on its strands: hair, thread or
        rope. A sand cloud has no surface, and :meth:`Scene.build` refuses it,
        as it refuses a name no object has. An object may take part in one sim
        only.

        Args:
            names (str): Names of scene objects, as :meth:`Scene.add` gave them.
            strand_diameter (Optional[float], optional): For rods only: how
                thick one strand is, in meters whatever the World Scaling.
                A rod heavier than one strand
                stands for as many as weigh the same and catches the wind of
                all of them, so a rope or a wire needs its own diameter here.
                Defaults to 0.00008, a hair's.

        Returns:
            FluidSim: This sim, for chaining.

        Example:
            Let the air move a sheet and flow around a ball::

                sim.influence("sheet", "ball")

            Hair, and a rope 10 mm thick::

                sim.influence("hair")
                sim.influence("rope", strand_diameter=0.01)
        """
        if strand_diameter is not None:
            strand_diameter = _positive(
                f"fluid sim '{self.name}': strand_diameter", strand_diameter)
        for name in names:
            if not isinstance(name, str):
                raise TypeError(f"an object is named by a str, got {name!r}")
            for other in self._manager._sims:
                if other is not self and name in other._objects:
                    raise ValueError(
                        f"object '{name}' is already influenced by fluid sim "
                        f"'{other.name}'; an object takes part in one sim only, so "
                        f"it cannot join '{self.name}' too"
                    )
            if name not in self._objects:
                self._objects.append(name)
            if strand_diameter is not None:
                self._strand_diameter[name] = strand_diameter
        return self

    # [feature] frontend:FluidSim.emitter
    def emitter(self, V, F, velocity=(0.0, 0.0, 0.0), start: float = 0.0, end: float = -1.0,
                transforms=None, t0: float = 0.0, dt: float = 1.0 / 60.0,
                name: Optional[str] = None, follow: bool = False) -> "FluidSim":
        """Add an air emitter: the inside of a closed mesh.

        The mesh is not an obstacle. While it is active, the air inside it
        moves at the given velocity, plus the mesh's own where it moves. At
        rest and with no velocity it does nothing.

        Args:
            V: ``(N, 3)`` vertices, in the emitter's own coordinates.
            F: ``(M, 3)`` triangles of a closed surface.
            velocity (optional): Velocity of the blown air in m/s, in world
                axes. Defaults to ``(0, 0, 0)``.
            start (float, optional): When it starts, in seconds. Defaults to 0.
            end (float, optional): When it stops, in seconds; negative to never
                stop. Defaults to -1.
            transforms (optional): ``(K, 3, 4)`` object-to-world matrices, one
                per time sample. None leaves the mesh where its vertices are.
            t0 (float, optional): Time of the first sample. Defaults to 0.
            dt (float, optional): Seconds between samples. Defaults to 1/60.
            name (Optional[str], optional): A name for messages. Defaults to
                ``emitter-<index>``.
            follow (bool, optional): ``velocity`` is in the emitter's own axes
                and turns with ``transforms``. Defaults to False.

        Returns:
            FluidSim: This sim, for chaining.

        Example:
            A source that moves along X for one second::

                M = np.tile(np.eye(3, 4), (61, 1, 1))
                M[:, 0, 3] = np.linspace(0.0, 0.5, 61)
                sim.emitter(V, F, transforms=M, dt=1 / 60, end=1.0)
        """
        if name is None:
            name = f"emitter-{len(self._emitters)}"
        what = f"fluid sim '{self.name}': emitter '{_name('an emitter name', name)}'"
        if any(e["name"] == name for e in self._emitters):
            raise ValueError(f"{what} is there twice; give each emitter its own name")
        vert = _f32_array(f"{what}: the vertices", V, (3,))
        face = _closed_faces(what, F, len(vert))
        if transforms is None:
            transforms = np.eye(3, 4)[None]
        matrix = _f32_array(f"{what}: transforms", transforms, (3, 4))
        begin = _finite_in_range(f"{what}: start", start, low=0.0)
        stop = _finite_in_range(f"{what}: end", end)
        if 0.0 <= stop <= begin:
            raise ValueError(
                f"{what}: end is {stop}, not after its start {begin}; use a negative "
                "end for an emitter that never stops"
            )
        self._emitters.append({
            "name": name,
            "vert": vert,
            "face": face,
            "transform": matrix,
            "t0": _finite_in_range(f"{what}: t0", t0),
            "dt": _positive(f"{what}: dt", dt),
            "velocity": _vector(f"{what}: velocity", velocity),
            "follow": bool(follow),
            "start": begin,
            "end": stop,
        })
        return self


# [feature] frontend:FluidSimManager
class FluidSimManager:
    """The fluid sims of a scene, reached as ``scene.fluid_sim``.

    Example:
        Two sims in one scene, each with its own object::

            scene.fluid_sim.add("left", wind=(1, 0, 0)).influence("flag-a")
            scene.fluid_sim.add("right", wind=(-1, 0, 0)).influence("flag-b")
    """

    def __init__(self):
        self._sims: list = []

    # [feature] frontend:FluidSimManager.add
    def add(self, name: str = "Fluid", *, cell_size: float = 0.02,
            max_cells: int = 4_000_000, air_density: float = 1.2,
            wind=(0.0, 0.0, 0.0), vorticity: float = 0.0, detail: float = 1.0,
            surface_cells: int = 4, levels: int = MAX_LEVELS,
            rebuild_every: int = 4, max_iterations: int = 200,
            residual: float = 1e-4, residual_speed: float = 0.0, sweeps: int = 2,
            stop_unsolved: bool = False,
            two_way: bool = True) -> FluidSim:
        """Add a fluid sim to the scene.

        Args:
            name (str, optional): A name no other sim has. Defaults to "Fluid".
            cell_size (float, optional): Edge of the finest cells, in meters.
                The solver chooses where coarser cells do. Defaults to 0.02.
            max_cells (int, optional): The solver coarsens quiet regions to
                stay under this many cells. Defaults to 4000000.
            air_density (float, optional): kg/m^3. Defaults to 1.2.
            wind (optional): Velocity of the air far away and at the start, in
                m/s. Defaults to ``(0, 0, 0)``.
            vorticity (float, optional): Vorticity confinement, from 0 to 1.
                Defaults to 0.
            detail (float, optional): How readily the moving air gets smaller
                cells, from 0.1 to 10. 4 is about one size smaller. Defaults
                to 1.
            surface_cells (int, optional): Cells of the finest size kept on
                each side of a surface, from 3 to 64. Defaults to 4.
            levels (int, optional): Cell sizes the grid may use, each twice
                the one before, from 1 to 11. Defaults to 11.
            rebuild_every (int, optional): Steps between two rebuilds of the
                grid, from 1 to 100. A surface that comes near the edge of its
                fine cells has it rebuilt earlier. Defaults to 4.
            max_iterations (int, optional): Most iterations of a step's
                pressure solve, from 1 to 10000. Defaults to 200.
            residual (float, optional): The solve ends when its residual is
                this part of the right side, from 1e-6 to 0.1. Defaults to
                1e-4.
            residual_speed (float, optional): Or when no more than this flow,
                in m/s through a finest cell's face, is still into a cell in
                the mean. 0 for never. Defaults to 0.
            sweeps (int, optional): Smoothing sweeps on each level of the
                solve's cycle, from 1 to 16. Defaults to 2.
            stop_unsolved (bool, optional): End the run when a solve reaches
                its iterations before its residual. Defaults to False, which
                goes on and counts it in :attr:`FluidFrame.work`.
            two_way (bool, optional): False keeps the air from pushing the
                objects. They move the air either way. Defaults to True.

        Returns:
            FluidSim: The sim, to give objects and emitters.

        Example:
            Air at rest, resolved to a centimeter::

                sim = scene.fluid_sim.add("air", cell_size=0.01)
        """
        name = _name("a fluid sim's name", name)
        if any(sim.name == name for sim in self._sims):
            raise ValueError(f"there is already a fluid sim named '{name}'")
        what = f"fluid sim '{name}'"
        sim = FluidSim(self, {
            "name": name,
            "cell_size": _positive(f"{what}: cell_size", cell_size),
            "max_cells": _integer(f"{what}: max_cells", max_cells, BLOCK_CELLS, MAX_CELLS_LIMIT),
            "air_density": _positive(f"{what}: air_density", air_density),
            "wind": _vector(f"{what}: wind", wind),
            "vorticity": _finite_in_range(f"{what}: vorticity", vorticity, low=0.0, high=1.0),
            "detail": _finite_in_range(f"{what}: detail", detail, low=0.1, high=10.0),
            "surface_cells": _integer(f"{what}: surface_cells", surface_cells, 3, 64),
            "levels": _integer(f"{what}: levels", levels, 1, MAX_LEVELS),
            "rebuild_every": _integer(f"{what}: rebuild_every", rebuild_every, 1, 100),
            "max_iterations": _integer(f"{what}: max_iterations", max_iterations, 1, 10_000),
            "residual": _finite_in_range(f"{what}: residual", residual, low=1e-6, high=0.1),
            "residual_speed": _finite_in_range(f"{what}: residual_speed", residual_speed, low=0.0),
            "sweeps": _integer(f"{what}: sweeps", sweeps, 1, 16),
            "stop_unsolved": _switch(f"{what}: stop_unsolved", stop_unsolved),
            "two_way": _switch(f"{what}: two_way", two_way),
        })
        self._sims.append(sim)
        return sim

    # [feature] frontend:FluidSimManager.sims
    @property
    def sims(self) -> list:
        """The sims, in the order they were added."""
        return list(self._sims)

    # [feature] frontend:FluidSimManager.empty
    @property
    def empty(self) -> bool:
        """``True`` when no sim was added."""
        return not self._sims

    # [feature] frontend:FluidSimManager.clear
    def clear(self) -> "FluidSimManager":
        """Remove every sim."""
        self._sims = []
        return self


# --- resolution against the built scene -------------------------------------


def resolve_sims(manager: FluidSimManager, vertices: dict, collision_vertices: dict,
                 n_vert: int, n_collision_vert: int, has_surface: dict, rods: dict,
                 piece=None, label=lambda name: name) -> Optional[dict]:
    """Give every vertex of the built scene its sim index.

    Args:
        manager: The scene's sims.
        vertices: Object name to its solver vertex indices, one entry per
            object that is solved.
        collision_vertices: The same for the static objects, whose indices
            count the vertices of the collision mesh.
        n_vert: How many solver vertices there are.
        n_collision_vert: How many collision-mesh vertices there are.
        has_surface: Object name to whether it has triangles.
        rods: Object name to its density in kg/m, for the rods.
        piece: Object name to the welded mesh it is part of, for the objects
            that share vertices with others.
        label: The name a message gives an object.

    Returns:
        None when the scene has no sim, else a dict with ``sims``, the
        per-vertex ``vertex_sim``, ``collision_vertex_sim`` and
        ``strand_diameter``, and the influenced ``rods`` as ``(sim, label,
        density, strand diameter)``.

    Raises:
        ValueError: A sim names an object the scene does not have, one the
            air cannot push, part of a welded mesh only, or a strand diameter
            for an object that is no rod.
    """
    if manager.empty:
        return None
    vertex_sim = np.full(n_vert, NO_SIM, dtype=np.uint32)
    collision_vertex_sim = np.full(n_collision_vert, NO_SIM, dtype=np.uint32)
    strand_diameter = np.zeros(n_vert, dtype=np.float32)
    found_rods = []
    sim_of: dict = {}
    for index, sim in enumerate(manager.sims):
        for name in sim.objects:
            if name not in has_surface:
                raise ValueError(
                    f"fluid sim '{sim.name}' influences object '{name}', which is not "
                    f"in the scene; its objects are {sorted(map(label, has_surface))}"
                )
            if name in rods:
                thick = sim._strand_diameter.get(name, STRAND_DIAMETER)
                at = np.asarray(vertices[name], dtype=np.int64)
                strand_diameter[at] = np.maximum(strand_diameter[at], np.float32(thick))
                found_rods.append((sim.name, label(name), float(rods[name]), thick))
            elif name in sim._strand_diameter:
                raise ValueError(
                    f"fluid sim '{sim.name}' is given a strand diameter for object "
                    f"'{label(name)}', which is not a rod"
                )
            elif not has_surface[name]:
                raise ValueError(
                    f"fluid sim '{sim.name}' influences object '{label(name)}', which "
                    "has no surface; sand cannot take part in a fluid sim"
                )
            sim_of[name] = index
    for name, index in sim_of.items():
        if name in vertices:
            vertex_sim[np.asarray(vertices[name], dtype=np.int64)] = index
        else:
            collision_vertex_sim[np.asarray(collision_vertices[name], dtype=np.int64)] = index
    # Welded objects are one mesh. If only some took part, the triangles along
    # the seam would have vertices of both kinds and the air would pass there.
    first: dict = {}
    for name, root in (piece or {}).items():
        other = first.setdefault(root, name)
        if sim_of.get(name) != sim_of.get(other):
            raise ValueError(
                f"objects '{label(other)}' and '{label(name)}' are welded into one mesh "
                "but are not influenced by the same fluid sim; pick one sim for both, "
                "or none"
            )
    return {
        "sims": [{**sim.settings, "emitters": sim.emitters} for sim in manager.sims],
        "vertex_sim": vertex_sim,
        "collision_vertex_sim": collision_vertex_sim,
        "strand_diameter": strand_diameter,
        "rods": found_rods,
    }


def strand_notes(resolved: Optional[dict]) -> list:
    """What each influenced rod stands for, a line each, for the log."""
    out = []
    for sim, name, density, thick in (resolved or {}).get("rods", ()):
        many = strands_of(density, thick)
        out.append(
            f"fluid sim '{sim}': rod '{name}' of {density:g} kg/m stands for "
            f"{many:,.0f} strand{'s' if round(many) != 1 else ''} of {1000.0 * thick:g} mm"
        )
    return out


# --- the session writer -----------------------------------------------------


def _toml_string(value: str) -> str:
    # JSON's escapes are TOML's, except that TOML also escapes DEL and has no
    # surrogate pairs, which ensure_ascii=False avoids.
    return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007F")


def _toml_vector(value) -> str:
    return "[" + ", ".join(repr(float(v)) for v in value) + "]"


def write_session(session_path: str, resolved: Optional[dict]) -> None:
    """Write :func:`resolve_sims`'s result under ``<session>/bin/fluid_sim``.

    A scene with no sim writes nothing, and the solver then runs none.
    """
    if resolved is None:
        return
    directory = os.path.join(session_path, SIM_DIR)
    _disk_.makedirs(directory, exist_ok=True)

    def put(array, dtype, filename):
        _disk_.tofile(np.ascontiguousarray(array, dtype=dtype), os.path.join(directory, filename))
        return f'"{filename}"'

    lines = [
        f"version = {MANIFEST_VERSION}",
        f"vertex_sim = {put(resolved['vertex_sim'], '<u4', 'vertex_sim.bin')}",
        "collision_vertex_sim = "
        + put(resolved["collision_vertex_sim"], "<u4", "collision_vertex_sim.bin"),
        f"strand_diameter = {put(resolved['strand_diameter'], '<f4', 'strand_diameter.bin')}",
        "",
    ]
    for s, sim in enumerate(resolved["sims"]):
        lines += [
            "[[sim]]",
            f"name = {_toml_string(sim['name'])}",
            f"cell_size = {sim['cell_size']!r}",
            f"max_cells = {sim['max_cells']}",
            f"air_density = {sim['air_density']!r}",
            f"wind = {_toml_vector(sim['wind'])}",
            f"vorticity = {sim['vorticity']!r}",
            f"detail = {sim['detail']!r}",
            f"surface_cells = {sim['surface_cells']}",
            f"levels = {sim['levels']}",
            f"rebuild_every = {sim['rebuild_every']}",
            f"max_iterations = {sim['max_iterations']}",
            f"residual = {sim['residual']!r}",
            f"residual_speed = {sim['residual_speed']!r}",
            f"sweeps = {sim['sweeps']}",
            f"stop_unsolved = {str(sim['stop_unsolved']).lower()}",
            f"two_way = {str(sim['two_way']).lower()}",
            "",
        ]
        for e, emitter in enumerate(sim["emitters"]):
            stem = f"sim-{s}-emitter-{e}"
            lines += [
                "[[sim.emitter]]",
                f"name = {_toml_string(emitter['name'])}",
                f"vert = {put(emitter['vert'], '<f4', f'{stem}-vert.bin')}",
                f"face = {put(emitter['face'], '<u4', f'{stem}-face.bin')}",
                f"transform = {put(emitter['transform'], '<f4', f'{stem}-transform.bin')}",
                f"samples = {len(emitter['transform'])}",
                f"t0 = {emitter['t0']!r}",
                f"dt = {emitter['dt']!r}",
                f"velocity = {_toml_vector(emitter['velocity'])}",
                # Left out when off, which is what the solver reads it as.
                *(["follow = true"] if emitter["follow"] else []),
                f"start = {emitter['start']!r}",
                f"end = {emitter['end']!r}",
                "",
            ]
    with _disk_.open(os.path.join(directory, MANIFEST), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# --- the frame reader -------------------------------------------------------

FRAME_MAGIC = b"PPFFLUID"
FRAME_VERSION = 2
_FILE_HEADER = struct.Struct("<8sII")
# sim index, blocks, payload offset, origin, cell, time, wind, the two
# largest values, the two scales, the work.
_SIM_HEADER = struct.Struct("<IIQ3ddd3f2f2f2I2f2If")
_WORK = ("last_iterations", "most_iterations", "last_residual", "most_residual", "cut_short",
         "blocks", "seconds")
_BLOCK_BYTES = 16 + 2 * 4 * BLOCK_CELLS
#: The channels :meth:`FluidFrame.sample` takes.
CHANNELS = ("velocity", "pressure")


class _Level(NamedTuple):
    """The blocks of one level, findable by their coordinates."""

    axes: list
    keys: np.ndarray
    index: np.ndarray

    def find(self, block: np.ndarray) -> np.ndarray:
        """Per row of ``block`` its position in the frame, or -1."""
        found = np.ones(len(block), dtype=bool)
        key = np.zeros(len(block), dtype=np.int64)
        for axis, values in enumerate(self.axes):
            rank = np.minimum(np.searchsorted(values, block[:, axis]), len(values) - 1)
            found &= values[rank] == block[:, axis]
            key = key * len(values) + rank
        at = np.minimum(np.searchsorted(self.keys, key), len(self.keys) - 1)
        return np.where(found & (self.keys[at] == key), self.index[at], -1)


# [feature] frontend:FluidFrame
class FluidFrame:
    """One sim's air at one output frame, read back from the solver.

    The air is stored in blocks of 8 x 8 x 8 cells. A block at level ``l`` has
    cells of edge ``cell * 2**l``, and its lower corner is at
    ``origin + blocks[i, :3] * 8 * cell * 2**l``. Outside every block the air
    moves at ``wind`` and holds no pressure.

    Attributes:
        origin: ``(3,)`` float64.
        cell: Edge of the finest cells.
        time: Simulated time in seconds.
        wind: ``(3,)`` float32.
        blocks: ``(n, 4)`` int32, ``x, y, z, level`` per block.
        velocity: ``(n, 3, 8, 8, 8)`` float32 in m/s at cell centers, the last
            three indexed ``z, y, x``.
        pressure: ``(n, 8, 8, 8)`` float32, as ``velocity``, in pascals above
            the air around.
        work: What the steps since the frame before took: ``last_iterations``
            and ``last_residual`` of the last step's pressure solve,
            ``most_iterations`` and ``most_residual`` of any, ``cut_short``,
            the solves that ran out of iterations, ``blocks``, those of the
            whole grid, still air included, and ``seconds`` a step.

    Example:
        Draw the pressure along a vertical line::

            air = session.get.fluid_frame(60)["air"]
            y = np.linspace(0.0, 2.0, 200)
            line = np.stack([0 * y, y, 0 * y], axis=1)
            plt.plot(y, air.sample(line, "pressure"))
    """

    def __init__(self, origin, cell: float, time: float, wind, blocks,
                 velocity, pressure, work=None):
        self.origin = np.asarray(origin, dtype=np.float64)
        self.cell = float(cell)
        self.time = float(time)
        self.wind = np.asarray(wind, dtype=np.float32)
        self.blocks = blocks
        self.velocity = velocity
        self.pressure = pressure
        self.work = work or {}
        self._levels: Optional[dict] = None

    def _level_table(self) -> dict:
        if self._levels is None:
            table = {}
            for level in np.unique(self.blocks[:, 3]).tolist():
                index = np.nonzero(self.blocks[:, 3] == level)[0]
                at = self.blocks[index, :3].astype(np.int64)
                axes = [np.unique(at[:, a]) for a in range(3)]
                key = np.zeros(len(at), dtype=np.int64)
                for a, values in enumerate(axes):
                    key = key * len(values) + np.searchsorted(values, at[:, a])
                order = np.argsort(key)
                table[int(level)] = _Level(axes, key[order], index[order])
            self._levels = table
        return self._levels

    def _at_cells(self, data, outside, level: int, cells) -> np.ndarray:
        """The field at the centers of the level's ``cells``, whatever the
        level of the block they lie in."""
        out = np.repeat(outside[None], len(cells), axis=0)
        left = np.arange(len(cells))
        table = self._level_table()
        for have in sorted(table, key=lambda k: (k != level, k)):
            if not len(left):
                break
            at = cells[left]
            if have >= level:
                own = at >> (have - level)
                found = table[have].find(own >> 3)
                hit = found >= 0
                if have == level:
                    c = own[hit] & 7
                    out[left[hit]] = data[found[hit], :, c[:, 2], c[:, 1], c[:, 0]]
                else:
                    center = (at[hit] + 0.5) / 2.0 ** (have - level)
                    out[left[hit]] = self._interpolate(data, outside, have, center)
            elif have == level - 1:
                child = at << 1
                found = table[have].find(child >> 3)
                hit = found >= 0
                total = np.zeros((int(hit.sum()), data.shape[1]))
                for corner in range(8):
                    c = (child[hit] + [corner & 1, corner >> 1 & 1, corner >> 2]) & 7
                    total += data[found[hit], :, c[:, 2], c[:, 1], c[:, 0]]
                out[left[hit]] = total / 8.0
            else:
                continue
            left = left[~hit]
        return out

    def _interpolate(self, data, outside, level: int, position) -> np.ndarray:
        """Trilinear between cell centers; ``position`` in cells of ``level``."""
        low = np.floor(position - 0.5)
        f = position - 0.5 - low
        low = low.astype(np.int64)
        out = np.zeros((len(position), data.shape[1]))
        for corner in range(8):
            bit = np.array([corner & 1, corner >> 1 & 1, corner >> 2])
            weight = np.prod(np.where(bit, f, 1.0 - f), axis=1)
            out += weight[:, None] * self._at_cells(data, outside, level, low + bit)
        return out

    # [feature] frontend:FluidFrame.sample
    def sample(self, points, channel: str = "velocity") -> np.ndarray:
        """Read a channel at any points.

        Trilinear between cell centers, at the resolution of the block a point
        lies in. A point outside every block gets the background: ``wind`` for
        the velocity and 0 for the pressure.

        Args:
            points: ``(N, 3)`` positions, in scene units and the solver's axes.
            channel (str, optional): ``"velocity"`` or ``"pressure"``. Defaults
                to ``"velocity"``.

        Returns:
            np.ndarray: float32, ``(N, 3)`` for the velocity, else ``(N,)``.

        Example:
            The air's velocity at two places::

                air.sample([[0, 1, 0], [0, 2, 0]], "velocity")
        """
        if channel not in CHANNELS:
            raise ValueError(f"channel {channel!r} is not one of {', '.join(CHANNELS)}")
        at = np.asarray(points, dtype=np.float64)
        if at.ndim != 2 or at.shape[1] != 3:
            raise ValueError(f"the points have shape {at.shape}; expected (N, 3)")
        if not np.all(np.isfinite(at)):
            raise ValueError("a point to sample is not finite")
        vector = channel == "velocity"
        data = self.velocity if vector else getattr(self, channel)[:, None]
        outside = self.wind.astype(np.float64) if vector else np.zeros(1)
        out = np.repeat(outside[None], len(at), axis=0)
        place = (at - self.origin) / self.cell
        # Block coordinates are 32-bit, so a point past them is in no block.
        left = np.nonzero(np.all(np.abs(place) < 2.0**62, axis=1))[0]
        for level, table in self._level_table().items():
            position = place[left] / 2.0**level
            hit = table.find(np.floor(position).astype(np.int64) >> 3) >= 0
            out[left[hit]] = self._interpolate(data, outside, level, position[hit])
            left = left[~hit]
        return (out if vector else out[:, 0]).astype(np.float32)


def read_frame(path: str) -> dict:
    """Read a ``fluid_<frame>.bin`` as ``{sim index: FluidFrame}``.

    Raises:
        ValueError: The file is not a whole frame of the version this reads.
    """
    with _disk_.open(path, "rb") as f:
        raw = f.read()

    def refuse(why):
        raise ValueError(f"{path}: {why}")

    if len(raw) < _FILE_HEADER.size:
        refuse(f"{len(raw)} bytes is too short for a fluid frame")
    magic, version, n_sims = _FILE_HEADER.unpack_from(raw, 0)
    if magic != FRAME_MAGIC:
        refuse("this is not a fluid frame")
    if version != FRAME_VERSION:
        refuse(f"version {version} of the fluid frame, but this reads {FRAME_VERSION}: run the scene again")
    end = _FILE_HEADER.size + n_sims * _SIM_HEADER.size
    if len(raw) < end:
        refuse(f"{len(raw)} bytes is too short for the headers of {n_sims} sims")
    out: dict = {}
    for i in range(n_sims):
        h = _SIM_HEADER.unpack_from(raw, _FILE_HEADER.size + i * _SIM_HEADER.size)
        sim, n, offset = h[:3]
        if sim in out:
            refuse(f"sim {sim} is there twice")
        if offset != end:
            refuse(f"the data of sim {sim} starts at {offset}, not {end}")
        end += n * _BLOCK_BYTES
        if len(raw) < end:
            refuse(f"the data of sim {sim} is cut short")
        scale = dict(zip(CHANNELS, h[13:15]))
        if not all(np.isfinite(h[3:])) or not h[6] > 0 or not all(s > 0 for s in scale.values()):
            refuse(f"the header of sim {sim} holds a value that cannot be")
        blocks = np.frombuffer(raw, "<i4", 4 * n, offset).reshape(n, 4).astype(np.int32)
        if n and not 0 <= blocks[:, 3].min() <= blocks[:, 3].max() < 31:
            refuse(f"sim {sim} has a block of a level that cannot be")
        offset += 16 * n
        channel: dict[str, Any] = {}
        for name, parts in (("velocity", 3), ("pressure", 1)):
            values = np.frombuffer(raw, "<f2", n * parts * BLOCK_CELLS, offset)
            offset += values.nbytes
            shape = (n, 3, BLOCK, BLOCK, BLOCK) if parts == 3 else (n, BLOCK, BLOCK, BLOCK)
            channel[name] = (values.astype(np.float32) * np.float32(scale[name])).reshape(shape)
        work = dict(zip(_WORK, h[15:]))
        out[sim] = FluidFrame(h[3:6], h[6], h[7], h[8:11], blocks, work=work, **channel)
    if len(raw) != end:
        refuse(f"{len(raw)} bytes, but its headers account for {end}")
    return out


def frame_filename(frame: int) -> str:
    """As ``fluid_frame_filename`` in crates/ppf-cts-formats/src/files.rs."""
    return f"fluid_{int(frame)}.bin"


def read_session_frame(session_path: str, output_path: str, frame: int) -> Optional[dict]:
    """Every sim's air at an output frame, ``{sim name: FluidFrame}``, or None
    when the session wrote none for it."""
    path = os.path.join(output_path, frame_filename(frame))
    if not _disk_.exists(path):
        return None
    manifest = os.path.join(session_path, SIM_DIR, MANIFEST)
    with _disk_.open(manifest, "rb") as f:
        names = [sim["name"] for sim in tomllib.load(f)["sim"]]
    out = {}
    for index, air in read_frame(path).items():
        if index >= len(names):
            raise ValueError(f"{path} holds sim {index}, but {manifest} names {len(names)}")
        out[names[index]] = air
    return out
