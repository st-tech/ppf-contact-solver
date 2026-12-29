# File: fluid-flag.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A flag in a simulated wind. It is held only at the pole; the air makes it wave.
#
# Run it in Blender (Scripting workspace, or `blender --python fluid-flag.py`),
# or from the add-on's Examples panel. The simulation needs a solver.

import bpy
import numpy as np


def _resolve_solver():
    import addon_utils
    import importlib
    name = next((m.__name__ for m in addon_utils.modules()
                 if m.__name__.endswith(".ppf_contact_solver")), None)
    if name is None:
        raise ImportError("ZOZO's Contact Solver addon not found; enable it in "
                          "Preferences > Add-ons first.")
    return importlib.import_module(f"{name}.ops.api").solver


def _object(name: str, V, F, color, held=None):
    """A mesh object of this example, replacing one of the same name."""
    old = bpy.data.objects.get(name)
    if old is not None:
        bpy.data.objects.remove(old, do_unlink=True)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(np.asarray(V).tolist(), [], np.asarray(F).tolist())
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1.0)
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    if held is not None:
        obj.vertex_groups.new(name="held").add([int(i) for i in np.flatnonzero(held)], 1.0, "REPLACE")
    return obj


def _sheet(width: float, height: float, res: float):
    """A sheet in the xy plane from the origin to (width, -height), diagonals alternating."""
    nx, ny = max(2, round(width / res)), max(2, round(height / res))
    x, y = np.meshgrid(np.linspace(0, width, nx + 1), np.linspace(0, -height, ny + 1))
    V = np.stack([x.ravel(), y.ravel(), 0 * x.ravel()], axis=1)
    F = []
    for j in range(ny):
        for i in range(nx):
            a = j * (nx + 1) + i
            b, c, d = a + 1, a + nx + 2, a + nx + 1
            F += [[a, d, c], [a, c, b]] if (i + j) % 2 else [[a, d, b], [b, d, c]]
    return V, np.array(F)


def _material(group, density: float, young: float, bend: float, limit: float,
              friction: float, gap: float = 1e-3):
    p = group.param
    p.shell_density = density
    p.shell_young_modulus = young
    p.bend = bend
    p.enable_strain_limit = limit > 0.0
    if limit > 0.0:
        p.strain_limit_percent = limit
    p.friction = friction
    p.use_group_bounding_box_diagonal = False
    p.contact_gap = gap
    p.contact_offset = 0.0


LIMITS = {"res": (0.004, 0.05)}


def build(res: float = 0.0125, cell: float = 0.02, wind: float = 6.0,
          density: float = 0.12, bend: float = 6.5, max_cells: int = 6_000_000,
          frame_count: int = 360, group_name: str = "Flag"):
    """A flag in the wind (fluid simulator).

    A 1.2 x 0.8 m flag held at its pole, turned 10 degrees out of a wind that
    the fluid simulator carries. It flaps and sheds eddies behind it.
    """
    solver = _resolve_solver()
    V, F = _sheet(1.2, 0.8, res)
    # Upright in xz, then turned out of the wind about the pole.
    c, s = np.cos(np.radians(10.0)), np.sin(np.radians(10.0))
    P = np.stack([c * V[:, 0], s * V[:, 0], V[:, 1]], axis=1)
    obj = _object("Flag", P, F, (0.8, 0.1, 0.1), held=V[:, 0] < 1e-6)
    group = solver.create_group(group_name, type="SHELL")
    group.add(obj.name)
    _material(group, density, 1e3, bend, 3.0, 0.2)
    group.create_pin(obj.name, "held")
    # A second build replaces the first one's simulator.
    if any(sim["name"] == "Air" for sim in solver.get_fluid_sims()):
        solver.remove_fluid_sim("Air")
    solver.add_fluid_sim("Air", cell_size=cell, air_density=1.2, wind=(wind, 0.0, 0.0), max_cells=max_cells)
    group.param.fluid_sim = "Air"
    solver.param.frame_count = frame_count
    solver.param.frame_rate = 60
    solver.param.step_size = 1 / 240
    return obj


if __name__ == "__main__":
    _resolve_solver().clear()
    build()
