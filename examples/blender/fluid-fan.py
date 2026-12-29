# File: fluid-fan.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A four-bladed fan blows at four ribbons through simulated air. It stops and
# starts again, and the ribbons sink and rise.
#
# Run it in Blender (Scripting workspace, or `blender --python fluid-fan.py`),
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


LIMITS = {"res": (0.008, 0.05)}


def _fan():
    """Blades on a screw surface around the x axis, and a closed hub drum."""
    pitch, hub, tip = 0.2, 0.07, 0.45
    u, w = np.meshgrid(1 - np.linspace(1, 0, 25) ** 1.6, np.linspace(-1, 1, 25), indexing="ij")
    half = 0.32 + 0.22 * u
    half = half * np.sqrt(1 - 0.94 * np.clip((u - 0.7) / 0.3, 0, 1) ** 4)
    r, turn = hub + 0.004 + (tip - hub - 0.004) * u, half * w
    quads = [(25 * i + j, 25 * i + j + 1, 25 * i + j + 26, 25 * i + j + 25) for i in range(24) for j in range(24)]
    T = [t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))]
    parts = []
    for k in range(4):
        a = turn + k * np.pi / 2 + 0.4
        parts.append((np.stack([-pitch * turn, -r * np.sin(a), r * np.cos(a)], axis=-1).reshape(-1, 3), T))
    n, end = 32, 0.13
    a = np.arange(n) * 2 * np.pi / n
    ring = np.stack([0 * a, -hub * np.sin(a), hub * np.cos(a)], axis=1)
    drum = np.vstack([ring - [end, 0, 0], ring + [end, 0, 0], [[-end, 0, 0], [end, 0, 0]]])
    T = [t for i in range(n) for j in [(i + 1) % n]
         for t in ((i, j, n + j), (i, n + j, n + i), (2 * n, j, i), (2 * n + 1, n + i, n + j))]
    parts.append((drum, T))
    V, F, count = [], [], 0
    for q, t in parts:
        V.append(q)
        F.append(np.array(t) + count)
        count += len(q)
    return np.vstack(V), np.vstack(F)


def build(res: float = 0.013, cell: float = 0.02, rpm: float = 90.0,
          max_cells: int = 6_000_000, frame_count: int = 480,
          group_name: str = "Ribbons"):
    """A fan and ribbons (fluid simulator).

    A fan spins up, stops at about 3 s and starts again at 5 s. Only the air
    moves the ribbons hanging behind it.
    """
    solver = _resolve_solver()
    ribbons = solver.create_group(group_name, type="SHELL")
    _material(ribbons, 0.12, 1e3, 1.0, 3.0, 0.2)
    V, F = _sheet(0.13, 0.95, res)
    for k, y in enumerate((0.42, 0.14, -0.14, -0.42)):
        # Hung by its upper edge, facing the fan, 45 cm behind it.
        P = np.stack([np.full(len(V), 0.45), y + 0.065 - V[:, 0], 0.475 + V[:, 1]], axis=1)
        obj = _object(f"Ribbon {k + 1}", P, F, (0.9, 0.55, 0.1), held=V[:, 1] > -1e-6)
        ribbons.add(obj.name)
        ribbons.create_pin(obj.name, "held")
    P, T = _fan()
    fan = _object("Fan", P, T, (0.3, 0.32, 0.35), held=np.ones(len(P), bool))
    blades = solver.create_group("Fan", type="SHELL")
    blades.add(fan.name)
    _material(blades, 1.0, 1e3, 1.0, 0.0, 0.2)
    pin = blades.create_pin(fan.name, "held")
    fps, ramp = 60, 48

    def spin(first, last, part):
        if last > first:
            pin.spin(axis=(1, 0, 0), center=(0, 0, 0), angular_velocity=6.0 * rpm * part,
                     frame_start=first, frame_end=last)

    # Up to speed from 0.3 s, down to rest from 2.8 s, up again from 5 s.
    start, stop, again = 19, 169, 301
    for k in range(ramp):
        spin(start + k, start + k + 1, (k + 0.5) / ramp)
        spin(stop + k, stop + k + 1, 1 - (k + 0.5) / ramp)
        spin(again + k, again + k + 1, (k + 0.5) / ramp)
    spin(start + ramp, stop, 1.0)
    spin(again + ramp, max(frame_count, again + ramp), 1.0)
    # A second build replaces the first one's simulator.
    if any(sim["name"] == "Air" for sim in solver.get_fluid_sims()):
        solver.remove_fluid_sim("Air")
    solver.add_fluid_sim("Air", cell_size=cell, air_density=1.2, max_cells=max_cells)
    ribbons.param.fluid_sim = "Air"
    blades.param.fluid_sim = "Air"
    solver.param.frame_count = frame_count
    solver.param.frame_rate = fps
    solver.param.step_size = 1 / 240
    return fan


if __name__ == "__main__":
    _resolve_solver().clear()
    build()
