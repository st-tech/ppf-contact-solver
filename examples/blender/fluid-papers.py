# File: fluid-papers.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A heavy ball flies into a pile of paper sheets, and the air it drives throws
# the sheets about.
#
# Run it in Blender (Scripting workspace, or `blender --python fluid-papers.py`),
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


LIMITS = {"res": (0.008, 0.04), "sheets": (1, 32)}
BUDGET = ("paper vertices", "(sheets + 8) * (0.297 / res + 1) * (0.21 / res + 1)", 30_000)


def _bent(flat, way, middle, width, degrees):
    """The flat sheet bent by `degrees` in a band across the direction `way`."""
    c, s = np.cos(np.radians(way)), np.sin(np.radians(way))
    u, v = c * flat[:, 0] + s * flat[:, 1], -s * flat[:, 0] + c * flat[:, 1]
    t = np.linspace(-0.2, 0.2, 4001)
    a = np.radians(degrees) * np.clip((t - middle) / width + 0.5, 0, 1)
    along, up = np.cumsum(np.cos(a)) * (t[1] - t[0]), np.cumsum(np.sin(a)) * (t[1] - t[0])
    return np.stack([np.interp(u, t, along), v, np.interp(u, t, up)], axis=1)


def _turned(P, degrees):
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return P @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T


def build(res: float = 0.0135, cell: float = 0.02, sheets: int = 16,
          ball_speed: float = 35.0, ball_radius: float = 0.5,
          max_cells: int = 6_000_000, frame_count: int = 600,
          rng_seed: int = 3, group_name: str = "Paper"):
    """Paper blown by a fast ball (fluid simulator).

    A pile of A4 sheets settles on a table, then a heavy ball flies into it at
    high speed. The pressed air throws the sheets before the ball arrives.
    """
    solver = _resolve_solver()
    rng = np.random.default_rng(rng_seed)
    paper = solver.create_group(group_name, type="SHELL")
    # 160 g/m^2 card: it stretches under 1 %. Young's modulus is per density.
    _material(paper, 0.16, 1e6, 1760.0, 1.0, 0.3)
    V, F = _sheet(0.297, 0.21, res)
    flat = V - [0.1485, -0.105, 0.0]

    def creased(fold=50.0):
        """A handled paper: a fold across the sheet, or a bent corner."""
        up = 1 if rng.random() < 0.65 else -1
        if rng.random() < 0.5:
            return _bent(flat, rng.uniform(-25, 25), rng.uniform(-0.05, 0.05), 0.04,
                         up * fold * rng.uniform(0.6, 1.3))
        return _bent(flat, rng.choice([35, 145, 215, 325]) + rng.uniform(-10, 10),
                     rng.uniform(0.06, 0.1), 0.05, up * fold * rng.uniform(0.8, 1.5))

    def lay(name, at, x, y, level):
        at = at - [-x, -y, at[:, 2].min() - level]
        obj = _object(name, at, F, (0.92, 0.91, 0.86))
        # The paper's own shape is flat, whatever way it is laid down.
        uv = obj.data.uv_layers.new(name="Flat")
        for loop in obj.data.loops:
            uv.data[loop.index].uv = flat[loop.vertex_index, :2]
        paper.add(obj.name)
        solver.set_rest_shape_source(group_uuid=paper.uuid, object_name=obj.name,
                                     source="UV_PATTERN", pattern_uv_map="Flat")
        return at[:, 2].max()

    level = 0.002
    for k in range(sheets):
        level = lay(f"Pile {k + 1}", _turned(creased(5.0), rng.uniform(-40, 40)),
                    rng.uniform(-0.03, 0.03), rng.uniform(-0.03, 0.03), level) + 0.002
    beside = [(-0.42, -0.25, 8), (0.0, -0.31, -12), (0.38, -0.25, 10), (0.76, -0.27, -5),
              (-0.38, 0.26, -9), (0.04, 0.31, 14), (0.44, 0.25, -7), (0.82, 0.27, 11)]
    for k, (x, y, angle) in enumerate(beside):
        lay(f"Loose {k + 1}", _turned(creased(15.0), angle), x, y, 0.002)
    # The table: every vertex held but one sliver, so that the air meets it.
    T, G = _sheet(3.0, 2.0, 0.05)
    table = np.vstack([T + [-1.2, 1.0, 0.0], [-1.175, 1.005, 0.0]])
    G = np.vstack([G, [1, 0, len(T)]])
    held = np.arange(len(table)) < len(T)
    import bmesh
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=5, radius=ball_radius)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bm.verts.index_update()
    B = np.array([v.co for v in bm.verts])
    BF = np.array([[v.index for v in f.verts] for f in bm.faces])
    bm.free()
    # The ball waits far off until the pile has settled, then flies in level.
    fps, launch, start = 240, 481, 6.0
    height = ball_radius + 0.03
    ball = _object("Ball", B + [-start, 0.0, height], BF, (0.15, 0.3, 0.7), held=np.ones(len(B), bool))
    pressed = []
    top = _object("Table", table, G, (0.35, 0.22, 0.12), held=held)
    for name, obj, weight in (("Table", top, 5.0), ("Ball", ball, 1000.0)):
        group = solver.create_group(name, type="SHELL")
        group.add(obj.name)
        _material(group, weight, 1e3, 10.0, 0.0, 0.3)
        pin = group.create_pin(obj.name, "held")
        if name == "Ball":
            frames = int(round(2 * start / ball_speed * fps))
            pin.move_by(delta=(2 * start, 0.0, 0.0), frame_start=launch, frame_end=launch + frames)
        pressed.append(group)
    # A second build replaces the first one's simulator.
    if any(sim["name"] == "Air" for sim in solver.get_fluid_sims()):
        solver.remove_fluid_sim("Air")
    solver.add_fluid_sim("Air", cell_size=cell, air_density=1.2, max_cells=max_cells)
    for group in [paper, *pressed]:
        group.param.fluid_sim = "Air"
    solver.param.frame_count = frame_count
    solver.param.frame_rate = fps
    # While the pile settles, a drag on every vertex and a larger step; both
    # end before the ball flies.
    settled = launch - 72
    solver.param.step_size = 1 / 480
    solver.param.dyn("step_size").time(settled).hold().time(settled + 1).change(1 / 1000)
    solver.param.vertex_air_damp = 4e-6
    solver.param.dyn("vertex_air_damp").time(settled).hold().time(settled + 1).change(0.0)
    return ball


if __name__ == "__main__":
    _resolve_solver().clear()
    build()
