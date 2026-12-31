# File: nozzle.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The air nozzle: a closed mesh the add-on makes for a fluid emitter that blows
# along the object's own Z axis. Its origin is the middle of the opening and
# the body lies behind it, so placing and turning the object aims the air.

import math

import bpy  # pyright: ignore
from mathutils import Matrix, Vector  # pyright: ignore

from ..i18n.text import iface_
from . import fluid_sims as model

SIDES = 32
# Cells the solver needs across the opening for a jet without strong stripes,
# and along the body.
CELLS_ACROSS = 8
CELLS_LONG = 6


def nozzle_mesh(shape: str, radius: float, width: float, height: float, length: float):
    """``(vertices, faces)`` of a closed nozzle whose opening is at z = 0 and
    whose body reaches to z = -length, faces outward."""
    if shape == "SLOT":
        w, h = 0.5 * width, 0.5 * height
        ring = [(-w, -h), (w, -h), (w, h), (-w, h)]
    else:
        ring = [(radius * math.cos(2.0 * math.pi * i / SIDES),
                 radius * math.sin(2.0 * math.pi * i / SIDES)) for i in range(SIDES)]
    n = len(ring)
    vertices = [(x, y, -length) for x, y in ring] + [(x, y, 0.0) for x, y in ring]
    faces = [tuple(range(n - 1, -1, -1)), tuple(range(n, 2 * n))]
    faces += [(i, (i + 1) % n, (i + 1) % n + n, i + n) for i in range(n)]
    return vertices, faces


def add_nozzle(context, sim, shape="ROUND", radius=0.05, width=0.1, height=0.02,
               length=None, speed=5.0, location=None, direction=None, name="Air Nozzle"):
    """Make a nozzle, register it as an emitter of *sim* and select it. Raises
    ValueError saying why it cannot."""
    shape = shape.upper()
    if shape not in ("ROUND", "SLOT"):
        raise ValueError(iface_("The shape of a nozzle is ROUND or SLOT"))
    length = CELLS_LONG * sim.cell_size if length is None else length
    sizes = (radius,) if shape == "ROUND" else (width, height)
    if not all(math.isfinite(v) and v > 0.0 for v in (*sizes, length)):
        raise ValueError(iface_("The sizes of a nozzle must be above 0"))
    if not (math.isfinite(speed) and speed >= 0.0):
        raise ValueError(iface_("The speed of a nozzle cannot be negative"))
    aim = Vector((1.0, 0.0, 0.0) if direction is None else direction)
    if aim.length == 0.0:
        raise ValueError(iface_("The direction of a nozzle cannot be zero"))
    from ..core.selection import active_object

    edited = active_object(context)
    if edited is not None and edited.mode != "OBJECT":
        raise ValueError(iface_("A nozzle is added in Object Mode"))
    place = context.scene.cursor.location.copy() if location is None else Vector(location)

    mesh = bpy.data.meshes.new(name)
    vertices, faces = nozzle_mesh(shape, radius, width, height, length)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    context.scene.collection.objects.link(obj)
    obj.matrix_world = Matrix.LocRotScale(place, aim.to_track_quat("Z", "Y"), None)
    context.view_layer.update()
    try:
        emitter = model.add_emitter(context.scene, sim, obj)
    except ValueError:
        bpy.data.objects.remove(obj)
        bpy.data.meshes.remove(mesh)
        raise
    emitter.aim, emitter.speed = "OBJECT", speed
    for other in context.view_layer.objects:
        other.select_set(other == obj)
    context.view_layer.objects.active = obj
    return obj


def aim_at(context, obj, point) -> None:
    """Turn *obj* so that its Z axis points at *point*. Raises ValueError where
    the point is the object's own origin."""
    place, _, scale = obj.matrix_world.decompose()
    toward = Vector(point) - place
    if toward.length == 0.0:
        raise ValueError(iface_("A nozzle cannot aim at its own origin"))
    before = obj.matrix_basis.copy()  # what a constraint does not rewrite
    obj.matrix_world = Matrix.LocRotScale(place, toward.to_track_quat("Z", "Y"), scale)
    context.view_layer.update()
    # A constraint or a sheared parent decides the turn itself.
    if (obj.matrix_world.to_3x3() @ Vector((0.0, 0.0, 1.0))).angle(toward, math.pi) > 1e-3:
        obj.matrix_basis = before
        context.view_layer.update()
        raise ValueError(iface_("The nozzle cannot turn there: a constraint or its parent holds it"))


def resize(context, obj, axis: int, radius: float) -> None:
    """Scale the opening of *obj* so that half its width along *axis* is
    *radius*. Raises ValueError where either is not above 0."""
    now = half_width(obj, axis)
    if not (math.isfinite(radius) and radius > 0.0 and now > 0.0):
        raise ValueError(iface_("The sizes of a nozzle must be above 0"))
    grow = radius / now
    obj.scale = (obj.scale[0] * grow, obj.scale[1] * grow, obj.scale[2])
    context.view_layer.update()


def opening_size(obj) -> float:
    """The narrowest width of the opening of *obj*, across its own X and Y."""
    corners = [Vector(c) for c in obj.bound_box]
    scale = obj.matrix_world.to_scale()
    return min((max(c[k] for c in corners) - min(c[k] for c in corners)) * abs(scale[k])
               for k in (0, 1))


def cells_across(sim, obj, cell: float) -> float | None:
    """How many cells of size *cell* the opening of *obj* is wide, where the
    cell size is set by value; None where the triangles set it."""
    if sim.cell_from != "VALUE" or cell <= 0.0:
        return None
    return opening_size(obj) / cell


def half_width(obj, axis: int) -> float:
    """Half the width of the opening of *obj* along its own X (0) or Y (1)."""
    values = [c[axis] for c in obj.bound_box]
    return 0.5 * (max(values) - min(values)) * abs(obj.matrix_world.to_scale()[axis])


def side_axis(obj, view_direction) -> int:
    """The axis of the opening, 0 or 1, that lies most across *view_direction*,
    which is the one a handle can be dragged along."""
    matrix = obj.matrix_world.to_3x3()
    along = [abs(matrix.col[k].normalized().dot(view_direction)) for k in (0, 1)]
    return 0 if along[0] <= along[1] else 1


def frame(obj) -> tuple:
    """``(origin, x, z)`` of the opening of *obj* in the world, axes of length 1."""
    matrix = obj.matrix_world
    origin = matrix @ Vector((0.0, 0.0, max(c[2] for c in obj.bound_box)))
    return (origin, (matrix.to_3x3() @ Vector((1.0, 0.0, 0.0))).normalized(),
            (matrix.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized())


def active_nozzle(context):
    """``(sim, emitter, obj)`` where the active object blows along its own axis
    into the picked simulator, else None."""
    from ..core.selection import active_object
    from .groups import get_addon_data, has_addon_data

    obj = active_object(context)
    if obj is None or not has_addon_data(context.scene):
        return None
    sim = model.active_sim(get_addon_data(context.scene).state)
    if sim is None:
        return None
    for emitter in sim.emitters:
        if emitter.aim == "OBJECT" and model.emitter_object(emitter) == obj:
            return sim, emitter, obj
    return None
