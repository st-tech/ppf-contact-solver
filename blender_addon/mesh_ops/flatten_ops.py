# File: flatten_ops.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Lay a curved piece flat into a UV map, as the flat pattern it is cut from.
# The maths is core/flatten.py.

import numpy as np

from ..core import flatten as flatten_math
from ..core import stepped
from ..core.numpy_mesh_utils import loop_triangle_indices, loop_vertex_indices
from ..i18n.text import iface_
from . import seam_ops


# The UV map a flat piece's cut is kept in.


def _why(error, name) -> str:
    """A FlattenError in words for the artist."""
    words = {
        "empty": iface_("'{name}' has no face to lay flat"),
        "nonmanifold": iface_("'{name}' has an edge or a point where more than two sheets meet; split it there"),
        "orientation": iface_("'{name}' has neighboring faces that look to opposite sides; recalculate its normals"),
        "parts": iface_("'{name}' is in {count} loose parts; lay each flat as its own object"),
        "not_a_disk": iface_("'{name}' is closed, a tube or has a hole; cut it into pieces with one outline each"),
        "degenerate": iface_("'{name}' has {count} triangles too thin for a pattern; clean the mesh first"),
        "folds": iface_("'{name}' cannot lie flat in one piece: {count} triangles fold over; cut it into more pieces"),
        "unsettled": iface_("'{name}' did not settle flat; cut it into more pieces"),
    }
    return words[error.why].format(name=name, count=error.count)


def _new_map(mesh, name, of):
    """A UV map called *name* made for the object named *of*."""
    made = mesh.uv_layers.new(name=name, do_init=False)
    if made is None:
        raise ValueError(iface_("'{name}' has no room for another UV map").format(name=of))
    if made.name != name:
        given = made.name
        mesh.uv_layers.remove(made)
        raise ValueError(iface_("Blender would call the UV map '{made}', not '{name}'; pick another name")
                         .format(made=given, name=name))
    return made


# What the last run of the button came to, "worst", "refused" or "error" (what it
# raised), and before it "asked", the piece the tool that presses it names in place of the active one.
last_flattened: dict = {}


def flatten_to_pattern(scene, obj, uv_map="UVMap") -> float:
    """:func:`flatten_steps` run to its end."""
    return stepped.drain(flatten_steps(scene, obj, uv_map))


def flatten_steps(scene, obj, uv_map="UVMap"):
    """Write the piece *obj*, laid flat with as little stretch as possible, to
    its UV map *uv_map* in meters, making the map when it has none. Returns
    the worst stretch in percent. Raises ValueError with a reason, and then
    writes nothing. The mesh is written at the end, in one step."""
    seam_ops._require_writable(scene)
    if obj is None or obj.type != "MESH":
        raise ValueError(iface_("Pick a mesh to lay flat"))
    mesh = obj.data
    if obj.library is not None or mesh.library is not None:
        raise ValueError(iface_("A piece is library-linked and cannot be written"))
    if mesh.is_editmode:
        raise ValueError(iface_("Leave Edit Mode to lay '{name}' flat").format(name=obj.name))
    name = str(uv_map).strip()
    if not name:
        raise ValueError(iface_("Name the UV map to write"))
    if mesh.uv_layers.get(name) is None and mesh.attributes.get(name) is not None:
        raise ValueError(iface_("'{name}' already has other data called '{uv_map}'; name the UV map differently")
                         .format(name=obj.name, uv_map=name))
    world = seam_ops._world_array(scene, obj)
    tri = loop_triangle_indices(mesh).astype(np.int64)
    # A mirrored object shows its faces the other way round.
    if obj.matrix_world.determinant() < 0.0:
        tri = tri[:, ::-1]
    used = np.unique(tri)
    if len(used) != len(world):
        raise ValueError(iface_(
            "'{name}' has vertices on no face, which a pattern cannot place; remove them"
        ).format(name=obj.name))
    try:
        flat, worst = yield from stepped.steps_in_thread(flatten_math.flatten_steps(world, tri), lambda _value: None)
    except flatten_math.FlattenError as exc:
        raise ValueError(_why(exc, obj.name)) from None
    layer = mesh.uv_layers.get(name)
    if layer is None:
        layer = _new_map(mesh, name, obj.name)
    layer.uv.foreach_set("vector", flat[loop_vertex_indices(mesh)].astype(np.float32).ravel())
    mesh.update()
    return worst
