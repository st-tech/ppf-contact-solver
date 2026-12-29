# File: models/refined_mesh.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What Refine keeps of an object: the mesh it had before the first one. The
# pointer is a user of that mesh, so the file keeps it. The refined mesh is
# temporary until a bake makes it final.

import bpy  # pyright: ignore

from bpy.props import PointerProperty  # pyright: ignore


# The custom properties of a refined mesh: ``refine_carry.packed``, the part of
# the elastic energy the mesh before it did not resolve, and ``shape_of`` it.
HISTORY = "ppf_refined_from"
UNRESOLVED = "ppf_refined_unresolved"
SHAPE = "ppf_refined_shape"


def make_final(obj) -> None:
    """The refined mesh of *obj* stays: a bake put the solved shape in it. The
    original is let go of."""
    if obj.type != "MESH" or obj.ppf_refined.coarse is None:
        return
    obj.ppf_refined.coarse = None
    for key in (HISTORY, UNRESOLVED, SHAPE):
        if key in obj.data:
            del obj.data[key]


class RefinedMesh(bpy.types.PropertyGroup):
    # [feature] prop:RefinedMesh.coarse
    coarse: PointerProperty(type=bpy.types.Mesh, options={"HIDDEN"})  # pyright: ignore


def register():
    bpy.utils.register_class(RefinedMesh)
    bpy.types.Object.ppf_refined = PointerProperty(type=RefinedMesh)


def unregister():
    del bpy.types.Object.ppf_refined
    bpy.utils.unregister_class(RefinedMesh)
