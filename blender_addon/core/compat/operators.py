# File: core/compat/operators.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""Blender operators under names a released script calls."""

import sys

import bpy  # pyright: ignore

from ..availability import guard_scene_write

_RENAMED_REPAIRS = (
    "delete_duplicate_faces", "dissolve_degenerate", "merge_by_distance",
    "recalc_normals_outside", "remove_loose_vertices", "scan_mesh_defects",
    "symmetric_triangulate", "triangulate_for_solver",
)

_classes: list = []


def _alias(old: str, new: str) -> type:
    category, name = new.split(".")
    target = getattr(bpy.types, f"{category.upper()}_OT_{name}", None)
    rna = getattr(getattr(bpy.ops, category), name).get_rna_type()
    target = target or bpy.types.Operator.bl_rna_get_subclass_py(rna.identifier)

    # A declaration may sit on a base class, and is text (deferred
    # annotations) of the module that wrote it.
    declared = {}
    for cls in reversed(target.__mro__):
        if cls.__module__.partition(".")[0] != target.__module__.partition(".")[0]:
            continue
        scope = vars(sys.modules[cls.__module__])
        for prop, value in cls.__dict__.get("__annotations__", {}).items():
            value = eval(value, scope) if isinstance(value, str) else value
            if isinstance(value, bpy.props._PropertyDeferred):
                declared[prop] = value

    def execute(self, context):
        given = {p: getattr(self, p) for p in declared
                 if self.properties.is_property_set(p)}
        return getattr(getattr(bpy.ops, category), name)(**given)

    old_category, old_name = old.split(".")
    return type(f"{old_category.upper()}_OT_{old_name}", (bpy.types.Operator,), {
        "bl_idname": old,
        "bl_label": target.bl_label,
        # The current operator's own tooltip, which the catalogs translate.
        "bl_description": rna.description,
        "bl_options": {"REGISTER", "UNDO", "INTERNAL"},
        "__annotations__": declared,
        "execute": execute,
    })


def register() -> None:
    for name in _RENAMED_REPAIRS:
        cls = _alias(f"object.ppf_{name}", f"object.{name}")
        guard_scene_write(cls)
        bpy.utils.register_class(cls)
        _classes.append(cls)


def unregister() -> None:
    for cls in reversed(_classes):
        bpy.utils.unregister_class(cls)
    _classes.clear()
