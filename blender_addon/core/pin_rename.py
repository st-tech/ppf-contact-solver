# File: pin_rename.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# What a pin rename may name. The panel's Rename dialog and the MCP tool both
# ask here, so neither accepts a name the other refuses.

import bpy  # pyright: ignore

from .linked_data import linked_data_refusal
from .pc2 import pin_anim_key_clash


def rename_target_refusal(obj, vg_name: str, new_name: str) -> str:
    """Why the pin *vg_name* on *obj* cannot be renamed to *new_name*, or ""."""
    # A mesh's vertex group and a Hair Curves pin attribute live in the data; a
    # legacy curve's pin is a property of the object.
    if obj.type in ("MESH", "CURVES"):
        linked = linked_data_refusal([obj])
        if linked:
            return linked
    if obj.type == "MESH":
        if obj.vertex_groups.get(vg_name) is None:
            return (
                f"Object '{obj.name}' has no vertex group named '{vg_name}', "
                f"so the pin '{obj.name}::{vg_name}' names nothing to rename. "
                "Call list_vertex_groups to see what the object carries."
            )
        if obj.vertex_groups.get(new_name) is not None:
            return (
                f"Object '{obj.name}' already has a vertex group named "
                f"'{new_name}'. Blender would keep both by giving the renamed "
                "one a numbered suffix, which is not the name asked for, so "
                "pick a name the object does not already carry."
            )
        # A vertex group name lives in a fixed-width field that Blender
        # truncates to silently, so a name too long for it would be stored
        # under a name other than the one asked for. The field holds BYTES of
        # UTF-8, not characters, and its capacity counts the terminator, so
        # length_max reports one more byte than a name can occupy.
        capacity = bpy.types.VertexGroup.bl_rna.properties["name"].length_max - 1
        encoded = len(new_name.encode("utf-8"))
        if capacity > 0 and encoded > capacity:
            return (
                f"'{new_name}' is {encoded} bytes of UTF-8 and a vertex group "
                f"name holds at most {capacity} bytes. Blender truncates a "
                "longer name instead of refusing it, which would leave the "
                "pin naming a group that does not exist. Pick a shorter name."
            )
    elif obj.type == "CURVE":
        if f"_pin_{vg_name}" not in obj:
            return (
                f"Curve '{obj.name}' carries no '_pin_{vg_name}' property, so "
                f"the pin '{obj.name}::{vg_name}' holds no control-point "
                "indices to rename. Re-add the pin with add_pin_vertex_group "
                "and its indices."
            )
        if f"_pin_{new_name}" in obj:
            return (
                f"Curve '{obj.name}' already carries a '_pin_{new_name}' "
                "property holding another pin's control points, and renaming "
                "onto it would overwrite them. Pick a name the curve does not "
                "already carry."
            )
        # No length check on this branch: Blender refuses a custom property
        # name longer than it can store, naming the limit, and the curve keeps
        # its indices. Only the mesh field above truncates instead.
        return ""
    elif obj.type == "CURVES":
        from .hair_curves import ROOTS_PIN_NAME, pin_exists

        attribute = obj.data.attributes.get(vg_name)
        if attribute is None and vg_name == ROOTS_PIN_NAME:
            return (
                f"The '{ROOTS_PIN_NAME}' pin on Hair Curves '{obj.name}' is "
                "derived from its curves and stored nowhere, so there is "
                "nothing to rename. To pin another set of points, pass their "
                "'indices' to add_pin_vertex_group under the name you want."
            )
        if attribute is None or not pin_exists(obj, vg_name):
            return (
                f"Hair Curves '{obj.name}' carries no boolean or float point "
                f"attribute named '{vg_name}' that can store a pin, so the "
                f"pin '{obj.name}::{vg_name}' holds no points to rename. "
                "Re-add the pin with add_pin_vertex_group and its indices."
            )
        if obj.data.attributes.get(new_name) is not None:
            return (
                f"Hair Curves '{obj.name}' already carries an attribute named "
                f"'{new_name}'. Blender would keep both by giving the renamed "
                "one a numbered suffix, which is not the name asked for, so "
                "pick a name the object does not already carry."
            )
    else:
        return (
            f"Object '{obj.name}' is type {obj.type}; a pin names a mesh vertex "
            "group, a curve control-point set or a Hair Curves point attribute, "
            "so there is nothing to rename on this object."
        )
    other = pin_anim_key_clash(obj, new_name, renaming=vg_name)
    if other:
        return (
            f"'{new_name}' and the pin '{other}' on '{obj.name}' would keep "
            "their captured deformation in the same file, because a space and "
            "'/' are written as '_'. Pick a name that differs in more than that."
        )
    return ""
