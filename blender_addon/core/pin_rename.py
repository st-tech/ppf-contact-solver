# File: pin_rename.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# What a pin rename may name. The panel's Rename dialog and the MCP tool both
# ask here, so neither accepts a name the other refuses.

import bpy  # pyright: ignore

from .linked_data import linked_data_refusal
from ..i18n.text import iface_
from .capture_names import rename_name_refusal
from .pc2 import has_pin_anim_pc2, pin_anim_key_clash


def pin_name_refusal(vg_name: str) -> str:
    """Why no pin can be kept on a vertex group (or point set) *vg_name*, or "".

    A pin is stored as ``[object][name]``, and that reads back as another pair
    when the name holds ``][``.
    """
    if "][" not in vg_name:
        return ""
    return iface_(
        "A pin cannot be named '{vg_name}': a pin is stored as [object][name], "
        "which '][' in the name would split in another place"
    ).format(vg_name=vg_name)


def rename_target_refusal(obj, vg_name: str, new_name: str) -> str:
    """Why the pin *vg_name* on *obj* cannot be renamed to *new_name*, or ""."""
    from .display_names import name_text_refusal

    unreadable = (name_text_refusal(iface_("The new pin name"), new_name)
                  or pin_name_refusal(new_name))
    if unreadable:
        return unreadable
    # A mesh's vertex group and a Hair Curves pin attribute live in the data; a
    # legacy curve's pin is a property of the object.
    if obj.type in ("MESH", "CURVES"):
        linked = linked_data_refusal([obj])
        if linked:
            return linked
    if obj.type == "MESH":
        if obj.vertex_groups.get(vg_name) is None:
            return (
                iface_("Object '{obj_name}' has no vertex group named '{vg_name}', so the "
                "pin '{obj_name}::{vg_name}' names nothing to rename. Call "
                "list_vertex_groups to see what the object carries.").format(obj_name=obj.name, vg_name=vg_name)
            )
        if obj.vertex_groups.get(new_name) is not None:
            return (
                iface_("Object '{obj_name}' already has a vertex group named "
                "'{new_name}'. Blender would keep both by giving the renamed one a "
                "numbered suffix, which is not the name asked for, so pick a name "
                "the object does not already carry.").format(obj_name=obj.name, new_name=new_name)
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
                iface_("'{new_name}' is {encoded} bytes of UTF-8 and a vertex group name "
                "holds at most {capacity} bytes. Blender truncates a longer name "
                "instead of refusing it, which would leave the pin naming a group "
                "that does not exist. Pick a shorter name.").format(new_name=new_name, encoded=encoded, capacity=capacity)
            )
    elif obj.type == "CURVE":
        if f"_pin_{vg_name}" not in obj:
            return (
                iface_("Curve '{obj_name}' carries no '_pin_{vg_name}' property, so the "
                "pin '{obj_name}::{vg_name}' holds no control-point indices to "
                "rename. Re-add the pin with add_pin_vertex_group and its indices.").format(obj_name=obj.name, vg_name=vg_name)
            )
        if f"_pin_{new_name}" in obj:
            return (
                iface_("Curve '{obj_name}' already carries a '_pin_{new_name}' property "
                "holding another pin's control points, and renaming onto it would "
                "overwrite them. Pick a name the curve does not already carry.").format(obj_name=obj.name, new_name=new_name)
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
                iface_("The '{roots_pin_name}' pin on Hair Curves '{obj_name}' is derived "
                "from its curves and stored nowhere, so there is nothing to "
                "rename. To pin another set of points, pass their 'indices' to "
                "add_pin_vertex_group under the name you want.").format(roots_pin_name=ROOTS_PIN_NAME, obj_name=obj.name)
            )
        if attribute is None or not pin_exists(obj, vg_name):
            return (
                iface_("Hair Curves '{obj_name}' carries no boolean or float point "
                "attribute named '{vg_name}' that can store a pin, so the pin "
                "'{obj_name}::{vg_name}' holds no points to rename. Re-add the pin "
                "with add_pin_vertex_group and its indices.").format(obj_name=obj.name, vg_name=vg_name)
            )
        if obj.data.attributes.get(new_name) is not None:
            return (
                iface_("Hair Curves '{obj_name}' already carries an attribute named "
                "'{new_name}'. Blender would keep both by giving the renamed one a "
                "numbered suffix, which is not the name asked for, so pick a name "
                "the object does not already carry.").format(obj_name=obj.name, new_name=new_name)
            )
    else:
        return (
            iface_("Object '{obj_name}' is type {obj_type}; a pin names a mesh vertex "
            "group, a curve control-point set or a Hair Curves point "
            "attribute, so there is nothing to rename on this object.").format(obj_name=obj.name, obj_type=obj.type)
        )
    bad_name = rename_name_refusal(new_name, has_pin_anim_pc2(obj, vg_name))
    if bad_name:
        return iface_("Cannot rename to '{new_name}': {why}").format(
            new_name=new_name, why=bad_name)
    other = pin_anim_key_clash(obj, new_name, renaming=vg_name)
    if other:
        from .capture_names import same_capture_file

        # Two reasons put names in one file: a space and '/' written as '_',
        # which holds on every system, and a file system that ignores letter
        # case (Windows, macOS), which holds only there.
        if not same_capture_file(new_name, other, "linux"):
            return (
                iface_("'{new_name}' and the pin '{other}' on '{obj_name}' would keep "
                "their captured deformation in the same file, because a space and "
                "'/' are written as '_' and this file system ignores letter "
                "case. Pick a name that differs in more than that.").format(new_name=new_name, other=other, obj_name=obj.name)
            )
        return (
            iface_("'{new_name}' and the pin '{other}' on '{obj_name}' would keep "
            "their captured deformation in the same file, because a space and "
            "'/' are written as '_'. Pick a name that differs in more than "
            "that.").format(new_name=new_name, other=other, obj_name=obj.name)
        )
    return ""
