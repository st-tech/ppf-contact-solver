# File: param_introspect.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Runtime introspection helpers for parameter copy/paste. Walks
# ``bl_rna.properties`` so clipboard operations pick up newly added
# PropertyGroup fields automatically — no hardcoded per-param list.

# RNA scalar types we can round-trip with plain ``setattr``. POINTER
# (nested PropertyGroup) and COLLECTION need structural handling, so
# the walker skips them — callers deal with collections explicitly.
_SCALAR_RNA_TYPES = frozenset({"BOOLEAN", "INT", "FLOAT", "STRING", "ENUM"})

# ObjectGroup fields that must NEVER be copied: identity (uuid/name/
# index), the model classification (object_type, which selects the
# prefix filter rather than being a material param), the overlay color
# it derives (``update_object_type`` sets ``color`` from
# ``object_type``, and writing it repaints every assigned object), TOML
# profile binding, UI toggles, dynamic enums whose items depend on
# per-group context, computed caches, and per-assigned-object
# collections. Anything not in this set is treated as a material
# parameter and flows through copy/paste automatically.
from ..models.material_locks import (
    LOCKABLE_MATERIAL_PROPS as _LOCKABLE_MATERIAL_PROPS,
)

MATERIAL_CLIPBOARD_EXCLUDE = frozenset({
    "name",
    "uuid",
    "index",
    "object_type",
    "color",
    "assigned_objects_index",
    "pin_vertex_groups_index",
    # The selected row of the group's own material maps, which no paste
    # carries: it would move the destination's selection to a row of the
    # SOURCE's list, or past the end of an empty one.
    "material_maps_index",
    # The three intersection-allowance subsets and the switch that selects
    # each. The subset itself is a COLLECTION and is skipped anyway, and it
    # could not cross a paste even in principle: it names objects of the
    # SOURCE group, which the destination does not hold. So the switch must
    # not cross either. Carrying "Apply to All Objects" off into a group
    # whose list is empty would paste an allowance that reaches nothing,
    # which is the opposite of what pasting an enabled allowance promises;
    # the checkbox itself still copies, and lands on the destination's own
    # scope.
    "allow_self_intersection_all_objects",
    "allow_self_intersection_objects_index",
    "allow_inter_object_intersection_all_objects",
    "allow_inter_object_intersection_objects_index",
    "allow_inter_group_intersection_all_objects",
    "allow_inter_group_intersection_objects_index",
    "allow_existing_intersection_all_objects",
    "allow_existing_intersection_objects_index",
    # The parts fluid_sim is stored in, which copies as the simulator's name.
    "fluid_sim_uuid",
    "fluid_sim_name",
    "active",
    "material_profile_path",
    "material_profile_selection",
    "material_preset_selection",
    "pin_profile_path",
    "pin_profile_selection",
    "velocity_object_selection",
    "collision_window_object_selection",
    "tet_object_selection",
    "pdrd_hinge_object_selection",
    "bend_ref_object_selection",
    "rest_shape_object_selection",
    "lock_translation_object_selection",
    "pdrd_hinge_visualize",
    "preview_velocity",
    "preview_lock_translation",
    "show_parameters",
    "show_overlay_color",
    "show_stats",
    "show_pin",
    "pin_overlay_size",
    "show_pdrd_hinge",
    "show_group",
    "pin_vertex_group_items",
    # Per-parameter locks. A lock is the DESTINATION artist's protection, not
    # part of a material, so neither a paste nor a preset may carry one. If it
    # did, pasting from an unlocked group would clear every protection on the
    # target, which is the opposite of what the padlock promises.
    *(f"lock_{_p}" for _p in _LOCKABLE_MATERIAL_PROPS),
})

# PinOperation ``show_*`` flags are viewport-only preview toggles; the
# remaining fields are the operation's semantic payload.
PIN_OP_CLIPBOARD_EXCLUDE = frozenset({
    "from_graph",
    "show_overlay",
    "show_vertex_spin",
    "show_max_towards_spin",
    "show_vertex_scale",
    "show_max_towards_scale",
})


def list_copyable_params(pg_instance_or_class, exclude=frozenset()):
    """Yield property identifiers on *pg_instance_or_class* that can be
    shuttled via ``setattr`` — scalar RNA types, minus anything in
    *exclude*. POINTER/COLLECTION properties are skipped because they
    need structural handling that plain attribute copy can't do.
    """
    bl_rna = getattr(pg_instance_or_class, "bl_rna", None)
    if bl_rna is None:
        return
    for prop in bl_rna.properties:
        name = prop.identifier
        if name in exclude:
            continue
        if prop.type not in _SCALAR_RNA_TYPES:
            continue
        if getattr(prop, "is_readonly", False):
            continue
        yield name


def material_param_applies(name: str, object_type: str) -> bool:
    """Paste-time filter: skip model-specific params whose prefix
    doesn't match the source's object_type so a SOLID→SHELL paste
    doesn't overwrite the shell_* side with SOLID's unused defaults.
    Shared params (no solid_/shell_/rod_ prefix) always apply.
    """
    if name.startswith("solid_"):
        return object_type == "SOLID"
    if name.startswith("shell_"):
        return object_type == "SHELL"
    if name.startswith("rod_"):
        return object_type == "ROD"
    if name.startswith("pdrd_"):
        return object_type == "PDRD"
    if name.startswith("sand_"):
        return object_type == "SAND"
    return True


def copy_scalar_props(src, dst, exclude=frozenset(), filter_fn=None):
    """Copy all scalar RNA props from *src* to *dst*. *filter_fn*, if
    given, is called with the property name and must return True for
    the prop to be copied. Float vectors (``array_length > 0``) are
    read as a tuple and assigned back as a tuple so Blender accepts
    them on both sides.
    """
    bl_rna = getattr(src, "bl_rna", None)
    if bl_rna is None:
        return
    for prop in bl_rna.properties:
        name = prop.identifier
        if name in exclude:
            continue
        if prop.type not in _SCALAR_RNA_TYPES:
            continue
        if getattr(prop, "is_readonly", False):
            continue
        if filter_fn is not None and not filter_fn(name):
            continue
        try:
            value = getattr(src, name)
            if prop.type == "FLOAT" and getattr(prop, "array_length", 0) > 0:
                value = tuple(value)
            setattr(dst, name, value)
        except Exception:
            # Some enums may have dynamic items that don't contain the
            # source's current value on the destination; skip rather
            # than abort the whole copy.
            continue
