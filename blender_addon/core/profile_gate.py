# File: profile_gate.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Whether a profile entry may be applied, judged whole before anything is
# written. Every load of an entry asks here: the panel's profile dropdowns
# (scene, material, pin, connection), their Reload buttons, the Python API's
# property setter and MCP load_profile, so a file one of them refuses the
# others refuse with the same words.
#
# An apply assigns one value after another, and Blender raises at the first
# it refuses (a string for a number, an enum identifier it lacks, a vector of
# another length), so a file another add-on version wrote stopped a load
# halfway: the values before that one applied, a schedule or a collider list
# cleared and half rebuilt. A number past a property's limit is stored as the
# limit with nothing said. Each value is judged against the property it lands
# on, nested ones included, before the first is written.

from __future__ import annotations

import sys

from ..i18n.text import iface_
from .profile import (
    _LEGACY_SCENE_PARAM_KEYS,
    _MATERIAL_PARAM_FIELDS,
    _OP_FIELDS,
    _RETIRED_PROFILE_KEY_DEFAULT,
    _RETIRED_PROFILE_KEYS,
    _SCENE_PARAM_FIELDS,
    _SSH_STATE_FIELDS,
    PROFILE_TYPE_MAP,
    ProfileFileError,
    _retired_type,
    load_profiles,
    pin_motion_refusal,
)

KINDS = ("SCENE", "MATERIAL", "PIN", "CONNECTION")

# TOML key -> property name, for the keys an apply writes with a plain
# assignment. A PIN entry's operations are the whole of that kind, rebuilt
# rather than assigned, which is why its map is empty.
FIELDS = {
    "SCENE": _SCENE_PARAM_FIELDS,
    "MATERIAL": _MATERIAL_PARAM_FIELDS,
    "PIN": {},
    "CONNECTION": _SSH_STATE_FIELDS,
}

# Every key an apply understands: the field maps, a scene entry's retired
# keys, dynamic parameters, invisible colliders and fluid simulators, a material entry's
# embedded pins, a pin entry's operations and a connection entry's server
# type.
RECOGNIZED = {
    "SCENE": (
        frozenset(_SCENE_PARAM_FIELDS)
        | frozenset(_LEGACY_SCENE_PARAM_KEYS)
        | frozenset({"dyn_params", "colliders", "fluid_sims"})
    ),
    "MATERIAL": frozenset(_MATERIAL_PARAM_FIELDS) | frozenset({"pins"}),
    "PIN": frozenset({"operations"}),
    "CONNECTION": (
        frozenset(_SSH_STATE_FIELDS)
        | frozenset(_RETIRED_PROFILE_KEYS)
        | frozenset({"type"})
    ),
}

CONTENTS = {
    "SCENE": (
        "the scene solver parameters, the dynamic parameter schedules, "
        "the invisible colliders and the fluid simulators"
    ),
    "MATERIAL": "one dynamics group's material parameters",
    "PIN": "the operations of one pin",
    "CONNECTION": "the solver host connection settings",
}

# Values an apply writes when a row leaves the key out, so a row is judged
# as it will be written. A dynamic parameter row without a param_type is
# written as "", which no parameter type is.
_DYN_ROW_DEFAULTS = {"param_type": ""}
_COLLIDER_ROW_DEFAULTS = {"collider_type": "WALL", "name": ""}
_KEYFRAME_ROW_DEFAULTS = {"frame": 1}


def assigned_values(kind: str, entry: dict) -> list[tuple[str, str, object]]:
    """(entry key, property name, value) for every key the apply assigns.

    A key outside this kind's field map addresses a structure the apply
    rebuilds rather than assigns, so it names no single property and is left
    out. A SCENE entry may spell a key by a retired name, and a CONNECTION
    entry may carry a retired path key; the apply reads each under the current
    name when the current one is absent, and the same renaming is done here.
    The pair keeps the name the entry uses, so a refusal names the key the
    user would edit.
    """
    fields = FIELDS[kind]
    assigned = []
    for key, value in entry.items():
        if kind == "SCENE" and key in _LEGACY_SCENE_PARAM_KEYS:
            current = _LEGACY_SCENE_PARAM_KEYS[key]
            if current not in entry:
                assigned.append((key, fields[current], value))
            continue
        if kind == "CONNECTION" and key in _RETIRED_PROFILE_KEYS:
            prop_name = _RETIRED_PROFILE_KEYS[key].get(
                sys.platform, _RETIRED_PROFILE_KEY_DEFAULT[key])
            if prop_name not in entry:
                assigned.append((key, prop_name, value))
            continue
        prop_name = fields.get(key)
        if prop_name is not None:
            assigned.append((key, prop_name, value))
    return assigned


def apply_target(kind: str, owner, group, pin_item):
    """The PropertyGroup this kind's field map is written onto."""
    if kind == "MATERIAL":
        return group
    if kind == "PIN":
        return pin_item
    return owner


def _value_refusal(prop, label: str, value) -> str | None:
    from ..mcp.rna_bindings import assignment_refusal, value_refusal

    return assignment_refusal(prop, label, value) or value_refusal(prop, label, value)


def _table_refusals(struct, table, label: str, keymap=None, defaults=None) -> list[str]:
    """Refusals for the values of *table* an apply assigns onto a *struct*.

    *keymap* is TOML key to property name; without one a key names the
    property itself, which is how the nested tables (dynamic parameter
    keyframes, colliders) are written. A key naming no plain property is
    left alone: the apply does not assign it either. *defaults* are the
    values the apply writes for a key the table leaves out.
    """
    if not isinstance(table, dict):
        return [f"{label} must be a table, got {table!r}"]
    refusals = []
    for key, value in {**(defaults or {}), **table}.items():
        prop_name = keymap.get(key) if keymap is not None else key
        prop = struct.properties.get(prop_name) if prop_name else None
        if prop is None or prop.type in ("POINTER", "COLLECTION") or prop.is_readonly:
            continue
        refusal = _value_refusal(prop, f"{label}.{key}", value)
        if refusal:
            refusals.append(refusal)
    return refusals


def _rows_refusals(struct, rows, label: str, keymap=None, nested=None,
                   defaults=None) -> list[str]:
    """Refusals for a list of tables, each assigned onto a new *struct* item,
    and for the list *nested* names inside each (its key and struct)."""
    if not isinstance(rows, list):
        return [f"{label} must be a list of tables, got {rows!r}"]
    refusals = []
    for i, row in enumerate(rows):
        where = f"{label}[{i}]"
        refusals += _table_refusals(struct, row, where, keymap, defaults)
        if nested is not None and isinstance(row, dict) and nested[0] in row:
            key, inner = nested
            refusals += _rows_refusals(
                inner, row[key], f"{where}.{key}", defaults=_KEYFRAME_ROW_DEFAULTS)
    return refusals


def _op_struct(group, pin_item):
    if pin_item is not None:
        return pin_item.bl_rna.properties["operations"].fixed_type
    if group is not None:
        return group.bl_rna.properties["pin_vertex_groups"].fixed_type \
            .properties["operations"].fixed_type
    return None


def value_refusals(kind: str, entry: dict, owner, group, pin_item, locked) -> list[str]:
    """Every value of *entry* its apply would refuse, or store clamped.

    A parameter in *locked* keeps its value and is not judged.
    """
    target = apply_target(kind, owner, group, pin_item)
    properties = target.bl_rna.properties
    refusals = []
    for key, prop_name, value in assigned_values(kind, entry):
        if prop_name in locked:
            continue
        refusal = _value_refusal(properties[prop_name], key, value)
        if refusal:
            refusals.append(refusal)
    if kind == "SCENE":
        dyn = properties["dyn_params"].fixed_type
        if "dyn_params" in entry:
            refusals += _rows_refusals(
                dyn, entry["dyn_params"], "dyn_params",
                nested=("keyframes", dyn.properties["keyframes"].fixed_type),
                defaults=_DYN_ROW_DEFAULTS)
        if "colliders" in entry:
            collider = properties["invisible_colliders"].fixed_type
            refusals += _rows_refusals(
                collider, entry["colliders"], "colliders",
                nested=("keyframes", collider.properties["keyframes"].fixed_type),
                defaults=_COLLIDER_ROW_DEFAULTS)
        if "fluid_sims" in entry:
            from ..models.fluid_sims import profile_refusals

            refusals += _rows_refusals(
                properties["fluid_sims"].fixed_type, entry["fluid_sims"], "fluid_sims")
            refusals += profile_refusals(entry["fluid_sims"])
    op_struct = _op_struct(group, pin_item)
    if kind == "PIN" and "operations" in entry:
        refusals += _rows_refusals(op_struct, entry["operations"], "operations", _OP_FIELDS)
    if kind == "MATERIAL" and "pins" in entry:
        pins = entry["pins"]
        if not isinstance(pins, dict):
            refusals.append(f"pins must be a table, got {pins!r}")
        else:
            for pin_key, pin in pins.items():
                if not isinstance(pin, dict):
                    refusals.append(f"pins.{pin_key} must be a table, got {pin!r}")
                elif "operations" in pin:
                    refusals += _rows_refusals(
                        op_struct, pin["operations"], f"pins.{pin_key}.operations",
                        _OP_FIELDS)
    if kind == "CONNECTION" and "type" in entry and not isinstance(entry["type"], str):
        refusals.append(f"type must be a name, got {entry['type']!r}")
    return refusals


def connection_lock_refusal() -> str | None:
    """Why a CONNECTION entry cannot be applied now, or None.

    Every entry an apply accepts writes the server type, which the panel (its
    profile row and its connection fields) and set_connection_settings lock
    while a connection is up.
    """
    from ..mcp.handlers.connection import _connection_setting_lock

    reason = _connection_setting_lock("server_type")
    if reason is None:
        return None
    return (
        f"A CONNECTION profile cannot be loaded now: {reason}. It "
        "would rewrite the server type and the settings of the "
        "connection in use, which the panel locks."
    )


def _schedule_refusals(scene) -> list[str]:
    """Why the curves a profile's keyframe lists replace cannot be replaced:
    Blender deletes and inserts no key on a locked, baked or linked curve."""
    from .scene_schedule import PARAM_FIELDS, param_curves

    out = []
    for param_type in PARAM_FIELDS:
        for curve in param_curves(scene, param_type):
            if (curve.lock or (curve.group is not None and curve.group.lock)
                    or len(curve.sampled_points)
                    or getattr(curve.id_data, "library", None) is not None):
                out.append(
                    f"The F-curve of '{curve.data_path}' is locked, baked to "
                    "samples or linked from another .blend, so the profile's "
                    "keyframe list cannot replace it.")
    return out


def entry_refusal(kind: str, name: str, absolute: str, entry, owner, group,
                  pin_item, scene) -> str | None:
    """Why the profile entry *name* of the file *absolute* cannot be applied
    whole, or None. Nothing is written either way."""
    from ..models.groups import get_addon_data
    from ..models.material_locks import locked_props

    if not isinstance(entry, dict):
        return f"{absolute} holds '{name}' as {entry!r}, not an [entry] table."
    recognized = RECOGNIZED[kind]
    if not any(key in recognized for key in entry):
        return (
            f"Profile '{name}' carries none of the keys a {kind} profile is "
            f"made of, which are {CONTENTS[kind]}. Its keys are "
            f"{', '.join(sorted(entry))}, so it was probably saved under a "
            "different kind."
        )
    locked = locked_props(group) if kind == "MATERIAL" else set()
    past = value_refusals(kind, entry, owner, group, pin_item, locked)
    if past:
        return f"{kind} profile '{name}' from {absolute} was not applied: " + " ".join(past)
    if kind == "PIN" and "operations" in entry:
        refusal = pin_motion_refusal(
            pin_item, [op.get("op_type") for op in entry["operations"]])
        if refusal is not None:
            return f"{refusal}. Nothing was loaded."
    if kind in ("SCENE", "MATERIAL", "PIN"):
        from .direction_pairs import profile_refusals

        state = get_addon_data(scene).state
        refusals = [r for r in profile_refusals(
            kind, entry, scene, state, _op_struct(group, pin_item)) if r]
        if kind == "SCENE" and "dyn_params" in entry:
            refusals.extend(_schedule_refusals(scene))
        if refusals:
            return " ".join(refusals) + " Nothing was written."
    if kind == "PIN" and "operations" in entry:
        from .center_vertex import ops_data_refusals, pin_object

        obj = pin_object(pin_item)
        refusals = [] if obj is None else ops_data_refusals(
            entry["operations"], _op_struct(group, pin_item), obj,
            iface_("The profile's pin"))
        if refusals:
            return " ".join(refusals) + " Nothing was written."
    if kind == "MATERIAL" and "pins" in entry:
        from .center_vertex import embedded_pins_refusals

        refusals = embedded_pins_refusals(
            entry["pins"], group, _op_struct(group, pin_item))
        if refusals:
            return " ".join(refusals) + " Nothing was written."
    if kind == "CONNECTION":
        type_str = entry.get("type", "")
        if PROFILE_TYPE_MAP.get(type_str) is None and _retired_type(type_str) is None:
            return (
                "The entry names no server type this addon knows, so no "
                "connection setting was written. Its 'type' key has to be one of "
                f"{', '.join(PROFILE_TYPE_MAP)}."
            )
    return None


def selection_refusal(kind: str, owner, absolute: str, name: str, scene):
    """(entry, None) when the panel may apply the entry *name* of the file
    *absolute* onto *owner* (the scene state, a dynamics group or the
    connection settings), else (None, why). Nothing is written either way.

    A PIN entry goes to the group's selected pin, which is what its
    dropdown applies to.
    """
    if kind == "CONNECTION":
        refusal = connection_lock_refusal()
        if refusal is not None:
            return None, refusal
    group = owner if kind in ("MATERIAL", "PIN") else None
    pin_item = None
    if kind == "PIN":
        # The panel draws no pin profile row for these groups, and MCP
        # load_profile and save_profile refuse them; the operators and the
        # dropdown, which a script reaches, refuse them too.
        from ..models.groups import rigid_pin_refusal, static_pin_refusal

        refusal = static_pin_refusal(owner) or rigid_pin_refusal(owner, iface_("operation profile"))
        if refusal is not None:
            return None, refusal
        index = owner.pin_vertex_groups_index
        if not 0 <= index < len(owner.pin_vertex_groups):
            return None, (
                "No pin is selected in this group, so a PIN profile has no "
                "pin to apply to. Select a pin first."
            )
        pin_item = owner.pin_vertex_groups[index]
    try:
        entries = load_profiles(absolute)
    except ProfileFileError as e:
        return None, str(e)
    if name not in entries:
        return None, (
            f"{absolute} holds no profile named '{name}'. It holds "
            f"{', '.join(entries) or 'none'}."
        )
    entry = entries[name]
    refusal = entry_refusal(kind, name, absolute, entry, owner, group, pin_item, scene)
    if refusal is not None:
        return None, refusal
    return entry, None


def apply_entry(kind: str, entry: dict, owner, group, pin_item) -> list[str]:
    """Write a profile entry that ``entry_refusal`` passed.

    Returns the embedded pins a MATERIAL entry left alone.
    """
    from .profile import (
        apply_material_profile,
        apply_pin_operations,
        apply_profile,
        apply_scene_profile,
    )

    if kind == "SCENE":
        apply_scene_profile(entry, owner)
        return []
    if kind == "MATERIAL":
        return apply_material_profile(entry, group)
    if kind == "PIN":
        apply_pin_operations(entry, pin_item)
        return []
    apply_profile(entry, owner)
    return []
