# File: handlers/presets.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""MCP handlers for material presets, parameter profiles, and the clipboards.

A PRESET is bundled with the addon and read only. ``presets/materials.toml``
holds one table per material, carrying physically grounded parameters for a
fabric or a soft solid, plus an ``object_type`` that decides which groups may
take it and a ``description`` for the dropdown. Applying one writes material
parameters onto a group and nothing else: it never changes the group's Type,
and it never overwrites a parameter the artist has locked.

A PROFILE is the artist's own TOML file, written by the addon from the current
settings and applied back later. There are four kinds, and each binds a file
path plus a selected entry onto a different PropertyGroup:

- SCENE reads the solver parameters, the dynamic parameter schedules and the
  invisible colliders off the scene state.
- MATERIAL reads one dynamics group's material parameters.
- PIN reads the operations of one pin.
- CONNECTION reads the solver host connection settings.

They differ only in what they read and where the binding lives, so one set of
tools takes the kind as an argument. The file format is shared: a TOML table
per entry, several entries per file.

Removing an entry from a profile file has no path in the addon, so no tool
here does it; ``clear_profile_path`` unbinds the file from the scene, which is
what the panel's Clear button does, and leaves the file untouched.
"""

import contextlib
import math
import os
from typing import Literal

import bpy  # pyright: ignore

from ...core.material_presets import (
    # The same set the apply skips, imported so this module's report of what a
    # preset writes cannot disagree with what it actually wrote.
    _SKIP_KEYS,
    load_material_presets,
)
from ...core.material_presets import (
    apply_material_preset as apply_preset_to_group,
)
from ...core.param_introspect import (
    MATERIAL_CLIPBOARD_EXCLUDE,
    list_copyable_params,
)
from ...core.profile import (
    ProfileFileError,
    load_profiles,
    pin_motion_refusal,
    read_connection_profile,
    read_material_profile,
    read_pin_operations,
    read_scene_profile,
    save_profile_entry,
)
from ...core.profile_gate import (
    CONTENTS,
    FIELDS,
    RECOGNIZED,
    apply_target,
    assigned_values,
    connection_lock_refusal,
    entry_refusal,
)
from ...core.profile_gate import apply_entry as apply_gated_entry
from ...core.selected_row import selected_row
from ...core.uuid_registry import get_object_uuid
from ...models.groups import (
    decode_vertex_group_identifier,
    get_addon_data,
    parse_pin_identifier,
)
from ...models.intersection_allowances import unoffered_switch_refuses_value
from ...models.material_locks import locked_props
from ...ui.dynamics.profile_ops import material_clipboard_names
from ...ui.dynamics.velocity_keyframe_ops import clipboard_spin_refusal
from ..decorators import MCPError, group_handler, mcp_handler
from ..undo_steps import mark_written
from .group import get_active_group_by_uuid_helper, get_group_index_by_uuid

# The bundled library, named in every refusal that involves it so a caller
# knows which file to look at.
_PRESET_FILE = "presets/materials.toml"

# Each profile kind: where its binding lives, which operator clears it, what
# it reads, and which entry keys its apply function understands.
#
# ``recognized``, ``fields`` and ``contents`` are core/profile_gate.py's,
# which the panel's dropdowns and Reload buttons judge an entry by too, so a
# key this module reports as ignored really is one the apply drops and a
# refusal reads the same from either side.
_PROFILE_KINDS = {
    "SCENE": {
        "path_prop": "scene_profile_path",
        "selection_prop": "scene_profile_selection",
        "clear_operator": "scene.clear_scene_profile",
        "needs_group": False,
        "needs_pin": False,
        "contents": CONTENTS["SCENE"],
        "recognized": RECOGNIZED["SCENE"],
        "fields": FIELDS["SCENE"],
    },
    "MATERIAL": {
        "path_prop": "material_profile_path",
        "selection_prop": "material_profile_selection",
        "clear_operator": "object.clear_material_profile",
        "needs_group": True,
        "needs_pin": False,
        "contents": CONTENTS["MATERIAL"],
        "recognized": RECOGNIZED["MATERIAL"],
        "fields": FIELDS["MATERIAL"],
    },
    "PIN": {
        "path_prop": "pin_profile_path",
        "selection_prop": "pin_profile_selection",
        "clear_operator": "object.clear_pin_profile",
        "needs_group": True,
        "needs_pin": True,
        "contents": CONTENTS["PIN"],
        "recognized": RECOGNIZED["PIN"],
        "fields": FIELDS["PIN"],
    },
    "CONNECTION": {
        "path_prop": "profile_path",
        "selection_prop": "profile_selection",
        "clear_operator": "ssh.clear_profile",
        "needs_group": False,
        "needs_pin": False,
        "contents": CONTENTS["CONNECTION"],
        "recognized": RECOGNIZED["CONNECTION"],
        "fields": FIELDS["CONNECTION"],
    },
}

# The dropdowns use this identifier for "no profile selected", so an entry
# carrying it as a name could not be selected once saved.
_NO_SELECTION = "NONE"


# ---------------------------------------------------------------------------
# Scene and RNA access
# ---------------------------------------------------------------------------


def _scene():
    """The active scene, or a refusal."""
    scene = bpy.context.scene
    if scene is None:
        raise MCPError("No active Blender scene")
    return scene


def _object_group_properties():
    """The RNA properties of a dynamics group.

    Read off the registered class, so what a preset key is checked against is
    what Blender will accept when the value is written.
    """
    from ...ui.object_group import ObjectGroup

    return ObjectGroup.bl_rna.properties


def _plain(value):
    """An RNA value as JSON can carry it.

    A vector property reads back as a Blender array rather than a list, and a
    result carrying one cannot be serialized.
    """
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if hasattr(value, "__len__"):
        return [_plain(item) for item in value]
    return value


def _matches(current, wanted) -> bool:
    """Whether a property now holds the value a preset asked for.

    Float properties are 32 bit, so a decimal from the TOML file is stored as
    the nearest float32 and an exact comparison would report every float as
    refused.
    """
    if isinstance(wanted, list | tuple):
        current = list(current) if hasattr(current, "__len__") else [current]
        if len(current) != len(wanted):
            return False
        return all(
            _matches(now, asked)
            for now, asked in zip(current, wanted, strict=True)
        )
    if isinstance(wanted, bool) or isinstance(current, bool):
        return bool(current) is bool(wanted)
    if isinstance(wanted, int | float) and isinstance(current, int | float):
        return math.isclose(float(current), float(wanted), rel_tol=1e-6, abs_tol=1e-9)
    return current == wanted


def _describe_refused(refused: list[tuple[str, object, object]]) -> str:
    """Name each property that did not take a value, and both values.

    A property that will not take a value stores something else instead, a
    number clamped into its range or the value it already held, and reports
    nothing. What it holds now is the measurement a caller can act on, so it
    is named beside what was asked for.
    """
    return ", ".join(
        f"{name} asked for {asked!r} and holds {current!r}"
        for name, asked, current in sorted(refused, key=lambda item: item[0])
    )


def _run_operator(operator, name: str, **properties):
    """Run a UI operator and refuse unless it reports FINISHED.

    ``EXEC_DEFAULT`` skips the confirm and file select flow, which needs a
    window an MCP call does not have. An operator that refuses its own
    preconditions returns CANCELLED, and reporting that as success would hide
    a scene that was never changed.
    """
    result = operator("EXEC_DEFAULT", **properties)
    if "FINISHED" not in result:
        raise MCPError(
            f"Operator {name} returned {sorted(result)} rather than FINISHED, "
            "so nothing was changed."
        )
    return result


def _refresh_viewport(overlays: bool):
    """Redraw the panels, and rebuild the overlays when values behind them moved."""
    from ...core.utils import redraw_all_areas

    if overlays:
        from ...models.groups import invalidate_overlays

        invalidate_overlays()
    redraw_all_areas(bpy.context)


# ---------------------------------------------------------------------------
# Material presets
# ---------------------------------------------------------------------------


def _preset_library() -> dict:
    """Every bundled preset, or a refusal naming the file."""
    presets = load_material_presets()
    if not presets:
        raise MCPError(
            f"The bundled preset library {_PRESET_FILE} holds no preset. It "
            "ships with the addon, so an empty result means the file is "
            "missing from the installed extension or is not valid TOML."
        )
    return presets


def _object_type_identifiers() -> list[str]:
    """The group Type values, read from the RNA rather than restated here."""
    return [
        item.identifier
        for item in _object_group_properties()["object_type"].enum_items
    ]


def _preset_parameters(preset: dict) -> tuple[dict, list[str]]:
    """Split a preset table into the parameters it writes and its stray keys.

    ``object_type`` and ``description`` classify the preset, and the rest of
    the skip set is group identity and UI state, so none of them is a material
    parameter. A key that names no group property is written by nothing and is
    reported separately: the apply drops it in silence.
    """
    properties = _object_group_properties()
    parameters = {}
    unknown = []
    for key, value in preset.items():
        if key in _SKIP_KEYS:
            continue
        if key not in properties:
            unknown.append(key)
            continue
        parameters[key] = value
    return parameters, unknown


@mcp_handler
def list_material_presets(object_type: str | None = None):
    """List the bundled material presets and the parameters each one writes.

    A preset carries an object_type that decides which groups may take it: a
    SHELL group is offered the fabrics and a SOLID group the soft solids, and
    apply_material_preset refuses a mismatch. A Type the library ships no
    preset for gives an empty list rather than an error, so an empty result is
    an answer and not a failure.

    'parameters' is what applying the preset writes, keyed by group property
    name. 'unknown_keys' names any key in the preset table that matches no
    group property; those are written by nothing, and a non-empty list is a
    defect in the bundled file rather than something a caller can act on.

    Args:
        object_type: Group Type to filter by, one of SOLID, SHELL, ROD,
            STATIC, PDRD, SAND. Omit to list every preset.
    """
    if object_type is not None:
        valid = _object_type_identifiers()
        if object_type not in valid:
            raise MCPError(
                f"Unknown object_type '{object_type}'. Valid types are "
                f"{', '.join(valid)}."
            )
    presets = []
    for name, preset in _preset_library().items():
        preset_type = preset.get("object_type", "")
        if object_type is not None and preset_type != object_type:
            continue
        parameters, unknown = _preset_parameters(preset)
        presets.append(
            {
                "name": name,
                "object_type": preset_type,
                "description": preset.get("description", ""),
                "parameters": {key: _plain(v) for key, v in parameters.items()},
                "parameter_count": len(parameters),
                "unknown_keys": unknown,
            }
        )
    return {
        "presets": presets,
        "preset_count": len(presets),
        "object_type_filter": object_type,
        "source": _PRESET_FILE,
    }


@group_handler
def apply_material_preset(group_uuid: str, preset_name: str):
    """Write a bundled material preset's parameters onto a dynamics group.

    The preset's object_type has to match the group's Type. Applying one never
    changes the Type, so a fabric preset on a SOLID group would write shell
    parameters that group's elements never read, and it is refused instead.
    Use set_group_type first, or pick a preset for the Type the group has.

    A parameter the group has locked keeps its value, which is what the
    padlock beside it promises against the tools that overwrite a whole group
    at once. Locked parameters are reported under 'kept_locked'. A written
    parameter that carries keyframes is also listed under 'keyframed': the
    solve follows its keyframes, not the preset's value.

    'written' reports every parameter that now carries the preset's value,
    including any that already did. A parameter whose property did not take
    the preset's value leaves the group holding part of the preset and raises,
    naming the value asked for and the value the group now holds.

    Args:
        group_uuid: UUID of the group to write the preset onto.
        preset_name: Preset name as reported by list_material_presets.
    """
    group = get_active_group_by_uuid_helper(group_uuid)
    library = _preset_library()
    preset = library.get(preset_name)
    if preset is None:
        available = [
            name
            for name, entry in library.items()
            if entry.get("object_type") == group.object_type
        ]
        offer = (
            f"Presets for a {group.object_type} group: {', '.join(available)}."
            if available
            else f"No bundled preset targets a {group.object_type} group."
        )
        raise MCPError(f"Unknown material preset '{preset_name}'. {offer}")

    preset_type = preset.get("object_type", "")
    if preset_type != group.object_type:
        raise MCPError(
            f"Preset '{preset_name}' targets a {preset_type} group, and group "
            f"'{group.name}' is {group.object_type}. Applying a preset never "
            "changes the Type: call set_group_type first, or pick a preset "
            "list_material_presets reports for this Type."
        )

    parameters, unknown = _preset_parameters(preset)
    locked = locked_props(group)
    if not apply_preset_to_group(preset_name, group):
        raise MCPError(
            f"The preset library no longer holds '{preset_name}'; it was read "
            "back as missing between the lookup and the apply."
        )

    written = {}
    kept_locked = []
    refused = []
    for key, value in parameters.items():
        if key in locked:
            kept_locked.append(key)
            continue
        current = getattr(group, key)
        if _matches(current, value):
            written[key] = _plain(current)
        else:
            refused.append((key, _plain(value), _plain(current)))

    _refresh_viewport(overlays=True)

    if refused:
        raise MCPError(
            f"Preset '{preset_name}' wrote {len(written)} of its "
            f"parameters onto group '{group.name}' and {len(refused)} did "
            "not take the value the preset names, so the group holds part "
            f"of the preset: {_describe_refused(refused)}. The property "
            f"behind each one did not accept the value {_PRESET_FILE} "
            "carries, which can be a value outside the range the property "
            "enforces, an enum identifier it does not offer, or a value of "
            "the wrong type. Nothing in the apply distinguishes the three, "
            "so this refusal does not pick one."
        )

    return {
        "message": (
            f"Applied preset '{preset_name}' to group '{group.name}', writing "
            f"{len(written)} parameters"
        ),
        "group_uuid": group_uuid,
        "preset_name": preset_name,
        "object_type": group.object_type,
        "written": written,
        "written_count": len(written),
        "kept_locked": sorted(kept_locked),
        "keyframed": sorted(_keyframed(group, written)),
        "unknown_keys": unknown,
    }


# ---------------------------------------------------------------------------
# Profile resolution
# ---------------------------------------------------------------------------


def _check_kind(kind: str) -> str:
    """The profile kind as this module spells it, or a refusal."""
    normalized = kind.strip().upper()
    if normalized not in _PROFILE_KINDS:
        raise MCPError(
            f"Unknown profile kind '{kind}'. Valid kinds are "
            f"{', '.join(_PROFILE_KINDS)}."
        )
    return normalized


def _binder(kind: str) -> str:
    """What a refusal calls the thing this kind's file path is bound to.

    MATERIAL and PIN store their path on one dynamics group and the other two
    on the scene, so a message that says "the scene" for all four names the
    wrong place for two of them.
    """
    return "this group" if _PROFILE_KINDS[kind]["needs_group"] else "this scene"


def _resolve_owner(kind: str, group_uuid: str | None):
    """The PropertyGroup holding this kind's file path, and its group.

    MATERIAL and PIN bind their file to one dynamics group, so both need a
    group_uuid and the other two kinds refuse one: a group named on a SCENE or
    CONNECTION call is a caller mistake, and ignoring it would report success
    for a call that addressed something else.
    """
    spec = _PROFILE_KINDS[kind]
    if spec["needs_group"]:
        if group_uuid is None:
            raise MCPError(
                f"A {kind} profile belongs to one dynamics group, so "
                "group_uuid is required. Call get_active_groups for the "
                "groups in the scene."
            )
        group = get_active_group_by_uuid_helper(group_uuid)
        return group, group
    if group_uuid is not None:
        raise MCPError(
            f"A {kind} profile is not per group, so group_uuid is not "
            "accepted. Drop it, or pass kind MATERIAL or PIN."
        )
    addon_data = get_addon_data(_scene())
    if kind == "SCENE":
        return addon_data.state, None
    return addon_data.ssh_state, None


def _refuse_locked_connection_profile(kind: str, done: str) -> None:
    """Refuse a CONNECTION Save or Clear where the panel greys its profile
    row: while a connection is up or being made."""
    if kind != "CONNECTION":
        return
    from .connection import _connection_setting_lock

    reason = _connection_setting_lock("server_type")
    if reason is not None:
        raise MCPError(f"A CONNECTION profile cannot be {done} now: {reason}")


def _resolve_pin_item(group, vertex_group_identifier: str):
    """(pin item, row index) for a pin of `group`, matched by object UUID.

    Identity is the object's UUID plus the vertex group name, never the
    display name, so a renamed object still resolves to its own pin.
    """
    obj_name, vg_name = parse_pin_identifier(vertex_group_identifier, MCPError)
    obj = bpy.data.objects.get(obj_name)
    if obj is None:
        raise MCPError(f"Object '{obj_name}' not found in the scene")
    obj_uuid = get_object_uuid(obj)
    if not obj_uuid:
        raise MCPError(
            f"Object '{obj_name}' carries no UUID, so no pin can be matched "
            "to it"
        )
    for index, item in enumerate(group.pin_vertex_groups):
        if item.object_uuid != obj_uuid:
            continue
        _, item_vg = decode_vertex_group_identifier(item.name)
        if item_vg == vg_name:
            return item, index
    raise MCPError(
        f"Pin '{obj_name}::{vg_name}' not found in group '{group.name}'. Call "
        "list_pins for the pins it carries."
    )


def _resolve_pin_argument(kind: str, group, vertex_group_identifier: str | None):
    """The pin a PIN profile reads or writes, or (None, None) for the rest."""
    if not _PROFILE_KINDS[kind]["needs_pin"]:
        if vertex_group_identifier is not None:
            raise MCPError(
                f"A {kind} profile does not address a pin, so "
                "vertex_group_identifier is not accepted. Drop it, or pass "
                "kind PIN."
            )
        return None, None
    if vertex_group_identifier is None:
        raise MCPError(
            "A PIN profile holds the operations of one pin, so "
            "vertex_group_identifier is required, in "
            "'object::vertex_group' form, as list_pins reports it. Call list_pins for the "
            "pins the group carries."
        )
    _refuse_rigid_pin(group, "operation profile")
    return _resolve_pin_item(group, vertex_group_identifier)


def _refuse_rigid_pin(group, what: str) -> None:
    """Refuse a pin route the panel of a STATIC or rigid (PDRD) group does not
    draw."""
    from ...models.groups import rigid_pin_refusal, static_pin_refusal

    refusal = static_pin_refusal(group) or rigid_pin_refusal(group, what)
    if refusal is not None:
        raise MCPError(refusal)


def _check_entry_name(name: str) -> str:
    """The entry name to write, or a refusal."""
    from ...core.profile import profile_entry_refusal

    if not isinstance(name, str) or not name.strip():
        raise MCPError(
            "name must be a non-empty string naming the entry to write. Each "
            "profile file holds several entries, one TOML table per name."
        )
    stripped = name.strip()
    # The panel's Save dialogs strip and ask the same function.
    refusal = profile_entry_refusal(stripped)
    if refusal:
        raise MCPError(refusal)
    return stripped


def _resolve_path(kind: str, owner, path: str | None) -> tuple[str, str]:
    """(path as the binding stores it, path on disk) for this call.

    The addon stores the path the artist chose, which may be a '//' path
    relative to the .blend or carry a '~'. Both are resolved here, and a path
    that still is not absolute afterwards is refused: it would be read
    relative to whatever directory Blender was started in, which is not
    something a caller can predict.
    """
    spec = _PROFILE_KINDS[kind]
    # A '~' the caller passes is expanded before it is bound: the panel's
    # profile row asks the disk for the bound path without expanding one, so
    # a bound '~/p.toml' read as a file that is not there.
    if path is not None and not path.strip():
        raise MCPError(
            "path is empty; leave it out to use the file the scene binds, or "
            "name a file"
        )
    stored = (
        getattr(owner, spec["path_prop"]) if path is None
        else os.path.expanduser(path)
    )
    if not stored:
        raise MCPError(
            f"No {kind} profile file is bound to {_binder(kind)}, so there is "
            "nothing to read. Pass 'path' to name a file; saving to it binds "
            "it for later calls."
        )
    absolute = os.path.expanduser(bpy.path.abspath(stored))
    if not os.path.isabs(absolute):
        raise MCPError(
            f"'{stored}' does not resolve to an absolute path. A '//' path is "
            "relative to the .blend file and needs one that has been saved; "
            "otherwise pass an absolute path."
        )
    return stored, absolute


def _read_file(absolute: str) -> tuple[dict, list[str]]:
    """(entries, keys that are not entries) of a profile file, or a refusal.

    An entry is a TOML table. A scalar written at the top level of the file is
    not one, and is reported rather than offered as an entry that would fail
    on use.
    """
    if not os.path.isfile(absolute):
        raise MCPError(f"No profile file at {absolute}")
    try:
        raw = load_profiles(absolute)
    except ProfileFileError as e:
        raise MCPError(str(e)) from e
    if not raw:
        raise MCPError(
            f"{absolute} holds no profile entry. Check that it holds at "
            "least one [entry] table."
        )
    entries = {key: value for key, value in raw.items() if isinstance(value, dict)}
    others = [key for key in raw if key not in entries]
    if not entries:
        raise MCPError(
            f"{absolute} holds no [entry] table; its top level carries only "
            f"{', '.join(others)}."
        )
    return entries, others


def _select_entry(owner, spec: dict, stored_path: str, name: str):
    """Point the panel's file path and dropdown at the entry just used.

    The path is set first: the dropdown reads its items out of the bound file,
    so a name set before the path would not be among them. Setting the
    selection re-applies the entry through the property's own update callback,
    which is the same work the caller just asked for.
    """
    from ...ui.profile_selection import reported_by_caller, row_refusal

    setattr(owner, spec["path_prop"], stored_path)
    with reported_by_caller():
        setattr(owner, spec["selection_prop"], name)
    refusal = row_refusal(owner, spec["selection_prop"])
    if refusal is not None:
        raise MCPError(refusal)


def _keyframed(target, prop_names) -> set:
    """Which of *prop_names* on *target* carry keyframes, so the solve follows
    the curve rather than the value just written."""
    from ...core.utils import get_id_fcurves

    paths = {fcurve.data_path for fcurve in get_id_fcurves(target.id_data)}
    # One path lookup for the target: Blender's path_from_id searches every
    # collection of the add-on's state, so asking it once per name is a
    # multiple of 70 ms with thousands of merge pairs.
    base = target.path_from_id()
    return {name for name in prop_names if f"{base}.{name}" in paths}


def _current_selection(owner, spec: dict) -> str | None:
    """The entry the panel has selected, or None when it has none."""
    selection = getattr(owner, spec["selection_prop"])
    return None if selection == _NO_SELECTION else selection


def _read_entry(kind: str, owner, group, pin_item) -> dict:
    """The current settings this kind of profile saves.

    A material entry carries the group's own parameters and no pins. The read
    that also embeds the operations of every pin in the group nests a table
    inside the entry, and the addon's TOML writer has no rule for a nested
    table: it emits the Python repr, which does not parse, so the whole file
    stops being readable. A PIN profile is how a pin's operations are saved.
    """
    if kind == "SCENE":
        return read_scene_profile(owner)
    if kind == "MATERIAL":
        return read_material_profile(group)
    if kind == "PIN":
        return read_pin_operations(pin_item)
    return read_connection_profile(owner)


def _apply_entry(kind: str, entry: dict, owner, group, pin_item) -> list[str]:
    """Write a profile entry back onto the scene.

    Returns the embedded pins a MATERIAL entry left alone.
    """
    return apply_gated_entry(kind, entry, owner, group, pin_item)


# ---------------------------------------------------------------------------
# Profiles
# ---------------------------------------------------------------------------


@mcp_handler
def list_profiles(
    kind: Literal[tuple(_PROFILE_KINDS)],
    group_uuid: str | None = None,
    path: str | None = None,
):
    """List the entries of a profile file, for one of the four profile kinds.

    A profile file holds several entries, one TOML table per name, and the
    scene binds one file and one selected entry per kind. With no 'path' the
    bound file is read, and a kind with no file bound is refused rather than
    reported as empty.

    MATERIAL and PIN bind their file to a dynamics group, so both need
    group_uuid; SCENE and CONNECTION refuse one.

    'unrecognized_keys' names keys of an entry that this kind's apply drops,
    which is what an entry saved under a different kind looks like from here.
    'path' is the file as given or stored, 'absolute_path' where it resolves
    and 'bound_path' the file the scene binds for the kind; 'selected_entry'
    is the entry the panel has selected (null for none) and
    'non_entry_keys' the top-level keys of the file that are not entries.

    Args:
        kind: SCENE, MATERIAL, PIN or CONNECTION.
        group_uuid: UUID of the group the file is bound to, for MATERIAL and
            PIN.
        path: Profile file to read instead of the bound one. Absolute, or
            '//' relative to a saved .blend; a leading '~' is
            expanded before the path is bound.
    """
    kind = _check_kind(kind)
    spec = _PROFILE_KINDS[kind]
    owner, _group = _resolve_owner(kind, group_uuid)
    stored, absolute = _resolve_path(kind, owner, path)
    entries, non_entry_keys = _read_file(absolute)
    recognized = spec["recognized"]
    listed = []
    for name, entry in entries.items():
        unrecognized = sorted(key for key in entry if key not in recognized)
        listed.append(
            {
                "name": name,
                "key_count": len(entry),
                "recognized_key_count": len(entry) - len(unrecognized),
                "unrecognized_keys": unrecognized,
            }
        )
    return {
        "kind": kind,
        "path": stored,
        "absolute_path": absolute,
        "bound_path": getattr(owner, spec["path_prop"]),
        "selected_entry": _current_selection(owner, spec),
        "profiles": listed,
        "profile_count": len(listed),
        "non_entry_keys": non_entry_keys,
        "contents": spec["contents"],
    }


@mcp_handler
def save_profile(
    kind: Literal[tuple(_PROFILE_KINDS)],
    name: str,
    group_uuid: str | None = None,
    vertex_group_identifier: str | None = None,
    path: str | None = None,
):
    """Save current settings as a named entry in a profile file.

    Each kind reads a different part of the scene: SCENE the solver
    parameters, the dynamic parameter schedules and the invisible colliders;
    MATERIAL one group's material parameters, and no pins; PIN the operations
    of one pin; CONNECTION the solver host settings. MATERIAL and PIN need
    group_uuid, and PIN also needs vertex_group_identifier.

    An entry that already carries this name is replaced, and the result says
    so under 'replaced_existing_entry'. Every other entry in the file is kept.
    A file whose top level carries a key outside an [entry] table is refused
    before anything is written, because the writer emits entry tables only;
    edit such a file by hand first.

    An entry does not hold every setting. A SCENE entry leaves out World
    Scaling, Take Unit Scale from Scene and fix_xz, which are sizes in the
    scene's own units, the Save Checkpoints list and the force fields. A
    MATERIAL entry leaves out a SAND group's grain radius, the material maps
    and the padlocks. 'entry_keys' lists what was stored.

    With no 'path' the file already bound is written, which for MATERIAL and
    PIN is the file bound to the group and for SCENE and CONNECTION the file
    bound to the scene; passing one writes that file and binds it, which is
    what the panel's Save button does with a file it was just given. The file
    and the entry become the selection the panel shows.

    A CONNECTION save is refused while a connection is up or being made, as
    the panel greys its profile row then.

    Args:
        kind: SCENE, MATERIAL, PIN or CONNECTION.
        name: Entry name to write, without its surrounding spaces. An entry
            named NONE is refused, since that identifier means "no profile"
            in the dropdowns, as is one holding a line break, a control
            character or a bidirectional control, as the panel's Save does.
        group_uuid: UUID of the group to read, for MATERIAL and PIN.
        vertex_group_identifier: Pin to read, for PIN, as list_pins
            reports it ('object::vertex_group', or '[object][vertex_group]'
            when a name holds '::'). The pin also
            becomes the one selected in the panel, which is how the pin
            profile picker addresses a pin.
        path: Profile file to write instead of the bound one. Absolute, or
            '//' relative to a saved .blend; a leading '~' is
            expanded before the path is bound.
    """
    kind = _check_kind(kind)
    _refuse_locked_connection_profile(kind, "saved")
    spec = _PROFILE_KINDS[kind]
    entry_name = _check_entry_name(name)
    owner, group = _resolve_owner(kind, group_uuid)
    pin_item, pin_index = _resolve_pin_argument(kind, group, vertex_group_identifier)
    stored, absolute = _resolve_path(kind, owner, path)

    existing = {}
    # A file that exists and holds no bytes is a first save into it, not a
    # file that cannot be read: load_profiles answers {} for both, so the
    # size on disk is what separates them. A file of zero bytes carries no
    # entry to keep and no key to refuse, so neither check runs on one.
    if os.path.isfile(absolute) and os.path.getsize(absolute) > 0:
        existing, non_entry_keys = _read_file(absolute)
        if non_entry_keys:
            held = f"{len(existing)} " + (
                "entry" if len(existing) == 1 else "entries"
            )
            raise MCPError(
                f"{absolute} carries {', '.join(non_entry_keys)} at its top "
                "level, outside any [entry] table, and nothing was written. "
                "The addon's TOML writer emits one [entry] table per profile "
                f"and cannot keep a top-level key beside the {held} the file "
                "holds. Move those keys into an entry table or remove them by "
                "hand first, or pass 'path' to save into another file."
            )
    entry = _read_entry(kind, owner, group, pin_item)
    try:
        save_profile_entry(absolute, entry_name, entry)
    except ProfileFileError as e:
        raise MCPError(str(e)) from e
    except OSError as e:
        # A folder or a read-only file at the path, no folder to hold it, or
        # a write the system refused: the old file, if any, is as it was.
        raise MCPError(f"{e}; nothing was written") from e

    if pin_index is not None:
        # The pin dropdown applies to the selected pin, so the pin this call
        # named becomes the selected one before the selection is set.
        group.pin_vertex_groups_index = pin_index
    # Bound as the panel's Save binds it, without applying the entry back:
    # applying rebuilt the colliders or the pin's operations from the file
    # and reset what an entry does not carry.
    from ...ui.profile_selection import bind_saved

    bind_saved(owner, spec["selection_prop"], stored, entry_name)
    _refresh_viewport(overlays=kind != "CONNECTION")

    return {
        "message": f"Saved {kind} profile '{entry_name}' to {absolute}",
        "kind": kind,
        "name": entry_name,
        "path": stored,
        "absolute_path": absolute,
        "entry_keys": sorted(entry),
        "entry_key_count": len(entry),
        "replaced_existing_entry": entry_name in existing,
        "profile_count": len(load_profiles(absolute)),
    }


@mcp_handler
def load_profile(
    kind: Literal[tuple(_PROFILE_KINDS)],
    name: str,
    group_uuid: str | None = None,
    vertex_group_identifier: str | None = None,
    path: str | None = None,
):
    """Apply a named entry from a profile file onto the scene.

    The entry overwrites every setting its kind covers, so a MATERIAL entry
    replaces the group's material parameters, including its Type and, when the
    entry embeds pins, the operations of the pins it names. A parameter the
    group has locked keeps its value, as it does against a preset and a paste;
    those are reported under 'kept_locked'. Operations never replace those of
    a keyframed or captured pin, and never come from one: a PIN load is
    refused, and an embedded pin is kept and listed under 'kept_pins'. An
    applied key whose setting
    carries keyframes is also listed under 'keyframed': the solve follows the
    keyframes, not the entry's value.

    An entry whose keys this kind's apply understands none of is refused
    rather than applied as nothing, which is what loading an entry saved under
    a different kind would otherwise look like. Keys the apply does drop are
    reported under 'ignored_keys', for an entry written by an older build.

    Every value the entry names for one of this kind's own parameters is read
    back off its property afterwards and compared with what the entry asked
    for, and a value the property did not take raises, naming both. Blender
    clamps a number outside a property's range and reports nothing, so a value
    the entry names is otherwise reported as applied while the property holds
    something else. A PIN entry's operations are rebuilt rather than assigned
    to properties this way, so they are reported as applied without that
    comparison.

    An entry holding a value its property would not take (a string for a
    number, a vector of another length, an enum name this build does not
    have, as a file from another add-on version may) or a number past its
    property's limit, at the top level or in a dynamic parameter keyframe, a
    collider or a pin operation, is refused naming each such key before
    anything is applied.

    An entry that would store a zero-length direction or axis with a nonzero
    magnitude (the scene's wind or a wind keyframe, a pin SPIN's axis) or a
    zero Max Towards direction or wall normal, or a pin operation whose window
    ends at or before its start, is refused before anything is
    applied, as is a pin operation whose VERTEX center names a vertex the
    object of the pin it would be written to does not have.

    On a SAND group, a MATERIAL entry that turns on allow_existing_intersection
    or allow_rest_proximity, which a SAND group is never offered, leaves the
    switch as it is and names it under 'kept_off'; an entry that turns it off
    is written.

    The file and the entry become the selection the panel shows.

    A CONNECTION entry is refused while a connection is up or being made, as
    the panel's profile row and set_connection_settings refuse it then:
    disconnect first.

    Args:
        kind: SCENE, MATERIAL, PIN or CONNECTION.
        name: Entry name, as reported by list_profiles.
        group_uuid: UUID of the group to write, for MATERIAL and PIN.
        vertex_group_identifier: Pin to write, for PIN, as list_pins
            reports it ('object::vertex_group', or '[object][vertex_group]'
            when a name holds '::'). The pin also
            becomes the one selected in the panel, which is how the pin
            profile picker addresses a pin.
        path: Profile file to read instead of the bound one. Absolute, or
            '//' relative to a saved .blend; a leading '~' is
            expanded before the path is bound.
    """
    kind = _check_kind(kind)
    spec = _PROFILE_KINDS[kind]
    if kind == "CONNECTION":
        # Every entry the apply accepts writes the server type, which the
        # panel (its profile row and its connection fields) and
        # set_connection_settings lock while a connection is up.
        reason = connection_lock_refusal()
        if reason is not None:
            raise MCPError(reason)
    owner, group = _resolve_owner(kind, group_uuid)
    pin_item, pin_index = _resolve_pin_argument(kind, group, vertex_group_identifier)
    stored, absolute = _resolve_path(kind, owner, path)
    entries, _non_entry_keys = _read_file(absolute)
    entry = entries.get(name)
    if entry is None:
        raise MCPError(
            f"{absolute} holds no profile named '{name}'. It holds "
            f"{', '.join(entries)}."
        )

    recognized = spec["recognized"]
    applied_keys = sorted(key for key in entry if key in recognized)
    ignored_keys = sorted(key for key in entry if key not in recognized)
    locked = locked_props(group) if kind == "MATERIAL" else set()
    # The panel's dropdowns and Reload buttons ask the same question, so an
    # entry refused here is refused there in the same words: no key of this
    # kind, a value the assignment would refuse or store clamped, operations
    # a moving pin cannot take, a zero direction carrying a magnitude, or no
    # server type. Nothing is written before it answers.
    refusal = entry_refusal(
        kind, name, absolute, entry, owner, group, pin_item, bpy.context.scene)
    if refusal is not None:
        raise MCPError(refusal)
    kept_pins = _apply_entry(kind, entry, owner, group, pin_item)
    if pin_index is not None:
        # The pin dropdown applies to the selected pin, so the pin this call
        # named becomes the selected one before the selection is set.
        group.pin_vertex_groups_index = pin_index
    _select_entry(owner, spec, stored, name)
    _refresh_viewport(overlays=kind != "CONNECTION")

    # The apply assigns each mapped value and reads nothing back, and Blender
    # clamps a number outside a property's range without raising, so a key
    # this handler recognizes is not on its own evidence that the property
    # took the entry's value. Read them back after the selection callback,
    # which is the last writer.
    target = apply_target(kind, owner, group, pin_item)
    refused = []
    kept_locked = []
    kept_off = []
    keyed = _keyframed(
        target, [prop_name for _k, prop_name, _v in assigned_values(kind, entry)]
    )
    for key, prop_name, value in assigned_values(kind, entry):
        if prop_name in locked:
            kept_locked.append(key)
            continue
        if kind == "MATERIAL" and unoffered_switch_refuses_value(
            target, prop_name, value
        ):
            kept_off.append(key)
            continue
        current = getattr(target, prop_name)
        if not _matches(current, value):
            refused.append((key, _plain(value), _plain(current)))
    if refused:
        mark_written()
        raise MCPError(
            f"{kind} profile '{name}' from {absolute} was applied, but not "
            "every value it names is what the property now holds: "
            f"{_describe_refused(refused)}. Everything else the entry names "
            "was written. Edit the entry to values the properties take before "
            "loading it again."
        )

    return {
        "message": f"Applied {kind} profile '{name}' from {absolute}",
        "kind": kind,
        "name": name,
        "path": stored,
        "absolute_path": absolute,
        "applied_keys": [
            key for key in applied_keys
            if key not in kept_locked and key not in kept_off
        ],
        "ignored_keys": ignored_keys,
        "kept_locked": sorted(kept_locked),
        "kept_off": sorted(kept_off),
        "kept_pins": sorted(kept_pins),
        "keyframed": sorted(
            key for key, prop_name, _v in assigned_values(kind, entry)
            if prop_name in keyed and prop_name not in locked
        ),
    }


@mcp_handler
def clear_profile_path(kind: Literal[tuple(_PROFILE_KINDS)], group_uuid: str | None = None):
    """Unbind a profile file from the scene, leaving the file untouched.

    This is the panel's Clear button: the scene stops pointing at the file,
    and the dropdown for that kind goes empty. Nothing on disk changes, and
    the settings the last load applied stay as they are. Removing an entry
    from a profile file has no path in the addon, so no tool here does it.
    CONNECTION is refused while a connection is up or being made, as the panel
    greys its profile row then.

    Args:
        kind: SCENE, MATERIAL, PIN or CONNECTION.
        group_uuid: UUID of the group the file is bound to, for MATERIAL and
            PIN.
    """
    kind = _check_kind(kind)
    _refuse_locked_connection_profile(kind, "cleared")
    spec = _PROFILE_KINDS[kind]
    owner, _group = _resolve_owner(kind, group_uuid)
    previous = getattr(owner, spec["path_prop"])

    operator_id = spec["clear_operator"]
    module, _, function = operator_id.partition(".")
    operator = getattr(getattr(bpy.ops, module), function)
    properties = {}
    if spec["needs_group"]:
        properties["group_index"] = get_group_index_by_uuid(group_uuid)
    _run_operator(operator, operator_id, **properties)

    return {
        "message": (
            f"Unbound the {kind} profile file {previous}"
            if previous
            else f"No {kind} profile file was bound"
        ),
        "kind": kind,
        "cleared_path": previous,
    }


# ---------------------------------------------------------------------------
# Clipboards
# ---------------------------------------------------------------------------


def _window_manager():
    """The WindowManager the clipboards live on."""
    wm = bpy.context.window_manager
    if wm is None:
        raise MCPError("No window manager, so the clipboards are unreachable")
    return wm


@group_handler
def copy_material_parameters(group_uuid: str):
    """Copy a group's material parameters into the addon's material clipboard.

    The clipboard holds one set of parameters at a time and lives on the
    window manager, so it is not saved in the .blend and is empty again after
    a Blender restart. Copying records the source group's Type as well, which
    decides which parameters a later paste applies.

    This copies parameters only. Identity, the group's Type, its overlay
    color, its profile bindings, its per parameter locks and everything owned
    by an assigned object stay with their own group.

    Args:
        group_uuid: UUID of the group to copy from.
    """
    group = get_active_group_by_uuid_helper(group_uuid)
    slot = get_group_index_by_uuid(group_uuid)
    _run_operator(
        bpy.ops.object.copy_material_params,
        "object.copy_material_params",
        group_index=slot,
    )
    wm = _window_manager()
    if not getattr(wm, "material_clipboard_valid", False):
        raise MCPError(
            "The copy operator reported success but left the material "
            "clipboard marked empty, so a paste would refuse."
        )
    copied = sorted(
        list_copyable_params(group, exclude=MATERIAL_CLIPBOARD_EXCLUDE)
    )
    return {
        "message": (
            f"Copied {len(copied)} material parameters from group "
            f"'{group.name}'"
        ),
        "group_uuid": group_uuid,
        "source_object_type": group.object_type,
        "parameters": copied,
        "parameter_count": len(copied),
    }


@group_handler
def paste_material_parameters(group_uuid: str):
    """Paste the material clipboard onto a group, keeping its locked values.

    Call copy_material_parameters first: the clipboard lives on the window
    manager, so a paste is refused after a restart, and after a session that
    never copied.

    A parameter the target has locked keeps its value, which is what the
    padlock beside it promises; those are reported under 'kept_locked'. A
    pasted parameter that carries keyframes is also listed under 'keyframed':
    the solve follows the keyframes, not the pasted value. A parameter only
    the source's Type reads is not pasted at all, so a paste between two Types
    carries the shared parameters and leaves the target's own model fields
    alone. The target's Type never changes. On a SAND group a clipboard that
    holds allow_existing_intersection or allow_rest_proximity on, which a SAND
    group is never offered, leaves the switch as it is and lists it under
    'kept_off'.

    Args:
        group_uuid: UUID of the group to paste onto.
    """
    group = get_active_group_by_uuid_helper(group_uuid)
    wm = _window_manager()
    if not getattr(wm, "material_clipboard_valid", False):
        raise MCPError(
            "The material clipboard is empty. Call copy_material_parameters "
            "on the source group first; the clipboard lives on the window "
            "manager, so it does not survive a Blender restart."
        )
    source_type = wm.material_clipboard_src_type or group.object_type
    locked = locked_props(group)
    candidates = material_clipboard_names(wm.material_clipboard, source_type)
    kept_off = sorted(
        name for name in candidates
        if name not in locked
        and unoffered_switch_refuses_value(
            group, name, getattr(wm.material_clipboard, name, None)
        )
    )
    pasted = sorted(
        name for name in candidates if name not in locked and name not in kept_off
    )
    kept_locked = sorted(name for name in candidates if name in locked)

    slot = get_group_index_by_uuid(group_uuid)
    _run_operator(
        bpy.ops.object.paste_material_params,
        "object.paste_material_params",
        group_index=slot,
    )
    _refresh_viewport(overlays=True)

    return {
        "message": (
            f"Pasted {len(pasted)} material parameters onto group "
            f"'{group.name}', keeping {len(kept_locked)} locked"
        ),
        "group_uuid": group_uuid,
        "source_object_type": source_type,
        "target_object_type": group.object_type,
        "pasted": pasted,
        "pasted_count": len(pasted),
        "kept_locked": kept_locked,
        "kept_off": kept_off,
        "keyframed": sorted(_keyframed(group, pasted)),
    }


@group_handler
def copy_pin_operations(group_uuid: str, vertex_group_identifier: str):
    """Copy one pin's operations into the addon's pin operation clipboard.

    The clipboard holds the operations of one pin at a time and lives on the
    window manager, so it is not saved in the .blend and is empty again after
    a Blender restart. The pin named here also becomes the one selected in the
    panel, which is how the pin clipboard addresses a pin.

    Args:
        group_uuid: UUID of the group that owns the pin.
        vertex_group_identifier: Pin id in 'object::vertex_group' form, as list_pins reports it ('[object][vertex_group]' when a name holds '::')
    """
    group = get_active_group_by_uuid_helper(group_uuid)
    _refuse_rigid_pin(group, "operation clipboard")
    pin_item, pin_index = _resolve_pin_item(group, vertex_group_identifier)
    slot = get_group_index_by_uuid(group_uuid)
    with selected_row(group, "pin_vertex_groups_index", pin_index):
        _run_operator(
            bpy.ops.object.copy_pin_ops,
            "object.copy_pin_ops",
            group_index=slot,
        )
        wm = _window_manager()
        if not getattr(wm, "pin_ops_clipboard_valid", False):
            raise MCPError(
                "The copy operator reported success but left the pin operation "
                "clipboard marked empty, so a paste would refuse."
            )
    return {
        "message": (
            f"Copied {len(pin_item.operations)} operations from pin "
            f"'{vertex_group_identifier}'"
        ),
        "group_uuid": group_uuid,
        "vertex_group_identifier": vertex_group_identifier,
        "operation_count": len(wm.pin_ops_clipboard.operations),
    }


@group_handler
def paste_pin_operations(group_uuid: str, vertex_group_identifier: str):
    """Paste the pin operation clipboard onto a pin, replacing its operations.

    Every operation the target pin carries is discarded and replaced by the
    clipboard's, so this is not an append. Call copy_pin_operations first: the
    clipboard lives on the window manager, so a paste is refused after a
    restart, and after a session that never copied.

    A keyframed or captured pin keeps its motion, so pasting onto one is
    refused, as is pasting operations copied from one. So is a clipboard
    holding a SPIN with a zero-length axis and a nonzero angular velocity, or
    a MAX_TOWARDS center with a zero-length direction, or an operation whose
    window ends at or before its start, which the panel can store while one
    field is typed after the other, and one whose VERTEX
    center names a vertex the target pin's object does not have, as
    add_pin_operation refuses it.

    The pin named here also becomes the one selected in the panel, which is
    how the pin clipboard addresses a pin.

    Args:
        group_uuid: UUID of the group that owns the pin.
        vertex_group_identifier: Pin id in 'object::vertex_group' form, as list_pins reports it ('[object][vertex_group]' when a name holds '::')
    """
    group = get_active_group_by_uuid_helper(group_uuid)
    _refuse_rigid_pin(group, "operation clipboard")
    pin_item, pin_index = _resolve_pin_item(group, vertex_group_identifier)
    wm = _window_manager()
    if not getattr(wm, "pin_ops_clipboard_valid", False):
        raise MCPError(
            "The pin operation clipboard is empty. Call copy_pin_operations "
            "on the source pin first; the clipboard lives on the window "
            "manager, so it does not survive a Blender restart."
        )
    refusal = pin_motion_refusal(
        pin_item, [op.op_type for op in wm.pin_ops_clipboard.operations]
    )
    if refusal is not None:
        raise MCPError(f"{refusal}. Nothing was pasted.")
    from ...core.direction_pairs import pin_op_refusals
    from ._helpers import refuse_zero_directions

    refuse_zero_directions([
        refusal
        for i, op in enumerate(wm.pin_ops_clipboard.operations)
        for refusal in pin_op_refusals(op, f"The clipboard's operation {i}")
    ])
    from ...core.center_vertex import center_vertex_refusals, pin_object

    # A VERTEX center is a vertex of the pin it was copied from. The panel's
    # Paste stores it, as its Vertex Index field stores any number typed, and
    # Transfer refuses one this pin's object lacks; MCP refuses it here, as
    # add_pin_operation and set_pin_operation do.
    target_object = pin_object(pin_item)
    far = [] if target_object is None else [
        refusal
        for i, op in enumerate(wm.pin_ops_clipboard.operations)
        for refusal in center_vertex_refusals(
            op, target_object, f"The clipboard's operation {i}")
    ]
    if far:
        raise MCPError(" ".join(far) + " Nothing was pasted.")
    replaced = len(pin_item.operations)
    slot = get_group_index_by_uuid(group_uuid)
    with selected_row(group, "pin_vertex_groups_index", pin_index):
        _run_operator(
            bpy.ops.object.paste_pin_ops,
            "object.paste_pin_ops",
            group_index=slot,
        )
    return {
        "message": (
            f"Pasted {len(pin_item.operations)} operations onto pin "
            f"'{vertex_group_identifier}', replacing {replaced}"
        ),
        "group_uuid": group_uuid,
        "vertex_group_identifier": vertex_group_identifier,
        "operation_count": len(pin_item.operations),
        "replaced_operation_count": replaced,
    }


@contextlib.contextmanager
def _velocity_object(group_uuid: str, object_name: str):
    """Make *object_name* the Velocity panel's object and yield (group, assigned).

    The velocity clipboard operators act on the object that panel shows, so
    the object named here becomes that one, as a click on its dropdown does,
    and a refused or failed call puts the pulldown back. A muted object is not listed there, so it is refused rather than written.
    """
    from .group import resolve_assigned_with_index

    group, assigned, _index, obj_uuid = resolve_assigned_with_index(group_uuid, object_name)
    if not assigned.included:
        raise MCPError(
            f"'{object_name}' is excluded from the simulation in this group; "
            "include it with set_object_included first"
        )
    with selected_row(group, "velocity_object_selection", obj_uuid):
        yield group, assigned


@group_handler
def copy_velocity_keyframes(group_uuid: str, object_name: str):
    """Copy one object's velocity keyframes into the addon's velocity clipboard.

    The clipboard holds one object's keyframes at a time and lives on the
    window manager, so it is not saved in the .blend and is empty again after
    a Blender restart. The object named here also becomes the one the
    Velocity panel shows, which is how that clipboard addresses an object. An
    object with no velocity keyframe is refused, as the greyed button is.

    Args:
        group_uuid: UUID of the group the object is assigned to.
        object_name: Name of the object to copy from.
    """
    with _velocity_object(group_uuid, object_name):
        _run_operator(
            bpy.ops.object.copy_velocity_keyframes,
            "object.copy_velocity_keyframes",
            group_index=get_group_index_by_uuid(group_uuid),
        )
        wm = _window_manager()
        if not getattr(wm, "velocity_keyframes_clipboard_valid", False):
            raise MCPError(
                "The copy operator reported success but left the velocity "
                "clipboard marked empty, so a paste would refuse."
            )
    count = len(wm.velocity_keyframes_clipboard.velocity_keyframes)
    return {
        "message": f"Copied {count} velocity keyframes from '{object_name}'",
        "group_uuid": group_uuid,
        "object_name": object_name,
        "keyframe_count": count,
    }


@group_handler
def paste_velocity_keyframes(group_uuid: str, object_name: str):
    """Paste the velocity clipboard onto an object, replacing its keyframes.

    Every velocity keyframe the object carries is discarded and replaced by
    the clipboard's, so this is not an append. Call copy_velocity_keyframes
    first: the clipboard lives on the window manager, so a paste is refused
    after a restart, and after a session that never copied. The object named
    here also becomes the one the Velocity panel shows.

    A STATIC group takes none. A ROD or SAND object is sent no spin, so a
    clipboard holding a keyframe that spins is refused there, with nothing
    pasted. So is a clipboard holding a keyframe with a zero-length direction
    and a nonzero speed, or a zero CUSTOM axis and a nonzero angular speed.

    Args:
        group_uuid: UUID of the group the object is assigned to.
        object_name: Name of the object to paste onto.
    """
    wm = _window_manager()
    if not getattr(wm, "velocity_keyframes_clipboard_valid", False):
        raise MCPError(
            "The velocity clipboard is empty. Call copy_velocity_keyframes on "
            "the source object first; the clipboard lives on the window "
            "manager, so it does not survive a Blender restart."
        )
    target = get_active_group_by_uuid_helper(group_uuid)
    if target.object_type == "STATIC":
        raise MCPError(
            "A STATIC group takes no velocity keyframe: the solver never "
            "receives one for a collider"
        )
    refusal = clipboard_spin_refusal(
        target, wm.velocity_keyframes_clipboard.velocity_keyframes
    )
    if refusal is not None:
        raise MCPError(refusal)
    from ...core.direction_pairs import velocity_keyframe_refusals
    from ._helpers import refuse_zero_directions

    refuse_zero_directions([
        refusal
        for kf in wm.velocity_keyframes_clipboard.velocity_keyframes
        for refusal in velocity_keyframe_refusals(
            kf, f"The clipboard's velocity keyframe at frame {kf.frame}")
    ])
    with _velocity_object(group_uuid, object_name) as (group, assigned):
        replaced = len(assigned.velocity_keyframes)
        _run_operator(
            bpy.ops.object.paste_velocity_keyframes,
            "object.paste_velocity_keyframes",
            group_index=get_group_index_by_uuid(group_uuid),
        )
    _refresh_viewport(overlays=True)
    return {
        "message": (
            f"Pasted {len(assigned.velocity_keyframes)} velocity keyframes onto "
            f"'{object_name}', replacing {replaced}"
        ),
        "group_uuid": group_uuid,
        "object_name": object_name,
        "keyframe_count": len(assigned.velocity_keyframes),
        "replaced_keyframe_count": replaced,
        "frames": [int(kf.frame) for kf in assigned.velocity_keyframes],
    }
