# File: material_presets.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Bundled material-preset library loaded from ``presets/materials.toml``.
# Presets set physically-grounded material parameters on a dynamics group
# with one click. The preset menu is FILTERED by the group's current Type
# (object_type below), and applying a preset never changes the Type.
#
# Adding a material is a TOML edit only; this module needs no change. The
# whole addon tree is auto-bundled by Blender extensions, so the new
# ``presets/`` directory requires no blender_manifest.toml entry.

import os
import tomllib

from ..i18n.text import iface_

from .param_introspect import MATERIAL_CLIPBOARD_EXCLUDE
from ..models.material_locks import locked_props
from .profile import _VECTOR_PROPERTIES

# <addon>/presets/materials.toml, resolved relative to this file
# (<addon>/core/material_presets.py -> <addon>/presets/materials.toml).
_PRESETS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "presets", "materials.toml"
)

# Parsed-once cache; the bundled file never changes at runtime.
_cache = None
# Property names per group class; a class's properties are fixed while it is
# registered, and a reload brings a new class and a new module.
_names: dict = {}

# Keys a preset table may carry that are NOT applied to the group:
#  - ``description`` is the dropdown tooltip;
#  - everything in MATERIAL_CLIPBOARD_EXCLUDE is identity (name/uuid/index),
#    classification (object_type, whose skip enforces D2: apply never changes
#    Type), profile bindings, and UI toggles. Reusing that set keeps a stray or
#    typo'd preset key from silently overwriting group identity or UI state,
#    matching how copy/paste and material profiles already protect those fields.
# None of these are real material params, so excluding them never drops a value
# a preset legitimately ships.
_SKIP_KEYS = MATERIAL_CLIPBOARD_EXCLUDE | {"description"}


def load_material_presets() -> dict:
    """Parse and cache ``presets/materials.toml``.

    Returns a dict mapping preset display name -> preset table. The file ships
    with the add-on, so one that cannot be read or parsed is a broken install
    and raises ``RuntimeError`` naming the file, never "no presets".
    """
    global _cache
    if _cache is None:
        try:
            with open(_PRESETS_PATH, "rb") as f:
                data = tomllib.load(f)
            # Keep only table entries (one [Table] per preset). A stray
            # top-level scalar (e.g. a future ``version = 1`` line) would
            # otherwise be iterated as a preset and make ``.get()`` raise on a
            # non-dict during a panel draw.
            _cache = {k: v for k, v in data.items() if isinstance(v, dict)}
        except (OSError, tomllib.TOMLDecodeError) as exc:
            raise RuntimeError(
                f"the bundled material presets {_PRESETS_PATH} cannot be read: {exc}"
            ) from exc
    return _cache


def _holds(group, key, want) -> bool:
    """Whether *group* has the value *want* of a preset, as a float32 keeps it."""
    have = getattr(group, key)
    if isinstance(want, list):
        return all(abs(h - w) <= 1e-6 * max(1.0, abs(w)) for h, w in zip(have, want))
    if isinstance(want, (int, float)) and not isinstance(want, bool):
        return abs(have - want) <= 1e-6 * max(1.0, abs(want))
    return have == want


def _params(group, preset: dict):
    """What applying *preset* writes on *group*, padlocks aside, as (key, value).

    Lazy, and against the property names read once: the Dynamics panel asks
    for the preset of every open group on every redraw, and a lookup in
    ``bl_rna.properties`` per preset key is what that redraw then spent its
    time on.
    """
    names = _property_names(group)
    return ((k, v) for k, v in preset.items() if k not in _SKIP_KEYS and k in names)


def _property_names(group) -> frozenset:
    cls = type(group)
    names = _names.get(cls)
    if names is None:
        names = _names[cls] = frozenset(group.bl_rna.properties.keys())
    return names


def preset_of(group) -> str:
    """The preset whose every value *group* has now, or "".

    Read from the values rather than remembered, so it is right after an edit,
    a paste, a loaded profile, a padlocked parameter and an undo.
    """
    for name, preset in load_material_presets().items():
        if preset.get("object_type") == group.object_type and all(
            _holds(group, k, v) for k, v in _params(group, preset)
        ):
            return name
    return ""


def is_untouched(group) -> bool:
    """Whether every parameter a preset of the group's Type writes is still
    what a new group starts with."""
    from ..models.groups import OBJECT_GROUP_DEFAULTS

    keys = {
        key
        for preset in load_material_presets().values()
        if preset.get("object_type") == group.object_type
        for key, _value in _params(group, preset)
    }
    return all(
        _holds(group, key, OBJECT_GROUP_DEFAULTS[key])
        for key in keys
        if key in OBJECT_GROUP_DEFAULTS
    )


def get_preset_items(object_type: str, custom: bool = False) -> list:
    """EnumProperty items for presets matching *object_type*.

    Returns ``[("NONE", "Select Preset...", ""), (name, name, description), ...]``
    in file order. With *custom* the first one reads "Custom": the values are
    those of no preset. The caller (the EnumProperty ``items=`` callback) MUST stash
    the returned list in a module-level reference, or Blender frees the strings
    and the dropdown renders garbage (see ``ui/object_group.py``).
    """
    items = [("NONE", iface_("Custom") if custom else iface_("Select Preset..."), "")]
    for name, preset in load_material_presets().items():
        if preset.get("object_type") == object_type:
            items.append((name, name, preset.get("description", "")))
    return items


def has_presets_for(object_type: str) -> bool:
    """True if any bundled preset targets *object_type* (drives UI row visibility)."""
    return any(
        preset.get("object_type") == object_type
        for preset in load_material_presets().values()
    )


def apply_material_preset(name: str, group) -> bool:
    """Apply the named preset's parameters onto *group*.

    Iterates the preset's own keys (NOT ``profile._MATERIAL_PARAM_FIELDS``,
    which omits fields such as the ``sand_*`` group, so reusing it would
    silently drop them). Keys in ``_SKIP_KEYS`` (the description
    tooltip plus identity/classification/UI fields from
    ``MATERIAL_CLIPBOARD_EXCLUDE``) are never applied; skipping ``object_type``
    there is what enforces D2 (apply never changes the group's Type), and
    skipping the rest stops a stray key from overwriting group identity or UI
    state. Every remaining key is validated against the group's RNA before
    ``setattr`` so a typo'd TOML key is dropped rather than raising. Vector
    fields are coerced to tuples like ``profile.apply_material_profile``.

    Returns True if the preset exists, False otherwise. A value the group
    refuses raises, naming the preset and the field.
    """
    preset = load_material_presets().get(name)
    if not preset:
        return False
    rna_props = group.bl_rna.properties
    # A locked parameter keeps its value. The padlock beside it guards against
    # the tools that overwrite a whole group at once, and a preset is exactly
    # that; Blender's own lock_location reads the same way against transform
    # tools. Animation is unaffected: a locked channel still takes its F-curve.
    locked = locked_props(group)
    for key, value in preset.items():
        if key in _SKIP_KEYS:
            continue
        if key in locked:
            continue
        if key not in rna_props:
            continue
        if key in _VECTOR_PROPERTIES and isinstance(value, list):
            value = tuple(value)
        try:
            setattr(group, key, value)
        except Exception as exc:
            raise RuntimeError(
                f"material preset {name!r}: cannot set {key} to {value!r}: {exc}"
            ) from exc
    return True
