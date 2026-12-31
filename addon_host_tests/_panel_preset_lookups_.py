# File: addon_host_tests/_panel_preset_lookups_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The Dynamics panel asks which preset each open group has
# (`core/material_presets.py`, `preset_of`) several times on every redraw. A
# `key in group.bl_rna.properties` is a search through Blender's property list,
# and asking it once per preset key made that redraw take 50 ms with 24 groups.
# The names are read once per group class.

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

CORE = Path(__file__).resolve().parents[1] / "blender_addon" / "core"


def _load(monkeypatch):
    def module(name, **values):
        made = types.ModuleType(name)
        made.__dict__.update(values)
        monkeypatch.setitem(sys.modules, name, made)
        return made

    for package in ("pl", "pl.core", "pl.i18n", "pl.models"):
        module(package, __path__=[])
    module("pl.i18n.text", iface_=str)
    module("pl.core.param_introspect", MATERIAL_CLIPBOARD_EXCLUDE=frozenset({"object_type"}))
    module("pl.core.profile", _VECTOR_PROPERTIES=frozenset())
    module("pl.models.material_locks", locked_props=lambda group: ())
    defaults = {}
    module("pl.models.groups", OBJECT_GROUP_DEFAULTS=defaults)
    spec = importlib.util.spec_from_file_location("pl.core.material_presets", CORE / "material_presets.py")
    presets = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, presets)
    spec.loader.exec_module(presets)
    return presets, defaults


def test_the_property_names_are_read_once_and_the_answers_follow_the_values(monkeypatch):
    presets, defaults = _load(monkeypatch)
    table = {name: p for name, p in presets.load_material_presets().items() if p["object_type"] == "SHELL"}
    keys = {k for p in table.values() for k in p if k not in presets._SKIP_KEYS}
    reads = []

    class Names:
        def __contains__(self, key):
            reads.append("in")
            return key in keys

        def keys(self):
            reads.append("keys")
            return list(keys)

    class Group:
        bl_rna = types.SimpleNamespace(properties=Names())
        object_type = "SHELL"

    def other(value):
        """A value of the same type that no preset ships."""
        if isinstance(value, list):
            return [other(v) for v in value]
        return "?" if isinstance(value, str) else type(value)(-1) if not isinstance(value, bool) else value

    group = Group()
    for preset in table.values():
        for key in keys & set(preset):
            setattr(group, key, other(preset[key]))
            defaults[key] = other(preset[key])
    for _ in range(50):
        assert presets.preset_of(group) == ""
        assert presets.is_untouched(group)
    name, preset = next(iter(table.items()))
    for key, value in preset.items():
        if key in keys:
            setattr(group, key, value)
    assert presets.preset_of(group) == name
    assert not presets.is_untouched(group)
    assert reads == ["keys"], f"{len(reads)} reads of the property names"
