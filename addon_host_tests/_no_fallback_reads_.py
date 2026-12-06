# File: addon_host_tests/_no_fallback_reads_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A read that fails is an error, not a default (owner rule 2026-12-05):
#   * the bundled material presets that cannot be read raise, not "no presets";
#   * a stored JSON record that is present but damaged raises, and only an
#     empty one reads as "nothing recorded".

from __future__ import annotations

import pytest

from conftest import load_addon_module


def test_unreadable_material_presets_raise(tmp_path):
    mp = load_addon_module("core.material_presets")
    mp._cache = None
    saved = mp._PRESETS_PATH
    try:
        mp._PRESETS_PATH = str(tmp_path / "absent.toml")
        with pytest.raises(RuntimeError, match="absent.toml"):
            mp.load_material_presets()
        assert mp._cache is None
        bad = tmp_path / "bad.toml"
        bad.write_text("not [valid")
        mp._PRESETS_PATH = str(bad)
        with pytest.raises(RuntimeError, match="bad.toml"):
            mp.load_material_presets()
        assert mp._cache is None
    finally:
        mp._PRESETS_PATH = saved
        mp._cache = None


def test_the_shipped_material_presets_load():
    mp = load_addon_module("core.material_presets")
    mp._cache = None
    assert mp.load_material_presets()


def test_a_damaged_stored_record_raises_and_an_empty_one_is_nothing():
    st = load_addon_module("core.utils")
    assert st.stored_json_record("", "mesh_hash_json") == {}
    assert st.stored_json_record('{"a": 1}', "mesh_hash_json") == {"a": 1}
    with pytest.raises(ValueError, match="mesh_hash_json"):
        st.stored_json_record("{broken", "mesh_hash_json")
