# File: addon_host_tests/_no_fallback_files_a_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A file that exists and cannot be read is an error naming the file, not an
# empty answer (owner rule 2026-12-05). Only a file that is not there is the
# modelled "none":
#   * profile files, the project manifest and the PC2 inventory.

from __future__ import annotations

import json

import pytest

from conftest import load_addon_module


def test_profile_file_absent_is_none_and_damaged_raises(tmp_path):
    pr = load_addon_module("core.profile")
    assert pr.load_profiles(str(tmp_path / "absent.toml")) == {}
    good = tmp_path / "good.toml"
    good.write_text("[a]\nx = 1\n")
    assert pr.load_profiles(str(good)) == {"a": {"x": 1}}
    bad = tmp_path / "bad.toml"
    bad.write_text("[a\nx = ")
    with pytest.raises(pr.ProfileFileError, match="bad.toml"):
        pr.load_profiles(str(bad))
    with pytest.raises(pr.ProfileFileError, match="bad.toml"):
        pr.get_profile_names(str(bad))
    binary = tmp_path / "binary.toml"
    binary.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(pr.ProfileFileError, match="binary.toml"):
        pr.load_profiles(str(binary))
    with pytest.raises(pr.ProfileFileError, match="tmp"):
        pr.load_profiles(str(tmp_path))


def test_manifest_absent_is_none_and_damaged_raises(tmp_path):
    mf = load_addon_module("core.manifest")
    blend = str(tmp_path / "scene.blend")
    assert mf.load_manifest("") is None
    assert mf.load_manifest(blend) is None
    mf.save_manifest(blend, mf.ProjectManifest(addon_version="1.2.3"))
    assert mf.load_manifest(blend).addon_version == "1.2.3"
    path = tmp_path / mf.MANIFEST_FILENAME
    path.write_text("{broken")
    with pytest.raises(mf.ManifestError, match=r"\.manifest\.json"):
        mf.load_manifest(blend)
    path.write_text("[1, 2]")
    with pytest.raises(mf.ManifestError, match=r"\.manifest\.json"):
        mf.load_manifest(blend)
    whole = json.loads(json.dumps(mf.ProjectManifest().to_dict()))
    for field in whole:
        short = {k: v for k, v in whole.items() if k != field}
        path.write_text(json.dumps(short))
        with pytest.raises(mf.ManifestError, match=field):
            mf.load_manifest(blend)
    path.write_text(json.dumps({**whole, "schema_version": "x"}))
    with pytest.raises(mf.ManifestError, match=r"\.manifest\.json"):
        mf.load_manifest(blend)
    path.write_text(json.dumps({**whole, "pc2_entries": [{"nope": 1}]}))
    with pytest.raises(mf.ManifestError, match=r"\.manifest\.json"):
        mf.load_manifest(blend)


def test_manifest_write_failure_raises(tmp_path):
    mf = load_addon_module("core.manifest")
    blend = str(tmp_path / "gone" / "scene.blend")
    with pytest.raises(mf.ManifestError, match="manifest"):
        mf.save_manifest(blend, mf.ProjectManifest())


def test_inventory_names_the_unreadable_file(tmp_path):
    mf = load_addon_module("core.manifest")
    short = tmp_path / "abc.pc2"
    short.write_bytes(b"PC2")
    with pytest.raises(mf.ManifestError, match="abc.pc2"):
        mf.build_pc2_inventory(str(tmp_path), set())
    with pytest.raises(mf.ManifestError, match="missing.bin"):
        mf.sha256_file(str(tmp_path / "missing.bin"))
