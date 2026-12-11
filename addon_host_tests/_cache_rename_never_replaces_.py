# File: addon_host_tests/_cache_rename_never_replaces_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Moving a cache file or folder (the Migrate button after a .blend rename, a
# legacy name-keyed cache) never lands on another one, and a rename that
# changes only the case of a name is carried out.
#
# Both went through os.rename, which differs by system: on Linux and macOS it
# replaced an existing target file without a word, losing that cache, and on
# Windows it refused. On a case-insensitive file system (macOS's and Windows'
# default) "Scene" and "scene" are one folder, so a .blend renamed only in
# case found its new cache folder "already there" and the migration was
# refused as if a stranger's folder stood in the way.
#
# The case-only tests run where the file system folding case is real (a Mac,
# Windows), and are skipped on a case-sensitive one.
#
#   python -m pytest addon_host_tests/_cache_rename_never_replaces_.py

from __future__ import annotations

import os

import pytest

from conftest import load_addon_module


@pytest.fixture
def rename():
    return load_addon_module("core.replace_file").rename_without_replacing


def _folds_case(folder) -> bool:
    probe = folder / "case-probe"
    probe.write_text("x", encoding="utf-8")
    try:
        return (folder / "CASE-PROBE").exists()
    finally:
        probe.unlink()


def test_an_existing_file_is_not_replaced(rename, tmp_path):
    source, target = tmp_path / "a.pc2", tmp_path / "b.pc2"
    source.write_bytes(b"moving")
    target.write_bytes(b"kept")
    with pytest.raises(FileExistsError):
        rename(str(source), str(target))
    assert source.read_bytes() == b"moving" and target.read_bytes() == b"kept"


def test_an_existing_folder_is_not_replaced(rename, tmp_path):
    source, target = tmp_path / "old", tmp_path / "new"
    source.mkdir()
    target.mkdir()   # empty: POSIX rename would have taken its place
    with pytest.raises(FileExistsError):
        rename(str(source), str(target))
    assert source.is_dir() and target.is_dir()


def test_a_free_name_is_taken(rename, tmp_path):
    source, target = tmp_path / "a.pc2", tmp_path / "b.pc2"
    source.write_bytes(b"x")
    rename(str(source), str(target))
    assert not source.exists() and target.read_bytes() == b"x"


def test_a_case_only_rename_of_a_file_is_carried_out(rename, tmp_path):
    if not _folds_case(tmp_path):
        pytest.skip("this file system tells case apart")
    source = tmp_path / "scene.pc2"
    source.write_bytes(b"x")
    rename(str(source), str(tmp_path / "Scene.pc2"))
    assert os.listdir(tmp_path) == ["Scene.pc2"]
    assert (tmp_path / "Scene.pc2").read_bytes() == b"x"


def test_a_case_only_rename_of_a_folder_is_carried_out(rename, tmp_path):
    if not _folds_case(tmp_path):
        pytest.skip("this file system tells case apart")
    (tmp_path / "Scene").mkdir()
    (tmp_path / "Scene" / "u.pc2").write_bytes(b"x")
    rename(str(tmp_path / "Scene"), str(tmp_path / "scene"))
    assert os.listdir(tmp_path) == ["scene"]
    assert (tmp_path / "scene" / "u.pc2").read_bytes() == b"x"


def test_move_cache_file_refuses_an_existing_target(tmp_path):
    """The cache mover itself, which needs numpy for the rest of its module."""
    pytest.importorskip("numpy")
    pc2 = load_addon_module("core.pc2")
    source, target = tmp_path / "a.pc2", tmp_path / "b.pc2"
    source.write_bytes(b"moving")
    target.write_bytes(b"kept")
    with pytest.raises(FileExistsError):
        pc2.move_cache_file(str(source), str(target))
    assert target.read_bytes() == b"kept"
