# File: addon_host_tests/_replacing_user_paths_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# core.replace_file.replacing, which every profile save, statistics CSV and
# cache export goes through, against the paths a user names.
#
# - A folder that does not exist is refused naming that folder. mkdtemp's own
#   error named the staging folder inside it, a file the user never asked
#   for, and that text reached the panel and the MCP reply.
# - A write that fails halfway (a full disk) leaves the old file byte for
#   byte, and no staging folder behind.
# - On Windows a destination whose ordinary path is short enough is staged
#   one folder deeper, past the 247 characters a folder may have in that form
#   (Blender's executable is not long-path aware), so the save failed where
#   writing the file itself would not. The staging steps take the extended
#   form there and only there. The real-file test runs on Windows only; the
#   choice of form is checked everywhere.
# - What the writer puts beside the file lands beside the file a link points
#   to, not beside the link.
#
#   python -m pytest addon_host_tests/_replacing_user_paths_.py

from __future__ import annotations

import errno
import os
import sys

import pytest

from conftest import load_addon_module


@pytest.fixture
def rf():
    return load_addon_module("core.replace_file")


def test_missing_folder_is_named(rf, tmp_path):
    target = tmp_path / "no such folder" / "p.toml"
    with pytest.raises(FileNotFoundError) as caught:
        with rf.replacing(str(target)) as staged:
            open(staged, "w", encoding="utf-8").close()
    text = str(caught.value)
    assert str(tmp_path / "no such folder") in text
    assert ".ppf-writing" not in text
    assert not (tmp_path / "no such folder").exists()


def test_half_written_file_keeps_the_old_one(rf, tmp_path):
    target = tmp_path / "p.toml"
    target.write_bytes(b"[Old]\nx = 1\n")
    with pytest.raises(OSError) as caught:
        with rf.replacing(str(target)) as staged:
            with open(staged, "w", encoding="utf-8") as f:
                f.write("[New]\n")
                raise OSError(errno.ENOSPC, "No space left on device")
    assert caught.value.errno == errno.ENOSPC
    assert target.read_bytes() == b"[Old]\nx = 1\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["p.toml"]


def test_ordinary_form_kept_when_it_reaches(rf, monkeypatch):
    monkeypatch.setattr(rf.os, "name", "nt")
    folder = "C:\\" + "a" * 200
    assert rf._long_form(folder, "p.toml") == folder


def test_extended_form_when_staging_would_not_reach(rf, monkeypatch):
    monkeypatch.setattr(rf.os, "name", "nt")
    # 230 characters: an ordinary folder, a 237-character file in it, and a
    # 252-character staging folder, past 247.
    folder = "C:\\" + "a" * 227
    assert rf._long_form(folder, "p.toml") == "\\\\?\\" + folder
    share = "\\\\server\\share\\" + "b" * 220
    assert rf._long_form(share, "p.toml") == "\\\\?\\UNC\\server\\share\\" + "b" * 220
    already = "\\\\?\\" + folder
    assert rf._long_form(already, "p.toml") == already


def test_posix_never_takes_another_form(rf, monkeypatch):
    monkeypatch.setattr(rf.os, "name", "posix")
    folder = "/" + "a" * 400
    assert rf._long_form(folder, "p.toml") == folder


@pytest.mark.skipif(sys.platform != "win32", reason="the 260-character limit is Windows'")
def test_windows_long_folder_is_written(rf, tmp_path):
    base = os.path.abspath(str(tmp_path))
    deep = os.path.join(base, "L" * max(1, 230 - len(base) - 1))
    os.makedirs(deep)
    target = os.path.join(deep, "p.toml")
    open(target, "w", encoding="utf-8").write("old")
    with rf.replacing(target) as staged:
        with open(staged, "w", encoding="utf-8") as f:
            f.write("new")
    assert open(target, encoding="utf-8").read() == "new"
    assert os.listdir(deep) == ["p.toml"]


@pytest.mark.skipif(not hasattr(os, "symlink") or sys.platform == "win32",
                    reason="needs a symlink without privileges")
def test_side_files_land_beside_the_linked_file(rf, tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    (real / "scene.usda").write_text("old", encoding="utf-8")
    shown = tmp_path / "shown"
    shown.mkdir()
    (shown / "scene.usda").symlink_to(real / "scene.usda")
    with rf.replacing(str(shown / "scene.usda")) as staged:
        os.makedirs(os.path.join(os.path.dirname(staged), "textures"))
        with open(os.path.join(os.path.dirname(staged), "textures", "t.png"), "wb") as f:
            f.write(b"png")
        with open(staged, "w", encoding="utf-8") as f:
            f.write("usd")
    assert (real / "scene.usda").read_text(encoding="utf-8") == "usd"
    assert (shown / "scene.usda").is_symlink()
    assert (real / "textures" / "t.png").read_bytes() == b"png"
    assert not (shown / "textures").exists()
