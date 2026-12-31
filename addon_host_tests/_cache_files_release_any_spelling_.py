# File: _cache_files_release_any_spelling_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A cache file held open for writing is let go before it is deleted, replaced
# or renamed (on Windows an open handle refuses all three). The table of held
# files was keyed by normcase(abspath), which names one file twice when it is
# reached through a symlink or junction, an 8.3 short name, or on macOS a
# spelling in another case: release() in one spelling then left the handle the
# other spelling had opened, and the delete failed on Windows. The key is the
# file's own identity now.

import os

import pytest

from conftest import load_addon_module

cache_files = load_addon_module("core.cache_files")


@pytest.fixture(autouse=True)
def _clean():
    cache_files.release_all()
    yield
    cache_files.release_all()


def test_release_by_another_spelling_lets_the_handle_go(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    (real / "a.pc2").write_bytes(b"x" * 8)
    link = tmp_path / "link"
    os.symlink(real, link, target_is_directory=True)
    cache_files.writer(str(real / "a.pc2"))
    assert cache_files.held() == 1
    cache_files.release(str(link / "a.pc2"))
    assert cache_files.held() == 0


def test_two_spellings_share_one_handle(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    (real / "a.pc2").write_bytes(b"x" * 8)
    link = tmp_path / "link"
    os.symlink(real, link, target_is_directory=True)
    first = cache_files.writer(str(real / "a.pc2"))
    assert cache_files.writer(str(link / "a.pc2")) is first
    assert cache_files.held() == 1


def test_release_after_the_file_is_gone_still_finds_the_handle(tmp_path):
    path = tmp_path / "a.pc2"
    path.write_bytes(b"x" * 8)
    cache_files.writer(str(path))
    os.remove(path)
    cache_files.release(str(path))
    assert cache_files.held() == 0


def test_a_release_of_another_file_keeps_this_one(tmp_path):
    a = tmp_path / "a.pc2"
    b = tmp_path / "b.pc2"
    a.write_bytes(b"x")
    b.write_bytes(b"x")
    cache_files.writer(str(a))
    cache_files.release(str(b))
    assert cache_files.held() == 1


def test_a_release_with_nothing_held_resolves_no_name(tmp_path, monkeypatch):
    # Clearing the caches of many objects releases each file: resolving its
    # name, folder by folder, was a fifth of that where none is held.
    asked = []
    real = cache_files._spelling
    monkeypatch.setattr(cache_files, "_spelling",
                        lambda path: (asked.append(path), real(path))[1])
    path = tmp_path / "a.pc2"
    path.write_bytes(b"x")
    cache_files.wrote(str(path))
    cache_files.release(str(path))
    assert asked == [] and not cache_files._unread
    held = cache_files.writer(str(path))
    cache_files.release(str(path))
    assert asked and held.closed and cache_files.held() == 0
