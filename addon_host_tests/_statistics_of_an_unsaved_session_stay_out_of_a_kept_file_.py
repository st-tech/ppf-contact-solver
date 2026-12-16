# File: _statistics_of_an_unsaved_session_stay_out_of_a_kept_file_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A save moved the unsaved session's statistics (the temp folder's manifest
# and .stats files) into the saved file's data folder, over the statistics
# that file already kept. Only a file with none of its own takes them.

import os

from conftest import load_addon_module

stats = load_addon_module("core.statistics_cache")


def _setup(tmp_path, monkeypatch):
    temp = tmp_path / "tmp"
    (temp / "data").mkdir(parents=True)
    (temp / "data" / stats.MANIFEST_FILENAME).write_text("unsaved")
    (temp / "data" / "u1.stats").write_text("unsaved")
    target = tmp_path / "data" / "B"
    target.mkdir(parents=True)
    monkeypatch.setattr(stats, "unsaved_dir", lambda: str(temp / "data"))
    monkeypatch.setattr(stats, "get_pc2_dir", lambda: str(target))
    return temp / "data", target


def test_a_file_with_its_own_statistics_keeps_them(tmp_path, monkeypatch):
    source, target = _setup(tmp_path, monkeypatch)
    (target / stats.MANIFEST_FILENAME).write_text("mine")
    (target / "u1.stats").write_text("mine")
    stats.migrate_statistics_on_save()
    assert (target / stats.MANIFEST_FILENAME).read_text() == "mine"
    assert (target / "u1.stats").read_text() == "mine"
    assert (source / stats.MANIFEST_FILENAME).read_text() == "unsaved"


def test_a_file_with_none_takes_the_unsaved_sessions(tmp_path, monkeypatch):
    source, target = _setup(tmp_path, monkeypatch)
    stats.migrate_statistics_on_save()
    assert (target / stats.MANIFEST_FILENAME).read_text() == "unsaved"
    assert (target / "u1.stats").read_text() == "unsaved"
    assert not os.path.exists(source / "u1.stats")
