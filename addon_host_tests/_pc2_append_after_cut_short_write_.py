# File: _pc2_append_after_cut_short_write_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A frame whose data reached the file but whose count never landed (disk full,
# an exception between the two writes) leaves bytes past the last counted
# frame. The retry of that frame went after them, so every later frame sat
# one slot late and the cache played shifted frames with no error.

import os

import numpy as np

from conftest import load_addon_module

pc2 = load_addon_module("core.pc2")
cache_files = load_addon_module("core.cache_files")


def frame(v):
    return np.full((2, 3), v, "<f")


def leave_orphan(path):
    with open(path, "r+b") as f:
        f.seek(0, 2)
        f.write(frame(9.0).tobytes())


def test_a_retried_append_lands_on_the_next_counted_slot(tmp_path):
    p = str(tmp_path / "a.pc2")
    pc2.create_pc2_file(p, 2)
    pc2.append_pc2_frame(p, frame(1.0), 2)
    cache_files.release_all()
    leave_orphan(p)
    pc2.append_pc2_frame(p, frame(2.0), 2)
    pc2.append_pc2_frame(p, frame(3.0), 2)
    cache_files.release_all()
    assert pc2.read_pc2_frame_count(p) == 3
    assert [float(pc2.read_pc2_frame(p, i, 2)[0][0]) for i in range(3)] == [1.0, 2.0, 3.0]
    assert os.path.getsize(p) == pc2.PC2_HEADER_SIZE + 3 * 2 * 12


def test_gap_frames_land_after_the_last_counted_frame(tmp_path):
    p = str(tmp_path / "g.pc2")
    pc2.create_pc2_file(p, 2)
    pc2.append_pc2_frame(p, frame(1.0), 2)
    cache_files.release_all()
    leave_orphan(p)
    pc2.fill_gap_frames(p, 0, 3, 2)
    cache_files.release_all()
    assert pc2.read_pc2_frame_count(p) == 3
    assert [float(pc2.read_pc2_frame(p, i, 2)[0][0]) for i in range(3)] == [1.0, 1.0, 1.0]
    assert os.path.getsize(p) == pc2.PC2_HEADER_SIZE + 3 * 2 * 12
