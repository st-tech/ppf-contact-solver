# File: _pc2_reads_hold_the_data_once_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A PC2 file read into memory, and a capture kept after it was written, hold
# the frames once.
#
# ``frombuffer(f.read(n)).copy()`` held the bytes and the copy together, and
# the capture caches kept a copy of the array the job still held: a captured
# animation of 500,000 vertices x 20 frames peaked at 240 MB for 120 MB of
# data on load, and the same again at the end of a capture. The peak of each
# is now the data itself, and what is read is what the file holds.

import tracemalloc

import numpy as np
import pytest

from conftest import load_addon_module

pc2 = load_addon_module("core.pc2")
cache_files = load_addon_module("core.cache_files")

VERTS, FRAMES = 20_000, 8
DATA = VERTS * FRAMES * 12


def frames_of(seed=1):
    return np.random.default_rng(seed).random((FRAMES, VERTS, 3)).astype("<f")


def peak_of(fn):
    tracemalloc.start()
    try:
        fn()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_a_whole_file_is_read_with_the_data_held_once(tmp_path):
    path = str(tmp_path / "a.pc2")
    frames = frames_of()
    pc2.write_pc2(path, list(frames))
    cache_files.release_all()
    got = pc2._load_pc2_array(path)
    assert got.dtype == np.dtype("<f") and got.flags.writeable
    assert np.array_equal(got, frames)
    assert peak_of(lambda: pc2._load_pc2_array(path)) < 1.1 * DATA


def test_a_frame_is_read_with_the_data_held_once(tmp_path):
    path = str(tmp_path / "a.pc2")
    frames = frames_of()
    pc2.write_pc2(path, list(frames))
    cache_files.release_all()
    got = pc2.read_pc2_frame(path, 3, VERTS)
    assert got.flags.writeable and np.array_equal(got, frames[3])
    assert peak_of(lambda: pc2.read_pc2_frame(path, 3, VERTS)) < 1.1 * VERTS * 12


def test_a_file_cut_short_is_still_refused(tmp_path):
    path = str(tmp_path / "a.pc2")
    pc2.write_pc2(path, list(frames_of()))
    cache_files.release_all()
    with open(path, "r+b") as f:
        f.truncate(pc2.PC2_HEADER_SIZE + 3 * VERTS * 12 + 5)
    with pytest.raises(ValueError):
        pc2.read_pc2_frame(path, 3, VERTS)
    with pytest.raises(ValueError):
        pc2._load_pc2_array(path)


@pytest.mark.parametrize("which", ["static", "pin"])
def test_a_written_capture_is_not_copied_into_the_cache(tmp_path, monkeypatch, which):
    path = str(tmp_path / "c.pc2")
    monkeypatch.setattr(pc2, "get_pc2_path", lambda key: path)
    monkeypatch.setattr(pc2, "static_deform_pc2_key", lambda obj: "k")
    monkeypatch.setattr(pc2, "pin_anim_pc2_key", lambda obj, vg: "k")
    record = pc2.capture_record_for(np.eye(4).tolist(), 1, pc2.CAPTURE_SAMPLED)
    frames = frames_of(2)

    def write():
        if which == "static":
            pc2.write_static_deform_pc2(None, frames, record)
        else:
            pc2.write_pin_anim_pc2(None, "v", frames, record)

    # Held at the end: the array itself, not a second one.
    assert peak_of(write) < 0.2 * DATA
    cache = pc2._static_deform_cache if which == "static" else pc2._pin_anim_cache
    assert cache["k"] is frames
    cache_files.release_all()
    assert np.array_equal(pc2._load_pc2_array(path), frames)
