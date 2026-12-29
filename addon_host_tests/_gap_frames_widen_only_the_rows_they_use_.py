# File: _gap_frames_widen_only_the_rows_they_use_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A fetch fills the frames in front of the first one it receives from the
# object's captured deformation. It widened the whole capture to double
# precision first (2.4 GB for 500,000 vertices x 200 frames, one stall of
# about a second on the main thread) to read the few leading rows. Only the
# rows it reads are widened now, and they come out the same.

import tracemalloc
import types

import numpy as np

from conftest import load_addon_module

client = load_addon_module("core.client")
utils = load_addon_module("core.utils")

VERTS, FRAMES = 4_000, 12


class _Vertices:
    def __init__(self, co):
        self._co = co

    def foreach_get(self, name, out):
        assert name == "co"
        out[:] = self._co.ravel()


def fake_object(n):
    obj = types.SimpleNamespace()
    obj.type = "MESH"
    obj.data = types.SimpleNamespace(
        vertices=_Vertices(np.zeros((n, 3), np.float64)))
    obj.animation_data = None
    obj.parent = None
    obj.constraints = []
    return obj


def capture():
    rng = np.random.default_rng(3)
    return (rng.random((FRAMES, VERTS, 3)) * 7 - 3).astype("<f")


def patched(monkeypatch, cache):
    monkeypatch.setattr(client, "has_static_deform_animation", lambda obj: True)
    monkeypatch.setattr(client, "get_static_deform_cache", lambda obj: cache)
    monkeypatch.setattr(utils, "has_deforming_modifier_stack", lambda obj: False)
    inv = np.array([[1.0, 0.5, 0, 2.0], [0, 1, 0.25, -1.0], [0, 0, 2, 0.5], [0, 0, 0, 1]])
    monkeypatch.setattr(client, "inv_world_matrix", lambda obj: inv)
    scene = types.SimpleNamespace(frame_current=1, frame_subframe=0.0)
    monkeypatch.setattr(client.bpy, "context", types.SimpleNamespace(scene=scene),
                        raising=False)
    return inv


def test_the_leading_rows_are_the_widened_rows_of_the_capture(monkeypatch):
    cache = capture()
    inv = patched(monkeypatch, cache)
    obj = fake_object(VERTS)
    rows = client._leading_gap_rows(3, VERTS, obj, 1)
    assert len(rows) == 3
    for i, row in enumerate(rows):
        want = cache[i].astype(np.float64) @ inv[:3, :3].T + inv[:3, 3]
        assert row.dtype == np.float64 and np.array_equal(row, want)
    # Past the capture's end a gap frame is the rest pose.
    rows = client._leading_gap_rows(FRAMES + 2, VERTS, obj, 1)
    assert len(rows) == FRAMES + 2
    assert np.array_equal(rows[-1], np.zeros((VERTS, 3)))


def test_the_capture_is_not_widened_whole(monkeypatch):
    cache = capture()
    patched(monkeypatch, cache)
    obj = fake_object(VERTS)
    tracemalloc.start()
    try:
        client._leading_gap_rows(1, VERTS, obj, 1)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    # One row widened, the rest pose and a little working space; the whole
    # capture widened is FRAMES x 24 * VERTS.
    assert peak < 6 * VERTS * 24
    assert peak < 0.5 * cache.size * 8
