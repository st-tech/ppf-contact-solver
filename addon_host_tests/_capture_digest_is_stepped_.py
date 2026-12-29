# File: _capture_digest_is_stepped_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The upload hash fingerprints a STATIC object's captured deformation by its
# bytes. It copied the whole capture and hashed it in one call, a single step
# of the hash walk (about 190 ms for 240 MB, and ten times that where sha256
# has no hardware help). It is hashed in steps of a few frames now, with no
# copy, and the digest is the one the old call gave, so stored upload hashes
# stay valid.

import hashlib
import tracemalloc

import numpy as np
import pytest

from conftest import load_addon_module

steps_mod = load_addon_module("core.encoder.steps")


def digest_and_steps(cache):
    steps = 0
    gen = steps_mod.sha256_steps(cache)
    while True:
        try:
            next(gen)
        except StopIteration as done:
            return done.value, steps
        steps += 1


@pytest.mark.parametrize("shape", [(1, 5, 3), (7, 40, 3), (3, 0, 3), (0, 4, 3), (50, 1000, 3)])
def test_the_digest_is_the_one_of_the_whole_bytes(shape):
    cache = np.random.default_rng(5).random(shape).astype("<f")
    digest, _ = digest_and_steps(cache)
    assert digest == hashlib.sha256(cache.tobytes()).hexdigest()


def test_a_view_that_is_not_contiguous_hashes_as_its_bytes():
    cache = np.random.default_rng(6).random((6, 20, 3)).astype("<f")[:, ::2]
    digest, _ = digest_and_steps(cache)
    assert digest == hashlib.sha256(cache.tobytes()).hexdigest()


def test_a_large_capture_is_hashed_in_steps_without_a_copy(monkeypatch):
    monkeypatch.setattr(steps_mod, "SHA256_BYTES_PER_STEP", 1 << 16)
    cache = np.random.default_rng(7).random((40, 2000, 3)).astype("<f")
    tracemalloc.start()
    try:
        digest, steps = digest_and_steps(cache)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert digest == hashlib.sha256(cache.tobytes()).hexdigest()
    # 40 frames of 24 kB, 64 kB a step: the walk yields between slices.
    assert steps >= cache.nbytes // (1 << 16)
    assert peak < cache.nbytes // 20
