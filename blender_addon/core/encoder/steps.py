# File: blender_addon/core/encoder/steps.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""Encodes written in steps.

A heavy encode is a generator: it does a part of its work, yields, and
returns its result at the end. ``drain`` runs it to the end at once, for a
script, an MCP call or a headless Blender; the staged operators run it a
slice at a time from their timer, so the interface keeps turning.
"""

import hashlib

import numpy as np

#: Bytes of an array hashed between two yields (about 25 ms of sha256 where
#: the CPU's SHA instructions reach Python, 0.1 s where they do not).
SHA256_BYTES_PER_STEP = 8 << 20


def drain(steps):
    """Run the generator *steps* to its end and give what it returns."""
    while True:
        try:
            next(steps)
        except StopIteration as done:
            return done.value


def restore_frame(scene, frame, subframe: float = 0.0) -> None:
    """Put *scene* back on *frame* at the end of steps that moved it. Steps
    ended by a file load are closed after their scene is gone, and then there
    is nothing to put back."""
    try:
        scene.frame_set(frame, subframe=subframe)
    except ReferenceError:  # the file holding the scene was closed
        pass


def sha256_steps(array):
    """The sha256 (hex) of the bytes of *array*, in steps of about
    ``SHA256_BYTES_PER_STEP``, a few rows of its first axis at a time.

    ``hashlib.sha256(array.tobytes())`` copied the whole array and hashed it
    in one call: 240 MB for a capture of 200,000 vertices x 100 frames, one
    stall of about 190 ms, and ten times that where sha256 has no hardware
    help. The rows are fed to the hash as they lie, and the digest is the
    same, so a digest stored by an earlier version still matches.
    """
    digest = hashlib.sha256()
    row_bytes = max(1, int(np.prod(array.shape[1:])) * array.itemsize)
    per_step = max(1, SHA256_BYTES_PER_STEP // row_bytes)
    for start in range(0, array.shape[0], per_step):
        digest.update(np.ascontiguousarray(array[start:start + per_step]))
        yield
    return digest.hexdigest()
