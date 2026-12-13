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
