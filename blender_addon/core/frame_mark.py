# File: core/frame_mark.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The timeline position a step puts back after it moved the frame.


def frame_mark(scene) -> tuple[int, float]:
    """The whole position of *scene*'s timeline: the frame and the subframe.

    A timeline can rest between two frames (the timeline's Show Subframe), and
    ``frame_set`` with a whole frame puts the subframe at zero, so a step that
    saved only ``frame_current`` and put it back moved the artist's playhead.
    """
    return scene.frame_current, scene.frame_subframe


def at_mark(scene, mark: tuple[int, float]) -> bool:
    """Whether *scene*'s timeline is already at *mark*."""
    return frame_mark(scene) == mark


def restore_mark(scene, mark: tuple[int, float]) -> None:
    """Put *scene*'s timeline back at *mark*."""
    scene.frame_set(mark[0], subframe=mark[1])
