# File: _negative_scene_start_still_moves_the_timeline_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A fetch moves the scene to the latest frame it applied. "Nothing applied
# yet" was the number 0, so a scene whose start is negative and whose frames
# land at or below 0 never moved the timeline or the viewport.

import inspect

from conftest import load_addon_module

CLIENT = load_addon_module("core.client")


def test_the_latest_frame_is_the_first_one_even_at_or_below_zero():
    latest = CLIENT.latest_blender_frame
    assert latest(None, -7) == -7
    assert latest(None, 0) == 0
    assert latest(-7, -3) == -3
    assert latest(-3, -7) == -3


def test_the_scene_is_moved_whenever_a_frame_was_applied():
    src = inspect.getsource(CLIENT)
    assert "if max_blender_frame is not None:" in src
    assert "if max_blender_frame > 0:" not in src
