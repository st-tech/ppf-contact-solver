# File: frontend/tests/_animate_reload_reports_failure_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# The animation's Reload button shows a failed frame read in its status label
# instead of leaving the label and the frame count as they were with no
# message, and a good reload still extends the frames and the slider.

from __future__ import annotations

from types import SimpleNamespace

from frontend._session_ import FixedSession


class _Get:
    def __init__(self, latest):
        self._latest = latest

    def latest_frame(self):
        if isinstance(self._latest, Exception):
            raise self._latest
        return self._latest

    def vertex(self, i):
        return (f"v{i}", None)


def _widgets():
    return (
        SimpleNamespace(disabled=False, description="Reload"),
        SimpleNamespace(max=2),
        SimpleNamespace(value="Loaded 2 frames"),
    )


def test_a_failed_read_is_shown_and_the_button_is_released():
    button, slider, label = _widgets()
    frames = ["a", "b"]
    fake = SimpleNamespace(get=_Get(OSError("disk gone")))
    FixedSession._reload_animation(fake, button, frames, slider, label)
    assert "disk gone" in label.value and label.value.startswith("Reload failed")
    assert frames == ["a", "b"] and slider.max == 2
    assert button.description == "Reload" and button.disabled is False


def test_new_frames_extend_the_list_and_the_slider():
    button, slider, label = _widgets()
    frames = ["a", "b"]
    fake = SimpleNamespace(get=_Get(4))
    FixedSession._reload_animation(fake, button, frames, slider, label)
    assert frames == ["a", "b", "v2", "v3"] and slider.max == 4
    assert label.value == "Loaded 4 frames"
    assert button.description == "Reload" and button.disabled is False
