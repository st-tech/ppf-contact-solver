# File: _recapture_waits_for_the_captures_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# solver.recapture_all_deformations(wait=True) runs the steps of the
# Re-capture All Deformations button in one call. It returns only when every
# capture is written, takes the static colliders before the pins, refuses
# beside another job as the button does, and always ends the job it started.

import sys
import types

import pytest

from conftest import load_addon_module

capture_now = load_addon_module("ui.dynamics.capture_now")


class Job:
    """A capture of *ticks* steps that writes down what is called on it."""

    def __init__(self, name, log, ticks=3, start=(True, ""), abort_at=None, error=""):
        self.name, self.log, self.ticks, self.answer = name, log, ticks, start
        self.abort_at, self.error, self.done = abort_at, error, 0

    def start(self, _context, targets):
        self.log.append((self.name, "start", tuple(targets)))
        return self.answer

    def advance(self, _context):
        self.done += 1
        self.log.append((self.name, "step"))
        if self.done == self.abort_at:
            return False, True, self.error
        return self.done < self.ticks, False, ""

    def finalize(self, _context):
        self.log.append((self.name, "write"))
        return 2, 20

    def cleanup(self, _context):
        self.log.append((self.name, "end"))


@pytest.fixture
def scene(monkeypatch):
    def setup(statics=("Body",), pins=((0, 0),), refusal="", static=None, pin=None):
        log = []
        static = Job("static", log, **(static or {}))
        pin = Job("pin", log, **(pin or {}))
        modules = {
            "core": {"__path__": []},
            "core.utils": {"redraw_all_areas": lambda context: None},
            "ui.dynamics.static_deform_ops": {
                "capture_start_refusal": lambda kind: refusal,
                "collect_capturable_static_objects": lambda c, allow_eval=False: list(statics),
                "start_capture_for_objects": static.start, "advance_capture": static.advance,
                "finalize_capture": static.finalize, "cleanup_capture": static.cleanup},
            "ui.dynamics.pin_capture_ops": {
                "collect_capturable_pins": lambda c, cheap=False: list(pins),
                "start_capture_for_pins": pin.start, "advance_pin_capture": pin.advance,
                "finalize_pin_capture": pin.finalize, "cleanup_pin_capture": pin.cleanup},
        }
        for name, attrs in modules.items():
            module = types.ModuleType(f"blender_addon.{name}")
            vars(module).update(attrs)
            monkeypatch.setitem(sys.modules, module.__name__, module)
            parent, _, leaf = module.__name__.rpartition(".")
            if parent in sys.modules:
                monkeypatch.setattr(sys.modules[parent], leaf, module, raising=False)
        return log, types.SimpleNamespace()
    return setup


def test_statics_then_pins_are_written_before_it_returns(scene):
    log, context = scene()
    assert capture_now.recapture_all_now(context) == (2, 2)
    one = [("step",)] * 3 + [("write",), ("end",)]
    assert log == ([("static", "start", ("Body",))] + [("static", *x) for x in one]
                   + [("pin", "start", ((0, 0),))] + [("pin", *x) for x in one])


def test_a_scene_with_one_kind_captures_that_kind(scene):
    log, context = scene(pins=())
    assert capture_now.recapture_all_now(context) == (2, 0)
    assert {entry[0] for entry in log} == {"static"}
    log, context = scene(statics=())
    assert capture_now.recapture_all_now(context) == (0, 2)
    assert {entry[0] for entry in log} == {"pin"}


def test_beside_another_job_it_is_refused_and_touches_nothing(scene):
    log, context = scene(refusal="A bake is in progress; wait for it to finish")
    with pytest.raises(ValueError, match="A bake is in progress"):
        capture_now.recapture_all_now(context)
    assert log == []


def test_nothing_to_capture_is_refused(scene):
    log, context = scene(statics=(), pins=())
    with pytest.raises(ValueError, match="No deformations to capture"):
        capture_now.recapture_all_now(context)
    assert log == []


def test_a_capture_that_stops_writes_nothing_and_ends_its_job(scene):
    log, context = scene(static={"abort_at": 2, "error": "'Body' changed its vertex count"})
    with pytest.raises(ValueError, match="changed its vertex count"):
        capture_now.recapture_all_now(context)
    assert ("static", "write") not in log and log[-1] == ("static", "end")
    assert all(entry[0] == "static" for entry in log)


def test_a_capture_that_does_not_start_says_why(scene):
    log, context = scene(static={"start": (False, "'Body' has no vertices; skipped")})
    with pytest.raises(ValueError, match="has no vertices"):
        capture_now.recapture_all_now(context)
    assert [entry[1] for entry in log] == ["start"]
