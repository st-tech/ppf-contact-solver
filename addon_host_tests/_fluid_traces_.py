# File: _fluid_traces_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
"""The kept tracers of the fetched frames (``core.fluid_traces``): what is
followed again when the frames change, and what is drawn."""

import os

import numpy as np
import pytest

from _fluid_cache_ import cache  # noqa: F401
from _fluid_tracer_ import FPS, air, moving, sheet
from conftest import load_addon_module

fc = load_addon_module("core.fluid_cache")
ff = load_addon_module("core.fluid_frame")
ft = load_addon_module("core.fluid_tracer")
tz = load_addon_module("core.fluid_traces")
synthetic = load_addon_module("debug.synthetic_fluid")

SCENE = synthetic.session_toml(["Wind"], 0.05)
SETTINGS = ((0, ft.Settings(count=40, life=3)),)


@pytest.fixture
def fetched(cache):
    """Frames as a fetch leaves them, on demand: ``fetched(n, speed)``."""
    rest, tri = sheet()
    surfaces = moving(tri, len(rest))

    def put(n, speed=1.0):
        blob = ff.encode([air(lambda p, t: np.array([0.0, speed, 0.0]), n / FPS)])
        fc.commit(fc.stage(fc.directory(), n, 0, SCENE, blob, surfaces, rest))

    yield put
    tz.forget()


def follow(settings=SETTINGS):
    trace = tz.want(fc.directory(), fc.signatures(), settings)
    trace.wait()
    assert not trace.error, trace.error
    return trace


def places(trace):
    return [m[0].place.copy() for m in trace.moments]


def same(a, b):
    return all(np.array_equal(x, y, equal_nan=True) for x, y in zip(a, b, strict=True))


def test_every_order_of_asking_gives_the_same_tracers(fetched):
    for n in range(6):
        fetched(n)
    whole = places(follow())
    assert len(whole) == 6
    # Frame by frame, as a run is fetched while it goes on.
    fc.clear_fluid_cache()
    tz.forget()
    serials = set()
    for n in range(6):
        fetched(n)
        serials.add(follow().serial)
    assert len(serials) == 1, "a frame more goes on with the same trace"
    assert same(places(tz.current()), whole)
    # Other settings, and back.
    follow(((0, ft.Settings(count=40, life=4)),))
    assert same(places(follow()), whole)


def test_a_replaced_frame_is_followed_again_from_there(fetched):
    for n in range(6):
        fetched(n)
    before = follow()
    old = places(before)
    fetched(3, speed=4.0)
    now = follow()
    assert now is not before
    assert now.moments[2] is before.moments[2], "what came before is kept"
    assert not same(places(now)[3:4], old[3:4])
    # A resumed run drops the later frames.
    fc.drop_frames_after(2)
    now = follow()
    assert [n for n, _ in now.frames] == [0, 1, 2] and same(places(now), old[:3])
    assert now.index(3) == -1 and now.index(2) == 2


def test_frames_without_surfaces_are_told_apart(fetched):
    fetched(0)
    assert all(mark is not None for _, mark in fc.signatures())
    os.remove(fc.surface_file(fc.directory(), 0))
    fc._bump()
    assert fc.signatures() == [(0, None)]


def test_a_file_that_goes_missing_is_said_and_the_thread_ends(fetched):
    for n in range(3):
        fetched(n)
    frames = fc.signatures()
    os.remove(os.path.join(fc.directory(), "fluid_1.bin"))
    trace = tz.want(fc.directory(), frames, SETTINGS)
    trace.wait()
    assert "fluid_1.bin" in trace.error and not trace.running
    # Asked again, it is not tried again and again.
    assert tz.want(fc.directory(), frames, SETTINGS) is trace and not trace.running


def test_forget_ends_a_trace_that_is_going_on(fetched):
    for n in range(30):
        fetched(n)
    trace = tz.want(fc.directory(), fc.signatures(), ((0, ft.Settings(count=2000, life=30)),))
    tz.forget()
    trace.wait()
    assert not trace.running and len(trace.moments) < 30 and tz.current() is None


def test_the_trails_follow_each_life_alone(fetched):
    for n in range(8):
        fetched(n)
    trace = follow()
    for frame in range(8):
        lines, colors, points, point_colors = tz.trails(trace, frame, 4, 2.0)
        assert len(points) == np.isfinite(trace.moments[frame][0].place[:, 0]).sum()
        assert len(lines) == len(colors) and len(points) == len(point_colors)
        assert np.isfinite(lines).all() and np.isfinite(colors).all()
        # The air moves by 1/30 a frame: no line jumps to where another began.
        ends = lines.reshape(-1, 2, 3)
        long = np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)
        assert len(long) == 0 or long.max() < 1.01 / FPS / ft.PARTS
        # A life of 3 frames leaves 12 pieces at most.
        assert len(ends) <= 40 * 3 * ft.PARTS
        assert (colors[:, 3] <= 1).all()
    assert len(tz.trails(trace, 7, 0, 2.0)[0]) == 0
    # A frame that was not followed draws nothing.
    assert [len(a) for a in tz.trails(trace, 99, 4, 2.0)] == [0, 0, 0, 0]


def test_a_first_save_keeps_what_was_followed(fetched, tmp_path):
    for n in range(4):
        fetched(n)
    before = follow()
    there = tmp_path / "saved"
    os.rename(fc.directory(), there)
    now = tz.want(str(there), fc.signatures(), SETTINGS)
    now.wait()
    assert not now.error and now.moments[3] is before.moments[3]
