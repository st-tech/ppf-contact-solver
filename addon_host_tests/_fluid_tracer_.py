# File: _fluid_tracer_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
"""Tracers in air whose flow is known (``core.fluid_tracer``). No solver."""

import dataclasses

import numpy as np
import pytest

from conftest import load_addon_module

ff = load_addon_module("core.fluid_frame")
fs = load_addon_module("core.fluid_surface")
ft = load_addon_module("core.fluid_tracer")
synthetic = load_addon_module("debug.synthetic_fluid")

CELL = 0.05
FPS = 30.0


def air(flow, time, *, half=2, cell=CELL, wind=(0, 0, 0), exact=False):
    """Blocks around the origin with ``flow(points, time)`` at their cells.
    *exact* leaves out the rounding of the file's half floats."""
    b = np.stack(np.meshgrid(*[np.arange(-half, half)] * 3, indexing="ij"), -1).reshape(-1, 3)
    c = np.arange(ff.SIDE) + 0.5
    z, y, x = np.meshgrid(c, c, c, indexing="ij")
    at = (b[:, :, None, None, None] * ff.SIDE + np.stack([x, y, z])[None]) * cell
    v = flow(np.moveaxis(at, 1, -1).reshape(-1, 3), time)
    v = np.moveaxis(np.broadcast_to(v, (at.size // 3, 3)).reshape(len(b), 8, 8, 8, 3), -1, 1)
    none = np.zeros((len(b), 8, 8, 8))
    frame = ff.make_frame(0, np.c_[b, np.zeros(len(b), int)], (0, 0, 0), cell, time, wind,
                          v, none)
    if exact:
        order = np.lexsort((b[:, 0], b[:, 1], b[:, 2]))
        frame = dataclasses.replace(frame, velocity=v[order], scale_velocity=1.0)
    return frame


def no_surface():
    e = np.zeros((0, 3), np.int64)
    return fs.Surfaces(np.zeros(0, np.int64), e, np.zeros(0, np.int64),
                       np.zeros((0, 3)), e, np.zeros(0, np.int64))


def sheet(n=6, size=0.5):
    """A square across X: its places at X = 0, and its triangles."""
    g = np.linspace(-size, size, n)
    y, z = np.meshgrid(g, g, indexing="ij")
    points = np.stack([np.zeros(n * n), y.ravel(), z.ravel()], 1)
    i = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)).ravel()
    tri = np.concatenate([np.c_[i, i + 1, i + n], np.c_[i + 1, i + n + 1, i + n]])
    return points, tri


def moving(tri, k):
    e = np.zeros((0, 3), np.int64)
    return fs.Surfaces(np.arange(k), tri, np.zeros(len(tri), np.int64), np.zeros((0, 3)), e,
                       np.zeros(0, np.int64))


def follow(start, frames, flow, *, surfaces=None, points=None, dt=1 / FPS, cfl=1.0,
           stop=lambda: False, **kw):
    """The places of tracers put at *start*, one array a frame."""
    start = np.asarray(start, dtype=float)
    held = [air(flow, n * dt, **kw) for n in range(frames)]
    empty = np.zeros((0, 3))

    def read(n):
        return held[n], points(n * dt) if points else empty

    settings = ft.Settings(count=len(start), life=10 ** 6, steady=False, cfl=cfl)
    tracer = ft.Tracer(surfaces or no_surface(), 0, settings, 0, read, stop)
    m = dataclasses.replace(tracer.begin(0), place=start.copy())
    out = [m]
    for n in range(1, frames):
        out.append(tracer.advance(out[-1], n))
    return out


def turn(p, t):
    """Solid rotation about Z, once in 2 pi."""
    return np.stack([-p[:, 1], p[:, 0], 0 * p[:, 0]], 1)


def test_a_uniform_wind_carries_them_along():
    wind = (3.0, 0.5, -1.0)
    start = np.random.default_rng(0).uniform(-0.6, -0.2, (50, 3)) * [1, 1, -1]
    got = follow(start, 6, lambda p, t: np.array(wind), wind=wind)
    for n, m in enumerate(got):
        assert np.allclose(m.place, start + np.array(wind) * n / FPS, atol=1e-4)
        assert n == 0 or np.allclose(m.speed, np.linalg.norm(wind), rtol=1e-3)
    # The places in between are on the way.
    assert np.allclose(got[1].way[1], start + np.array(wind) * 0.5 / FPS, atol=1e-4)


def test_a_solid_rotation_returns_and_its_error_falls_at_third_order():
    start = np.array([[0.5, 0, 0], [0, 0.3, 0.1], [-0.2, -0.2, -0.3]])
    # Few long frames, so that the steps of the tracers are what matters.
    errors, steps = [], []
    for cfl in (4.0, 2.0, 1.0, 0.5):
        asked = []
        end = follow(start, 5, turn, dt=2 * np.pi / 4, cfl=cfl, exact=True,
                     stop=lambda asked=asked: asked.append(1))[-1].place
        errors.append(np.linalg.norm(end - start, axis=1).max())
        steps.append(len(asked))        # asked once a step
    order = -np.polyfit(np.log(steps), np.log(errors), 1)[0]
    print("rotation errors", errors, "steps", steps, "order", order)
    assert 2.7 < order < 3.3
    assert errors[2] < 0.01 * CELL


def test_a_flow_that_changes_gives_path_lines_and_not_stream_lines():
    def swing(p, t):
        return np.array([1.0, 2.0 * np.cos(6 * t), 0.0])

    start = np.array([[-0.6, 0.0, 0.0]])
    got = follow(start, 25, swing)
    t = np.arange(25) / FPS
    path = np.stack([start[0, 0] + t, np.sin(6 * t) / 3, 0 * t], 1)
    place = np.array([m.place[0] for m in got])
    assert np.abs(place - path).max() < 0.1 * CELL
    # The line of the flow at time 0 goes straight up: far from where it went.
    assert np.abs(place[-1] - (start[0] + t[-1] * np.array([1.0, 2.0, 0.0]))).max() > 10 * CELL


def tracks(got):
    """Every kept place, ``(times in frames, places)``."""
    times, places = [0.0], [got[0].place]
    for n in range(1, len(got)):
        for k, p in enumerate((*got[n].way, got[n].place)):
            times.append(n - 1 + (k + 1) / ft.PARTS)
            places.append(p)
    return np.array(times), np.array(places)


@pytest.mark.parametrize("speed", [0.0, 6.0])
def test_none_crosses_a_sheet_and_the_two_sides_do_not_mix(speed):
    """Air along Y, up on one side of the sheet and down on the other, both
    pressing on it, while it swings by up to four cells a frame."""
    rest, tri = sheet()

    def where(t):
        return 0.3 * np.sin(speed / 0.3 * t)

    def flow(p, t):
        side = np.where(p[:, 0] > where(t), 1.0, -1.0)
        return np.stack([-1.5 * side + speed * np.cos(speed / 0.3 * t), 1.0 * side, 0 * side], 1)

    rng = np.random.default_rng(1)
    # The air takes them a third of a unit along; the edge is at a half.
    start = rng.uniform(-0.1, 0.1, (1500, 3))
    start[:, 0] = rng.uniform(1e-4, 0.12, 1500) * rng.choice([-1, 1], 1500)
    got = follow(start, 11, flow, surfaces=moving(tri, len(rest)),
                 points=lambda t: rest + [where(t), 0, 0], half=3)
    side = np.sign(start[:, 0])
    # Between two frames the sheet goes straight.
    times, places = tracks(got)
    straight = np.interp(times, np.arange(11), [where(n / FPS) for n in range(11)])
    assert np.isfinite(places).all()
    assert ((places[..., 0] - straight[:, None]) * side > 0).all()
    end = got[-1].place
    # No tracer near the sheet was moved by the air of the other side: all of
    # one side went the same way, at that side's speed.
    went = (end - start)[:, 1] * side
    assert np.abs(went - 10 / FPS).max() < 1e-3


def test_a_tracer_beside_a_sheet_that_carries_its_air_stays_beside_it():
    """The sheet and all its air move alike, by several cells a frame."""
    rest, tri = sheet()
    start = np.array([[0.01, 0.1, 0.0], [-0.01, 0.0, 0.1], [0.06, -0.1, 0.1]]) - [0.2, 0, 0]
    got = follow(start, 5, lambda p, t: np.array([4.0, 0, 0]), surfaces=moving(tri, len(rest)),
                 points=lambda t: rest + [4.0 * t - 0.2, 0, 0])
    assert np.allclose(got[-1].place, start + [4 * 4 / FPS, 0, 0], atol=1e-3)


def test_a_corner_that_closes_holds_or_ends_them_and_lets_none_out():
    """Two sheets close on the tracers between them."""
    rest, tri = sheet()
    n = len(rest)

    def points(t):
        gap = max(0.2 - 2.0 * t, 0.002)
        return np.concatenate([rest - [gap, 0, 0], rest + [gap, 0, 0]])

    start = np.random.default_rng(2).uniform(-1, 1, (300, 3)) * [0.19, 0.3, 0.3]
    got = follow(start, 6, lambda p, t: np.array([0.0, 0, 0]),
                 surfaces=moving(np.concatenate([tri, tri + n]), 2 * n), points=points)
    for k, m in enumerate(got):
        live = np.isfinite(m.place[:, 0])
        gap = max(0.2 - 2.0 * k / FPS, 0.002)
        assert (np.abs(m.place[live, 0]) < gap).all()
    print("left between", live.sum(), "ended", got[-1].held)
    assert live.sum() + got[-1].held == 300


def test_a_closed_solid_lets_none_in_and_none_is_released_in_it():
    sh = load_addon_module("core.fluid_sheets")
    from _fluid_sheets_ import ball
    points, tri = ball()
    points = 0.2 * points
    e = np.zeros((0, 3), np.int64)
    still = fs.Surfaces(np.zeros(0, np.int64), e, np.zeros(0, np.int64), points, tri,
                        np.zeros(len(tri), np.int64))
    held = [air(lambda p, t: np.array([3.0, 0, 0]), n / FPS) for n in range(12)]
    box = (-0.3, -0.3, -0.3, 0.6, 0, 0, 0, 0.6, 0, 0, 0, 0.6)
    for kw in ({"release": "BOX", "box": box}, {"release": "OBJECTS"},
               {"release": "SLICE", "plane": (2, 0.05)}):
        tracer = ft.Tracer(still, 0, ft.Settings(count=400, life=8, **kw), 0,
                           lambda n: (held[n], np.zeros((0, 3))))
        m = tracer.begin(0)
        some = 0
        for n in range(1, 12):
            m = tracer.advance(m, n)
            for at in (m.place, *m.way):
                at = at[np.isfinite(at[:, 0])].astype(float)
                some += len(at)
                assert not sh.inside(at, points[tri], np.ones(len(tri))).any()
                if kw["release"] == "SLICE":
                    assert len(at) > 50
        assert some > 1000


def test_the_velocity_is_that_of_the_flow_views_reader():
    frame = synthetic.vortex_ring(ff, 0.2, half_blocks=2)
    assert len(np.unique(frame.blocks[:, 3])) == 2
    low, high = frame.bounds()
    rng = np.random.default_rng(3)
    x = rng.uniform(low - 0.1, high + 0.1, (4000, 3))
    want = frame.sample(x, "velocity")
    for part in (slice(0, 20), slice(0, 200), slice(None)):
        got = ft.Air(frame)
        for y, w in ((x[part], want[part]), (x[:5], want[:5])):
            assert np.allclose(got.velocity(y, got.block(y)), w, atol=1e-5)


def test_the_same_tracers_whatever_was_asked_first():
    flow = [air(turn, n / FPS) for n in range(9)]
    settings = ft.Settings(count=100, life=4, release="BOX",
                           box=(-0.5, -0.5, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0.1))

    def make():
        return ft.Tracer(no_surface(), 0, settings, 0, lambda n: (flow[n], np.zeros((0, 3))))

    one = make()
    first = [one.begin(0)]
    for n in range(1, 9):
        first.append(one.advance(first[-1], n))
    # Taken up again in the middle by another one.
    m = make().advance(first[4], 5)
    m = make().advance(m, 6)
    assert np.array_equal(m.place, first[6].place, equal_nan=True)
    assert np.array_equal(m.way, first[6].way, equal_nan=True)
    # The count holds, and none is older than its life.
    for n, m in enumerate(first):
        assert np.isfinite(m.place[:, 0]).all()
        assert (n - ft.born(settings, 0, n) < 4 + 1e-9).all()


def test_a_single_release_and_a_gap_between_frames():
    held = {n: air(lambda p, t: np.array([1.0, 0, 0]), n / FPS) for n in (0, 1, 5, 6)}
    settings = ft.Settings(count=10, life=4, steady=False, at_frame=1, release="BOX",
                           box=(-0.5, 0, 0, 0.1, 0, 0, 0, 0.1, 0, 0, 0, 0.1))
    tracer = ft.Tracer(no_surface(), 0, settings, 0, lambda n: (held[n], np.zeros((0, 3))))
    a = tracer.begin(0)
    assert not np.isfinite(a.place).any()
    b = tracer.advance(a, 1)
    assert np.isfinite(b.place).all() and not np.isfinite(b.way).any()
    c = tracer.advance(b, 5)        # over at frame 5
    assert np.allclose(c.way[1], b.place + [2 / FPS, 0, 0], atol=1e-4)
    assert not np.isfinite(c.place).any()


def test_a_trace_can_be_stopped():
    tracer = ft.Tracer(no_surface(), 0, ft.Settings(
        count=5, release="BOX", box=(0, 0, 0, .1, 0, 0, 0, .1, 0, 0, 0, .1)), 0,
        lambda n: (air(turn, n / FPS), np.zeros((0, 3))), stop=lambda: True)
    with pytest.raises(ft.Stopped):
        tracer.advance(tracer.begin(0), 1)
