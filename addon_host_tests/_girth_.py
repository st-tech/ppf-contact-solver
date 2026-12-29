# File: _girth_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# core/girth.py, the tape laid round a body: the same lengths to the last bit as
# a face at a time measured, without a Python call per face, and an answer kept
# under all it is made of. No Blender needed.

import importlib.util
import os
import sys

import numpy as np

CORE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "blender_addon", "core")

_spec = importlib.util.spec_from_file_location("girth", os.path.join(CORE, "girth.py"))
girth = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(girth)


def _joined(parent, x):
    while parent.setdefault(x, x) != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def _one_face_at_a_time(points, tri, height, hull) -> float:
    z = points[tri][:, :, 2] - height
    cut = tri[(z.min(axis=1) < 0.0) & (z.max(axis=1) >= 0.0)]
    if not len(cut):
        return 0.0
    parent, crossed = {}, {}
    for face in cut.tolist():
        ends = []
        for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            low, high = points[a, 2] - height, points[b, 2] - height
            if (low < 0.0) != (high < 0.0):
                key = (min(a, b), max(a, b))
                crossed[key] = points[a, :2] + (points[b, :2] - points[a, :2]) * (low / (low - high))
                ends.append(key)
        parent[_joined(parent, ends[0])] = _joined(parent, ends[1])
    parts: dict = {}
    for key, at in crossed.items():
        parts.setdefault(_joined(parent, key), []).append(at)
    parts = [np.array(part) for part in parts.values()]
    centers = np.array([(part.min(axis=0) + part.max(axis=0)) / 2.0 for part in parts])
    inside = [part for part, on in zip(parts, girth._within(hull, centers)) if on]
    if not inside:
        return 0.0
    tape = girth._hull(np.concatenate(inside))
    return float(np.linalg.norm(np.roll(tape, -1, axis=0) - tape, axis=1).sum())


def _tube(around, up, radius=1.0, at=(0.0, 0.0), rng=None):
    """An upright tube of *around* by *up* vertices, its faces mixed."""
    turn = np.linspace(0.0, 2.0 * np.pi, around, endpoint=False)
    z = np.linspace(0.0, 2.0, up)
    points = np.array([(at[0] + radius * np.cos(t), at[1] + radius * np.sin(t), h) for h in z for t in turn])
    if rng is not None:
        points += 0.02 * rng.standard_normal(points.shape)
    tri = []
    for row in range(up - 1):
        for k in range(around):
            a, b = row * around + k, row * around + (k + 1) % around
            tri += [(a, b, b + around), (a, b + around, a + around)]
    tri = np.array(tri)
    if rng is not None:
        tri = tri[rng.permutation(len(tri))]
    return points, tri


def _join(*bodies):
    base = np.cumsum([0] + [len(p) for p, _ in bodies])
    return np.concatenate([p for p, _ in bodies]), np.concatenate([t + b for (_, t), b in zip(bodies, base)])


def test_the_same_lengths_as_one_face_at_a_time():
    rng = np.random.default_rng(7)
    points, tri = _join(_tube(37, 12, rng=rng), _tube(11, 9, 0.3, (1.7, 0.0), rng), _tube(9, 5, 0.2, (9.0, 0.0), rng))
    body = girth._Body(points, tri)
    hulls = [girth._hull(np.array([(-1.2, -1.2), (2.5, -1.2), (2.5, 1.2), (-1.2, 1.2)])),
             girth._hull(np.array([(-1.2, -1.2), (1.2, -1.2), (0.0, 1.2)])),
             girth._hull(np.array([(5.0, 5.0), (6.0, 5.0), (5.0, 6.0)]))]
    some = 0
    # Every vertex height too, where a face touches the plane.
    for height in [*np.linspace(-0.1, 2.1, 60), *points[::17, 2]]:
        for hull in hulls:
            want = _one_face_at_a_time(points, tri, float(height), hull)
            assert girth._girth(body, float(height), hull) == want
            some += want > 0.0
    assert some > 50


def _python_calls(run) -> int:
    calls = [0]

    def seen(frame, event, arg):
        calls[0] += event == "call"

    sys.setprofile(seen)
    try:
        run()
    finally:
        sys.setprofile(None)
    return calls[0]


def test_a_height_makes_no_python_call_per_face():
    hull = girth._hull(np.array([(-2.0, -2.0), (2.0, -2.0), (2.0, 2.0), (-2.0, 2.0)]))
    counts = []
    for around in (50, 800):
        body = girth._Body(*_tube(around, 4))
        counts.append(_python_calls(lambda: girth._girth(body, 0.5, hull)))
    assert counts[1] < 2 * counts[0], counts


def _walk(tape, ring, length):
    steps = tape.way_down(ring, length)
    taken = 0
    while True:
        try:
            next(steps)
            taken += 1
        except StopIteration as stop:
            return stop.value, taken


def test_an_answer_is_kept_under_all_it_is_made_of(monkeypatch):
    girth._ways.clear()
    points, tri = _tube(24, 40)
    ring = np.array([(1.3 * np.cos(t), 1.3 * np.sin(t), 1.9) for t in np.linspace(0, 6, 12)])
    first, taken = _walk(girth.Tape(points, tri), ring, 100.0)
    assert taken > 100 and first > 1.0, (first, taken)
    # The same body and opening again: no height is measured.
    assert _walk(girth.Tape(points.copy(), tri.copy()), ring.copy(), 100.0) == (first, 0)
    moved = points.copy()
    moved[0, 0] += 1e-3
    other_tri = tri.copy()
    other_tri[0] = tri[0][[1, 2, 0]]
    changed = ring.copy()
    changed[0, 0] += 1e-3
    for tape, at, length in ((girth.Tape(moved, tri), ring, 100.0), (girth.Tape(points, other_tri), ring, 100.0),
                             (girth.Tape(points, tri), changed, 100.0), (girth.Tape(points, tri), ring, 99.0)):
        assert _walk(tape, at, length)[1] > 0
    monkeypatch.setattr(girth, "STEP", 2 * girth.STEP)
    assert _walk(girth.Tape(points, tri), ring, 100.0)[1] > 0
    for k in range(girth.KEPT + 8):
        _walk(girth.Tape(points, tri), ring, 0.001 * k)
    assert len(girth._ways) == girth.KEPT
