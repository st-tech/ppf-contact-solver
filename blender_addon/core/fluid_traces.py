# File: fluid_traces.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""The tracers of the fetched frames, followed on a thread of their own.

They are followed once, from the first frame on, and kept: playing, jumping and
going backward read what is kept. A frame that is fetched later is added at the
end, and one that was replaced has them followed again from there. No Blender
in this module, and none may be called from the thread.
"""

from __future__ import annotations

import itertools
import os
import threading

import numpy as np

from . import fluid_cache, fluid_frame, fluid_tracer
from .fluid_frame import solver_to_blender_axes
from .fluid_view import color

_serials = itertools.count(1)
# The trace wanted last, or None.
_current = None


class Trace:
    """The tracers of every simulator under one choice of settings."""

    def __init__(self, folder, frames, settings, kept=()):
        self.serial = next(_serials)
        self.folder, self.settings = folder, settings
        # ``(solver frame, mark of its files)``, and what was traced of them:
        # a ``Moment`` of each simulator, by its index.
        self.frames, self.moments = list(frames), list(kept)
        self.error = ""
        # What the timer that redraws saw last.
        self.seen = None
        self._lock = threading.Lock()
        self._stopped = False
        self._thread = None
        self._tracers = None
        self._files = {}

    # -- main thread --

    def start(self) -> None:
        with self._lock:
            if self._thread is None and not self.error and len(self.moments) < len(self.frames):
                self._thread = threading.Thread(target=self._run, name="fluid tracers", daemon=True)
                self._thread.start()

    def extend(self, frames) -> None:
        with self._lock:
            self.frames = list(frames)
        self.start()

    def stop(self) -> None:
        """End the thread at its next step, without waiting for it."""
        self._stopped = True

    def wait(self) -> None:
        thread = self._thread
        if thread is not None:
            thread.join()

    @property
    def running(self) -> bool:
        return self._thread is not None

    def index(self, frame: int) -> int:
        """The place of solver frame *frame* among those traced, or -1."""
        done = len(self.moments)
        return next((i for i, (n, _) in enumerate(self.frames[:done]) if n == frame), -1)

    # -- the thread --

    def _run(self) -> None:
        try:
            while True:
                with self._lock:
                    i = len(self.moments)
                    if self._stopped or i == len(self.frames):
                        self._thread = None
                        return
                self.moments.append(self._follow(i))
        except fluid_tracer.Stopped:
            self._thread = None
        except Exception as e:
            self.error = str(e) or type(e).__name__
            self._thread = None

    def _read(self, sim: int, n: int):
        """The air of *sim* and the place of the moving vertices in frame *n*."""
        if n not in self._files:
            with fluid_cache.files_in_use:
                with open(os.path.join(self.folder, f"fluid_{n}.bin"), "rb") as file:
                    air = file.read()
                with open(fluid_cache.surface_file(self.folder, n), "rb") as file:
                    place = file.read()
            name = f"surface_{n}.bin"
            for old in sorted(self._files)[:-1]:
                del self._files[old]
            self._files[n] = ({f.sim_index: f for f in fluid_frame.decode(air, f"fluid_{n}.bin")},
                              self._surfaces.points(place, name))
        frames, points = self._files[n]
        return frames[sim], points

    def _follow(self, i: int) -> dict:
        if self._tracers is None:
            with fluid_cache.files_in_use:
                self._surfaces = fluid_cache.load_surfaces(self.folder)
            self._tracers = {
                sim: fluid_tracer.Tracer(self._surfaces, sim, settings, self.frames[0][0],
                                         lambda n, sim=sim: self._read(sim, n),
                                         stop=lambda: self._stopped)
                for sim, settings in self.settings}
        n = self.frames[i][0]
        if i == 0:
            return {sim: t.begin(n) for sim, t in self._tracers.items()}
        return {sim: t.advance(self.moments[i - 1][sim], n) for sim, t in self._tracers.items()}


def want(folder: str, frames, settings) -> Trace:
    """The trace of *frames* (``fluid_cache.signatures``) under *settings*,
    ``(simulator, fluid_tracer.Settings)`` of each. Begins it, goes on with it,
    or answers the one there is."""
    global _current
    frames, now = list(frames), _current
    if now is not None and now.settings == settings:
        if now.folder == folder:
            if now.frames == frames:
                return now
            if now.frames == frames[:len(now.frames)]:
                now.extend(frames)
                return now
        same = 0
        while same < min(len(now.frames), len(frames)) and now.frames[same] == frames[same]:
            same += 1
        kept = now.moments[:same]
    else:
        kept = ()
    forget()
    _current = Trace(folder, frames, settings, kept)
    _current.start()
    return _current


def current() -> Trace | None:
    return _current


def forget() -> None:
    """Stop, and let go of what was kept."""
    global _current
    if _current is not None:
        _current.stop()
    _current = None


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------


def trails(trace: Trace, frame: int, length: int, top: float):
    """What is drawn at solver frame *frame*, Blender's axes: the lines each
    tracer left over the last *length* frames, ``(points, colors)`` with two
    points a piece, and the tracers, ``(points, colors)``."""
    last = trace.index(frame)
    out = [[np.zeros((0, 3))], [np.zeros((0, 4))], [np.zeros((0, 3))], [np.zeros((0, 4))]]
    for sim, settings in trace.settings if last >= 0 else ():
        first = last
        while first > 0 and trace.frames[first - 1][0] >= frame - length:
            first -= 1
        times, places, speeds = [], [], []
        for i in range(first, last + 1):
            m, n = trace.moments[i][sim], trace.frames[i][0]
            if i > first:
                a, before = trace.frames[i - 1][0], trace.moments[i - 1][sim]
                for k, way in enumerate(m.way):
                    s = (k + 1) / fluid_tracer.PARTS
                    times.append(a + s * (n - a))
                    places.append(way)
                    # One released on the way has the speed it arrives with.
                    was = np.where(np.isfinite(before.speed), before.speed, m.speed)
                    speeds.append(was + (m.speed - was) * s)
            times.append(n)
            places.append(m.place)
            speeds.append(m.speed)
        times = np.array(times, dtype=np.float64)
        now = trace.moments[last][sim]
        live = np.flatnonzero(np.isfinite(now.place[:, 0]))
        born = fluid_tracer.born(settings, trace.frames[0][0], frame)[live]
        where = np.stack([p[live] for p in places]).astype(np.float64)
        speed = np.stack([s[live] for s in speeds])
        # Of the life it is in alone.
        there = np.isfinite(where[..., 0]) & np.isfinite(speed) & (times[:, None] >= born - 1e-9)
        rgb = color("speed", np.where(there, speed, 0.0), top)
        alpha = np.clip(1.0 - (frame - times) / max(length, 1), 0.0, 1.0) ** 1.3
        rgba = np.concatenate([rgb, np.broadcast_to(alpha[:, None, None], (*there.shape, 1))], axis=-1)
        where = solver_to_blender_axes(where)
        both = there[:-1] & there[1:]
        out[0].append(np.stack([where[:-1][both], where[1:][both]], axis=1).reshape(-1, 3))
        out[1].append(np.stack([rgba[:-1][both], rgba[1:][both]], axis=1).reshape(-1, 4))
        out[2].append(where[-1])
        out[3].append(np.concatenate([rgb[-1], np.ones((len(live), 1))], axis=1))
    return tuple(np.concatenate(part) for part in out)
