# File: capture_end.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# How a deformation capture reads a frame and how it ends, for the STATIC
# colliders' job and the pins'.
#
# Once the last frame is in, the job goes on in steps with the interface
# turning: each capture is written beside the cache file it will replace
# (``pc2.StagedCapture``), the frame and the solver caches the job found are
# put back, and what can have changed under the job is asked once more. Only
# then are the staged files put in place, all in one timer event, which ends
# the job. A stop, a failure, an undo or a file load before that leaves every
# earlier capture as it was.
#

import contextlib
import time

from ...core import stepped
from ...core.utils import eval_deform_local_positions
from ...core.uuid_registry import get_object_by_uuid


class FrameReader:
    """Reads the points of the captured objects over the frames of one slice.

    The modifiers a read has to hide stay hidden until the slice ends, where
    :func:`slice_of_frames` shows them again: each frame was otherwise
    evaluated with the Subdivision of a garment and then again without it.
    *hides*, kept by the job, names them for the next slice, which hides them
    before it evaluates anything. The pins of one object share the read of a
    frame.
    """

    def __init__(self, hides: dict):
        self.hidden: list = []
        self._hides = hides
        self._last = None
        for uid, named in hides.items():
            obj = get_object_by_uuid(uid)
            if obj is not None:
                self._hide(m for m in obj.modifiers
                           if (m.name, m.type) in named and m.show_viewport)

    def _hide(self, modifiers) -> None:
        for modifier in modifiers:
            modifier.show_viewport = False
            self.hidden.append(modifier)

    def points(self, obj, uid: str, context, exclude, frame: int):
        """``eval_deform_local_positions`` of *obj* at *frame*, which the
        scene shows."""
        asked = (uid, frame, frozenset(exclude))
        if self._last is None or self._last[0] != asked:
            cut: list = []
            points = eval_deform_local_positions(
                obj, context, exclude_modifier_names=exclude, cut=cut)
            self._hides.setdefault(uid, set()).update((m.name, m.type) for m in cut)
            self._hide(cut)
            self._last = asked, points
        return self._last[1]


@contextlib.contextmanager
def slice_of_frames(job: dict):
    """Open around the frames one slice of *job* reads: gives its
    :class:`FrameReader`."""
    reader = FrameReader(job["hides"])
    try:
        yield reader
    finally:
        for modifier in reader.hidden:
            modifier.show_viewport = True


def fresh() -> dict:
    """What a job holds of its end before it gets there: ``finish`` the runner
    of the steps, ``staged`` the captures by cache key, and ``restored``
    whether the frame and the caches it found are back. ``hides`` is
    :class:`FrameReader`'s."""
    return {"finish": None, "staged": {}, "restored": False, "hides": {}}


def steps(captures, restore, check=None):
    """Write *captures* (an iterable of ``StagedCapture`` or None), put back
    what the job changed with ``restore()``, then run the steps of
    ``check()``."""
    for capture in captures:
        if capture is not None:
            yield from capture.steps()
    # Each evaluates and draws the scene, so on a timer event of its own.
    yield stepped.WAIT
    restore()
    yield stepped.WAIT
    if check is not None:
        yield from check()


def begin(job: dict, work) -> None:
    job["finish"] = stepped.Runner(work, stepped.Job(""), clock=time.perf_counter)


def advance(job: dict, deadline: float) -> bool:
    """Run steps of the end until *deadline*, at least one. True while there
    are more, False once they are over or stopped the job."""
    done, _ = job["finish"].advance(deadline - time.perf_counter())
    return not done and not job["aborted"]


def staged(job: dict, key: str, make):
    """The staged capture of the cache *key*, made by ``make()`` at first."""
    capture = job["staged"].get(key)
    if capture is None:
        capture = job["staged"][key] = make()
    return capture


def drop(job: dict) -> None:
    """End the steps where they are and delete what was staged and not put in
    place. Touches no Blender data."""
    if job["finish"] is not None:
        job["finish"].cancel()
    for capture in job["staged"].values():
        capture.discard()
