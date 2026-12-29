# File: stepped.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Long operators in slices, so the interface keeps turning while they run.
#
# An operator writes its work once, as a generator of steps (``steps``). A
# script, an MCP tool and a headless Blender drain it in one call, so they get
# the finished result. A button runs the same generator from a modal: for up to
# ``BUDGET`` seconds per timer event (longer where each turn costs a long
# redraw, ``slice_budget``), with the event loop turning in between. A
# run that ends inside the first slice never goes modal at all.
#
# While a modal run is going:
#
#   * keys and clicks are held back (the view can still be moved), so nothing
#     can be edited under it, and Esc or a right click cancels it;
#   * no other stepped run starts, and the jobs, mesh edits and MCP tools that
#     read ``running_label`` refuse;
#   * an undo, a redo, a file load or an add-on reload ends it.
#
# What a canceled run leaves behind is the steps' business: they write either
# everything at the end, or one whole item per step, and ``finally`` puts
# right what has to be. ``Job.wrote`` says whether anything was written, which
# is what decides whether the operator ends FINISHED (and so gets an undo step)
# or CANCELLED.
#

import contextlib
import threading
import time

from ..i18n.text import iface_

#: Seconds of steps run for one timer event, at least.
BUDGET = 0.03
#: And at most. Between the two, a slice is as long as the event loop just took
#: to come back: writing to a large scene makes it redraw, and a short slice
#: after each long redraw would multiply the run by the redraws.
MAX_BUDGET = 0.08
#: A loop turn longer than this is already a stall the user sees, and a run that
#: changes a large scene pays one (the scene evaluated and drawn) every turn.
#: One such turn alone is the first redraw after a change and says nothing about
#: the next.
SLOW_TURN = 0.1
#: The longest slice where turns are that slow: the fewer redraws a run pays
#: for, the shorter it is, and the longer the loop is away for each slice.
SLOW_BUDGET = 0.18

#: Yielded by a step that has nothing more to do on this timer event (it waits
#: for a worker thread).
WAIT = object()


class Job:
    """What one run is doing: its name, how far it is, and whether it has
    written anything."""

    def __init__(self, label: str):
        self.label = label
        self.progress = 0.0
        self.wrote = False
        #: Set before the run is closed over data an undo, a redo or a file
        #: load has replaced: a ``finally`` then touches no scene data.
        self.stale = False


class Runner:
    """A step generator and its job, advanced a slice at a time."""

    def __init__(self, steps, job: Job, clock=time.monotonic):
        self._steps = steps
        self._clock = clock
        self.job = job
        self.running = True

    def advance(self, budget: float = BUDGET):
        """Run steps for up to *budget* seconds, at least one.

        Returns ``(done, result)``. A step that raises ends the run and the
        exception passes to the caller.
        """
        deadline = self._clock() + budget
        while True:
            try:
                value = next(self._steps)
            except StopIteration as stop:
                self.running = False
                return True, stop.value
            except BaseException:
                self.running = False
                raise
            # A wait ends a slice, except where a turn costs so much that
            # spending one to look at a thread again is what makes a run long.
            if (value is WAIT and budget <= SLOW_TURN) or self._clock() >= deadline:
                return False, None

    def cancel(self) -> set:
        """End the run where it stands, running the steps' ``finally``."""
        if self.running:
            self.running = False
            self._steps.close()
        return {"FINISHED"} if self.job.wrote else {"CANCELLED"}


def slice_budget(away: float, before: float) -> float:
    """How long the next slice may run, the event loop having been *away* this
    long since the last one ended, and *before* seconds the time before."""
    if min(away, before) > SLOW_TURN:
        # Each turn costs a redraw whatever the slice does, so short slices
        # multiply the run by the redraws. Twice as long working as away
        # keeps the run within half again of one call.
        return min(2 * away, SLOW_BUDGET)
    return min(max(BUDGET, away), MAX_BUDGET)


def drain(steps):
    """Run every step now and return the generator's result."""
    while True:
        try:
            next(steps)
        except StopIteration as stop:
            return stop.value


def sliced(inner, context, seconds: "float | None" = BUDGET):
    """Run the generator *inner*, which yields wherever it may be left, yielding
    once per *seconds* of it, or never when None, and return what it returns.

    ``context()`` is open only while *inner* runs, so nothing that must not
    outlive a slice is held while the event loop turns."""
    while True:
        with context():
            until = None if seconds is None else time.monotonic() + seconds
            # At least one step, however short the slice.
            while True:
                try:
                    next(inner)
                except StopIteration as stop:
                    return stop.value
                if until is not None and time.monotonic() >= until:
                    break
        yield


#: Elements below which numpy work takes milliseconds: less than the start of a
#: thread and the loop turn spent waiting for it, which a selection of thousands
#: of small meshes would pay for each of them.
INLINE_SIZE = 20000


def in_thread(work, size: int):
    """Run ``work()`` over *size* elements, on a worker thread when that is many,
    yielding until it is done.

    For numpy over arrays already read from the mesh: it must not touch
    ``bpy``. A canceled run leaves the thread to finish and drops its result.
    """
    if size < INLINE_SIZE:
        return work()
    box: list = []

    def run():
        try:
            box.append((True, work()))
        except BaseException as error:  # noqa: BLE001 - raised by the caller
            box.append((False, error))

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    while True:
        thread.join(0.002)
        if not thread.is_alive():
            break
        yield WAIT
    ok, value = box[0]
    if not ok:
        raise value
    return value


def steps_in_thread(steps, report):
    """Run the generator *steps* on a worker thread, yielding WAIT until it ends,
    and return what it returns. ``report(value)`` is called here with the last
    value it yielded.

    For long steps that must not touch ``bpy``: one of them may be longer than
    the interface can wait. A canceled run stops the thread at the next step of
    *steps* and drops its result.
    """
    stop = threading.Event()
    box: list = []
    latest: list = []

    def run():
        try:
            while not stop.is_set():
                try:
                    latest[:] = [next(steps)]
                except StopIteration as end:
                    box.append((True, end.value))
                    return
            steps.close()
        except BaseException as error:  # noqa: BLE001 - raised by the caller
            box.append((False, error))

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    try:
        while True:
            thread.join(0.002)
            if not thread.is_alive():
                break
            if latest:
                report(latest[0])
            yield WAIT
    finally:
        stop.set()
    ok, value = box[0]
    if not ok:
        raise value
    return value


#: The job of the run a modal is driving, or None.
_running_job: Job | None = None


def running_label() -> str:
    """The name of the operation running in slices, or "" when none is."""
    return _running_job.label if _running_job is not None else ""


def refusal() -> str:
    """Why nothing that edits the scene may start now, or ""."""
    if _running_job is None:
        return ""
    return iface_(
        "{operation} is running; wait for it to finish or press Esc"
    ).format(operation=_running_job.label)


@contextlib.contextmanager
def lent():
    """For the steps of the running job that call the add-on's own tools and
    operators, which would otherwise refuse them for the run they are part of."""
    global _running_job
    held, _running_job = _running_job, None
    try:
        yield
    finally:
        _running_job = held


def claim(job: Job) -> None:
    global _running_job
    if _running_job is not None:
        raise RuntimeError(refusal())
    _running_job = job


def release(job: Job) -> None:
    global _running_job
    if _running_job is job:
        _running_job = None
