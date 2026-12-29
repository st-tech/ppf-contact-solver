# File: stepped_op.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The operator side of ``stepped``: what a button does with a step generator.

import contextlib
import time

import bpy  # pyright: ignore

from .op_reports import hearing, told
from ..i18n.text import iface_
from . import stepped
from .timer_failures import report_timer_failure
from .utils import attach_modal, redraw_all_areas

# The events that only move the view. Everything else a user does is held back
# while a run is going, so that nothing is edited under it.
NAVIGATION = frozenset({
    "MOUSEMOVE", "INBETWEEN_MOUSEMOVE", "MIDDLEMOUSE", "WHEELUPMOUSE",
    "WHEELDOWNMOUSE", "WHEELINMOUSE", "WHEELOUTMOUSE", "TRACKPADPAN",
    "TRACKPADZOOM", "MOUSEROTATE", "MOUSESMARTZOOM", "NDOF_MOTION",
    "WINDOW_DEACTIVATE",
})


def history_moves() -> int:
    """How many undos, redos and file loads there have been."""
    from ..mcp.undo_steps import history_moves as moves
    return moves()


def read_after(after, result):
    """The steps of *after*, a caller's read of what an operator that ended
    with *result* did: none where it did nothing."""
    if after is None or "FINISHED" not in result:
        return
    try:
        yield from after()
    except Exception:
        from ..mcp.undo_steps import mark_written

        mark_written()
        raise


class StepOwner:
    """Who pressed a stepped operator from outside the panel and waits for its
    run to end (``mcp.deferred``), with the interface turning meanwhile.

    ``before`` and ``after``, when given, are functions returning step
    generators, what the caller reads of the scene on either side of the work:
    they run as steps of the same run, so they are sliced with it. ``after``
    runs only where the work ended FINISHED, so one that raises leaves the undo
    step of what was done.

    A run that does not end in its first slice sets ``taken`` and goes modal.
    ``done(outcome)`` is then called once, inside *around* as every slice is.
    :meth:`cancel` ends the run at its next event, as Esc does.
    """

    taken = False
    cancelled = False

    def __init__(self, done, around=contextlib.nullcontext, before=None, after=None):
        self.done = done
        self.around = around
        self.before = before
        self.after = after

    def bracket(self, steps):
        """*steps* with ``before`` run ahead of them and ``after`` behind."""
        if self.before is not None:
            yield from self.before()
        result = yield from steps
        yield from read_after(self.after, result)
        return result

    def cancel(self) -> None:
        """Callable from any thread: the next event of the run reads it."""
        self.cancelled = True


class Outcome:
    """How a run a :class:`StepOwner` waits for ended: ``result`` is the
    operator's result set, ``error`` the text of its ERROR reports, ``raised``
    the exception a slice ended with, ``canceled`` whether it was stopped, ``stale`` whether by an undo,
    redo or file load, and ``wrote`` whether it had written something."""

    def __init__(self, result=None, error="", canceled=False, stale=False,
                 wrote=False, raised=None):
        self.result = result
        self.error = error
        self.raised = raised
        self.canceled = canceled
        self.stale = stale
        self.wrote = wrote


_owner = None


@contextlib.contextmanager
def owned_by(owner: StepOwner):
    """Make *owner* the owner of the stepped run started inside."""
    global _owner
    before, _owner = _owner, owner
    try:
        yield
    finally:
        _owner = before


class SteppedOperator:
    """Mixin, before ``Operator`` in the bases: ``steps(context, job)`` is a
    generator that does the operator's work and returns its result set.

    ``execute`` drains it, unless this instance was started by ``invoke`` (a
    button, or a dialog the button opened) in a window: then it runs in slices
    from a modal. A redo from Adjust Last Operation is a new instance, so it
    runs in one call, as Blender requires of a redo.
    """

    #: A run of this operator is an unfinished interaction of the user
    #: (``mcp.undo_steps.user_operator_running``).
    holds_input = True
    _from_ui = False
    _runner = None
    _timer = None
    #: Whether the run stopped a playing timeline, to start it again.
    _played = False
    #: ``_timer.time_duration`` at the last slice.
    _fired = 0.0
    _history = 0
    #: When the last slice ended.
    _ended = 0.0
    #: How long the event loop was away before the last slice.
    _away = 0.0
    #: The :class:`StepOwner` of this run, when somebody waits for its end.
    _owner = None
    #: The ERROR reports of an owned run since it went modal, which ``bpy.ops``
    #: no longer raises to the caller. The steps make them through
    #: ``told(...)`` so they are heard.
    _errors = None

    def steps(self, context, job):
        raise NotImplementedError

    def invoke(self, context, event):
        self._from_ui = True
        return self.execute(context)

    def execute(self, context):
        refusal = stepped.refusal()
        if refusal:
            self.report({"ERROR"}, refusal)
            return {"CANCELLED"}
        global _owner
        # Only the operator pressed takes the owner, not one it presses.
        owner, _owner = _owner, None
        job = stepped.Job(iface_(type(self).bl_label))
        steps = self.steps(context, job)
        if owner is not None:
            steps = owner.bracket(steps)
        if ((owner is None and not self._from_ui) or bpy.app.background
                or context.window is None):
            return stepped.drain(steps)
        runner = stepped.Runner(steps, job)
        done, result = runner.advance()
        if done:
            return result
        # A step before the first yield may have left Edit Mode, and the
        # modal's own events carry what the context then is.
        self._runner = runner
        self._history = history_moves()
        self._ended = time.monotonic()
        stepped.claim(job)
        try:
            self._timer = attach_modal(self, context, 0.01)
        except BaseException:
            self._release(context)
            runner.cancel()
            raise
        # The steps read and key at the current frame, which playback would
        # move between two slices.
        if context.screen.is_animation_playing:
            bpy.ops.screen.animation_cancel(restore_frame=False)
            self._played = True
        context.window_manager.progress_begin(0, 100)
        self._show(context)
        if owner is not None:
            owner.taken = True
            self._owner = owner
            self._errors = []
        return {"RUNNING_MODAL"}

    def _around(self):
        owner = self._owner
        return contextlib.nullcontext() if owner is None else owner.around()

    def _end_owned(self, **how):
        """Tell the owner how the run ended. Returns whether there is one,
        whose run then ends CANCELLED to Blender: the caller records its own
        undo step, where a FINISHED modal would add the operator's."""
        owner, self._owner = self._owner, None
        if owner is None:
            return False
        error = "".join(f"Error: {text}\n" for text in self._errors or ())
        if error:
            how.setdefault("error", error)
        owner.done(Outcome(wrote=self._runner.job.wrote, **how))
        return True

    def _show(self, context):
        job = self._runner.job
        percent = int(100 * max(0.0, min(1.0, job.progress)))
        context.window_manager.progress_update(percent)
        context.workspace.status_text_set(
            iface_("{operation}: {percent}% (Esc to cancel)").format(
                operation=job.label, percent=percent
            )
        )

    def _release(self, context):
        stepped.release(self._runner.job)
        if self._timer is not None:
            context.window_manager.event_timer_remove(self._timer)
            self._timer = None
            context.window_manager.progress_end()
            if context.workspace is not None:
                context.workspace.status_text_set(None)
        redraw_all_areas(context)

    def _resume_playback(self, context):
        """Start the timeline again if the run stopped it."""
        if self._played:
            self._played = False
            if not context.screen.is_animation_playing:
                bpy.ops.screen.animation_play()

    def _stop(self, context):
        """Cancel the run: what the steps' ``finally`` leaves is what stays."""
        runner = self._runner
        try:
            result = runner.cancel()
        finally:
            self._release(context)
            self._resume_playback(context)
        if runner.job.stale:
            result = {"CANCELLED"}
        with self._around():
            message = iface_("{operation} canceled.").format(operation=runner.job.label)
            if "FINISHED" in result:
                message = iface_(
                    "{operation} canceled. What it had already done stays; "
                    "undo takes it back."
                ).format(operation=runner.job.label)
            told(self).report({"WARNING"}, message)
        if self._end_owned(canceled=True, stale=runner.job.stale):
            return {"CANCELLED"}
        return result

    def modal(self, context, event):
        runner = self._runner
        if runner is None or not runner.running:
            return {"CANCELLED"}
        if history_moves() != self._history:
            # The data the steps hold is gone, with what they had written.
            runner.job.stale = True
            return self._stop(context)
        if self._owner is not None and self._owner.cancelled:
            return self._stop(context)
        # A TIMER event of another timer of the window is not this run's: a
        # slice on it would run a second one before the window is redrawn.
        if event.type == "TIMER" and self._timer.time_duration != self._fired:
            self._fired = self._timer.time_duration
            away = time.monotonic() - self._ended
            budget = stepped.slice_budget(away, self._away)
            self._away = away
            try:
                with self._around(), hearing() as said:
                    try:
                        done, result = runner.advance(budget)
                    finally:
                        if self._owner is not None:
                            self._errors.extend(said.of("ERROR"))
            except Exception as error:  # noqa: BLE001 - reported below
                self._release(context)
                self._resume_playback(context)
                report_timer_failure(
                    f"{type(self).__name__} modal", error, repeating=False)
                # The panel's message. An owner words the exception itself,
                # as ``bpy.ops`` would have raised it to it.
                with self._around():
                    told(self).report({"ERROR"}, iface_("{operation} failed: {error}").format(
                        operation=runner.job.label, error=error))
                if self._end_owned(raised=error):
                    return {"CANCELLED"}
                # What was written before the failure needs its undo step.
                return {"FINISHED"} if runner.job.wrote else {"CANCELLED"}
            if done:
                self._release(context)
                self._resume_playback(context)
                if self._end_owned(result=result):
                    return {"CANCELLED"}
                return result
            self._show(context)
            self._ended = time.monotonic()
            # Other timers of the window are still theirs.
            return {"PASS_THROUGH"}
        if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
            return self._stop(context)
        if event.type in NAVIGATION or event.type.startswith("TIMER"):
            return {"PASS_THROUGH"}
        return {"RUNNING_MODAL"}

    def cancel(self, context):
        # Blender ended the modal from outside (a file load, a closing window,
        # the add-on unregistering).
        if self._runner is not None and self._runner.running:
            if history_moves() != self._history:
                # An undo no modal event has followed yet.
                self._runner.job.stale = True
            try:
                self._runner.cancel()
            finally:
                self._release(context)
                self._end_owned(canceled=True, stale=self._runner.job.stale)
