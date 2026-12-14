# File: stepped_op.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The operator side of ``stepped``: what a button does with a step generator.

import time

import bpy  # pyright: ignore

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
        job = stepped.Job(iface_(type(self).bl_label))
        steps = self.steps(context, job)
        if not self._from_ui or bpy.app.background or context.window is None:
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
        return {"RUNNING_MODAL"}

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
        message = iface_("{operation} canceled.").format(operation=runner.job.label)
        if "FINISHED" in result:
            message = iface_(
                "{operation} canceled. What it had already done stays; "
                "undo takes it back."
            ).format(operation=runner.job.label)
        self.report({"WARNING"}, message)
        return result

    def modal(self, context, event):
        runner = self._runner
        if runner is None or not runner.running:
            return {"CANCELLED"}
        if history_moves() != self._history:
            # The data the steps hold is gone, with what they had written.
            runner.job.stale = True
            return self._stop(context)
        # A TIMER event of another timer of the window is not this run's: a
        # slice on it would run a second one before the window is redrawn.
        if event.type == "TIMER" and self._timer.time_duration != self._fired:
            self._fired = self._timer.time_duration
            away = time.monotonic() - self._ended
            budget = stepped.slice_budget(away, self._away)
            self._away = away
            try:
                done, result = runner.advance(budget)
            except Exception as error:  # noqa: BLE001 - reported below
                self._release(context)
                self._resume_playback(context)
                report_timer_failure(
                    f"{type(self).__name__} modal", error, repeating=False)
                self.report({"ERROR"}, iface_("{operation} failed: {error}").format(
                    operation=runner.job.label, error=error))
                # What was written before the failure needs its undo step.
                return {"FINISHED"} if runner.job.wrote else {"CANCELLED"}
            if done:
                self._release(context)
                self._resume_playback(context)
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
