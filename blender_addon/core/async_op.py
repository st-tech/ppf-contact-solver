# File: async_op.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
import time

from bpy.types import Operator  # pyright: ignore
from ..i18n.text import iface_

from . import encode_progress
from .timer_failures import report_timer_failure
from .utils import attach_modal, get_timer_wait_time, redraw_all_areas


def _history_moves() -> int:
    """How many undos, redos and file loads there have been."""
    from ..mcp.undo_steps import history_moves
    return history_moves()


class StageAbort(Exception):
    """Raised by a staged-work callback to cancel the run with a user-facing
    message. :meth:`AsyncOperator.modal` catches it, reports it through
    ``self.report`` at ``level`` (default ``ERROR``), and ends the modal."""

    def __init__(self, message: str, level: str = "ERROR"):
        super().__init__(message)
        self.level = level


def _group_membership(scene) -> tuple:
    """What ties the geometry a staged encode sends to its parameters: every
    active group of *scene*, its type, and the objects it ships."""
    from ..models.groups import iterate_active_object_groups

    return tuple(
        (group.uuid, group.object_type,
         tuple((a.uuid, bool(a.included)) for a in group.assigned_objects))
        for group in iterate_active_object_groups(scene)
    )


class AsyncOperator(Operator):
    """Base class for modal operators with timer-based polling.

    Subclasses must implement:
        is_complete() -> bool: Return True when the operation is done.

    Optionally override:
        on_complete(context): Called when is_complete() returns True.
        on_timeout(context): Called when timeout is exceeded.
        timeout: float = 60.0: Maximum seconds before timeout.

    Optionally drive blocking pre-work with :meth:`start_stages`: a list of
    ``(label, fn)`` stages is run one per timer tick (so the panel paints a
    labeled progress bar between them) before the modal falls through to the
    ``is_complete()`` wait. Used by Transfer / Run to surface the otherwise
    silent scene-encode and drift-check phases.
    """

    _timer = None
    _start_time: float = 0.0
    timeout: float = 60.0
    auto_redraw: bool = False
    _stages = None
    _stage_index: int = 0

    def is_complete(self) -> bool:
        raise NotImplementedError

    def is_cancelled(self) -> bool:
        return False

    def on_complete(self, context):
        pass

    def on_timeout(self, context):
        self.report({"ERROR"}, iface_("Operation timed out"))

    def setup_modal(self, context):
        self._start_time = time.time()
        self._timer = attach_modal(self, context, get_timer_wait_time())

    def start_stages(self, context, stages, at_once=False):
        """Begin a staged modal: run each ``(label, fn)`` in *stages* one per
        timer tick, publishing an ``encode_progress`` snapshot between them so
        the panel paints a labeled bar from the moment the operator returns
        ``RUNNING_MODAL``. ``fn(context)`` does one chunk of blocking work and
        may raise :class:`StageAbort` to cancel with a message. The final
        stage typically dispatches the async request; once every stage has
        run, the modal proceeds to the normal ``is_complete()`` wait.

        With ``at_once`` every stage runs inside this call, for a caller that
        has no panel to paint and needs the answer: a stage that refuses
        reports it from ``execute``, so ``bpy.ops`` raises it to the caller.
        Staged on the timer, the refusal goes only to the status bar, after
        the call has already returned. The completion wait stays modal.

        Call this from ``execute`` instead of ``setup_modal`` and return its
        result.
        """
        self._stages = list(stages)
        self._stage_index = 0
        self._stage_scene = context.scene.session_uid
        self._stage_groups = None
        self._stage_history = _history_moves()
        first_label = self._stages[0][0] if self._stages else ""
        encode_progress.begin(len(self._stages), first_label)
        if at_once:
            while self._stages is not None:
                if self._run_stage_tick(context) == {"CANCELLED"}:
                    return {"CANCELLED"}
            try:
                self.setup_modal(context)
            except BaseException:
                # No window to attach to: the operator is never run again and has no
                # cancel() call, so the bar it began would stay on and grey out every
                # staged operator for the rest of the session.
                self._end_stages()
                self.cleanup_modal(context)
                raise
            return {"RUNNING_MODAL"}
        # Paint the bar with the first stage's label now, during the ~one-tick
        # gap before the first timer fires, so that label is on screen while
        # the first (blocking) stage runs rather than appearing only after it.
        redraw_all_areas(context)
        try:
            self.setup_modal(context)
        except BaseException:
            # No window to attach to: the operator is never run again and has no
            # cancel() call, so the bar it began would stay on and grey out every
            # staged operator for the rest of the session.
            self._end_stages()
            self.cleanup_modal(context)
            raise
        return {"RUNNING_MODAL"}

    def _end_stages(self):
        # Only clear the shared snapshot when THIS operator owns an active
        # staged run, so a non-staging operator's teardown can't wipe a bar
        # another operator is publishing.
        if self._stages is not None:
            encode_progress.end()
        self._stages = None
        self._stage_index = 0

    def _run_stage_tick(self, context):
        """Run the current stage. Returns a modal result dict to return now,
        or ``None`` when every stage has finished (fall through to the
        completion poll)."""
        _label, fn = self._stages[self._stage_index]
        try:
            # The stages read the shown scene: one switched between two of
            # them would send one scene's geometry with another's parameters.
            if context.scene.session_uid != self._stage_scene:
                raise StageAbort(iface_(
                    "The scene was switched while preparing; run it again"))
            # An undo or redo between two stages puts back another state of
            # the scene: the geometry one stage encoded would go out with the
            # parameters, pins and topology record of another.
            if _history_moves() != self._stage_history:
                raise StageAbort(iface_(
                    "An undo or redo was made while preparing; run it again"))
            # The interface runs between two stages, and the groups the
            # first one encoded must be the ones the next reads: an object
            # taken out of its group (which deletes its caches and captures)
            # or added would be sent with geometry and no parameters, or the
            # other way round.
            groups = _group_membership(context.scene)
            if self._stage_groups is None:
                self._stage_groups = groups
            elif groups != self._stage_groups:
                raise StageAbort(iface_(
                    "The groups changed while preparing; run it again"))
            fn(context)
        except StageAbort as exc:
            self._end_stages()
            self.cleanup_modal(context)
            self.report({exc.level}, str(exc))
            redraw_all_areas(context)
            return {"CANCELLED"}
        except Exception as exc:  # noqa: BLE001 - surface any encode failure
            self._end_stages()
            self.cleanup_modal(context)
            # Record it on the connection as well, not only in the status bar.
            # ``self.report`` writes a line that the next redraw clears, so an
            # unclassified encode failure would otherwise leave the panel
            # looking healthy while nothing had been uploaded. The stages that
            # recognize their own refusals already do this; doing it here too
            # means every encode failure is visible in the same place.
            from .client import communicator
            communicator.set_error(str(exc))
            self.report({"ERROR"}, iface_("Encoding failed: {error}").format(error=exc))
            redraw_all_areas(context)
            return {"CANCELLED"}
        self._stage_index += 1
        if self._stage_index >= len(self._stages):
            # All stages done; the dispatching stage (if any) has set the
            # server status, so let the completion poll take over this tick.
            # The timeout is for that wait, not for the encode before it.
            self._end_stages()
            self._start_time = time.time()
            return None
        # Publish the next (now-current) stage so the upcoming redraw shows
        # its label and an advanced bar before it blocks the main thread.
        encode_progress.update(
            self._stage_index, self._stages[self._stage_index][0]
        )
        redraw_all_areas(context)
        return {"PASS_THROUGH"}

    def cleanup_modal(self, context):
        if self._timer:
            try:
                context.window_manager.event_timer_remove(self._timer)
            except (RuntimeError, ReferenceError):
                pass
            self._timer = None

    def cancel(self, context):
        """Called by Blender when a file load or a closing window ends the
        operator, and by the add-on's unregister before it removes the class
        (Blender frees an unregistered operator without calling this). Drop
        the event timer and clear any in-flight encode-progress bar."""
        self._end_stages()
        self.cleanup_modal(context)

    def _is_stale_class(self):
        """Detect an instance whose class has been replaced by a module
        reload: ``bpy.types`` now points at a different class object
        bearing the same ``bl_idname``. Touching ``self`` properties on
        that instance risks reading a freed operator type."""
        import bpy  # pyright: ignore
        bl_idname = getattr(self.__class__, "bl_idname", "")
        if not bl_idname:
            return False
        # bl_idname like "ssh.run_command" → bpy.types.SSH_OT_run_command
        try:
            area, name = bl_idname.split(".", 1)
        except ValueError:
            return False
        registry_name = f"{area.upper()}_OT_{name}"
        current = getattr(bpy.types, registry_name, None)
        return current is not None and current is not self.__class__

    def modal(self, context, event):
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        # If the addon was reloaded while this modal was alive, our
        # class object is no longer the one registered under our
        # bl_idname. Bail out before touching attributes that would
        # read from a freed operator type.
        if self._is_stale_class():
            self._end_stages()
            self.cleanup_modal(context)
            redraw_all_areas(context)
            return {"CANCELLED"}
        # Blender ends a modal operator whose modal() raised without calling
        # cancel(): the event timer would keep sending events into the window
        # and the subclass's own state (a job flag, a request in flight) would
        # never be released. A raise is reported with its traceback and ends
        # the operator through the same cleanup as a cancel.
        try:
            return self._poll(context)
        except Exception as exc:  # noqa: BLE001 - reported, not swallowed
            self._end_stages()
            self.cleanup_modal(context)
            report_timer_failure(
                f"{type(self).__name__} modal", exc, repeating=False)
            self.on_failure(context, iface_("{operation} failed: {error}").format(
                operation=type(self).bl_label or type(self).__name__, error=exc))
            redraw_all_areas(context)
            return {"CANCELLED"}

    def on_failure(self, context, message):
        """The modal raised and has been ended. Blender calls no ``cancel()``
        for it, so whatever a cancel or a timeout records is recorded here.
        The base reports it where the staged stages report theirs: the status
        bar and the connection's error, which get_latest_error returns, since
        the status bar is gone with the next redraw and no tool client reads
        it."""
        from .client import communicator
        communicator.set_error(message)
        self.report({"ERROR"}, message)

    def _poll(self, context):
        """One timer tick of the modal after the stale-class check."""
        if self.auto_redraw:
            redraw_all_areas(context)
        if self.is_cancelled():
            self._end_stages()
            self.cleanup_modal(context)
            redraw_all_areas(context)
            return {"CANCELLED"}
        # Run any staged pre-work one stage per tick, before the completion
        # poll, so the panel paints the labeled encode bar between stages.
        if self._stages is not None:
            staged = self._run_stage_tick(context)
            if staged is not None:
                return staged
        if time.time() - self._start_time > self.timeout:
            self.cleanup_modal(context)
            self.on_timeout(context)
            redraw_all_areas(context)
            return {"CANCELLED"}
        if self.is_complete():
            self.cleanup_modal(context)
            self.on_complete(context)
            return {"FINISHED"}
        return {"PASS_THROUGH"}
