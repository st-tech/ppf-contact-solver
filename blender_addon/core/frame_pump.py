# File: frame_pump.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Credit: kivig2 reported that auto-save stopped while the add-on was enabled
# (GitHub issue #145).
#
# A dedicated modal operator that drives apply_animation + MESH_CACHE
# self-heal from a modal-operator timer context. This is the only context
# where Blender 5.x permits the ID writes these involve (writes to the
# State PropertyGroup, modifier.cache_format, scene.frame_start, etc.).
# The addon's persistent bpy.app.timers tick is NOT permissive and
# therefore cannot drive these writes.
#
# The operator runs only while it has work, and MUST NOT become
# resident. Blender refuses to auto-save while any modal operator handler
# is attached to a window: its auto-save timer re-arms itself for another
# 10 ms instead of writing, for as long as such a handler exists. A pump
# that stays up for the addon's lifetime therefore defers auto-save
# forever, and the user gets no recovery file for the whole session
# while the addon is merely enabled. work_pending() is the single
# predicate deciding both when to start and when to finish.

import time

import bpy  # pyright: ignore

from . import finished_hold
from bpy.types import Operator  # pyright: ignore

_pump_stop_requested = False

# The modal TIMER fires every 0.1s. Run the (O(N)) mesh-cache self-heal
# only every Nth tick (~once per second) so a large scene doesn't spend
# the main thread re-scanning every object 10x/second. Starts at 0 so the
# first tick heals immediately.
_heal_tick_counter = 0
_HEAL_EVERY_N_TICKS = 10

# A heal pass owed to the scene: requested when the addon registers and
# whenever a .blend is loaded, since Blender cancels every modal
# operator on file load and the pump is not resident to notice.
_heal_requested = False

# How long the modal keeps running after its work is gone. Without it a
# momentary idle between two stages of one solve would tear the modal
# down and rebuild it on the next 0.25s tick. Auto-save pays nothing for
# this: its retry cadence is 10 ms against an interval of minutes.
_IDLE_LINGER_S = 1.0


def _log_pump_error(msg: str) -> None:
    """Record a pump failure with the timer-failure record: the same message
    every tick is counted, not repeated, and shown again after a tick that
    ran well, which a once-per-message set never did."""
    from .timer_failures import report_timer_failure
    report_timer_failure("frame pump", RuntimeError(msg))


def _request_stop() -> None:
    global _pump_stop_requested
    _pump_stop_requested = True


def _clear_stop() -> None:
    global _pump_stop_requested
    _pump_stop_requested = False


def request_heal() -> None:
    """Ask for one MESH_CACHE heal pass, starting the pump if needed.

    The heal is what rebinds a ContactSolverCache the scene lost, so it
    has to run once after the addon registers and once after every file
    load. Both are moments when no solve is in flight, which is exactly
    when the pump is otherwise absent.
    """
    global _heal_requested
    _heal_requested = True


def work_pending() -> bool:
    """True when something needs a modal-operator context.

    Three sources: a requested heal, an engine that is not idle (a solve
    building, running, fetching or applying), and frames still queued for
    apply_animation. The last one is separate from the second because a
    solve can return the state machine to idle while its final frames are
    still waiting in the runner's buffer.

    Both ensure_modal_running and the modal itself read this, so the
    start and stop conditions cannot drift apart.
    """
    if _heal_requested:
        return True
    try:
        from .facade import _engine_is_idle, communicator
        if not _engine_is_idle():
            return True
        # A frame taken from the queue and not fully written yet is work
        # too: the pump writes it over several ticks.
        if communicator.applying:
            return True
        return communicator.has_pending_animation_frames()
    except Exception as e:
        # Half-built facade during register or teardown. Report it and
        # keep the pump running: a spurious tick costs a deferred
        # auto-save, while a pump that refuses to start drops frames.
        _log_pump_error(f"work_pending failed, assuming work: {e}")
        return True


# [node] none: no button; it applies fetched frames
# [feature] op:ppf.frame_pump
class PPF_OT_FramePump(Operator):
    """Internal modal that applies simulation frames and heals broken
    MESH_CACHE modifiers.

    Started on demand and finished as soon as work_pending() has been
    false for _IDLE_LINGER_S, so that an idle scene carries no modal
    handler and Blender can auto-save."""

    bl_idname = "ppf.frame_pump"
    bl_label = "PPF Frame Pump (internal)"
    bl_options = {"INTERNAL"}

    _timer = None
    _idle_since = 0.0

    def execute(self, context):
        # Reset so the first tick after a (re)start always heals once,
        # catching a post-load/reload MESH_CACHE teardown even when the
        # engine is idle (periodic heal is otherwise skipped at rest).
        global _heal_tick_counter
        _heal_tick_counter = 0
        self._idle_since = 0.0
        self._timer = context.window_manager.event_timer_add(
            0.1, window=context.window
        )
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def _detach_timer(self, context):
        # The pump is stopping, so no frame is coming: let the cache
        # files it kept open go.
        try:
            from . import cache_files
            cache_files.release_all()
        except Exception as e:
            _log_pump_error(f"releasing cache files failed: {e}")
        if self._timer:
            try:
                context.window_manager.event_timer_remove(self._timer)
            except Exception:
                pass
            self._timer = None

    def cancel(self, context):
        """Called by Blender when it tears the running operator down, on a
        file load or when its window closes. Not when the class is
        unregistered: Blender then frees the operator without it, which is
        why :func:`unregister` detaches the timer itself."""
        self._detach_timer(context)

    def modal(self, context, event):
        if _pump_stop_requested:
            self._detach_timer(context)
            return {"CANCELLED"}
        # If the addon was reloaded, our class is stale. Check whether
        # the registry still points at the class we're an instance of;
        # if not, bail out so we don't read from a freed operator type.
        current = getattr(bpy.types, "PPF_OT_frame_pump", None)
        if current is None or current is not self.__class__:
            self._detach_timer(context)
            return {"CANCELLED"}
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        from .utils import own_timer_event
        if not own_timer_event(self):
            return {"PASS_THROUGH"}
        # A staged encode (Transfer, Update Params, Run, Resume) reads the
        # scene a slice per tick and ends, sending nothing, when the scene
        # changes between two slices. What the pump writes (the cache files,
        # the mesh cache modifier, a heal) is such a change, and the frames
        # queued when one of these starts are those of the run it replaces:
        # they wait until the encode is over.
        from . import encode_progress
        if encode_progress.is_active():
            return {"PASS_THROUGH"}
        try:
            from .client import (
                PUMP_BUDGET_S, apply_animation, heal_mesh_caches_if_stale,
                take_live_refusal,
            )
            # apply_animation is the latency-sensitive path: it applies
            # simulation frames as they stream in from the solver (frame
            # arrival is async with no Blender event, hence the poll). It
            # early-outs to ~0ms when no frames are pending, so polling it
            # every tick is essentially free at rest.
            #
            # heal is pure self-repair (recreates a broken/missing
            # MESH_CACHE modifier). Scanning every assigned object is O(N)
            # in bpy API calls, so it must NOT run 10x/second on a large
            # scene. It only matters while caches may be changing (frames
            # arriving) or once right after the modal (re)starts to catch a
            # post-load/reload teardown. On a fully idle scene it is
            # skipped entirely, so an at-rest scene costs ~0 here.
            global _heal_tick_counter, _heal_requested
            # An owed heal runs on the next tick, whenever it was asked
            # for. Keyed only to the modal's first tick, a request_heal()
            # that arrived while the pump was already resident on an idle
            # engine was never served: _heal_requested stayed set, so
            # work_pending() stayed true, the pump never finished, and
            # Blender's auto-save was deferred for as long as it lived.
            heal_error = None
            run_heal = _heal_tick_counter == 0 or _heal_requested
            if not run_heal and _heal_tick_counter % _HEAL_EVERY_N_TICKS == 0:
                from .facade import _engine_is_idle
                run_heal = not _engine_is_idle()
            # The counter moves on whatever the heal does, and the frames are
            # applied whatever it does: a heal that raised on every tick left
            # the counter at 0 and skipped apply_animation, so no queued frame
            # was ever applied and the fetch stayed APPLYING.
            _heal_tick_counter += 1
            if run_heal:
                try:
                    heal_mesh_caches_if_stale()
                except Exception as e:
                    # Raised again once the frames are applied.
                    heal_error = e
                finally:
                    # Settled by the pass above, whether it healed or
                    # raised (the error is logged below). Cleared after
                    # the call rather than before so the debt cannot go
                    # missing between the request and the work it asks
                    # for; cleared on a failure too, since a debt that
                    # cannot be paid kept work_pending() true for good:
                    # the pump stayed resident, retried and logged every
                    # tick, and auto-save stayed deferred. A heal still
                    # owed is asked for again by whatever finds it so.
                    _heal_requested = False
            apply_animation(budget_s=PUMP_BUDGET_S)
            finished_hold.settle(look=run_heal)
            refusal = take_live_refusal()
            if refusal:
                # Kept as the last fetch's ending: the error line it also sets
                # is cleared by the server's next answer.
                from ..ui.dynamics.job_outcomes import report_live_refusal
                from .facade import communicator
                report_live_refusal(self, communicator.session_id, refusal)
            if heal_error is not None:
                raise heal_error
        except Exception as e:
            _log_pump_error(str(e))
        else:
            from .timer_failures import timer_step_ok
            timer_step_ok("frame pump")
        if self._idle_expired():
            self._detach_timer(context)
            return {"FINISHED"}
        return {"PASS_THROUGH"}

    def _idle_expired(self) -> bool:
        """True once work_pending() has been false for _IDLE_LINGER_S.

        Finishing is what lets Blender auto-save again, so this is the
        whole point of the operator being non-resident; see the module
        comment.
        """
        if work_pending():
            self._idle_since = 0.0
            return False
        now = time.monotonic()
        if self._idle_since == 0.0:
            self._idle_since = now
            return False
        return now - self._idle_since >= _IDLE_LINGER_S


def ensure_modal_running() -> str:
    """Spawn the frame-pump modal if work is pending and no live
    instance exists. Called both from the register-time kickoff timer
    and from the persistent Blender tick, so the modal starts whenever a
    solve, a queued frame or a requested heal needs a modal-operator
    context, and is absent the rest of the time so Blender can auto-save.

    The live pump is found through the windows' modal handlers, which is
    where a running pump is attached. An instance holds its event timer
    exactly while its handler is attached: execute() sets both, and every
    way out (its own finish, Blender's cancel on file load or window
    close) drops both, while unregistering the class frees the instance
    together with its handler. Blender leaves a None in the list for a
    handler whose operator was freed that way, so it is skipped. Asking
    the handlers costs microseconds; walking every Python object on the
    heap for an instance with a timer, which is what this used to do four
    times a second during a whole run, cost a millisecond or more.

    Returns the decision it reached, one of ``stopped``, ``unregistered``,
    ``no-work``, ``already-running``, ``started`` or ``error``. Callers
    ignore it; it is what makes the gate observable to a test, since
    whether a spawn happened is otherwise only visible through the event
    loop, which no synchronous caller can advance.
    """
    if _pump_stop_requested:
        return "stopped"
    if getattr(bpy.types, "PPF_OT_frame_pump", None) is None:
        return "unregistered"
    if not work_pending():
        return "no-work"
    for window in bpy.context.window_manager.windows:
        for op in window.modal_operators:
            if op is not None and op.bl_idname == "PPF_OT_frame_pump":
                return "already-running"
    try:
        bpy.ops.ppf.frame_pump("INVOKE_DEFAULT")
    except Exception as e:
        print(f"frame pump ensure: {e}")
        return "error"
    return "started"


def _kickoff_modal():
    _clear_stop()
    # Owed unconditionally: this is the addon's one chance to rebind a
    # ContactSolverCache in a .blend that was already open when the
    # addon was enabled, and it is also what starts the pump at all.
    request_heal()
    ensure_modal_running()
    return None  # one-shot


@bpy.app.handlers.persistent
def _restart_apply_on_undo(*_):
    """undo_post / redo_post: a half-written frame is started over."""
    from .client import restart_apply_after_undo
    restart_apply_after_undo()
    finished_hold.settle(look=True)


def _remove_undo_handlers() -> None:
    # By name, so one left by an earlier copy of this module goes too.
    for handlers in (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        for handler in list(handlers):
            if getattr(handler, "__name__", "") == _restart_apply_on_undo.__name__:
                handlers.remove(handler)


def register() -> None:
    _remove_undo_handlers()
    bpy.app.handlers.undo_post.append(_restart_apply_on_undo)
    bpy.app.handlers.redo_post.append(_restart_apply_on_undo)
    try:
        bpy.utils.register_class(PPF_OT_FramePump)
    except ValueError:
        # The class is still registered from a previous session (e.g.
        # reload that skipped unregister). Reuse it.
        pass
    # Deferred start: bpy.ops must not be called during addon register.
    # Deregister any stale kickoff timer still in the queue from a
    # previous generation so two kickoffs don't race.
    if bpy.app.timers.is_registered(_kickoff_modal):
        try:
            bpy.app.timers.unregister(_kickoff_modal)
        except ValueError:
            pass
    # Persistent: it also clears the stop an earlier unregister asked for, and
    # a file loaded before it fires would leave the pump stopped for good.
    bpy.app.timers.register(_kickoff_modal, first_interval=1.0, persistent=True)


def unregister() -> None:
    # Ask the running modal to stop on its next tick. Unregistering the
    # class below frees a running instance and its handler at once,
    # without calling cancel(): Blender leaves the cleanup to whoever
    # unregisters. Its event timer would then keep sending TIMER events
    # into the window for the rest of the session, so it is detached here
    # first. The modal additionally self-cancels if it detects its class
    # object is no longer the registered one, so any stale instance left
    # over from an earlier reload will bail out cleanly on its next modal
    # invocation instead of reading a freed operator type.
    _request_stop()
    _remove_undo_handlers()
    context = bpy.context
    for window in context.window_manager.windows:
        for op in window.modal_operators:
            if op is not None and op.bl_idname == "PPF_OT_frame_pump":
                op._detach_timer(context)
    # Remove the deferred kickoff timer if it hasn't fired yet so it
    # can't re-invoke the modal after the class has been unregistered.
    if bpy.app.timers.is_registered(_kickoff_modal):
        try:
            bpy.app.timers.unregister(_kickoff_modal)
        except ValueError:
            pass
    try:
        bpy.utils.unregister_class(PPF_OT_FramePump)
    except RuntimeError:
        pass
