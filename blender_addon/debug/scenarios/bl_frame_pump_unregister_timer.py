# File: scenarios/bl_frame_pump_unregister_timer.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Disabling or reloading the add-on while the frame pump runs leaves no
# event timer behind.
#
# Background: the pump's modal holds a window event timer that fires every
# 0.1 s. Its cancel() removes it, but Blender does not call cancel() on an
# operator whose class is unregistered: it frees the operator and its
# handler, assuming whoever unregisters cleans up. The timer then kept
# sending TIMER events into the window for the rest of the session, one
# more for every reload during a run.
#
# A modal probe with no timer of its own counts the TIMER events the window
# receives.
#
#   A. pump_timer_reaches_probe: while the pump runs, the probe receives its
#      timer's events (the control: the probe sees a pump timer at all).
#   B. pump_gone_after_unregister: unregistering the frame pump detaches
#      its modal.
#   C. no_timer_left_after_unregister: after the unregister, the probe
#      receives no periodic TIMER stream for over a second, counted once the
#      event queue has drained. A leaked pump timer fires ten times a second
#      (control A needs at least five in the same span); Blender's own UI
#      timers (a button's tooltip delay once the pointer rests on one) send
#      a TIMER event or two into the window at any moment, with no timer of
#      the add-on involved, so the count is judged against that rate, not
#      against zero. The gate saw 1 to 2 such events after a quiet 0.6 s on
#      about 40 runs.
#   D. a_foreign_timer_is_not_a_leak: a timer that is not the pump's, sent
#      into the same count (a 0.5 s timer, so two events), reaches the
#      probe and still leaves C passing: the count of exactly zero failed it.
#
# Pure UI scenario: no server, no solver, no transfer. Needs the event loop,
# so it does not run headless.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True

# Left out where Blender runs --background (the Windows CI leg): it drives Blender's timers, which fire only in an event loop.
NEEDS_EVENT_LOOP = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, time, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})


class PPF_RIG_OT_timer_probe(bpy.types.Operator):
    bl_idname = "ppf_rig.timer_probe"
    bl_label = "Rig timer probe"
    bl_options = {"INTERNAL"}
    timer_events = 0

    def invoke(self, context, event):
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type == "TIMER":
            type(self).timer_events += 1
        return {"PASS_THROUGH"}


# The probe must hear nothing for SETTLE_QUIET_S before the count starts, for
# at most SETTLE_MAX_S (a timer that is still live never goes quiet).
SETTLE_QUIET_S = 0.6
SETTLE_MAX_S = 20.0
# A pump timer left behind fires every 0.1 s, so the 1.2 s count holds at
# least A's floor of events (5). Fewer than LEAK_MIN_EVENTS are the stray
# events of timers that are not the pump's.
LEAK_MIN_EVENTS = 4


def record(name, ok, details=None):
    result["checks"][name] = {"ok": bool(ok), "details": details or {}}


fp = __import__(pkg + ".core.frame_pump",
                fromlist=["ensure_modal_running", "unregister", "register"])
window_manager = bpy.context.window_manager
window = window_manager.windows[0]
original_work_pending = fp.work_pending
st = {"phase": "start", "t": time.monotonic()}


def pump_attached():
    return any(op is not None and op.bl_idname == "PPF_OT_frame_pump"
               for op in window.modal_operators)


def tick():
    now = time.monotonic()
    if st["phase"] == "start":
        bpy.utils.register_class(PPF_RIG_OT_timer_probe)
        # Work stays pending, so the pump keeps running until unregistered.
        fp.work_pending = lambda: True
        with bpy.context.temp_override(window=window):
            bpy.ops.ppf_rig.timer_probe("INVOKE_DEFAULT")
            st["ensure"] = fp.ensure_modal_running()
        st.update(phase="running", t=now)
        return 0.5
    if st["phase"] == "running":
        PPF_RIG_OT_timer_probe.timer_events = 0
        st.update(phase="counting", t=now)
        return 1.2
    if st["phase"] == "counting":
        events = PPF_RIG_OT_timer_probe.timer_events
        attached = pump_attached()
        record("A_pump_timer_reaches_probe", attached and events >= 5,
               {"ensure": st["ensure"], "pump_attached": attached,
                "timer_events": events})
        fp.unregister()
        gone = not pump_attached()
        record("B_pump_gone_after_unregister", gone,
               {"pump_attached": not gone})
        st.update(phase="settle", t=now, drain_until=now + SETTLE_MAX_S)
        # A TIMER event already queued when the timer went can still be
        # delivered, and on a loaded host Blender is late in delivering
        # them: the queue holds the events of every tick it missed. So the
        # count starts once the probe has heard nothing for a whole
        # SETTLE_QUIET_S, not after a fixed wait.
        PPF_RIG_OT_timer_probe.timer_events = 0
        return SETTLE_QUIET_S
    if st["phase"] == "settle":
        if PPF_RIG_OT_timer_probe.timer_events and now < st["drain_until"]:
            # Still draining; a pump timer that was NOT removed never goes
            # quiet and fails the count below at the deadline.
            PPF_RIG_OT_timer_probe.timer_events = 0
            return SETTLE_QUIET_S
        PPF_RIG_OT_timer_probe.timer_events = 0
        st["foreign_timer"] = window_manager.event_timer_add(0.5, window=window)
        st.update(phase="after", t=now)
        return 1.2
    window_manager.event_timer_remove(st["foreign_timer"])
    events = PPF_RIG_OT_timer_probe.timer_events
    record("C_no_timer_left_after_unregister", events < LEAK_MIN_EVENTS,
           {"timer_events": events, "leak_min_events": LEAK_MIN_EVENTS})
    record("D_a_foreign_timer_is_not_a_leak", 1 <= events < LEAK_MIN_EVENTS,
           {"timer_events": events, "leak_min_events": LEAK_MIN_EVENTS})
    fp.work_pending = original_work_pending
    fp.register()
    return None


try:
    if bpy.app.background:
        result["errors"].append("needs the event loop; cannot run headless")
    else:
        DEFERRED = tick
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
