# File: scenarios/bl_tailor_arrange_steps.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Arrange and Bring Together round a body take seconds, so in a window they run
# in slices and can be stopped.
#
#   A. arrange_lets_the_window_turn: timers fire during the run, which ends on a
#      clean start.
#   B. bring_together_lets_the_window_turn, as A.
#   C. canceled_nothing_is_moved: either stopped on the way, every piece is
#      where it was.
#   E. every_long_stage_lets_the_window_turn: with a delay put into the reading
#      of the figure, into a round of the arranging and into the check of what
#      was written, timers fire during each of them.
#   F. a_late_stop_or_failure_takes_it_back: stopped while the written result is
#      checked, or failed in a round, every piece is where it was.
#   D. tailor_mode_goes_on: Join in Tailor Mode says what came of it, finished,
#      canceled and refused, and records one undo step only when it moved.
#
# Pure UI scenario: no server, no solver.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r
from ._tailor_arrange_lib import PIECES

NEEDS_BLENDER = True
# The runs are modal, which a Blender with --background cannot show.
NEEDS_EVENT_LOOP = True
BACKENDS = ("real",)

_CHECKS = (
    "A_arrange_lets_the_window_turn",
    "B_bring_together_lets_the_window_turn",
    "C_canceled_nothing_is_moved",
    "D_tailor_mode_goes_on",
    "E_every_long_stage_lets_the_window_turn",
    "F_a_late_stop_or_failure_takes_it_back",
)

_DRIVER_BODY = r"""
import time
from types import SimpleNamespace as NS

stepped_op = mod("core.stepped_op")
tailor_mode = mod("ui.dynamics.tailor_mode")
beats = [0]


def beat():
    beats[0] += 1
    return 0.01


def window():
    win = bpy.context.window_manager.windows[0]
    area = next(a for a in win.screen.areas if a.type == "VIEW_3D")
    region = next(x for x in area.regions if x.type == "WINDOW")
    return bpy.context.temp_override(window=win, screen=win.screen, area=area, region=region)


current = []


def run(op, stop=False, **props):
    # Press *op* as a caller that waits for its end; yields until it has ended. With
    # *stop* it is stopped once its first slice is over and it goes on in the window.
    ended = []
    owner = stepped_op.StepOwner(ended.append)
    current[:] = [owner]
    raised = ""
    with window(), stepped_op.owned_by(owner):
        try:
            op("EXEC_DEFAULT", **props)
        except RuntimeError as exc:
            # It failed before it could go on in the window.
            raised = str(exc)
    first = beats[0]
    until = time.monotonic() + 60.0
    while owner.taken and not ended and time.monotonic() < until:
        if stop:
            owner.cancel()
        yield 0.005
    return {"taken": owner.taken, "beats": beats[0] - first, "canceled": bool(ended and ended[0].canceled),
            "ended": bool(ended),
            "error": ended[0].error or str(ended[0].raised or "") if ended else raised}


def where():
    return [places(n) + repr(bpy.data.objects[n].matrix_world).encode() for n in ("Front", "Back")]


def script():
    arrange = bpy.ops.object.tailor_arrange
    bring = bpy.ops.object.tailor_bring_together
    seam = dict(pair_index=0, seam_index=0)
    panels()
    got = yield from run(arrange)
    record("A_arrange_lets_the_window_turn",
           got["taken"] and got["ended"] and got["beats"] >= 1 and not got["error"] and found() == NOTHING,
           {"run": got, "found": found()})
    panels()
    got = yield from run(bring, **seam)
    record("B_bring_together_lets_the_window_turn",
           got["taken"] and got["ended"] and got["beats"] >= 1 and not got["error"] and found() == NOTHING,
           {"run": got, "found": found()})

    stopped = {}
    for name, op, props in (("arrange", arrange, {}), ("bring", bring, seam)):
        panels()
        was = where()
        got = yield from run(op, True, **props)
        stopped[name] = dict(got, stayed=where() == was)
    record("C_canceled_nothing_is_moved",
           all(s["canceled"] and s["stayed"] for s in stopped.values()), stopped)

    told = {}
    real_owner = stepped_op.StepOwner
    owners = []

    class Owner(real_owner):
        def __init__(self, *given, **named):
            super().__init__(*given, **named)
            owners.append(self)

    stepped_op.StepOwner = Owner
    live = tailor_mode._live["session"]
    try:
        for name in ("finished", "canceled", "refused"):
            panels()
            if name == "refused":
                # Moved by hand on a later frame, which going to the start would undo.
                tube = bpy.data.objects["Tube"]
                tube.keyframe_insert("location", frame=bpy.context.scene.frame_current)
                bpy.context.scene.frame_set(bpy.context.scene.frame_current + 2)
                tube.location.z += 0.01
            was = where()
            lines, steps = [], []
            session = NS(selected=lambda: {"pair": 0, "seam": 0}, sync=lambda: None,
                         say=lambda text, error=False: lines.append((str(text), error)))
            mode = NS(report=lambda level, text: None, _header=lambda: None,
                      _area=NS(tag_redraw=lambda: None),
                      _step=lambda s, step, wrote=False: steps.append(step))
            tailor_mode._live["session"] = session
            with window():
                tailor_mode.OBJECT_OT_TailorMode._bring(mode, session)
            until = time.monotonic() + 60.0
            while not lines and time.monotonic() < until:
                if name == "canceled":
                    owners[-1].cancel()
                yield 0.005
            told[name] = {"lines": lines, "steps": steps, "stayed": where() == was}
            if name == "refused":
                bpy.context.scene.frame_set(bpy.context.scene.frame_current - 2)
    finally:
        stepped_op.StepOwner = real_owner
        tailor_mode._live["session"] = live
    record("D_tailor_mode_goes_on",
           [len(t["lines"]) for t in told.values()] == [1, 1, 1]
           and [len(t["steps"]) for t in told.values()] == [1, 0, 0]
           and [t["stayed"] for t in told.values()] == [False, True, True]
           and "Arranged 2" in told["finished"]["lines"][0][0]
           and "canceled" in told["canceled"]["lines"][0][0]
           and "not keyed" in told["refused"]["lines"][0][0] and told["refused"]["lines"][0][1], told)

    yield from stages()


def stages():
    arrange = bpy.ops.object.tailor_arrange
    core = mod("core.arrange")
    real = (arrange_ops._figure, core.arrange_steps, start_check.check_start_pose_steps)
    during, mode = {}, [""]
    was = []

    def held(stage):
        # A stage that takes long: timers fire during it only if it is off the
        # main thread.
        first = beats[0]
        time.sleep(0.3)
        during[stage] = beats[0] - first

    def figure(pieces):
        held("figure")
        return real[0](pieces)

    def rounds(*args, **kwargs):
        held("round")
        if mode[0] == "failed":
            raise RuntimeError("injected")
        return (yield from real[1](*args, **kwargs))

    def check(context, job=None):
        # The check of the written result is on the main thread, so it has to
        # come in slices.
        if where() != was[0]:
            first = beats[0]
            if mode[0] == "stopped":
                current[0].cancel()
            for _ in range(3):
                time.sleep(0.1)
                yield
            during["check"] = beats[0] - first
        return (yield from real[2](context, job))

    arrange_ops._figure, core.arrange_steps, start_check.check_start_pose_steps = figure, rounds, check
    try:
        ends = {}
        for name in ("finished", "stopped", "failed"):
            panels()
            was[:] = [where()]
            mode[0] = name
            got = yield from run(arrange)
            ends[name] = dict(got, stayed=where() == was[0], during=dict(during))
            during.clear()
    finally:
        arrange_ops._figure, core.arrange_steps, start_check.check_start_pose_steps = real
    done = ends["finished"]
    record("E_every_long_stage_lets_the_window_turn",
           done["ended"] and not done["error"] and not done["stayed"]
           and sorted(done["during"]) == ["check", "figure", "round"] and all(done["during"].values()), done)
    record("F_a_late_stop_or_failure_takes_it_back",
           ends["stopped"]["canceled"] and ends["stopped"]["stayed"]
           and ends["failed"]["ended"] and ends["failed"]["stayed"] and "injected" in ends["failed"]["error"], ends)


bpy.app.timers.register(beat, persistent=True)
steps_of_script = script()


def DEFERRED():
    try:
        return next(steps_of_script)
    except StopIteration:
        pass
    except Exception as exc:
        failed(exc)
    bpy.app.timers.unregister(beat)
    return None
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(PIECES + _DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS, timeout=240.0)
