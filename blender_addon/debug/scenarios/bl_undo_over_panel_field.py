# File: scenarios/bl_undo_over_panel_field.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Undo and redo with the mouse over a sidebar field of the add-on, with the
# frame pump stopped and with it running (the class of public issue #182: a
# step handler that touches the interface makes Blender finish the button under
# the mouse, whose data the step freed).
#
#   A. undo_over_a_panel_field: Blender lives and the value is back.
#   B. redo_over_a_panel_field: and the redo brings it again.
#   C. undo_while_the_pump_runs: the same with the pump's modal running, which
#      goes on to serve the heal the step asked for and ends.
#   D. render_warning_over_a_panel_field: an animation render with frames left
#      on the server warns from its render handler with a popup, which opens
#      under the mouse; Blender lives through it and an undo after it.

from __future__ import annotations

from . import _panel_window
from . import _runner as r


NEEDS_BLENDER = True

# The second Blender needs a window, which a headless run has none of.
NEEDS_EVENT_LOOP = True

# Events and undo; the solver steps nothing.
BACKENDS = ("real",)


_STEPS = r'''
def steps():
    x, y = yield from over_a_field()
    pump = module("core.frame_pump")
    key = {"oskey": True} if sys.platform == "darwin" else {"ctrl": True}

    def step(name, **extra):
        press_key("Z", x, y, **key, **extra)
        for _ in range(8):
            yield
        seen[name] = values()
        save()

    yield from step("undone")
    yield from step("redone", shift=True)
    pump.request_heal()
    pump.ensure_modal_running()
    seen["pump_at_step"] = pumping()
    yield from step("undone_pumping")
    for _ in range(20):
        yield
    seen["pump_after"] = pumping()
    seen["heal_owed"] = pump._heal_requested
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = scene.render.resolution_y = 32
    scene.render.filepath = os.path.join(FOLDER, "frame_")
    scene.frame_end = scene.frame_start + 2
    com = module("core.facade").communicator
    module("models.groups").get_addon_data(scene).state.project_name = com.project_name or ""
    com._runner._response_cache.record({"frame": 10})
    pc2 = module("core.pc2")
    warnings, once = [], pc2.once

    def recorded(callback, *args):
        warnings.append(1)
        return once(callback, *args)

    pc2.once = recorded
    bpy.ops.ed.undo_push(message="render")
    bpy.ops.render.render("INVOKE_DEFAULT", animation=True)
    for _ in range(40):
        if warnings and not bpy.app.is_job_running("RENDER"):
            break
        yield
    for _ in range(4):
        yield
    seen["warnings"] = len(warnings)
    press_key("ESC", x, y)
    yield
    yield from step("undone_after_warning")
    seen["done"] = True
'''

_CHECKS = r'''
moved = seen.get("moved")
ok = seen["exit"] == 0 and bool(moved) and "error" not in seen
kept = lambda name, was: ok and name in seen and all(seen[name][k] == seen[was][k] for k in moved)
dh.record("A_undo_over_a_panel_field", kept("undone", "before"), brief)
dh.record("B_redo_over_a_panel_field", kept("redone", "dragged"), brief)
dh.record("C_undo_while_the_pump_runs",
          kept("undone_pumping", "before") and seen.get("pump_at_step") is True
          and seen.get("pump_after") is False and seen.get("heal_owed") is False, brief)
dh.record("D_render_warning_over_a_panel_field",
          ok and seen.get("warnings") == 1 and "done" in seen, brief)
'''


def build_driver(ctx: r.ScenarioContext) -> str:
    return _panel_window.build(_STEPS, _CHECKS)


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 200.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
