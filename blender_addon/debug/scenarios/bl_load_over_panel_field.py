# File: scenarios/bl_load_over_panel_field.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A revert from key presses, with the mouse over a sidebar field of the
# add-on and the frame pump running. The load frees everything the field points
# at while the event is being handled, and runs every load handler.
#
#   A. load_over_a_panel_field: Blender lives and shows the saved value.
#   B. the_heal_owed_to_the_file_runs: the pass the load asks for is served and
#      the pump ends.
#   C. handlers_live_after_the_load: a field dragged in the loaded file is
#      undone by the next undo.

from __future__ import annotations

from . import _panel_window
from . import _runner as r


NEEDS_BLENDER = True

# The second Blender needs a window, which a headless run has none of.
NEEDS_EVENT_LOOP = True

# Events and files; the solver steps nothing.
BACKENDS = ("real",)


_STEPS = r'''
def steps():
    x, y = yield from over_a_field()
    pump = module("core.frame_pump")
    window = the_window()
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(FOLDER, "panel.blend"))
    keys = bpy.context.window_manager.keyconfigs.addon
    keys.keymaps.new(name="Window").keymap_items.new("wm.revert_mainfile", "F13", "PRESS")
    for _ in range(3):
        yield
    loads = []
    mark = bpy.app.handlers.persistent(lambda *_: loads.append(1))
    bpy.app.handlers.load_post.append(mark)
    pump.request_heal()
    pump.ensure_modal_running()
    seen["pump_at_load"] = pumping()
    press_key("F13", x, y)
    for _ in range(5):
        yield
    # Revert asks first; Return answers it.
    press_key("RET", x, y)
    for _ in range(30):
        yield
    seen["loads"] = len(loads)
    seen["loaded"] = values()
    seen["pump_after"] = pumping()
    seen["heal_owed"] = pump._heal_requested
    save()

    area = next(a for a in the_window().screen.areas if a.type == "VIEW_3D")
    region = next(r for r in area.regions if r.type == "UI")
    seen["region_there"] = region.width > 1
    bpy.ops.ed.undo_push(message="loaded")
    yield
    event("MOUSEMOVE", "NOTHING", x, y)
    yield
    event("LEFTMOUSE", "PRESS", x, y)
    yield
    for step in range(1, 5):
        event("MOUSEMOVE", "NOTHING", x + 8 * step, y)
        yield
    event("LEFTMOUSE", "RELEASE", x + 32, y)
    yield
    seen["dragged_again"] = values()
    key = {"oskey": True} if sys.platform == "darwin" else {"ctrl": True}
    press_key("Z", x, y, **key)
    for _ in range(10):
        yield
    seen["undone"] = values()
    seen["done"] = True
'''

_CHECKS = r'''
moved = seen.get("moved")
ok = seen["exit"] == 0 and bool(moved) and "error" not in seen
same = lambda a, b: ok and a in seen and b in seen and all(seen[a][k] == seen[b][k] for k in moved)
dh.record("A_load_over_a_panel_field", same("loaded", "dragged") and seen.get("loads") == 1, brief)
dh.record("B_the_heal_owed_to_the_file_runs",
          ok and seen.get("pump_at_load") is True and seen.get("pump_after") is False
          and seen.get("heal_owed") is False, brief)
dh.record("C_handlers_live_after_the_load",
          same("undone", "loaded") and not same("dragged_again", "loaded"), brief)
'''


def build_driver(ctx: r.ScenarioContext) -> str:
    return _panel_window.build(_STEPS, _CHECKS)


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 200.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
