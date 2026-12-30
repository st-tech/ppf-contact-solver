# File: scenarios/bl_undo_over_panel_timers.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Undo, redo, a timer's cleanup and a file load with the mouse over a field of
# the add-on's sidebar panel, while the add-on's timers and frame pump run.
#
# A panel widget points at the data it shows, which a step, a cleanup or a load
# can free while the mouse is still on it (public issue #182). A second Blender is started
# with --enable-event-simulate, so the keys and the mouse are real events.
#
#   A. undo_over_a_panel_field: Blender lives, and the value is back.
#   B. redo_while_the_pump_runs: the same for a redo with the frame pump up.
#   C. cleanup_timer_under_the_mouse: the group's object is deleted, and the
#      timer that takes its row away runs with the mouse still on the panel.
#   D. load_over_a_panel_field: a file opened from a timer, the mouse on the
#      panel.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

# The second Blender needs a window, which a headless run has none of.
NEEDS_EVENT_LOOP = True

# Events and undo; the solver steps nothing.
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import json
import os
import subprocess
import tempfile
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

CHILD = r'''
import importlib, json, os, sys, traceback
import addon_utils, bpy

OUT, PKG = sys.argv[-2:]
seen = {}


def save():
    with open(OUT, "w") as f:
        json.dump(seen, f)


def steps():
    addon_utils.enable(PKG)
    pump = importlib.import_module(PKG + ".core.frame_pump")
    groups = importlib.import_module(PKG + ".models.groups")
    window = bpy.context.window_manager.windows[0]

    def view():
        return next(a for a in window.screen.areas if a.type == "VIEW_3D")

    def region(kind):
        return next(r for r in view().regions if r.type == kind)

    def over(kind="WINDOW"):
        return bpy.context.temp_override(window=window, area=view(), region=region(kind))

    yield
    with over():
        bpy.ops.screen.screen_full_area()
    yield
    view().spaces.active.show_region_ui = True
    with over():
        bpy.data.objects["Cube"].select_set(True)
        bpy.ops.object.create_group()
        bpy.ops.object.add_objects_to_group(group_index=0)
    yield
    region("UI").active_panel_category = "ZOZO's Contact Solver"
    for _ in range(6):
        yield

    def values():
        # Every number the panel could drag.
        data = groups.get_addon_data(bpy.context.scene)
        owners = [data.state, *groups.iterate_active_object_groups(bpy.context.scene)]
        found = []
        for owner in owners:
            for prop in owner.bl_rna.properties:
                if prop.type in {"FLOAT", "INT"} and not prop.is_readonly and not getattr(prop, "is_array", False):
                    found.append(round(float(getattr(owner, prop.identifier)), 5))
        return found

    def rows():
        return sum(len(g.assigned_objects)
                   for g in groups.iterate_active_object_groups(bpy.context.scene))

    def move(px, py):
        window.event_simulate("MOUSEMOVE", "NOTHING", x=px, y=py)

    def key(name, shift=False):
        mods = {"oskey" if sys.platform == "darwin" else "ctrl": True, "shift": shift}
        window.event_simulate(name, "PRESS", x=x, y=y, **mods)
        window.event_simulate(name, "RELEASE", x=x, y=y, **mods)

    def pumping():
        return any(op is not None and op.bl_idname == "PPF_OT_frame_pump"
                   for op in window.modal_operators)

    with over():
        bpy.ops.ed.undo_push(message="probe")
    ui = region("UI")
    x = ui.x + ui.width * 2 // 3
    before = values()
    # Press and drag left down the panel until a number moves. The release is
    # outside the panel, where it does not press an operator button.
    y = ui.y + ui.height - 30
    while values() == before and y > ui.y + 10:
        move(x, y)
        yield
        window.event_simulate("LEFTMOUSE", "PRESS", x=x, y=y)
        yield
        for px in (x - 20, x - 60, ui.x - 100):
            move(px, y)
            yield
        window.event_simulate("LEFTMOUSE", "RELEASE", x=ui.x - 100, y=y)
        yield
        if values() == before:
            window.event_simulate("ESC", "PRESS", x=x, y=y)
            window.event_simulate("ESC", "RELEASE", x=x, y=y)
            yield
            y -= 9
    dragged = values()
    seen["dragged"] = dragged != before
    seen["at"] = [x, y]
    # The numbers the drag moved; a counter the add-on bumps on any edit is
    # not one of them, since a step does not take it back.
    moved = [i for i, (a, b) in enumerate(zip(before, dragged)) if a != b and b != a + 1]

    def at(numbers):
        now = values()
        return [now[i] for i in moved] == [numbers[i] for i in moved]
    seen["moved"] = [[before[i], dragged[i]] for i in moved]

    def hover():
        move(x, y)
        yield
        move(x + 2, y)
        yield

    yield from hover()
    for _ in range(40):
        if not pumping():
            break
        yield
    key("Z")
    for _ in range(10):
        yield
    seen["undone"] = bool(moved) and at(before)
    save()

    yield from hover()
    pump.request_heal()
    pump.ensure_modal_running()
    seen["pump_at_redo"] = pumping()
    key("Z", shift=True)
    for _ in range(10):
        yield
    seen["redone"] = bool(moved) and at(dragged)
    save()

    yield from hover()
    seen["rows_before"] = rows()
    bpy.data.objects.remove(bpy.data.objects["Cube"])
    pump.request_heal()
    for _ in range(10):
        yield
    yield from hover()
    seen["rows_after"] = rows()
    save()

    path = os.path.join(os.path.dirname(OUT), "other.blend")
    bpy.ops.wm.save_as_mainfile(filepath=path)
    yield from hover()
    pump.request_heal()
    pump.ensure_modal_running()
    bpy.ops.wm.open_mainfile(filepath=path, load_ui=False)
    window = bpy.context.window_manager.windows[0]
    for _ in range(4):
        yield
    yield from hover()
    for _ in range(6):
        yield
    seen["loaded"] = bpy.data.filepath == path


# The splash screen would take the events meant for the panel.
bpy.context.preferences.view.show_splash = False
run = steps()


def tick():
    try:
        next(run)
        return 0.15
    except StopIteration:
        pass
    except Exception:
        seen["error"] = traceback.format_exc()
    save()
    bpy.ops.wm.quit_blender()


bpy.app.timers.register(tick, first_interval=1.0, persistent=True)
'''

try:
    dh = DriverHelpers(pkg, result)
    with tempfile.TemporaryDirectory() as folder:
        script, out = os.path.join(folder, "child.py"), os.path.join(folder, "seen.json")
        with open(script, "w") as f:
            f.write(CHILD)
        done = subprocess.run(
            [bpy.app.binary_path, "--factory-startup", *EVENT_WINDOW, "--window-geometry", "0", "0", "1200", "1000",
             "--python", script, "--", out, pkg], capture_output=True, text=True, timeout=150)
        seen = json.load(open(out)) if os.path.exists(out) else {}
        seen["exit"] = done.returncode
        if done.returncode or "loaded" not in seen:
            seen["output"] = (done.stdout + done.stderr)[-1500:]
    dh.record("A_undo_over_a_panel_field",
              seen.get("dragged") is True and seen.get("undone") is True, seen)
    dh.record("B_redo_while_the_pump_runs",
              seen.get("pump_at_redo") is True and seen.get("redone") is True, seen)
    dh.record("C_cleanup_timer_under_the_mouse",
              seen.get("rows_before") == 1 and seen.get("rows_after") == 0, seen)
    dh.record("D_load_over_a_panel_field",
              seen.get("exit") == 0 and seen.get("loaded") is True, seen)
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 210.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
