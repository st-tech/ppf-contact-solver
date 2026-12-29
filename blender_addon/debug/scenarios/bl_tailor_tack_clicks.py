# File: scenarios/bl_tailor_tack_clicks.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Tack beside a button of the sidebar, with real events.
#
# A second Blender is started with --enable-event-simulate, for its events run
# through the same handlers as those of the mouse. Tack runs there, and:
#
#   A. a_click_in_the_view_stays_with_tack: a click where no two layers lie
#      keeps Tack running, and no button is pressed.
#   B. a_click_on_a_button_presses_it: a click on a button of the sidebar ends
#      Tack and presses the button, in one click.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

# The second Blender needs a window, which a headless run has none of.
NEEDS_EVENT_LOOP = True

# Events and buttons; the solver steps nothing.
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
import json, sys, traceback
import addon_utils, bpy

OUT, PKG = sys.argv[-2:]
seen = {"pressed": 0}


class PROBE_OT_press(bpy.types.Operator):
    bl_idname = "probe.press"
    bl_label = "Press"

    def execute(self, context):
        seen["pressed"] += 1
        return {"FINISHED"}


class PROBE_PT_panel(bpy.types.Panel):
    bl_label = "Probe"
    bl_space_type, bl_region_type, bl_category = "VIEW_3D", "UI", "Probe"
    bl_options = {"HIDE_HEADER"}

    def draw(self, context):
        row = self.layout.row()
        row.scale_y = 10.0
        row.operator("probe.press")


def tacking(window):
    return any(op.bl_idname == "OBJECT_OT_tailor_tack" for op in window.modal_operators)


def steps():
    addon_utils.enable(PKG)
    bpy.utils.register_class(PROBE_OT_press)
    bpy.utils.register_class(PROBE_PT_panel)
    window = bpy.context.window_manager.windows[0]
    area = next(a for a in window.screen.areas if a.type == "VIEW_3D")
    area.spaces.active.show_region_ui = True
    yield
    regions = {r.type: r for r in area.regions}
    view, side = regions["WINDOW"], regions["UI"]
    side.active_panel_category = "Probe"
    area.tag_redraw()
    yield
    yield

    def click(x, y):
        window.event_simulate("MOUSEMOVE", "NOTHING", x=x - 2, y=y)
        yield
        window.event_simulate("MOUSEMOVE", "NOTHING", x=x, y=y)
        yield
        window.event_simulate("LEFTMOUSE", "PRESS", x=x, y=y)
        yield
        window.event_simulate("LEFTMOUSE", "RELEASE", x=x, y=y)
        yield

    # Where the button is: the first place down the sidebar that presses it.
    x = side.x + side.width // 3
    y = side.y + side.height - 30
    while not seen["pressed"] and y > side.y + 40:
        y -= 40
        yield from click(x, y)
    seen["button_found"] = seen["pressed"] == 1
    seen["pressed"] = 0

    with bpy.context.temp_override(window=window, area=area, region=view):
        bpy.ops.object.tailor_tack("INVOKE_DEFAULT")
    seen["started"] = tacking(window)
    yield
    # Between the toolbar and the sidebar, off the cube of the start scene.
    left = max((r.x + r.width for r in area.regions if r.type == "TOOLS"), default=view.x)
    yield from click(left + 15, view.y + 60)
    seen["after_view"] = [tacking(window), seen["pressed"]]
    yield from click(x, y)
    yield
    seen["after_button"] = [tacking(window), seen["pressed"]]


run = steps()


def tick():
    try:
        next(run)
        return 0.15
    except StopIteration:
        pass
    except Exception:
        seen["error"] = traceback.format_exc()
    with open(OUT, "w") as f:
        json.dump(seen, f)
    bpy.ops.wm.quit_blender()


bpy.app.timers.register(tick, first_interval=1.0)
'''

try:
    dh = DriverHelpers(pkg, result)
    with tempfile.TemporaryDirectory() as folder:
        script, out = os.path.join(folder, "child.py"), os.path.join(folder, "seen.json")
        with open(script, "w") as f:
            f.write(CHILD)
        done = subprocess.run(
            [bpy.app.binary_path, "--factory-startup", "--enable-event-simulate", "--window-geometry", "0", "0", "900", "700",
             "--python", script, "--", out, pkg], capture_output=True, text=True, timeout=120)
        seen = json.load(open(out)) if os.path.exists(out) else {"error": (done.stdout + done.stderr)[-1500:]}
    dh.record("A_a_click_in_the_view_stays_with_tack",
              seen.get("started") is True and seen.get("after_view") == [True, 0], seen)
    dh.record("B_a_click_on_a_button_presses_it", seen.get("after_button") == [False, 1], seen)
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
