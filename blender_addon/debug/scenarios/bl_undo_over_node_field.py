# File: scenarios/bl_undo_over_node_field.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Undo with the mouse over a node's number field (public issue #182).
#
# An undo handler of the add-on called an operator, which made Blender finish
# the button under the mouse while that button still pointed at the node socket
# the undo had freed, and Blender crashed. A second Blender is started with
# --enable-event-simulate, drags a value of a Wave Texture node in the Shader
# Editor and presses undo with the mouse still over it.
#
#   A. undo_over_a_field_keeps_blender: Blender lives, and the value is back.
#   B. the_heal_after_the_step_still_runs: the pass the undo handler asks for
#      is served afterwards.
#   C. no_pump_starts_inside_the_step: the frame pump is not running when the
#      last undo handler is reached. This names the cause, where A shows only
#      the crash.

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
import importlib, json, sys, traceback
import addon_utils, bpy

OUT, PKG = sys.argv[-2:]
seen = {}


def save():
    with open(OUT, "w") as f:
        json.dump(seen, f)


def steps():
    addon_utils.enable(PKG)
    pump = importlib.import_module(PKG + ".core.frame_pump")
    window = bpy.context.window_manager.windows[0]
    material = bpy.data.materials.new("probe")
    material.use_nodes = True
    bpy.data.objects["Cube"].data.materials.clear()
    bpy.data.objects["Cube"].data.materials.append(material)
    tree = material.node_tree
    tree.nodes.clear()
    tree.nodes.new("ShaderNodeTexWave").name = "wave"
    area = next(a for a in window.screen.areas if a.type == "VIEW_3D")
    area.ui_type = "ShaderNodeTree"
    yield
    yield
    region = next(r for r in area.regions if r.type == "WINDOW")
    with bpy.context.temp_override(window=window, area=area, region=region):
        bpy.ops.node.view_all()
        bpy.ops.ed.undo_push(message="probe")
    yield
    yield

    def values():
        node = bpy.data.materials["probe"].node_tree.nodes["wave"]
        return [round(s.default_value, 3) for s in node.inputs if s.type == "VALUE"]

    node = tree.nodes["wave"]
    scale = bpy.context.preferences.system.ui_scale
    vx, vy = node.location.x * scale, node.location.y * scale
    left, top = region.view2d.view_to_region(vx, vy, clip=False)
    right, foot = region.view2d.view_to_region(
        vx + node.dimensions.x, vy - node.dimensions.y, clip=False)
    x = region.x + (left + right) // 2
    top, foot = region.y + top, region.y + foot
    before = values()

    def move(px, py):
        window.event_simulate("MOUSEMOVE", "NOTHING", x=px, y=py)

    # Drag up the node from its foot until a value moves: that is a field.
    y = foot + 8
    while values() == before and y < top:
        move(x, y)
        yield
        window.event_simulate("LEFTMOUSE", "PRESS", x=x, y=y)
        yield
        for step in range(1, 6):
            move(x + 8 * step, y)
            yield
        window.event_simulate("LEFTMOUSE", "RELEASE", x=x + 40, y=y)
        yield
        y += 9
    y -= 9
    seen["dragged"] = [before, values()]
    move(x, y)
    yield
    move(x + 2, y)
    yield
    def pumping():
        return any(op is not None and op.bl_idname == "PPF_OT_frame_pump"
                   for op in window.modal_operators)

    # A pump that already runs is not started again, and hides the crash. The
    # one of the add-on's start lingers a moment before it ends.
    for _ in range(40):
        if not pumping():
            break
        yield
    seen["pump_before"] = pumping()
    bpy.app.handlers.undo_post.append(
        lambda *_: seen.update(pump_in_step=pumping()))
    seen["undo_pressed"] = True
    save()
    key = {"oskey": True} if sys.platform == "darwin" else {"ctrl": True}
    window.event_simulate("Z", "PRESS", x=x + 2, y=y, **key)
    window.event_simulate("Z", "RELEASE", x=x + 2, y=y, **key)
    for _ in range(12):
        yield
    seen["after_undo"] = values()
    seen["heal_still_owed"] = pump._heal_requested


# The splash screen would take the events meant for the node. It is shown
# after this script runs, so this keeps it away.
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
        seen = json.load(open(out)) if os.path.exists(out) else {}
        seen["exit"] = done.returncode
        if done.returncode or "after_undo" not in seen:
            seen["output"] = (done.stdout + done.stderr)[-1500:]
    before, dragged = seen.get("dragged") or (None, None)
    dh.record("A_undo_over_a_field_keeps_blender",
              before != dragged and seen.get("after_undo") == before, seen)
    dh.record("B_the_heal_after_the_step_still_runs",
              seen.get("heal_still_owed") is False, seen)
    dh.record("C_no_pump_starts_inside_the_step",
              seen.get("pump_before") is False and seen.get("pump_in_step") is False, seen)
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
