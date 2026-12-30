# File: scenarios/_panel_window.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A second Blender with a window, the add-on's sidebar open and the mouse left
# over one of its number fields, for the undo and file load scenarios that need
# real events (`bl_undo_over_panel_field`, `bl_load_over_panel_field`).
#
# The field is found by dragging down the sidebar until a value of the add-on
# moves. The scenario's `STEPS` then go on from there, as a generator taking
# the namespace of the child script below.

from __future__ import annotations

from . import _driver_lib as dl

_CHILD = r'''
import importlib, json, os, sys, traceback
import addon_utils, bpy

OUT, PKG = sys.argv[-2:]
FOLDER = os.path.dirname(OUT)
seen = {}


def save():
    with open(OUT, "w") as f:
        json.dump(seen, f)


def module(name):
    return importlib.import_module(PKG + "." + name)


def the_window():
    return bpy.context.window_manager.windows[0]


def values():
    """Every number of the add-on a sidebar field can set."""
    root = module("models.groups").get_addon_data(bpy.context.scene)
    out = {}
    for prefix, owner in (("state", root.state), ("ssh", root.ssh_state),
                          ("group", root.object_group_0)):
        for prop in owner.bl_rna.properties:
            if prop.type in {"INT", "FLOAT"} and not prop.is_readonly and not prop.is_array:
                value = getattr(owner, prop.identifier)
                out[prefix + "." + prop.identifier] = round(value, 4)
    return out


def changed(a, b):
    return sorted(k for k in a if a[k] != b.get(k))


def event(kind, value, x, y, **keys):
    the_window().event_simulate(kind, value, x=x, y=y, **keys)


def press_key(kind, x, y, **keys):
    event(kind, "PRESS", x, y, **keys)
    event(kind, "RELEASE", x, y, **keys)


def pumping():
    return any(op is not None and op.bl_idname == "PPF_OT_frame_pump"
               for op in the_window().modal_operators)


def over_a_field():
    """Open the add-on's sidebar, drag one of its fields and leave the mouse
    over it."""
    addon_utils.enable(PKG)
    window = the_window()
    yield
    bpy.ops.object.create_group()
    # The connection and solver panels hold buttons only; without them Scene
    # Configuration, with its number fields, is at the top of the sidebar.
    for name in ("MAIN_PT_RemotePanel", "SSH_PT_SolverPanel"):
        bpy.utils.unregister_class(getattr(bpy.types, name))
    area = next(a for a in window.screen.areas if a.type == "VIEW_3D")
    area.spaces.active.show_region_ui = True
    yield
    yield
    region = next(r for r in area.regions if r.type == "UI")
    region.active_panel_category = module("core.utils").get_category_name()
    yield
    yield
    bpy.ops.ed.undo_push(message="probe")
    yield
    x = region.x + int(region.width * 0.65)
    # Below the profile buttons and the checkboxes of the frame rate.
    y = region.y + int(region.height * 0.62)
    before = values()
    while y > region.y + 8 and not changed(before, values()):
        event("MOUSEMOVE", "NOTHING", x, y)
        yield
        event("LEFTMOUSE", "PRESS", x, y)
        yield
        for step in range(1, 5):
            event("MOUSEMOVE", "NOTHING", x + 8 * step, y)
            yield
        event("LEFTMOUSE", "RELEASE", x + 32, y)
        yield
        if not changed(before, values()):
            press_key("ESC", x, y)
            yield
            y -= 11
    seen["before"] = before
    seen["dragged"] = values()
    seen["moved"] = changed(before, seen["dragged"])
    for dx in (0, 2):
        event("MOUSEMOVE", "NOTHING", x + dx, y)
        yield
    return x + 2, y

# STEPS

# The splash screen would take the events meant for the sidebar.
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

_DRIVER = r"""
import json
import os
import subprocess
import tempfile
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})


def run_child(child):
    with tempfile.TemporaryDirectory() as folder:
        script, out = os.path.join(folder, "child.py"), os.path.join(folder, "seen.json")
        with open(script, "w") as f:
            f.write(child)
        done = subprocess.run(
            [bpy.app.binary_path, "--factory-startup", *EVENT_WINDOW,
             "--window-geometry", "0", "0", "1100", "800", "--python", script, "--", out, pkg],
            capture_output=True, text=True, timeout=150)
        seen = {}
        if os.path.exists(out):
            with open(out) as f:
                seen = json.load(f)
        seen["exit"] = done.returncode
        if done.returncode or "error" in seen or "done" not in seen:
            seen["output"] = (done.stdout + done.stderr)[-1500:]
        return seen
"""


def build(steps: str, checks: str) -> str:
    """The driver running the child with *steps*; *checks* records from
    ``seen`` with ``dh``."""
    child = _CHILD.replace("# STEPS\n", steps)
    body = ("try:\n    dh = DriverHelpers(pkg, result)\n"
            "    seen = run_child(CHILD)\n"
            "    brief = {k: v for k, v in seen.items() if k not in ('before', 'dragged')}\n"
            + "".join("    " + line + "\n" for line in checks.strip().splitlines())
            + "except Exception as exc:\n"
              "    result['errors'].append(f'{type(exc).__name__}: {exc}')\n"
              "    result['errors'].append(traceback.format_exc())\n")
    return dl.DRIVER_LIB + _DRIVER + f"\nCHILD = {child!r}\n" + body
