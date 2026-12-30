# File: scenarios/bl_undo_modal_tools.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Undo, redo and File > Open while each interactive or sliced operator runs.
#
# A second Blender is started per case with --enable-event-simulate. A case is
# "tool:what": the tool is started, then either Ctrl+Z and Ctrl+Shift+Z are
# pressed with the mouse over the sidebar, or a file is loaded. Each case passes
# when Blender lives, no step raised, and the tool left nothing behind: no
# modal of its own, no draw handler, no job marked as running.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

# The second Blender needs a window, which a headless run has none of.
NEEDS_EVENT_LOOP = True

# Events and undo; the solver steps nothing.
BACKENDS = ("real",)

CASES = (
    "fasten:undo", "fasten:open", "tack:new", "stitch:undo", "stitch:open",
    "tailor:undo", "tailor:open", "resolveall:undo", "resolveall:open",
    "capture:undo", "capture:open", "scan:open",
)


_DRIVER_BODY = r"""
import os
import subprocess
import tempfile
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

CHILD = r'''
import sys, os, tempfile, traceback, faulthandler
import addon_utils, bpy
faulthandler.enable()
PKG, CASE = sys.argv[-2:]
def log(*a):
    print("PROBE", *a, flush=True)

def sheet(name, z=0.0, n=8, size=1.0, tilt=0.0):
    verts = [((i / n - .5) * size, (j / n - .5) * size, tilt * (i / n - .5)) for j in range(n + 1) for i in range(n + 1)]
    at = lambda i, j: j * (n + 1) + i
    faces = [(at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)) for j in range(n) for i in range(n)]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    layer = mesh.uv_layers.new(name="UVMap")
    for loop in mesh.loops:
        layer.uv[loop.index].vector = verts[loop.vertex_index][:2]
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.location.z = z
    return obj

def steps():
    command = {"oskey": True} if sys.platform == "darwin" else {"ctrl": True}
    addon_utils.enable(PKG)
    import importlib
    mod = lambda n: importlib.import_module(PKG + "." + n)
    solver = mod("ops.api").solver
    window = bpy.context.window_manager.windows[0]
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    yield
    area = next(a for a in window.screen.areas if a.type == "VIEW_3D")
    region = next(r for r in area.regions if r.type == "WINDOW")
    area.spaces.active.show_region_ui = True
    yield
    side = next(r for r in area.regions if r.type == "UI")
    over_panel = (side.x + side.width // 2, side.y + side.height - 60)
    r3d = area.spaces.active.region_3d
    r3d.view_rotation = (1, 0, 0, 0); r3d.view_location = (0, 0, 0); r3d.view_distance = 3.0; r3d.view_perspective = "ORTHO"
    top = sheet("Top", 0.0); under = sheet("Under", -0.01)
    g = solver.create_group("Cloth", "SHELL"); g.add("Top"); g.add("Under")
    yield
    cx, cy = region.x + region.width // 2, region.y + region.height // 2
    def over():
        return bpy.context.temp_override(window=bpy.context.window_manager.windows[0], area=area, region=region)
    def select(o):
        for x in bpy.context.scene.objects: x.select_set(False)
        o.select_set(True); bpy.context.view_layer.objects.active = o
    def push(msg):
        with over(): bpy.ops.ed.undo_push(message=msg)
    def move(x=cx, y=cy):
        window.event_simulate("MOUSEMOVE", "NOTHING", x=x, y=y)
    def key(t, **kw):
        # An undo or redo is pressed with the mouse over the sidebar's widgets.
        x, y = over_panel if t == "Z" else (cx, cy)
        window.event_simulate("MOUSEMOVE", "NOTHING", x=x, y=y)
        window.event_simulate(t, "PRESS", x=x, y=y, **kw)
        window.event_simulate(t, "RELEASE", x=x, y=y, **kw)
    def modals():
        return [o.bl_idname for w in bpy.context.window_manager.windows for o in w.modal_operators if o]

    select(top); push("base")
    yield
    tool, _, how = CASE.partition(":")
    if tool in ("resolveall", "capture", "scan"):
        yield from job(tool, how, select, push, over, key, move, cx, cy, window, solver, log, modals, mod)
        return
    button = None
    if tool == "fasten":
        button = sheet("Button", 0.2, n=2, size=0.1); select(button)
        yield
        push("add button"); yield
    if tool == "stitch":
        select(top)
    with over():
        if tool == "fasten": bpy.ops.object.tailor_fasten("INVOKE_DEFAULT")
        elif tool == "tack": bpy.ops.object.tailor_tack("INVOKE_DEFAULT")
        elif tool == "stitch": bpy.ops.object.stitch_line_draw("INVOKE_DEFAULT")
        elif tool == "tailor": bpy.ops.object.tailor_mode("INVOKE_DEFAULT")
        elif tool == "aim":
            select(top); bpy.ops.scene.fluid_nozzle_aim("INVOKE_DEFAULT")
    log("started", modals())
    yield
    move(cx - 40, cy); yield
    move(); yield
    move(cx + 20, cy + 10); yield
    if tool == "stitch":
        for d in (-60, 60):
            window.event_simulate("LEFTMOUSE", "PRESS", x=cx + d, y=cy); yield
            window.event_simulate("LEFTMOUSE", "RELEASE", x=cx + d, y=cy); yield
    if tool == "tailor":
        window.event_simulate("LEFTMOUSE", "PRESS", x=cx + 20, y=cy + 10); yield
        window.event_simulate("LEFTMOUSE", "RELEASE", x=cx + 20, y=cy + 10); yield
    log("before", modals(), [o.name for o in bpy.data.objects])
    if how == "undo":
        for i in range(4):
            key("Z", **command); yield; yield
            log("undone", i, [o.name for o in bpy.data.objects], modals())
            move(cx + 5 * i, cy); yield
        for i in range(4):
            key("Z", shift=True, **command); yield
            move(cx - 5 * i, cy); yield
        log("redone", modals())
    elif how == "new":
        with bpy.context.temp_override(window=window): bpy.ops.wm.read_homefile(app_template="")
        log("loaded")
    elif how == "open":
        path = os.path.join(bpy.app.tempdir, "probe.blend")
        with bpy.context.temp_override(window=window): bpy.ops.wm.save_as_mainfile(filepath=path, copy=True)
        with bpy.context.temp_override(window=bpy.context.window_manager.windows[0]): bpy.ops.wm.open_mainfile(filepath=path)
        log("loaded")
    yield; yield
    window = bpy.context.window_manager.windows[0]
    move(); yield
    move(cx + 30, cy); yield
    log("after move", modals())
    key("ESC"); yield; yield
    move(); yield
    t = mod("ui.dynamics.tailor_mode")._live
    log("end", modals(), "tailor", t.get("session") is not None, t.get("view") is not None, "hl", mod("mesh_ops.highlight")._live.get("handle") is not None, "drawing", bool(mod("mesh_ops.stitch_line_ops").drawing))

def job(tool, how, select, push, over, key, move, cx, cy, window, solver, log, modals, mod):
    command = {"oskey": True} if sys.platform == "darwin" else {"ctrl": True}
    for o in list(bpy.data.objects): bpy.data.objects.remove(o)
    yield
    push("empty"); yield
    g = solver.create_group("C2", "SHELL" if tool != "capture" else "STATIC")
    if tool == "resolveall":
        a = sheet("A", 0.0, n=150); b = sheet("B", 0.0, n=150, tilt=0.08); g.add("A"); g.add("B")
    elif tool == "scan":
        a = sheet("A", 0.0, n=700); g.add("A")
    else:
        a = sheet("A", 0.0, n=100); a.shape_key_add(name="Basis"); k = a.shape_key_add(name="K")
        for v in k.data: v.co.z += 0.3
        k.value = 0; k.keyframe_insert("value", frame=1); k.value = 1; k.keyframe_insert("value", frame=250)
        bpy.context.scene.frame_end = 250
        g.add("A")
    select(a); yield
    push("objects"); yield
    path = os.path.join(bpy.app.tempdir, "probe.blend")
    with bpy.context.temp_override(window=window): bpy.ops.wm.save_as_mainfile(filepath=path, copy=True)
    with over():
        if tool == "resolveall": r = bpy.ops.object.resolve_all_intersections("INVOKE_DEFAULT")
        elif tool == "scan": r = bpy.ops.object.scan_mesh_defects("INVOKE_DEFAULT")
        else: r = bpy.ops.solver.recapture_all_deformations("INVOKE_DEFAULT")
    log("started", r, modals())
    move(); yield
    log("running", modals())
    if how == "undo":
        for i in range(3):
            key("Z", **command); yield
            log("undone", i, [o.name for o in bpy.data.objects], modals())
    elif how == "new":
        with bpy.context.temp_override(window=window): bpy.ops.wm.read_homefile(app_template="")
        log("loaded")
    elif how == "open":
        with bpy.context.temp_override(window=window): bpy.ops.wm.open_mainfile(filepath=path)
        log("loaded")
    elif how == "delete":
        bpy.data.objects.remove(bpy.data.objects["A"]); push("del"); log("deleted")
    window = bpy.context.window_manager.windows[0]
    for i in range(150):
        yield
        if not [m for m in modals() if "pump" not in m]:
            break
    enc = mod("core.stepped")
    log("end", i, modals(), repr(enc.running_label()), mod("mesh_ops.shell_intersection_ops").get_busy(), mod("ui.dynamics.static_deform_ops")._capture_job.get("active"))

run = None
def tick():
    global run
    try:
        next(run)
        return 0.2
    except StopIteration:
        log("DONE")
    except Exception:
        log("ERROR", traceback.format_exc())
    bpy.ops.wm.quit_blender()

bpy.context.preferences.view.show_splash = False
run = steps()
bpy.app.timers.register(tick, first_interval=1.0, persistent=True)
'''

try:
    dh = DriverHelpers(pkg, result)
    with tempfile.TemporaryDirectory() as folder:
        script = os.path.join(folder, "child.py")
        with open(script, "w") as f:
            f.write(CHILD)
        for case in <<CASES>>:
            done = subprocess.run(
                [bpy.app.binary_path, "--factory-startup", *EVENT_WINDOW,
                 "--window-geometry", "0", "0", "900", "700", "--python", script,
                 "--", pkg, case], capture_output=True, text=True, timeout=150)
            said = [line for line in done.stdout.splitlines() if line.startswith("PROBE")]
            ends = [line for line in said if line.startswith("PROBE end")]
            tool = case.split(":")[0]
            if tool in ("resolveall", "capture", "scan"):
                left = bool(ends) and ends[-1].endswith(" '' None False")
                left = left and "OBJECT_OT" not in ends[-1] and "SOLVER_OT" not in ends[-1]
            else:
                left = bool(ends) and ends[-1].endswith("tailor False False hl False drawing False")
                left = left and "OBJECT_OT" not in ends[-1]
            ok = (done.returncode == 0 and left and "PROBE DONE" in said
                  and "Traceback" not in done.stdout + done.stderr)
            dh.record(case.replace(":", "_"), ok,
                      {"exit": done.returncode, "said": said[-8:],
                       "output": "" if ok else (done.stdout + done.stderr)[-1500:]})
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return (dl.DRIVER_LIB + _DRIVER_BODY).replace("<<CASES>>", repr(CASES))


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 900.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
