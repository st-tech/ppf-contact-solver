# File: scenarios/bl_capture_ends_in_steps.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The interface keeps turning while a capture ends, and the earlier captures
# are whole until the new ones are.
#
# After the last frame a capture is written, the frame shown before is set
# again and the vertices of the pins are read once more. With 240 frames of
# 160,000 vertices that was one call of 270 ms. Each is now in steps, over files
# beside the caches, which take their place in the last of them.
#
# Subtests (each write of a staged frame and each part of a pin read is slowed):
#   A. ends_in_steps: Re-capture All of two colliders and a pin has the event
#      loop turning while each kind is staged and while the pins are read, with
#      the earlier captures whole at every tick, no modifier hidden and, at the
#      end, the bytes a single call writes and no other file.
#   B. abort_keeps_the_old, C. failure_keeps_the_old, D. undo_keeps_the_old: a
#      pin capture stopped while it is staged.
#   E. pin_edit_keeps_the_old: a pin edited in the last read has it read again,
#      and the capture is refused.
#   F. saved_elsewhere: a file saved under another name meanwhile gets the new
#      capture beside it.
#   G. blocked_file_keeps_the_old: a new file that cannot be put in place.
#   H. subdivision_hidden_once: a Subdivision is hidden before the frames of a
#      slice are evaluated, not again at each.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

# Buttons only; no server is asked for anything.
BACKENDS = ("real",)

# The subject is Blender's event loop, which `--background` has none of.
NEEDS_EVENT_LOOP = True


_DRIVER_BODY = r"""
import glob
import os
import time

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})


def imp(name):
    return __import__(pkg + name, fromlist=["_"])


dh = DriverHelpers(pkg, result)
pin_ops = imp(".ui.dynamics.pin_capture_ops")
static_ops = imp(".ui.dynamics.static_deform_ops")
capture_end = imp(".ui.dynamics.capture_end")
outcomes = imp(".ui.dynamics.job_outcomes")
overlay_pins = imp(".ui.dynamics.overlay_geometry.pins")
pc2 = imp(".core.pc2")
DELAY_S = 0.05
FRAMES = 4

# What the slowed parts do: raise once when told to.
fail = [False]


def slowed_steps(real):
    def steps(self):
        for step in real(self):
            time.sleep(DELAY_S)
            if fail[0]:
                raise ValueError("rig: refused while staged")
            yield step
    return steps


def slowed(real):
    def call(*args, **kwargs):
        time.sleep(DELAY_S)
        return real(*args, **kwargs)
    return call


def press(op, **kwargs):
    window = bpy.context.window_manager.windows[0]
    area = next(a for a in window.screen.areas if a.type == "VIEW_3D")
    region = next(x for x in area.regions if x.type == "WINDOW")
    with bpy.context.temp_override(window=window, area=area, region=region):
        try:
            return sorted(op("INVOKE_DEFAULT", **kwargs))
        except RuntimeError as exc:
            return ["RuntimeError: " + str(exc).strip()]


def body(name, x):
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4, location=(x, 0.0, 0.0))
    obj = bpy.context.active_object
    obj.name = name
    obj.modifiers.new("Wave", "WAVE").height = 0.2
    obj.modifiers.new("Smooth", "SUBSURF")
    return obj


NAMES = ("WallA", "WallB", "Held")


def objects():
    return [bpy.data.objects[n] for n in NAMES]


def keys():
    a, b, held = objects()
    return [pc2.static_deform_pc2_key(a), pc2.static_deform_pc2_key(b), pc2.pin_anim_pc2_key(held, "Pin")]


def on_disk():
    found = []
    for key in keys():
        with open(pc2.get_pc2_path(key), "rb") as f:
            found.append(f.read())
    return found


def in_memory():
    a, b, held = objects()
    return [pc2.get_static_deform_cache(a).tobytes(), pc2.get_static_deform_cache(b).tobytes(),
            pc2.get_pin_anim_cache(held, "Pin").tobytes()]


def stray():
    folder = os.path.dirname(pc2.get_pc2_path(keys()[0]))
    return sorted(os.path.basename(p) for p in glob.glob(folder + "/*.pc2?*"))


def shown():
    return all(m.show_viewport for o in objects() for m in o.modifiers)


def job():
    for kind, module in (("static", static_ops), ("pin", pin_ops)):
        if module._capture_job["active"]:
            return kind, module._capture_job
    return "", None


def stage():
    kind, held = job()
    if held is None:
        return ""
    if held.get("read") is not None:
        return kind + " read"
    if held["finish"] is None:
        return kind + " frames"
    return kind + (" check" if held["restored"] else " staged")


def play(at=None, act=None):
    # One tick per call until no capture runs. `act()` is called at the second
    # tick of the stage `at`.
    begun, seen, old = time.monotonic(), {}, on_disk()
    whole = True
    while job()[0]:
        now = stage()
        seen[now] = seen.get(now, 0) + 1
        if job()[0] == "static":
            whole = whole and on_disk() == old
        else:
            whole = whole and on_disk()[2] == old[2]
        whole = whole and shown()
        if act is not None and now == at and seen[now] == 2:
            act()
            act = None
        if time.monotonic() - begun > 25.0:
            result["errors"].append("a capture did not end: " + now)
            break
        yield
    yield
    return seen, whole


def script():
    dh.reset_scene_to_pinned_plane(name="Sheet")
    dh.save_blend(PROBE_DIR, "capture_ends_in_steps.blend")
    dh.configure_state(project_name="capture_ends_in_steps", frame_count=FRAMES)
    walls = [body("WallA", 3.0), body("WallB", 6.0)]
    side = dh.api.solver.create_group("Walls", "STATIC")
    for obj in walls:
        side.add(obj.name)
    held = body("Held", 9.0)
    held.vertex_groups.new(name="Pin").add([0, 3, 4], 1.0, "REPLACE")
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add("Sheet")
    cloth.add("Held")
    cloth.create_pin("Held", "Pin")
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 1, FRAMES
    scene.frame_set(3)
    bpy.ops.ed.undo_push(message="before")

    def one_call():
        for module, begin, advance, finalize, cleanup in (
                (static_ops, lambda: static_ops.start_capture_for_objects(bpy.context, objects()[:2]),
                 static_ops.advance_capture, static_ops.finalize_capture, static_ops.cleanup_capture),
                (pin_ops, lambda: pin_ops.start_capture_for_pins(
                    bpy.context, pin_ops.collect_capturable_pins(bpy.context)),
                 pin_ops.advance_pin_capture, pin_ops.finalize_pin_capture, pin_ops.cleanup_pin_capture)):
            begin()
            while advance(bpy.context)[0]:
                pass
            finalize(bpy.context)
            cleanup(bpy.context)

    def heights(value):
        for obj in objects():
            obj.modifiers["Wave"].height = value

    # What the second capture has to write, then an earlier one of another
    # motion for it to replace.
    heights(0.4)
    one_call()
    wanted = on_disk()
    heights(0.2)
    one_call()
    old = on_disk()

    # H. Each evaluation with a Subdivision to hide is one hidden for a read.
    cuts = []
    real_read = capture_end.eval_deform_local_positions

    def counted(obj, *args, cut=None, **kwargs):
        points = real_read(obj, *args, cut=cut, **kwargs)
        cuts.append((obj.name, len(cut)))
        return points

    capture_end.eval_deform_local_positions = counted
    one_call()
    capture_end.eval_deform_local_positions = real_read
    dh.record(
        "H_subdivision_hidden_once",
        len(cuts) >= 3 * FRAMES and sorted(c for c in cuts if c[1]) == sorted((n, 1) for n in NAMES)
        and shown() and on_disk() == old,
        {"reads": cuts},
    )

    pc2.StagedCapture.steps = slowed_steps(pc2.StagedCapture.steps)
    overlay_pins._vertex_group_members = slowed(overlay_pins._vertex_group_members)
    pin_ops._READ_STEP = 5
    yield

    # A.
    heights(0.4)
    started = press(bpy.ops.solver.recapture_all_deformations)
    seen, whole = yield from play()
    dh.record(
        "A_ends_in_steps",
        started == ["RUNNING_MODAL"] and old != wanted and on_disk() == wanted
        and in_memory() == [d[32:32 + len(m)] for d, m in zip(wanted, in_memory())]
        and whole and not stray() and shown() and scene.frame_current == 3
        and min(seen.get(k, 0) for k in ("static staged", "pin read", "pin staged", "pin check")) >= 3,
        {"started": started, "seen": seen, "whole": whole, "stray": stray(),
         "same": [a == b for a, b in zip(on_disk(), wanted)], "frame": scene.frame_current},
    )
    old = on_disk()

    def pin_capture(at=None, act=None):
        ends = press(bpy.ops.object.capture_pin_deformation, group_index=1, pin_index=0)
        seen, whole = yield from play(at, act)
        return {"started": ends, "seen": seen, "whole": whole, "stray": stray(),
                "same": on_disk() == old and in_memory()[2] == old[2][32:32 + len(in_memory()[2])],
                "shown": shown(), "frame": bpy.context.scene.frame_current,
                "said": str(outcomes.last_outcomes.get(outcomes.PIN_CAPTURE))}

    def kept(got):
        return (got["started"] == ["RUNNING_MODAL"] and got["whole"] and got["same"]
                and not got["stray"] and got["shown"] and got["frame"] == 3)

    # B, C, D: another motion each time, stopped while it is staged.
    bpy.data.objects["Held"].modifiers["Wave"].height = 0.6
    bpy.ops.ed.undo_push(message="another motion")
    got = yield from pin_capture("pin staged", lambda: press(bpy.ops.solver.pin_capture_abort))
    dh.record("B_abort_keeps_the_old", kept(got) and "pin check" not in got["seen"], got)

    got = yield from pin_capture("pin staged", lambda: fail.__setitem__(0, True))
    fail[0] = False
    dh.record("C_failure_keeps_the_old", kept(got) and "rig: refused while staged" in got["said"], got)

    bpy.ops.ed.undo_push(message="and another")

    def undo():
        with bpy.context.temp_override(window=bpy.context.window_manager.windows[0]):
            bpy.ops.ed.undo()

    got = yield from pin_capture("pin staged", undo)
    dh.record("D_undo_keeps_the_old", kept(got) and "pin check" not in got["seen"], got)

    # E. The pin is given a vertex in the last read.
    def edit():
        bpy.data.objects["Held"].vertex_groups["Pin"].add([7], 1.0, "REPLACE")

    got = yield from pin_capture("pin check", edit)
    dh.record("E_pin_edit_keeps_the_old", kept(got) and "'Pin'" in got["said"] and "ERROR" in got["said"], got)
    bpy.data.objects["Held"].vertex_groups["Pin"].remove([7])

    # G. The new file cannot take the place of the old one.
    real_rename = pc2.rename_without_replacing

    def refuse(source, target):
        raise PermissionError("rig: held by another program")

    pc2.rename_without_replacing = refuse
    got = yield from pin_capture()
    pc2.rename_without_replacing = real_rename
    dh.record("G_blocked_file_keeps_the_old", kept(got) and "rig: held by another" in got["said"], got)

    # F. Save As while it is staged.
    before = os.path.dirname(pc2.get_pc2_path(keys()[0]))
    other = os.path.join(PROBE_DIR, "elsewhere", "copy.blend")
    os.makedirs(os.path.dirname(other), exist_ok=True)
    got = yield from pin_capture(
        "pin staged", lambda: bpy.ops.wm.save_as_mainfile(filepath=other))
    after = os.path.dirname(pc2.get_pc2_path(keys()[0]))
    left = sorted(os.path.basename(p) for p in glob.glob(before + "/*.pc2?*"))
    now = on_disk()
    dh.record(
        "F_saved_elsewhere",
        before != after and not left and not got["stray"] and now[:2] == old[:2]
        and now[2] != old[2] and len(now[2]) == len(old[2])
        and in_memory()[2] == now[2][32:32 + len(in_memory()[2])] and got["shown"],
        {**got, "left": left, "moved": before != after},
    )


_steps = script()


def DEFERRED():
    try:
        next(_steps)
        return 0.01
    except StopIteration:
        return None
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 120.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
