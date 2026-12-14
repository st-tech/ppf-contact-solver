# File: scenarios/bl_bake_yields.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The bake buttons work in slices: the event loop turns during every stage of
# Bake Single Frame and Bake Animation (building the queue, keying, removing
# the caches), Cancel and a failure leave each object either baked or
# untouched, and the result is the one a script gets. A run in slices stops a
# playing timeline, so every key of Make Keyframe lands on one frame.
#
# Each stage is made to take longer than a slice, and the number of timer beats
# at its start is noted. A blocking call shows the same number at every stage.
#
# Subtests:
#   A. a_scripted_single_frame_blocks: the control, by EXEC.
#   B. single_frame_yields_and_matches: every object's capture and write sees
#      beats in between, and the result is the scripted one.
#   C. single_frame_cancel: Esc before the first write leaves everything and the
#      frame; Esc after it leaves whole objects baked and the rest untouched.
#   D. single_frame_failure: a raising write ends the run the same way, and the
#      next run starts.
#   E. animation_yields_and_matches: the queue build, the keyframing and the
#      cache removal each see beats, and the result is a script's.
#   F. animation_abort_and_failure: Abort while the queue is built writes
#      nothing; a failing queue build ends the job; Abort is refused and keys
#      are held back while the caches are removed; a failing removal keeps
#      that object in its group.
#   G. the_dialog_reads_no_cache: opening Bake Animation's dialog builds no
#      queue entry.
#   H. keyframes_under_playback_land_on_one_frame.
#
# Headless Blender has no event loop; bl_bake_animation and
# bl_bake_single_frame_refuses_hair_only cover the bakes there.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

# The runs are modal (the Windows CI leg runs Blender --background).
NEEDS_EVENT_LOOP = True

BACKENDS = ("real",)


_DRIVER_BODY = r"""
import json
import os
import time
import traceback

import numpy

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

STAGE_SECONDS = 0.1
OBJECTS = 3
FRAMES = 3

dh = DriverHelpers(pkg, result)
mod = lambda name: __import__(pkg + "." + name, fromlist=["_"])
bake = mod("ui.dynamics.bake_ops")
pc2 = mod("core.pc2")
stepped = mod("core.stepped")
stepped_op = mod("core.stepped_op")
utils = mod("core.utils")
pins = mod("ui.dynamics.pin_ops")
groups = mod("models.groups")
job_outcomes = mod("ui.dynamics.job_outcomes")

beats = [0]


def beat():
    beats[0] += 1
    return 0.005


def override():
    window = bpy.context.window_manager.windows[0]
    area = next(a for a in window.screen.areas if a.type == "VIEW_3D")
    region = next(r for r in area.regions if r.type == "WINDOW")
    return bpy.context.temp_override(window=window, area=area, region=region)


def running():
    return bool(stepped.running_label()) or bake.is_bake_running()


def modals():
    return [op for w in bpy.context.window_manager.windows
            for op in w.modal_operators
            if type(op).__name__.startswith("OBJECT_OT_rig_bake")]


def until_done(limit=60.0):
    deadline = time.monotonic() + limit
    while running():
        if time.monotonic() > deadline:
            raise RuntimeError("a run did not end")
        yield 0.01


# ---- stages ---------------------------------------------------------------

seen = []          # (stage name, beats at its start)
failing = {}       # stage name -> the occurrence that raises, counted from 1
patched = []
hooks = {}         # stage name -> called at its start, with the occurrence


def note(name):
    seen.append((name, beats[0]))
    count = sum(1 for n, _b in seen if n == name)
    time.sleep(STAGE_SECONDS)
    if name in hooks:
        hooks[name](count)
    if failing.get(name) == count:
        raise RuntimeError(f"injected failure in {name}")


def patch(name):
    real = getattr(bake, name)

    def wrapper(*args, **kwargs):
        note(name)
        return real(*args, **kwargs)

    def stepping(*args):
        # A step generator: every one of its steps is a stage.
        for value in real(*args):
            yield value
            note(name)
    if name.endswith("_steps"):
        wrapper = stepping
    setattr(bake, name, wrapper)
    patched.append((name, real))


def inject(*names):
    seen.clear()
    failing.clear()
    hooks.clear()
    for name in names:
        patch(name)


def restore():
    while patched:
        name, real = patched.pop()
        setattr(bake, name, real)


def until_stage(name, count, limit=60.0):
    deadline = time.monotonic() + limit
    while running() and sum(1 for n, _b in seen if n == name) < count:
        if time.monotonic() > deadline:
            raise RuntimeError(f"{name} did not run {count} times")
        yield 0.001


def interleaved():
    counts = [b for _n, b in seen]
    return len(counts) >= 2 and all(a < b for a, b in zip(counts, counts[1:]))


# ---- the scene -------------------------------------------------------------

objects = []


def build(start=1):
    bpy.ops.wm.read_homefile(use_factory_startup=True)
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    directory = os.path.dirname(PROBE_DIR)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(directory, "bake_yields.blend"))
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    objects.clear()
    for i in range(OBJECTS):
        mesh = bpy.data.meshes.new(f"M{i}")
        mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [],
                         [(0, 1, 2, 3)])
        mesh.update()
        obj = bpy.data.objects.new(f"M{i}", mesh)
        obj.location = (2 * i, 0, 0)
        bpy.context.scene.collection.objects.link(obj)
        cloth.add(obj.name)
        rest = numpy.array([v.co for v in mesh.vertices], dtype=numpy.float32)
        path = pc2.get_pc2_path(pc2.object_pc2_key(obj))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        pc2.write_pc2(path, [rest + numpy.float32(0.1 * (f + 1) + i)
                             for f in range(FRAMES)])
        pc2.setup_mesh_cache_modifier(obj, path, frame_start=1)
        objects.append(obj.name)
    bpy.context.scene.frame_end = FRAMES
    bpy.context.scene.frame_set(2)


def group():
    return groups.get_addon_data(bpy.context.scene).object_group_0


def state():
    out = {"frame": bpy.context.scene.frame_current,
           "members": sorted(a.name for a in group().assigned_objects)}
    for name in objects:
        obj = bpy.data.objects[name]
        keys = obj.data.shape_keys
        out[name] = {
            "co": [[round(c, 5) for c in v.co] for v in obj.data.vertices],
            "modifiers": [m.name for m in obj.modifiers],
            "cache": os.path.exists(pc2.get_pc2_path(pc2.object_pc2_key_readonly(obj))),
            "keys": [] if keys is None else [
                (k.name, [[round(c, 5) for c in p.co] for p in k.data])
                for k in keys.key_blocks],
        }
    return out


# ---- the buttons ------------------------------------------------------------
# The buttons open a dialog whose OK a script cannot press: these operators,
# made from the same base and code, start the same run as the OK does.

def invoke_as_ok(self, context, event):
    self._from_ui = True
    return self.execute(context)


rig_classes = []


def rig_operator(model, bases, short):
    namespace = {
        "bl_idname": f"object.rig_bake_{short}", "bl_label": model.bl_label,
        "bl_options": {"REGISTER", "UNDO"}, "invoke": invoke_as_ok,
    }
    for name in ("steps", "_kind"):
        if name in model.__dict__:
            namespace[name] = model.__dict__[name]
    cls = type(f"OBJECT_OT_rig_bake_{short}", bases, namespace)
    bpy.utils.register_class(cls)
    rig_classes.append(cls)


clicked = []


class OBJECT_OT_rig_click(bpy.types.Operator):
    bl_idname = "object.rig_click"
    bl_label = "Rig click"
    bl_options = {"INTERNAL"}

    def invoke(self, context, event):
        self._timer = context.window_manager.event_timer_add(
            0.01, window=context.window)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type != "TIMER" or not clicked:
            return {"PASS_THROUGH"}
        call, returned = clicked.pop()
        try:
            with override():
                returned.append(call())
        except Exception as error:  # noqa: BLE001 - the subtests judge it
            returned.append(str(error))
        context.window_manager.event_timer_remove(self._timer)
        return {"FINISHED"}


def click(call):
    returned = []
    clicked.append((call, returned))
    with override():
        bpy.ops.object.rig_click("INVOKE_DEFAULT")
    while not returned:
        yield 0.001
    return returned[0]


def press_frame():
    return bpy.ops.object.rig_bake_frame("INVOKE_DEFAULT")


def press_animation():
    return bpy.ops.object.rig_bake_anim("INVOKE_DEFAULT")


def send(kind):
    event = type("Event", (), {"type": kind, "value": "PRESS"})()
    with override():
        return [op.modal(bpy.context, event) for op in modals()]


def script():
    rig_operator(bake.SOLVER_OT_BakeAllSingleFrame,
                 (stepped_op.SteppedOperator, bpy.types.Operator), "frame")
    rig_operator(bake.SOLVER_OT_BakeAllAnimation,
                 (bake._ModalBakeBase, bpy.types.Operator), "anim")
    frame_stages = ("_single_frame_pose", "_write_pose")

    # A: the scripted call.
    yield 0.05
    build()
    inject(*frame_stages)
    with override():
        bpy.ops.solver.bake_all_single_frame("EXEC_DEFAULT")
    restore()
    counts = [b for _n, b in seen]
    scripted = state()
    dh.record("A_a_scripted_single_frame_blocks",
              len(counts) == 2 * OBJECTS and len(set(counts)) == 1,
              {"counts": counts})

    # B: the button.
    yield 0.05
    build()
    before = state()
    inject(*frame_stages)
    returned = yield from click(press_frame)
    yield from until_done()
    restore()
    yielded = interleaved()
    yield 0.05
    after = state()
    dh.record("B_single_frame_yields_and_matches",
              returned == {"RUNNING_MODAL"} and yielded and after == scripted
              and after != before and len(seen) == 2 * OBJECTS,
              {"returned": str(returned), "yielded": yielded,
               "same": after == scripted, "stages": [n for n, _b in seen]})

    # C: Esc before the first write, and after it.
    detail = {}
    for label, stage, occurrence in (("capture", "_single_frame_pose", 2),
                                     ("write", "_write_pose", 1)):
        yield 0.05
        build()
        before = state()
        inject(*frame_stages)
        returned = yield from click(press_frame)
        yield from until_stage(stage, occurrence)
        send("ESC")
        yield from until_done()
        restore()
        yield 0.05
        now = state()
        baked = [n for n in objects if n not in now["members"]]
        whole = all(now[n] == scripted[n] for n in baked) and all(
            now[n] == before[n] for n in objects if n not in baked)
        detail[label] = {"baked": baked, "frame": now["frame"],
                         "whole": whole, "returned": str(returned)}
    dh.record(
        "C_single_frame_cancel",
        detail["capture"]["baked"] == [] and detail["capture"]["whole"]
        and detail["capture"]["frame"] == 2
        and len(detail["write"]["baked"]) == 1 and detail["write"]["whole"],
        detail)

    # D: a write raises.
    yield 0.05
    build()
    before = state()
    inject(*frame_stages)
    failing["_write_pose"] = 2
    returned = yield from click(press_frame)
    yield from until_done()
    restore()
    yield 0.05
    now = state()
    baked = [n for n in objects if n not in now["members"]]
    released = not stepped.running_label()
    # The object whose write raised has lost its cache and stays listed.
    untouched = [n for n in objects
                 if now[n] == before[n]]
    with override():
        again = bpy.ops.solver.bake_all_single_frame("EXEC_DEFAULT")
    dh.record("D_single_frame_failure",
              released and len(baked) == 1 and len(untouched) == 1
              and again == {"FINISHED"},
              {"baked": baked, "untouched": untouched, "released": released,
               "again": str(again)})

    # E: Bake Animation.
    anim_stages = ("_make_entry", "_process_one_frame", "cleanup_mesh_cache",
                   "_leave_groups_steps")
    yield 0.05
    build()
    with override():
        bpy.ops.solver.bake_all_animation("EXEC_DEFAULT")
    yield from until_done()
    scripted = state()
    yield 0.05
    build()
    inject(*anim_stages)
    returned = yield from click(press_animation)
    yield from until_done()
    restore()
    names = [n for n, _b in seen]
    yielded = interleaved()
    yield 0.05
    after = state()
    outcome = job_outcomes.last_outcomes.get(job_outcomes.BAKE, {})
    dh.record(
        "E_animation_yields_and_matches",
        returned == {"RUNNING_MODAL"} and yielded and after == scripted
        and names.count("_make_entry") == OBJECTS
        and names.count("_process_one_frame") == OBJECTS * FRAMES
        and names.count("cleanup_mesh_cache") == OBJECTS
        # One stage per row taken out of the group.
        and names.count("_leave_groups_steps") == OBJECTS
        and outcome.get("level") == "INFO",
        {"returned": str(returned), "yielded": yielded,
         "same": after == scripted, "stages": list(seen), "outcome": outcome})

    # F: Abort and failures.
    detail = {}
    yield 0.05
    build()
    before = state()
    inject(*anim_stages)

    def abort(n):
        if n == 1:
            with override():
                bpy.ops.solver.bake_abort()
    hooks["_make_entry"] = abort
    yield from click(press_animation)
    yield from until_done()
    restore()
    yield 0.05
    detail["abort_in_queue"] = (
        state() == before and [n for n, _b in seen] == ["_make_entry"])

    yield 0.05
    build()
    before = state()
    inject(*anim_stages)
    failing["_make_entry"] = 2
    yield from click(press_animation)
    yield from until_done()
    restore()
    yield 0.05
    outcome = job_outcomes.last_outcomes.get(job_outcomes.BAKE, {})
    detail["failure_in_queue"] = (
        state() == before and outcome.get("level") == "ERROR")

    yield 0.05
    build()
    inject(*anim_stages)
    held = {}

    def while_removing(n):
        if n == 1:
            held["abort"] = bpy.ops.solver.bake_abort.poll()
            held["key"] = send("G")
            held["esc"] = send("ESC")
            held["view"] = send("MIDDLEMOUSE")
    hooks["cleanup_mesh_cache"] = while_removing
    yield from click(press_animation)
    yield from until_done()
    restore()
    yield 0.05
    detail["held_in_removal"] = (
        held == {"abort": False, "key": [{"RUNNING_MODAL"}],
                 "esc": [{"RUNNING_MODAL"}], "view": [{"PASS_THROUGH"}]}
        and state() == scripted)

    yield 0.05
    build()
    inject(*anim_stages)
    failing["cleanup_mesh_cache"] = 2
    yield from click(press_animation)
    yield from until_done()
    restore()
    yield 0.05
    now = state()
    outcome = job_outcomes.last_outcomes.get(job_outcomes.BAKE, {})
    detail["failure_in_removal"] = (
        len(now["members"]) == 1 and outcome.get("level") == "ERROR"
        and now[now["members"][0]]["cache"])
    dh.record("F_animation_abort_and_failure", all(detail.values()),
              {**detail, "held": str(held)})

    # G: the dialog's list of modifiers needs no queue entry.
    yield 0.05
    build()
    inject("_make_entry")

    class Manager:
        def invoke_props_dialog(self, operator, **_):
            return {"RUNNING_MODAL"}

    context = type("Context", (), {"scene": bpy.context.scene,
                                   "window_manager": Manager()})()
    dialog = type("Dialog", (), {
        "_group_scope": lambda self: None,
        "report": lambda self, *a: None})()
    bake.SOLVER_OT_BakeAllAnimation.invoke(dialog, context, None)
    restore()
    dh.record("G_the_dialog_reads_no_cache",
              not seen and dialog._removable == [] and dialog._from_ui,
              {"entries": len(seen)})

    # H: playback.
    yield 0.05
    build()
    pins._KEYS = 1
    obj = bpy.data.objects[objects[0]]
    obj.vertex_groups.new(name="P").add([0, 1, 2, 3], 1.0, "REPLACE")
    group().pin_vertex_group_items = f"[{obj.name}][P]"
    bpy.context.view_layer.objects.active = obj
    with override():
        bpy.ops.object.add_pin_vertex_group(group_index=0)
    group().pin_vertex_groups_index = 0
    bpy.context.scene.frame_end = 250
    with override():
        bpy.ops.screen.animation_play()
    yield 0.2
    operator = pins.OBJECT_OT_MakePinKeyframe
    real_steps = operator.steps

    def slow_steps(self, context, job):
        # Every step takes long enough for playback to move on a frame.
        steps = real_steps(self, context, job)
        try:
            while True:
                try:
                    value = next(steps)
                except StopIteration as stop:
                    return stop.value
                time.sleep(STAGE_SECONDS)
                yield value
        finally:
            steps.close()

    operator.steps = slow_steps
    ran = []

    def press_key():
        value = bpy.ops.object.make_pin_keyframe("INVOKE_DEFAULT", group_index=0)
        ran.append(bpy.context.screen.is_animation_playing)
        return value

    returned = yield from click(press_key)
    yield from until_done()
    yield 0.2
    resumed = bpy.context.window_manager.windows[0].screen.is_animation_playing
    with override():
        bpy.ops.screen.animation_cancel(restore_frame=False)
    operator.steps = real_steps
    frames = sorted({round(k.co[0]) for fc in utils.get_id_fcurves(obj.data)
                     for k in fc.keyframe_points})
    dh.record("H_keyframes_under_playback_land_on_one_frame",
              returned == {"RUNNING_MODAL"} and ran == [False] and resumed
              and len(frames) == 1,
              {"returned": str(returned), "playing_in_run": ran,
               "resumed": resumed, "frames": frames})


stepped.SLOW_BUDGET = stepped.MAX_BUDGET
bpy.app.timers.register(beat, persistent=True)
bpy.utils.register_class(OBJECT_OT_rig_click)
rig_classes.append(OBJECT_OT_rig_click)
steps = script()


def DEFERRED():
    try:
        return next(steps)
    except StopIteration:
        pass
    except Exception as exc:
        result["errors"].append(f"{type(exc).__name__}: {exc}")
        result["errors"].append(traceback.format_exc())
    restore()
    for cls in rig_classes:
        bpy.utils.unregister_class(cls)
    bpy.app.timers.unregister(beat)
    return None
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 300.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
