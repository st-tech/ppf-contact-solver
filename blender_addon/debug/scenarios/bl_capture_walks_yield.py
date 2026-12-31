# File: scenarios/bl_capture_walks_yield.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The interface keeps turning while a Transfer asks whether a captured
# deformation is still what its collider does, and while captures are taken.
#
# The Transfer evaluates the collider again at every recorded frame, once for
# the geometry and once for the parameters. Each was one call: 1.2 s for
# 200,000 vertices x 100 frames. It is now a slice at a time, and the scene it
# walks and the modifiers it hides are there only while a slice runs.
#
# Subtests (the server is a stub: nothing is solved):
#   A. check_ticks_between_slices: with every frame slowed, the event loop ticks
#      part way through both stages, no tick finds the walked scene or another
#      frame, and the upload is byte for byte the one of a single call.
#   B. cancel_sends_nothing: Cancel part way leaves the scene as it was.
#   C. changed_capture_sends_nothing: a collider changed since is refused by its
#      name and frame, with nothing sent.
#   D. capture_ticks_between_rows: Re-capture All records two colliders and a
#      pin with the event loop turning, and writes what it had written.
#   E. capture_abort_keeps_the_old, F. capture_failure_keeps_the_old: stopped by
#      Abort or by an error part way, every earlier capture stays.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

# Buttons and encodes; the server is stubbed in the driver.
BACKENDS = ("real",)

# The subject is Blender's event loop, which `--background` has none of.
NEEDS_EVENT_LOOP = True


_DRIVER_BODY = r"""
import time
import traceback
from dataclasses import replace

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})


def imp(name):
    return __import__(pkg + name, fromlist=["_"])


dh = DriverHelpers(pkg, result)
facade = imp(".core.facade")
stm = imp(".core.state")
protocol = imp(".core.protocol")
groups_m = imp(".models.groups")
ui_solver = imp(".ui.solver")
progress = imp(".core.encode_progress")
utils = imp(".core.utils")
mesh_mod = imp(".core.encoder.mesh")
params_mod = imp(".core.encoder.params")
refusal_mod = imp(".core.encoder.capture_refusal")
pin_ops = imp(".ui.dynamics.pin_capture_ops")
outcomes = imp(".ui.dynamics.job_outcomes")
pc2 = imp(".core.pc2")
static_ops = imp(".ui.dynamics.static_deform_ops")
import numpy as np
engine, runner, com = facade.engine, facade.runner, facade.communicator
PROJECT = "capture_walks_yield"
ROOT = "/tmp/_rig_capture_walks_yield"
# Longer than a slice, so each slowed part ends its own, and short for CI.
DELAY_S = 0.06
CURRENT_FRAME = 3


class Stub:
    backend_type = "linux_native"
    server_port = 9090
    status = protocol.STATUS_READY

    @property
    def current_directory(self):
        return "/tmp"

    def query(self, request, project, chunk):
        return ({
            "protocol_version": protocol.PROTOCOL_VERSION,
            "upload_id": "", "status": self.status, "error": "",
            "frame": 0, "initialized": True, "loaded": True,
            "other_solvers": 0, "root": ROOT,
            "data_hash": "", "param_hash": "", "saved_states": [3],
        }, True)

    def receive_data(self, path, project, chunk_size=None, **_):
        raise RuntimeError("rig: nothing to receive")

    def is_alive(self):
        return True

    def disconnect(self):
        pass


stub = Stub()
sent = []
ran = []
resumed = []
# How many of the slowed parts have run, and the ticks seen part way: per
# stage label, the counts of parts done at a tick of that stage.
parts = [0]
seen = {}
# What the ticks of an encode found: the scenes of the file, the frame shown.
found = []
# [kind, how many of its parts run before one raises].
fail_in = ["", 0]


def slowed(real):
    # Each frame read takes longer than an event-loop turn.
    def step(*args, **kwargs):
        if fail_in[0] == "frame":
            if not fail_in[1]:
                raise ValueError("rig: refused at a frame")
            fail_in[1] -= 1
        time.sleep(DELAY_S)
        parts[0] += 1
        return real(*args, **kwargs)
    return step


def state():
    return groups_m.get_addon_data(bpy.context.scene).state


def online(solver=stm.Solver.READY):
    stub.status = (protocol.STATUS_RESUMABLE if solver == stm.Solver.RESUMABLE
                   else protocol.STATUS_READY)
    state().project_name = PROJECT
    runner.project_name = PROJECT
    with engine._lock:
        engine._state = replace(
            stm.AppState(), phase=stm.Phase.ONLINE,
            server=stm.Server.RUNNING, solver=solver,
            activity=stm.Activity.IDLE, remote_root=ROOT)
    runner._response_cache.clear()
    runner._response_cache.record({"saved_states": [3]})


def press(op, **kwargs):
    window = bpy.context.window_manager.windows[0]
    area = next(a for a in window.screen.areas if a.type == "VIEW_3D")
    region = next(x for x in area.regions if x.type == "WINDOW")
    with bpy.context.temp_override(window=window, area=area, region=region):
        try:
            return sorted(op("INVOKE_DEFAULT", **kwargs))
        except RuntimeError as exc:
            return ["RuntimeError: " + str(exc).strip()]


# What the encode put on the connection: every reason it was given. The
# connection's own error is not read back, because the status poll the add-on
# sends on its own every ten seconds clears it on any answer, and under load a
# stage outlasts that.
reasons = []
real_set_error = com.set_error


def recording_set_error(message):
    reasons.append(message)
    return real_set_error(message)


def reset_watch():
    parts[0] = 0
    seen.clear()
    found.clear()
    sent.clear()
    ran.clear()
    resumed.clear()
    com.set_error("")
    del reasons[:]


def watch(limit=40.0, at=None):
    # One tick per call until the encode is over. `at(label, done)` acts once,
    # at the first tick of a stage with parts done.
    start = time.monotonic()
    before = {}
    acted = False
    while progress.is_active():
        label = progress.snapshot()[2]
        before.setdefault(label, parts[0])
        done = parts[0] - before[label]
        seen.setdefault(label, []).append(done)
        found.append((len(bpy.data.scenes), bpy.context.scene.frame_current))
        if at is not None and not acted and done > 0:
            acted = at(label)
        if time.monotonic() - start > limit:
            result["errors"].append("an encode did not end: " + label)
            break
        yield
    yield


def part_way(label):
    # Ticks of the stage `label` with some of its slowed parts done and, by
    # the counts of its later ticks, more still to come. A stage run in one
    # call is over at its first tick after the start.
    counts = seen.get(label, [])
    return sum(1 for c in counts if 0 < c < max(counts, default=0))


GEOMETRY = "Encoding scene geometry..."
PARAMS = "Encoding parameters..."
FRAMES = 5


def body(name, x, wave=False):
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4, location=(x, 0.0, 0.0))
    obj = bpy.context.active_object
    obj.name = name
    obj.shape_key_add(name="Basis")
    key = obj.shape_key_add(name="Up")
    for i, point in enumerate(key.data):
        point.co.z += 0.1 * (i % 5)
    key.value = 0.0
    key.keyframe_insert("value", frame=1)
    key.value = 1.0
    key.keyframe_insert("value", frame=FRAMES)
    if wave:
        obj.modifiers.new("Wave", "WAVE").height = 0.2
    return obj


def script():
    dh.reset_scene_to_pinned_plane(name="Sheet")
    dh.save_blend(PROBE_DIR, "capture_walks_yield.blend")
    dh.configure_state(project_name=PROJECT, frame_count=FRAMES)
    scene = bpy.context.scene
    walls = [body("WallA", 3.0), body("WallB", 6.0)]
    side = dh.api.solver.create_group("Walls", "STATIC")
    for obj in walls:
        side.add(obj.name)
    sheet = body("Held", 9.0, wave=True)
    sheet.vertex_groups.new(name="Pin").add([0, 3, 4], 1.0, "REPLACE")
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add("Sheet")
    cloth.add("Held")
    cloth.create_pin("Held", "Pin")
    scene.frame_set(1)
    scene.frame_start = 1

    def held():
        return ([pc2.get_static_deform_cache(o).tobytes() for o in walls]
                + [pc2.get_pin_anim_cache(sheet, "Pin").tobytes()])

    for ops, start, advance, finalize, cleanup in (
            (static_ops, lambda: static_ops.start_capture_for_objects(bpy.context, walls),
             static_ops.advance_capture, static_ops.finalize_capture, static_ops.cleanup_capture),
            (pin_ops, lambda: pin_ops.start_capture_for_pins(
                bpy.context, pin_ops.collect_capturable_pins(bpy.context)),
             pin_ops.advance_pin_capture, pin_ops.finalize_pin_capture, pin_ops.cleanup_pin_capture)):
        start()
        while advance(bpy.context)[0]:
            pass
        finalize(bpy.context)
        cleanup(bpy.context)
    recorded = held()
    bpy.ops.wm.save_mainfile()
    runner._backend = stub
    com.set_error = recording_set_error
    com.build_pipeline = lambda **kw: (sent.append(
        (kw.get("data"), kw.get("param"))), kw["on_landed"](), True)[-1]
    online()
    one_call = (mesh_mod.encode_obj(bpy.context), params_mod.encode_param(bpy.context))
    scenes = len(bpy.data.scenes)
    refusal_mod._shape_now = slowed(refusal_mod._shape_now)
    yield

    # A. Ticks between the frames asked.
    reset_watch()
    online()
    pressed = press(bpy.ops.solver.transfer)
    yield from watch()
    ticks = {label: part_way(label) for label in (GEOMETRY, PARAMS)}
    dh.record(
        "A_check_ticks_between_slices",
        pressed == ["RUNNING_MODAL"] and sent == [one_call]
        and min(ticks.values()) >= 3 and set(found) == {(scenes, 1)},
        {"pressed": pressed, "uploads": len(sent),
         "same": [bool(sent) and sent[0][i] == one_call[i] for i in (0, 1)],
         "ticks_part_way": ticks, "found": sorted(set(found)), "reasons": reasons},
    )

    # B. Cancel part way.
    reset_watch()
    online()
    scene.frame_set(3)
    press(bpy.ops.solver.transfer)

    def cancel(label):
        if label != GEOMETRY:
            return False
        with bpy.context.temp_override(
                window=bpy.context.window_manager.windows[0]):
            bpy.ops.solver.encode_cancel()
        return True

    yield from watch(at=cancel)
    dh.record(
        "B_cancel_sends_nothing",
        not sent and not progress.is_active() and scene.frame_current == 3
        and len(bpy.data.scenes) == scenes and 0 < parts[0] < 2 * FRAMES
        and all(m.show_viewport for o in (*walls, sheet) for m in o.modifiers),
        {"sent": len(sent), "frame": scene.frame_current, "read": parts[0],
         "scenes": len(bpy.data.scenes)},
    )

    # C. A collider changed since its capture.
    reset_watch()
    online()
    fcurve = utils.get_id_fcurves(walls[1].data.shape_keys)[0]
    fcurve.keyframe_points[1].co[1] = 0.5
    fcurve.update()
    press(bpy.ops.solver.transfer)
    yield from watch()
    fcurve.keyframe_points[1].co[1] = 1.0
    fcurve.update()
    said = [m for m in reasons if m]
    dh.record(
        "C_changed_capture_sends_nothing",
        not sent and len(said) == 1 and "WallB" in said[0] and "at frame 2" in said[0]
        and scene.frame_current == 3 and len(bpy.data.scenes) == scenes,
        {"sent": len(sent), "reasons": said},
    )

    # D, E, F. Re-capture All.
    online()
    static_ops._process_one_frame = slowed(static_ops._process_one_frame)
    pin_ops._process_one_frame = slowed(pin_ops._process_one_frame)
    yield

    def recapture(at=None):
        parts[0] = 0
        counts = {"STATIC": [], "PIN": []}
        started = press(bpy.ops.solver.recapture_all_deformations)
        begun = time.monotonic()
        while static_ops.is_capture_running() or pin_ops.is_pin_capture_running():
            kind = "STATIC" if static_ops.is_capture_running() else "PIN"
            snapshot = (static_ops.capture_progress_snapshot if kind == "STATIC"
                        else pin_ops.pin_capture_progress_snapshot)()
            counts[kind].append(snapshot[0])
            if at is not None and parts[0] >= 3:
                at()
                at = None
            if time.monotonic() - begun > 30.0:
                result["errors"].append("a capture did not end")
                break
            yield
        yield
        return started, counts

    started, counts = yield from recapture()
    dh.record(
        "D_capture_ticks_between_rows",
        started == ["RUNNING_MODAL"] and held() == recorded
        and len(set(counts["STATIC"])) >= 5 and len(set(counts["PIN"])) >= 2
        and counts["STATIC"] == sorted(counts["STATIC"]) and scene.frame_current == 3,
        {"started": started, "counts": counts, "same": held() == recorded},
    )

    # The next captures would record another motion.
    fcurve.keyframe_points[1].co[1] = 0.5
    fcurve.update()
    yield from recapture(at=lambda: press(bpy.ops.solver.capture_abort))
    dh.record(
        "E_capture_abort_keeps_the_old",
        held() == recorded and parts[0] < 2 * FRAMES and scene.frame_current == 3,
        {"read": parts[0], "same": held() == recorded},
    )

    fail_in[:] = ["frame", 3]
    yield from recapture()
    fail_in[0] = ""
    last = outcomes.last_outcomes.get(outcomes.RECAPTURE_ALL)
    dh.record(
        "F_capture_failure_keeps_the_old",
        held() == recorded and parts[0] == 3 and scene.frame_current == 3
        and "rig: refused at a frame" in str(last),
        {"read": parts[0], "same": held() == recorded, "outcome": str(last)},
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
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
