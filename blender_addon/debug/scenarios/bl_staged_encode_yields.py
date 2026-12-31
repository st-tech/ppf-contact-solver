# File: scenarios/bl_staged_encode_yields.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The interface keeps turning while Transfer, Run, Update Params and Resume
# encode the scene.
#
# Each stage of these buttons was one call from the modal timer: on a heavy
# scene the interface stood still for seconds per press, with no way to stop
# it. A stage is now run a slice per tick. The parts of each stage are slowed
# here, so it lasts long enough to watch, and the event loop must tick while
# it is part done; a stage run in one call would give no such tick.
#
# Subtests (the server is a stub: nothing is solved):
#   A. transfer_ticks_in_every_stage: ticks while the geometry and the
#      parameter encodes are part done; the upload is byte for byte what the
#      same button gives in one call.
#   B. cancel_sends_nothing: Cancel during either stage ends it, with nothing
#      uploaded and the playhead back.
#   C. refusal_sends_nothing: an encode that raises between two slices ends
#      the same way, with the reason on the connection.
#   D. edits_end_it: an object moved, a file save, and an object removed from
#      its group between two slices each end it with nothing uploaded, and
#      the saved file holds the frame the artist was on.
#   E. run_ticks_in_every_stage: the Run button's checks tick, and the run is
#      asked for once, after them.
#   F. update_params_ticks: the panel's press ticks and uploads what a
#      script's call uploads.
#   G. resume_ticks_before_and_after_the_picker: the panel's Resume ticks
#      through its checks, lists the checkpoints, and ticks again after the
#      picker's OK before resuming.
#   H. file_load_ends_it: a file loaded mid-encode leaves no encode running.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

# Buttons and encodes; the server is stubbed in the driver.
BACKENDS = ("real",)

# The subject is Blender's event loop, which `--background` has none of.
NEEDS_EVENT_LOOP = True


_DRIVER_BODY = r"""
import shutil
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
params_mod = imp(".core.encoder.params")
engine, runner, com = facade.engine, facade.runner, facade.communicator
PROJECT = "staged_yields"
ROOT = "/tmp/_rig_staged_yields"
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
# [kind, how many of its parts run before one raises].
fail_in = ["", 0]


def slowed(name, real):
    def call(*args, **kwargs):
        if fail_in[0] == name:
            if not fail_in[1]:
                raise ValueError("rig: refused in " + name)
            fail_in[1] -= 1
        time.sleep(DELAY_S)
        parts[0] += 1
        return real(*args, **kwargs)
    return call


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


def script():
    dh.reset_scene_to_pinned_plane(name="Sheet")
    dh.save_blend(PROBE_DIR, "staged_yields.blend")
    dh.configure_state(project_name=PROJECT, frame_count=4)
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add("Sheet")
    for i in range(3):
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4,
                                        location=(3.0 * (i + 1), 0.0, 0.0))
        obj = bpy.context.active_object
        obj.name = "Grid%d" % i
        cloth.add(obj.name)
    scene = bpy.context.scene
    scene.frame_set(CURRENT_FRAME)
    bpy.ops.wm.save_mainfile()
    runner._backend = stub
    com.set_error = recording_set_error
    com.build_pipeline = lambda **kw: (sent.append(
        (kw.get("data"), kw.get("param"))), kw["on_landed"](), True)[-1]
    com.run = lambda context=None, on_taken_up=None: (ran.append(1), True)[-1]
    com.resume = lambda context=None, from_frame=None: (
        resumed.append(from_frame), True)[-1]
    utils.duplicate_face_steps = slowed("geometry", utils.duplicate_face_steps)
    for name in ("_encode_scene_params", "_encode_group_params",
                 "_encode_pin_config_steps", "encode_param_anim",
                 "_encode_invisible_colliders"):
        setattr(params_mod, name, slowed("params", getattr(params_mod, name)))
    yield

    # A. Transfer, and the same button in one call.
    reset_watch()
    online()
    pressed = press(bpy.ops.solver.transfer)
    yield from watch()
    staged = list(sent)
    ticks = {GEOMETRY: part_way(GEOMETRY), PARAMS: part_way(PARAMS)}
    seen_a = dict(seen)
    frame_after = scene.frame_current
    reset_watch()
    online()
    window = bpy.context.window_manager.windows[0]
    with bpy.context.temp_override(window=window):
        bpy.ops.solver.transfer("EXEC_DEFAULT", at_once=True)
    at_once = list(sent)
    yield
    dh.record(
        "A_transfer_ticks_in_every_stage",
        pressed == ["RUNNING_MODAL"] and len(staged) == 1
        and staged == at_once and ticks[GEOMETRY] >= 2 and ticks[PARAMS] >= 2
        and frame_after == CURRENT_FRAME,
        {"pressed": pressed, "uploads": len(staged),
         "same": staged == at_once, "ticks_part_way": ticks, "seen": dict(seen_a),
         "frame_after": frame_after, "error": com.error},
    )

    # B. Cancel in each stage.
    rows = {}
    for stage in (GEOMETRY, PARAMS):
        reset_watch()
        online()
        press(bpy.ops.solver.transfer)

        def cancel(label, stage=stage):
            if label != stage:
                return False
            with bpy.context.temp_override(
                    window=bpy.context.window_manager.windows[0]):
                bpy.ops.solver.encode_cancel()
            return True

        yield from watch(at=cancel)
        rows[stage] = {"sent": len(sent), "frame": scene.frame_current,
                       "active": progress.is_active()}
    dh.record(
        "B_cancel_sends_nothing",
        all(v == {"sent": 0, "frame": CURRENT_FRAME, "active": False}
            for v in rows.values()),
        rows,
    )

    # C. A refusal between two slices.
    rows = {}
    for stage in ("geometry", "params"):
        reset_watch()
        online()
        fail_in[:] = [stage, 2]
        press(bpy.ops.solver.transfer)
        yield from watch()
        fail_in[0] = ""
        label = GEOMETRY if stage == "geometry" else PARAMS
        rows[stage] = {"sent": len(sent), "frame": scene.frame_current,
                       "error": [m for m in reasons if m],
                       # A tick with the stage still to fail and parts of it done.
                       "ticked": any(seen.get(label, []))}
    dh.record(
        "C_refusal_sends_nothing",
        all(v["sent"] == 0 and v["frame"] == CURRENT_FRAME and v["ticked"]
            and len(v["error"]) == 1
            and ("rig: refused in " + k) in v["error"][0]
            for k, v in rows.items()),
        rows,
    )

    # D. Edits between two slices.
    def move(label):
        bpy.data.objects["Grid1"].location.z += 0.25
        bpy.context.view_layer.update()
        return True

    def save(label):
        with bpy.context.temp_override(
                window=bpy.context.window_manager.windows[0]):
            bpy.ops.wm.save_mainfile()
        return True

    def between(label):
        # After the geometry stage's last slice, before the parameters'.
        if label != PARAMS:
            return False
        return move(label)

    def ungroup(label):
        cloth.remove("Grid2")
        return True

    rows = {}
    for name, edit in (("move", move), ("save", save), ("ungroup", ungroup),
                       ("move_in_params", between)):
        reset_watch()
        online()
        press(bpy.ops.solver.transfer)
        yield from watch(at=edit)
        rows[name] = {"sent": len(sent), "frame": scene.frame_current,
                      "active": progress.is_active()}
    cloth.add("Grid2")
    # The file the save wrote holds the artist's frame, not the encode's.
    saved_frame = None
    copy = bpy.data.filepath + ".saved.blend"
    shutil.copyfile(bpy.data.filepath, copy)
    with bpy.data.libraries.load(copy) as (src, dst):
        dst.scenes = list(src.scenes)
    for other in list(bpy.data.scenes):
        if other != scene:
            saved_frame = other.frame_current
            bpy.data.scenes.remove(other)
    dh.record(
        "D_edits_end_it",
        all(v == {"sent": 0, "frame": CURRENT_FRAME, "active": False}
            for v in rows.values()) and saved_frame == CURRENT_FRAME,
        {"rows": rows, "saved_frame": saved_frame},
    )
    yield

    # E. Run.
    reset_watch()
    online()
    pressed = press(bpy.ops.solver.run)
    CHECK_GEOMETRY = "Checking scene geometry..."
    CHECK_PARAMS = "Checking parameters..."
    yield from watch()
    ticks = {CHECK_GEOMETRY: part_way(CHECK_GEOMETRY),
             CHECK_PARAMS: part_way(CHECK_PARAMS)}
    asked = len(ran)
    yield
    dh.record(
        "E_run_ticks_in_every_stage",
        pressed == ["RUNNING_MODAL"] and asked == 1
        and min(ticks.values()) >= 2,
        {"pressed": pressed, "asked": asked, "ticks_part_way": ticks,
         "error": com.error},
    )

    # F. Update Params, from the panel and from a script.
    reset_watch()
    online()
    pressed = press(bpy.ops.solver.update_params)
    yield from watch()
    staged = list(sent)
    ticks = part_way(PARAMS)
    reset_watch()
    online()
    with bpy.context.temp_override(
            window=bpy.context.window_manager.windows[0]):
        bpy.ops.solver.update_params("EXEC_DEFAULT")
    called = list(sent)
    yield
    dh.record(
        "F_update_params_ticks",
        pressed == ["RUNNING_MODAL"] and len(staged) == 1 and staged == called
        and ticks >= 2,
        {"pressed": pressed, "uploads": len(staged),
         "same": staged == called, "ticks_part_way": ticks,
         "error": com.error},
    )

    # G. Resume, around its picker.
    reset_watch()
    online(stm.Solver.RESUMABLE)
    state().checkpoint_frames.clear()
    pressed = press(bpy.ops.solver.resume_from, staged=True)
    yield from watch()
    before = part_way("Checking scene geometry...")
    for _ in range(5):
        yield
    listed = [item.frame for item in state().checkpoint_frames]
    reset_watch()
    online(stm.Solver.RESUMABLE)
    with bpy.context.temp_override(
            window=bpy.context.window_manager.windows[0]):
        confirmed = sorted(bpy.ops.solver.resume_from(
            "EXEC_DEFAULT", checked=True))
    early = len(resumed)
    yield from watch()
    after = part_way("Checking scene geometry...")
    dh.record(
        "G_resume_ticks_before_and_after_the_picker",
        pressed == ["RUNNING_MODAL"] and confirmed == ["RUNNING_MODAL"]
        and before >= 2 and after >= 2 and early == 0 and len(resumed) == 1
        and len(listed) == 1,
        {"pressed": pressed, "confirmed": confirmed, "listed": listed,
         "ticks_before": before, "ticks_after": after,
         "resumed": resumed[:], "error": com.error},
    )

    # H. A file loaded while an encode runs.
    reset_watch()
    online()
    press(bpy.ops.solver.transfer)
    loaded = [False]

    def load(label):
        loaded[0] = True
        with bpy.context.temp_override(
                window=bpy.context.window_manager.windows[0]):
            bpy.ops.wm.open_mainfile(filepath=bpy.data.filepath)
        return True

    yield from watch(at=load)
    for _ in range(5):
        yield
    handlers = [f for f in bpy.app.handlers.depsgraph_update_post
                if "SceneWatch" in getattr(f, "__qualname__", "")]
    dh.record(
        "H_file_load_ends_it",
        loaded[0] and not progress.is_active() and not sent and not handlers,
        {"loaded": loaded[0], "active": progress.is_active(),
         "sent": len(sent), "handlers": len(handlers)},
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
