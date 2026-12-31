# File: scenarios/bl_transfer_without_build_yields.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The interface keeps turning while Transfer without Build encodes the scene.
#
# The button encoded the whole scene in the call of its press: 0.97 s at 2000
# small objects, with no progress bar and no way to stop it. It now runs the
# stages of Transfer, a slice per tick.
#
# Subtests (the server is a stub: nothing is solved):
#   A. button_ticks_and_a_script_waits: the button ticks while each encode is
#      part done, and uploads byte for byte what a script's call uploads
#      before it returns.
#   B. delete_only_after_the_encode: a built project is deleted once the whole
#      scene is encoded.
#   C. cancel_and_failure_delete_nothing: in either stage.
#   D. a_run_or_another_connection_keeps_its_data: what happened while the
#      scene was encoded is asked about before the delete.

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
PROJECT = "twb_yields"
ROOT = "/tmp/_rig_twb_yields"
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
asked = []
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


def online(solver=stm.Solver.NO_DATA):
    stub.status = (protocol.STATUS_NO_DATA if solver == stm.Solver.NO_DATA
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
    asked.clear()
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
    dh.save_blend(PROBE_DIR, "twb_yields.blend")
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
    com.upload_only = lambda **kw: (sent.append(
        (kw.get("data"), kw.get("param"), kw.get("data_hash"), kw.get("param_hash"))),
        kw["on_landed"](), True)[-1]
    com.query = lambda request, message="": (asked.append(request), True)[-1]
    utils.duplicate_face_steps = slowed("geometry", utils.duplicate_face_steps)
    for name in ("_encode_scene_params", "_encode_group_params",
                 "_encode_pin_config_steps", "encode_param_anim",
                 "_encode_invisible_colliders"):
        setattr(params_mod, name, slowed("params", getattr(params_mod, name)))
    yield
    op = bpy.ops.debug.transfer_without_build

    # A. The button, and a script's call.
    reset_watch()
    online()
    pressed = press(op)
    yield from watch()
    staged = list(sent)
    ticks = {GEOMETRY: part_way(GEOMETRY), PARAMS: part_way(PARAMS)}
    yield 1.0
    reset_watch()
    online()
    with bpy.context.temp_override(window=bpy.context.window_manager.windows[0]):
        called = sorted(op("EXEC_DEFAULT"))
    at_once = list(sent)
    dh.record(
        "A_button_ticks_and_a_script_waits",
        pressed == called == ["RUNNING_MODAL"] and len(staged) == 1
        and staged == at_once and all(n >= 2 for n in ticks.values())
        and scene.frame_current == CURRENT_FRAME,
        {"pressed": pressed, "called": called, "uploads": [len(staged), len(at_once)],
         "same": staged == at_once, "ticks_part_way": ticks, "seen": dict(seen)},
    )
    yield 1.0

    # B. Over a built project the delete is asked for, after the encode.
    reset_watch()
    online(stm.Solver.READY)
    early = []
    press(op)
    yield from watch(at=lambda label: (early.append(len(asked)), True)[-1])
    dh.record(
        "B_delete_only_after_the_encode",
        early == [0] and asked == [{"request": "delete"}] and not sent,
        {"early": early, "asked": list(asked), "sent": len(sent)},
    )
    # The stub answers no delete: end that wait as a lost connection does.
    online(stm.Solver.READY)
    with engine._lock:
        engine._state = replace(engine._state, session_id="another")
    yield 1.0

    # C. Cancel in each stage, and an encode that raises in each.
    rows = {}
    for stage, kind in ((GEOMETRY, "geometry"), (PARAMS, "params")):
        reset_watch()
        online(stm.Solver.READY)
        press(op)

        def cancel(label, stage=stage):
            if label != stage:
                return False
            with bpy.context.temp_override(
                    window=bpy.context.window_manager.windows[0]):
                bpy.ops.solver.encode_cancel()
            return True

        yield from watch(at=cancel)
        rows["cancel " + kind] = [len(sent), len(asked), scene.frame_current,
                                  progress.is_active(), True]
        reset_watch()
        online(stm.Solver.READY)
        fail_in[:] = [kind, 2]
        press(op)
        yield from watch()
        fail_in[0] = ""
        said = [m for m in reasons if m]
        rows["fail " + kind] = [
            len(sent), len(asked), scene.frame_current, progress.is_active(),
            len(said) == 1 and "rig: refused in " + kind in said[0]]
    dh.record(
        "C_cancel_and_failure_delete_nothing",
        all(v == [0, 0, CURRENT_FRAME, False, True] for v in rows.values()), rows)

    # D. What the button asked is asked again before the delete.
    def started(label):
        # The server says so too, or its next answer takes the state back.
        stub.status = protocol.STATUS_BUSY
        with engine._lock:
            engine._state = replace(engine._state, solver=stm.Solver.RUNNING)
        return True

    def reconnected(label):
        with engine._lock:
            engine._state = replace(engine._state, session_id="another")
        return True

    rows = {}
    for name, act in (("a run started", started), ("another connection", reconnected)):
        reset_watch()
        online(stm.Solver.READY)
        press(op)
        yield from watch(at=act)
        rows[name] = [len(sent), len(asked), progress.is_active()]
    dh.record("D_a_run_or_another_connection_keeps_its_data",
              all(v == [0, 0, False] for v in rows.values()), rows)


_steps = script()


def DEFERRED():
    try:
        wait = next(_steps)
        return wait or 0.005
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
