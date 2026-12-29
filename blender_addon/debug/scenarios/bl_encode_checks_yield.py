# File: scenarios/bl_encode_checks_yield.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The checks the encode makes on every mesh of a cloth (doubled faces, a vertex
# midway along a sewing edge, triangles with no rest shape) run in slices, each
# yielding to the event loop, instead of blocking it.
#
# Each ran as one call from the encode's timer tick: at 490,000 vertices a
# single step of the encode lasted 180 to 370 ms, the sewing-edge check alone
# 100 to 300 ms. The same steps the Mesh Repair scan already ran in slices are
# now run in slices here too, with the same result.
#
# Subtests (the server is a stub: nothing is solved):
#   A. one_call_blocks_the_loop: the control. The scripted encode runs every
#      stage of every check back to back, with no beat of the event loop
#      between them.
#   B. every_check_yields: a Transfer button sees at least one beat between
#      the stages of each check, in each of two objects, and the upload is byte
#      for byte what the one call gave.
#   C. cancel_sends_nothing: Cancel between two checks ends the encode with
#      nothing sent.
#   D. refusal_sends_nothing: a check that raises ends it the same way, with its
#      reason on the connection.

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
engine, runner, com = facade.engine, facade.runner, facade.communicator
PROJECT = "encode_checks_yield"
ROOT = "/tmp/_rig_encode_checks_yield"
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


def staged(kind, real):
    # Each check is made three stages that each outlast a slice, and notes how
    # many beats of the event loop had passed when each began: a check that is
    # run to its end in one call (drained) shows the same beat at all three.
    def steps(*args, **kwargs):
        if fail_in[0] == kind:
            if not fail_in[1]:
                raise ValueError("rig: refused in " + kind)
            fail_in[1] -= 1
        for _stage in range(3):
            starts.append((kind, beats[0]))
            time.sleep(DELAY_S)
            parts[0] += 1
            yield
        return (yield from real(*args, **kwargs))
    return steps


beats = [0]
starts = []


def heartbeat():
    beats[0] += 1
    return 0.005


bpy.app.timers.register(heartbeat, persistent=True)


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


def script():
    dh.reset_scene_to_pinned_plane(name="Sheet")
    dh.save_blend(PROBE_DIR, "encode_checks_yield.blend")
    dh.configure_state(project_name=PROJECT, frame_count=4)
    scene = bpy.context.scene
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=6, y_subdivisions=6,
                                    location=(3.0, 0.0, 0.0))
    other = bpy.context.active_object
    other.name = "Other"
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add("Sheet")
    cloth.add("Other")
    scene.frame_set(CURRENT_FRAME)
    bpy.ops.wm.save_mainfile()
    runner._backend = stub
    com.set_error = recording_set_error
    com.build_pipeline = lambda **kw: (sent.append(
        (kw.get("data"), kw.get("param"))), kw["on_landed"](), True)[-1]
    real = {
        "duplicates": utils.duplicate_face_steps,
        "sewing": mesh_mod.hanging_stitch_steps,
        "tessellation": utils.degenerate_tessellation_steps,
    }
    utils.duplicate_face_steps = staged("duplicates", real["duplicates"])
    mesh_mod.hanging_stitch_steps = staged("sewing", real["sewing"])
    utils.degenerate_tessellation_steps = staged("tessellation", real["tessellation"])
    yield

    # A. The scripted call: every check, no beat between them.
    online()
    del starts[:]
    one_call = mesh_mod.encode_obj_with_hash(bpy.context)
    scripted = list(starts)
    yield
    dh.record(
        "A_one_call_blocks_the_loop",
        len(scripted) == 18 and len({n for _k, n in scripted}) == 1,
        {"starts": scripted},
    )

    # B. The button: a beat between each check and the next.
    reset_watch()
    del starts[:]
    online()
    pressed = press(bpy.ops.solver.transfer)
    yield from watch()
    staged_starts = list(starts)
    staged_beats = [n for _k, n in staged_starts]
    dh.record(
        "B_every_check_yields",
        pressed == ["RUNNING_MODAL"] and len(sent) == 1
        and sent[0][0] == one_call[0] and len(staged_starts) == 18
        and all(b > a for a, b in zip(staged_beats, staged_beats[1:])),
        {"pressed": pressed, "uploads": len(sent),
         "same_data": bool(sent) and sent[0][0] == one_call[0],
         "starts": staged_starts},
    )

    # C. Cancel between two checks.
    reset_watch()
    del starts[:]
    online()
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
        "C_cancel_sends_nothing",
        not sent and not progress.is_active()
        and scene.frame_current == CURRENT_FRAME,
        {"sent": len(sent), "active": progress.is_active(),
         "frame": scene.frame_current},
    )

    # D. A check that raises.
    for kind in ("duplicates", "sewing", "tessellation"):
        reset_watch()
        del starts[:]
        online()
        fail_in[:] = [kind, 1]
        press(bpy.ops.solver.transfer)
        yield from watch()
        fail_in[0] = ""
        said = [m for m in reasons if m]
        dh.record(
            "D_refusal_in_" + kind + "_sends_nothing",
            not sent and scene.frame_current == CURRENT_FRAME
            and len(said) == 1 and "rig: refused in " + kind in said[0],
            {"sent": len(sent), "reasons": said},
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
