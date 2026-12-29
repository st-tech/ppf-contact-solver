# File: scenarios/bl_capture_digest_encode_yields.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The sha256 of a STATIC object's captured deformation, which the upload hash
# records so a re-capture flips it, is taken in slices while the interface keeps
# turning.
#
# It copied the whole capture and hashed it in one call inside the geometry
# stage: 240 MB for 200,000 vertices x 100 frames, a stall of about 190 ms, and
# ten times that where sha256 has no hardware help. It now feeds a few frames
# at a time, yielding between them, with the digest of the old call.
#
# Subtests (the server is a stub: nothing is solved):
#   A. digest_is_the_whole_bytes: the digest stored for the object is the sha256
#      of the cache's bytes, and a one-call encode makes the same upload.
#   B. ticks_between_slices: with every slice slowed, the event loop ticks
#      while the capture is part hashed, and the upload is byte for byte what
#      the same encode gives in one call.
#   C. cancel_sends_nothing: Cancel part way ends the encode with nothing sent
#      and no topology summary stamped.
#   D. refusal_sends_nothing: a slice that raises ends it the same way, with its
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
steps_mod = imp(".core.encoder.steps")
pc2 = imp(".core.pc2")
static_ops = imp(".ui.dynamics.static_deform_ops")
import hashlib
import numpy as np
engine, runner, com = facade.engine, facade.runner, facade.communicator
PROJECT = "capture_digest_yields"
ROOT = "/tmp/_rig_capture_digest_yields"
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


def slowed_digest(real):
    # Each slice of the capture's hash takes longer than an event-loop turn.
    def steps(array):
        inner = real(array)
        while True:
            try:
                next(inner)
            except StopIteration as done:
                return done.value
            if fail_in[0] == "digest":
                if not fail_in[1]:
                    raise ValueError("rig: refused in digest")
                fail_in[1] -= 1
            time.sleep(DELAY_S)
            parts[0] += 1
            yield
    return steps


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
    dh.save_blend(PROBE_DIR, "capture_digest_yields.blend")
    dh.configure_state(project_name=PROJECT, frame_count=4)
    scene = bpy.context.scene
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add("Sheet")
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=20, y_subdivisions=20,
                                    location=(3.0, 0.0, 0.0))
    wall = bpy.context.active_object
    wall.name = "Wall"
    side = dh.api.solver.create_group("Wall", "STATIC")
    side.add("Wall")
    first, last, _source = static_ops._effective_frame_range(scene, wall)
    rng = np.random.default_rng(11)
    base = static_ops._frame_to_world_solver(
        wall, np.array([tuple(v.co) for v in wall.data.vertices], dtype=np.float32))
    frames = np.stack([base + rng.random(base.shape, dtype=np.float32) * 0.01
                       for _ in range(first, last + 1)])
    pc2.write_static_deform_pc2(
        wall, frames.copy(),
        pc2.capture_record_for(wall.matrix_world.copy(), first, pc2.CAPTURE_WRITTEN))
    cache = pc2.get_static_deform_cache(wall)
    scene.frame_set(first)
    scene.frame_start = first
    bpy.ops.wm.save_mainfile()
    runner._backend = stub
    com.set_error = recording_set_error
    com.build_pipeline = lambda **kw: (sent.append(
        (kw.get("data"), kw.get("param"))), kw["on_landed"](), True)[-1]
    # About six slices of the capture.
    steps_mod.SHA256_BYTES_PER_STEP = max(1, cache.nbytes // 6)
    expected = hashlib.sha256(cache.tobytes()).hexdigest()
    real_sha = steps_mod.sha256_steps
    mesh_mod.sha256_steps = slowed_digest(real_sha)
    yield

    import json as _json

    def forget():
        state().mesh_hash_json = ""
        state().pending_mesh_hash_json = ""

    def stored_digest():
        stamped = (_json.loads(state().pending_mesh_hash_json or "{}")
                   or state().get_mesh_hash())
        for group_hash in stamped.values():
            for item in group_hash.get("static_deform", {}).values():
                return item["sha256"]
        return None

    # A. The digest of the bytes, and the bytes of one call.
    online()
    forget()
    one_call = mesh_mod.encode_obj_with_hash(bpy.context)
    one_call_parts = parts[0]
    yield
    dh.record(
        "A_digest_is_the_whole_bytes",
        one_call_parts >= 5 and bool(one_call[0]) and stored_digest() == expected,
        {"slices": one_call_parts, "wanted": expected, "stored": stored_digest()},
    )

    # B. Ticks between slices.
    reset_watch()
    forget()
    online()
    pressed = press(bpy.ops.solver.transfer)
    yield from watch()
    staged = list(sent)
    ticks = part_way(GEOMETRY)
    dh.record(
        "B_ticks_between_slices",
        pressed == ["RUNNING_MODAL"] and len(staged) == 1
        and staged[0][0] == one_call[0] and ticks >= 2
        and stored_digest() == expected,
        {"pressed": pressed, "uploads": len(staged),
         "same_data": bool(staged) and staged[0][0] == one_call[0],
         "stored": stored_digest(), "wanted": expected,
         "ticks_part_way": ticks, "seen": dict(seen)},
    )

    # C. Cancel part way.
    reset_watch()
    forget()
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
        not sent and not progress.is_active() and stored_digest() is None
        and scene.frame_current == first,
        {"sent": len(sent), "active": progress.is_active(),
         "stored": stored_digest(), "frame": scene.frame_current},
    )

    # D. A slice that raises.
    reset_watch()
    forget()
    online()
    fail_in[:] = ["digest", 1]
    press(bpy.ops.solver.transfer)
    yield from watch()
    fail_in[0] = ""
    dh.record(
        "D_refusal_sends_nothing",
        not sent and stored_digest() is None and scene.frame_current == first
        and len([m for m in reasons if m]) == 1
        and "rig: refused in digest" in [m for m in reasons if m][0],
        {"sent": len(sent), "reasons": [m for m in reasons if m],
         "stored": stored_digest()},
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
