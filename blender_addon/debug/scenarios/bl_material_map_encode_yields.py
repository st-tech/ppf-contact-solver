# File: scenarios/bl_material_map_encode_yields.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The material maps of a group are read once per object and source, not once
# per map, and the interface keeps turning while they are read.
#
# Each map on a vertex group walked every vertex of every object again (and
# once more for each of its samples), and the whole read was one call from the
# encode's timer tick: a heavy cloth held Blender still for seconds with three
# maps on it. Now a source is read once per object, the read yields between
# reads, and the weights are read, clamped and searched with whole-array calls.
#
# Subtests (the server is a stub: nothing is solved):
#   A. reads_once_per_object_and_source: three maps on one vertex group, over
#      two objects, read the group twice, not six times; a map on another
#      group reads that one too.
#   B. ticks_between_reads: with every read slowed, the event loop ticks while
#      the maps are part read, and the upload is byte for byte what the same
#      encode gives in one call.
#   C. cancel_sends_nothing: Cancel part way ends the encode with nothing sent.
#   D. refusal_sends_nothing: a read that raises ends it the same way, with its
#      reason on the connection.
#   E. weights_reach_the_solver: the clamped weights and the weight of an
#      unpainted vertex are what the group holds.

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
params_mod = imp(".core.encoder.params")
maps_mod = imp(".core.encoder.material_maps")
engine, runner, com = facade.engine, facade.runner, facade.communicator
PROJECT = "material_map_yields"
ROOT = "/tmp/_rig_material_map_yields"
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
    dh.save_blend(PROBE_DIR, "material_map_yields.blend")
    dh.configure_state(project_name=PROJECT, frame_count=4)
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add("Sheet")
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=6, y_subdivisions=6,
                                    location=(3.0, 0.0, 0.0))
    other = bpy.context.active_object
    other.name = "Other"
    cloth.add("Other")
    side = dh.api.solver.create_group("Side", "SHELL")
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=5, y_subdivisions=5,
                                    location=(6.0, 0.0, 0.0))
    third = bpy.context.active_object
    third.name = "Third"
    side.add("Third")
    for obj in (bpy.data.objects["Sheet"], other, third):
        weights = obj.vertex_groups.new(name="Paint")
        weights.add(list(range(0, len(obj.data.vertices), 3)), 0.75, "REPLACE")
        obj.vertex_groups.new(name="Empty")
    scene = bpy.context.scene
    root = groups_m.get_addon_data(scene)
    for parameter in ("bend", "friction", "deformation-damping"):
        entry = root.object_group_0.material_maps.add()
        entry.parameter = parameter
        entry.source_type = "VERTEX_GROUP"
        entry.source_name = "Paint"
        entry.target_value = 0.5
    entry = root.object_group_1.material_maps.add()
    entry.parameter = "bend"
    entry.source_type = "VERTEX_GROUP"
    entry.source_name = "Paint"
    entry.target_value = 0.5
    scene.frame_set(CURRENT_FRAME)
    bpy.ops.wm.save_mainfile()
    runner._backend = stub
    com.set_error = recording_set_error
    com.build_pipeline = lambda **kw: (sent.append(
        (kw.get("data"), kw.get("param"))), kw["on_landed"](), True)[-1]
    real_group_read = maps_mod._weights_from_vertex_group
    reads = []

    def counting_read(obj, name):
        reads.append((obj.name, name))
        return real_group_read(obj, name)

    maps_mod._weights_from_vertex_group = counting_read
    yield

    # A. One read per object and source, and the bytes of one call.
    online()
    one_call = params_mod.encode_param_with_hash(bpy.context)
    one_call_reads = sorted(reads)
    yield
    dh.record(
        "A_reads_once_per_object_and_source",
        one_call_reads == [("Other", "Paint"), ("Sheet", "Paint"),
                           ("Third", "Paint")],
        {"reads": one_call_reads},
    )

    # E. The weights shipped.
    sheet = bpy.data.objects["Sheet"]
    want = [0.75 if i % 3 == 0 else 0.0 for i in range(len(sheet.data.vertices))]
    got = maps_mod._read_weights(sheet, "VERTEX_GROUP", "Paint", bpy.context)
    empty = maps_mod._read_weights(sheet, "VERTEX_GROUP", "Empty", bpy.context)
    dh.record(
        "E_weights_reach_the_solver",
        got == want and empty == [0.0] * len(want),
        {"painted": got[:6], "unpainted": empty[:3]},
    )

    # B. Ticks between reads.
    del reads[:]
    maps_mod._weights_from_vertex_group = slowed(
        "maps", counting_read)
    reset_watch()
    online()
    pressed = press(bpy.ops.solver.transfer)
    yield from watch()
    staged = list(sent)
    ticks = part_way(PARAMS)
    dh.record(
        "B_ticks_between_reads",
        pressed == ["RUNNING_MODAL"] and len(staged) == 1
        and staged[0][1] == one_call[0] and ticks >= 2,
        {"pressed": pressed, "uploads": len(staged),
         "same_params": bool(staged) and staged[0][1] == one_call[0],
         "ticks_part_way": ticks, "seen": dict(seen), "reads": len(reads)},
    )

    # C. Cancel part way.
    reset_watch()
    online()
    press(bpy.ops.solver.transfer)

    def cancel(label):
        if label != PARAMS:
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

    # D. A read that raises.
    reset_watch()
    online()
    fail_in[:] = ["maps", 1]
    press(bpy.ops.solver.transfer)
    yield from watch()
    fail_in[0] = ""
    dh.record(
        "D_refusal_sends_nothing",
        not sent and scene.frame_current == CURRENT_FRAME
        and len([m for m in reasons if m]) == 1
        and "rig: refused in maps" in [m for m in reasons if m][0],
        {"sent": len(sent), "reasons": [m for m in reasons if m]},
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
