# File: scenarios/bl_mcp_staged_tools_yield.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The interface keeps turning while an MCP tool encodes the scene.
#
# transfer_data, run_simulation, update_params, resume_simulation and
# resume_simulation_from ran every encode inside the one call the task pump
# made, so the interface stood still for the whole of it. The pump now presses
# the panel's staged operator and answers when its stages end. The parts of
# each stage are slowed here, and the event loop must tick while a stage is
# part done; a tool run in one call gives no such tick.
#
# Subtests (the server is a stub: nothing is solved). "Inline" is the same
# handler called directly, which runs its stages in the call as before:
#   A. ticks_in_every_stage: each tool, with ticks in every stage it encodes,
#      the reply and the upload of the inline call.
#   B. cancel_sends_nothing: Cancel is the call's refusal, nothing sent.
#   C. refusals_read_as_inline: an encode that raises part way, a drifted
#      Resume and a request the add-on turns down answer as inline.
#   D. a_second_call_waits: a call queued meanwhile runs after the reply.
#   E. edits_end_it: an object moved between two slices ends the call.
#   F. file_load_ends_it: a file loaded mid-encode answers the call and frees
#      the queue.
#   G. refusal_outlasts_the_error_line: a refused encode stays readable as
#      prepare_refusal after a status answer cleared the error line, until the
#      next staged run or a file load; a cancel leaves none.
#   H. fluid_volumes_name_what_was_sent: transfer_data and update_params list
#      each Fluid Flow volume they sent, and none without one.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

# Tools and encodes; the server is stubbed in the driver.
BACKENDS = ("real",)

# The subject is Blender's event loop, which `--background` has none of.
NEEDS_EVENT_LOOP = True


STUB = r"""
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
PROJECT = "mcp_staged"
ROOT = "/tmp/_rig_mcp_staged"
# Longer than a slice, so each slowed part ends its own, and short for CI.
DELAY_S = 0.06
CURRENT_FRAME = 3


# What the server says it holds; a status answer processed while a call
# waits reads the same.
hashes = {"server_data_hash": "", "server_param_hash": ""}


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
            "data_hash": hashes["server_data_hash"],
            "param_hash": hashes["server_param_hash"], "saved_states": [3],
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
refuse_run = [False]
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
    # A file load puts the real backend back.
    runner._backend = stub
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


def reset_watch():
    parts[0] = 0
    seen.clear()
    sent.clear()
    ran.clear()
    resumed.clear()
    com.set_error("")



task_system = imp(".mcp.task_system")
integration = imp(".mcp.integration")
CHECK_GEOMETRY = "Checking scene geometry..."
CHECK_PARAMS = "Checking parameters..."
GEOMETRY = "Encoding scene geometry..."
PARAMS = "Encoding parameters..."
# The stages whose slowed parts each tool runs.
TOOLS = (
    ("transfer_data", {}, (GEOMETRY, PARAMS)),
    ("run_simulation", {}, (CHECK_GEOMETRY, CHECK_PARAMS)),
    ("update_params", {}, (PARAMS,)),
    ("resume_simulation", {}, (CHECK_GEOMETRY,)),
    ("resume_simulation_from", None, (CHECK_GEOMETRY,)),
)


def setup_scene():
    dh.reset_scene_to_pinned_plane(name="Sheet")
    dh.save_blend(PROBE_DIR, "mcp_staged.blend")
    dh.configure_state(project_name=PROJECT, frame_count=4)
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add("Sheet")
    for i in range(3):
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4,
                                        location=(3.0 * (i + 1), 0.0, 0.0))
        obj = bpy.context.active_object
        obj.name = "Grid%d" % i
        cloth.add(obj.name)
    global scene
    scene = bpy.context.scene
    scene.frame_set(CURRENT_FRAME)
    bpy.ops.wm.save_mainfile()
    runner._backend = stub
    com.build_pipeline = lambda **kw: (sent.append(
        (kw.get("data"), kw.get("param"))), kw["on_landed"](), True)[-1]
    com.run = lambda context=None, on_taken_up=None: (
        ran.append(1), not refuse_run[0])[-1]
    com.resume = lambda context=None, from_frame=None: (
        resumed.append(from_frame), True)[-1]
    utils.duplicate_face_steps = slowed("geometry", utils.duplicate_face_steps)
    for name in ("_encode_scene_params", "_encode_group_params",
                 "_encode_pin_config_steps", "encode_param_anim",
                 "_encode_invisible_colliders"):
        setattr(params_mod, name, slowed("params", getattr(params_mod, name)))


def call_args(tool, args):
    if args is not None:
        return args
    frames = ui_solver.saved_checkpoint_frames(state(), [3])
    return {"frame": frames[0]}


def prepare(tool):
    reset_watch()
    online(stm.Solver.RESUMABLE if tool.startswith("resume") else stm.Solver.READY)


# The handler called directly, its stages inside the call.
def inline(tool, args):
    with bpy.context.temp_override(
            window=bpy.context.window_manager.windows[0]):
        reply = integration.get_integrated_handlers()[tool](args)
    return reply, list(sent), len(ran), list(resumed)


def post(tool, args):
    return task_system.post_mcp_task(tool, args)


"""


_DRIVER_BODY = STUB + r"""
# Tick until *task* is answered, noting the parts done at each tick of each
# stage. ``at(label)`` acts once, at the first tick of a stage with parts done.
# Leaves the reply in ``got``.
def answer(task, limit=40.0, at=None):
    got.clear()
    start = time.monotonic()
    before = {}
    acted = False
    while True:
        found, reply = task_system.try_get_mcp_result(task)
        if found:
            got.append(reply)
            return
        if progress.is_active():
            label = progress.snapshot()[2]
            before.setdefault(label, parts[0])
            done = parts[0] - before[label]
            seen.setdefault(label, []).append(done)
            if at is not None and not acted and done > 0:
                acted = at(label)
        if time.monotonic() - start > limit:
            result["errors"].append("a call was not answered")
            got.append(None)
            return
        yield


got = []


def part_way(label):
    # Ticks of the stage `label` with some of its slowed parts done and, by
    # the counts of its later ticks, more still to come. A stage run in one
    # call is over at its first tick after the start.
    counts = seen.get(label, [])
    return sum(1 for c in counts if 0 < c < max(counts, default=0))


def script():
    setup_scene()
    yield

    # A. Each tool against itself run inline.
    rows = {}
    for tool, args, stages in TOOLS:
        prepare(tool)
        args = call_args(tool, args)
        expected = inline(tool, args)
        yield
        prepare(tool)
        task = post(tool, args)
        yield from answer(task)
        ticks = {label: part_way(label) for label in stages}
        actual = (got[0], list(sent), len(ran), list(resumed))
        yield
        rows[tool] = {
            "same": actual == expected, "status": (got[0] or {}).get("status"),
            "ticks_part_way": ticks, "frame": scene.frame_current,
            "reply": got[0], "inline": expected[0],
        }
    dh.record(
        "A_ticks_in_every_stage",
        all(v["same"] and v["status"] == "success"
            and min(v["ticks_part_way"].values()) >= 2
            and v["frame"] == CURRENT_FRAME for v in rows.values()),
        rows,
    )

    # B. Cancel.
    rows = {}
    for tool, args, stages in TOOLS:
        prepare(tool)

        def cancel(label, stage=stages[-1]):
            if label != stage:
                return False
            with bpy.context.temp_override(
                    window=bpy.context.window_manager.windows[0]):
                bpy.ops.solver.encode_cancel()
            return True

        task = post(tool, call_args(tool, args))
        yield from answer(task, at=cancel)
        rows[tool] = {"reply": got[0], "did": len(sent) + len(ran) + len(resumed),
                      "frame": scene.frame_current,
                      "active": progress.is_active()}
    dh.record(
        "B_cancel_sends_nothing",
        all((v["reply"] or {}).get("status") == "error"
            and "Canceled before" in v["reply"]["message"]
            and v["did"] == 0 and v["frame"] == CURRENT_FRAME
            and not v["active"] for v in rows.values()),
        rows,
    )

    # C. Refusals.
    rows = {}

    def drift(which):
        def set_hashes():
            hashes[which] = "another"
            with engine._lock:
                engine._state = replace(engine._state, **{which: "another"})
        return set_hashes

    cases = [("geometry raises", tool, args, ("geometry", 2), None)
             for tool, args, _ in TOOLS if tool != "update_params"]
    cases += [("params raises", "update_params", {}, ("params", 2), None),
              ("params raises", "transfer_data", {}, ("params", 2), None)]
    for which in ("server_data_hash", "server_param_hash"):
        for tool, args, _ in TOOLS:
            if tool.startswith("resume") or tool == "run_simulation":
                cases.append((which, tool, args, None, drift(which)))
    cases.append(("turned down", "run_simulation", {}, None, "refuse"))
    for name, tool, args, raises, setup in cases:
        replies = []
        for way in ("inline", "later"):
            prepare(tool)
            if setup == "refuse":
                refuse_run[0] = True
            elif setup is not None:
                setup()
            if raises is not None:
                fail_in[:] = list(raises)
            if way == "inline":
                replies.append(inline(tool, call_args(tool, args))[0])
            else:
                yield from answer(post(tool, call_args(tool, args)))
                replies.append(got[0])
            fail_in[0] = ""
            refuse_run[0] = False
            hashes.update(server_data_hash="", server_param_hash="")
            replies.append(len(sent) + len(resumed))
            facade.tick()
            yield
        rows["%s: %s" % (tool, name)] = {
            "inline": replies[0], "later": replies[2],
            "did": [replies[1], replies[3]], "frame": scene.frame_current}
    dh.record(
        "C_refusals_read_as_inline",
        all(v["inline"] == v["later"] and v["later"]["status"] == "error"
            and v["did"] == [0, 0] and v["frame"] == CURRENT_FRAME
            for v in rows.values()),
        rows,
    )

    # D. A call queued behind a staged one.
    prepare("transfer_data")
    first = post("transfer_data", {})
    second = post("get_remote_status", {})
    early = []

    def look(label):
        early.append(task_system.try_get_mcp_result(second)[0])
        early.append(task_system.mcp_task_pending(second))
        return True

    yield from answer(first, at=look)
    reply_first, uploads = got[0], len(sent)
    yield from answer(second)
    dh.record(
        "D_a_second_call_waits",
        early == [False, True] and reply_first["status"] == "success"
        and uploads == 1 and got[0]["status"] == "success",
        {"early": early, "first": reply_first, "second": got[0]},
    )

    # E. An edit between two slices.
    def move(label):
        bpy.data.objects["Grid1"].location.z += 0.25
        bpy.context.view_layer.update()
        return True

    rows = {}
    for tool, args, _ in TOOLS:
        prepare(tool)
        yield from answer(post(tool, call_args(tool, args)), at=move)
        rows[tool] = {"reply": got[0], "did": len(sent) + len(ran) + len(resumed)}
    dh.record(
        "E_edits_end_it",
        all((v["reply"] or {}).get("status") == "error"
            and "edited while preparing" in v["reply"]["message"]
            and v["did"] == 0 for v in rows.values()),
        rows,
    )

    # F. A file loaded while a call encodes.
    prepare("transfer_data")
    loaded = [False]

    def load(label):
        loaded[0] = True
        with bpy.context.temp_override(
                window=bpy.context.window_manager.windows[0]):
            bpy.ops.wm.open_mainfile(filepath=bpy.data.filepath)
        return True

    yield from answer(post("transfer_data", {}), at=load)
    reply = got[0]
    for _ in range(5):
        yield
    online()
    yield from answer(post("get_remote_status", {}))
    dh.record(
        "F_file_load_ends_it",
        loaded[0] and reply["status"] == "error" and not sent
        and not progress.is_active() and got[0]["status"] == "success",
        {"loaded": loaded[0], "reply": reply, "next": got[0]},
    )


def refusals():
    def read():
        yield from answer(post("get_latest_error", {}))
        latest = got[0]
        yield from answer(post("get_remote_status", {}))
        return {"latest": latest.get("prepare_refusal"),
                "has_errors": latest.get("has_errors"),
                "status": got[0].get("prepare_refusal"),
                "error": got[0].get("error")}

    def refuse():
        prepare("transfer_data")
        fail_in[:] = ["geometry", 2]
        yield from answer(post("transfer_data", {}))
        fail_in[0] = ""

    rows = {}
    online()
    yield from refuse()
    rows["refused"] = yield from read()
    # The next status answer of the server, which clears the error line.
    com.query()
    start = time.monotonic()
    while com.error and time.monotonic() - start < 10.0:
        facade.tick()
        yield
    rows["after_answer"] = yield from read()

    def cancel(label):
        with bpy.context.temp_override(
                window=bpy.context.window_manager.windows[0]):
            bpy.ops.solver.encode_cancel()
        return True

    prepare("transfer_data")
    yield from answer(post("transfer_data", {}), at=cancel)
    rows["cancelled"] = yield from read()
    yield from refuse()
    prepare("transfer_data")
    yield from answer(post("transfer_data", {}))
    rows["sent"] = yield from read()
    yield from refuse()
    with bpy.context.temp_override(
            window=bpy.context.window_manager.windows[0]):
        bpy.ops.wm.open_mainfile(filepath=bpy.data.filepath)
    for _ in range(5):
        yield
    online()
    rows["loaded"] = yield from read()

    def why(row):
        return "rig: refused in geometry" in (row["latest"] or "")

    dh.record(
        "G_refusal_outlasts_the_error_line",
        why(rows["refused"]) and why(rows["after_answer"])
        and rows["after_answer"]["has_errors"] is True
        and not rows["after_answer"]["error"]
        and rows["after_answer"]["status"] == rows["after_answer"]["latest"]
        and all(rows[k]["latest"] is None and rows[k]["status"] is None
                for k in ("cancelled", "sent", "loaded")),
        rows,
    )


def add_fluid_flow():
    import os
    import numpy as np
    import openvdb

    folder = os.path.join(PROBE_DIR, "staged_vdb")
    os.makedirs(folder, exist_ok=True)
    velocity = np.full((8, 8, 8, 3), 0.5, dtype=np.float32)
    grid = openvdb.Vec3SGrid()
    grid.name = "vel"
    grid.transform = openvdb.createLinearTransform(voxelSize=0.25)
    grid.copyFromArray(velocity)
    path = os.path.join(folder, "vel.vdb")
    openvdb.write(path, grids=[grid])
    volume = bpy.data.volumes.new("RigVel")
    volume.filepath = path
    volume.grids.load()
    volume.velocity_unit = "SECOND"
    holder = bpy.data.objects.new("RigVel", volume)
    bpy.context.scene.collection.objects.link(holder)
    with bpy.context.temp_override(
            window=bpy.context.window_manager.windows[0]):
        bpy.ops.object.effector_add(type="FLUID", location=(0.0, 0.0, 0.0))
    flow = bpy.context.object
    flow.name = "RigFlow"
    flow.field.source_object = holder
    bpy.context.view_layer.update()
    return flow


def volumes():
    def send(tool):
        prepare(tool)
        yield from answer(post(tool, {}))
        return got[0]

    online()
    rows = {}
    for tool in ("transfer_data", "update_params"):
        rows["without " + tool] = yield from send(tool)
    flow = add_fluid_flow()
    for tool in ("transfer_data", "update_params"):
        rows["with " + tool] = yield from send(tool)
    bpy.data.objects.remove(flow)
    rows["removed"] = yield from send("transfer_data")

    def lines(name):
        return (rows[name] or {}).get("fluid_volumes")

    dh.record(
        "H_fluid_volumes_name_what_was_sent",
        lines("without transfer_data") == []
        and lines("without update_params") == []
        and lines("removed") == []
        and all(len(lines(k) or []) == 1
                and lines(k)[0].startswith("Fluid Flow 'RigFlow': ")
                and "'RigVel'" in lines(k)[0]
                for k in ("with transfer_data", "with update_params")),
        rows,
    )


def whole():
    yield from script()
    yield from refusals()
    yield from volumes()


_steps = whole()


def DEFERRED():
    try:
        next(_steps)
        return 0.01
    except StopIteration:
        return None
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


# Registered as 3 scenarios (this one and ``bl_mcp_staged_tools_yield_part2`` and
# ``_part3``). Subtests A, B, C and E loop over the tools (or the refusal cases
# built from them): each scenario runs every 3rd one from its own position, so
# together they run every tool and case once. D and F do not loop and run in
# this one, the first.
SHARD = (0, 3)

_MINE = """def mine(items):
    return [x for j, x in enumerate(items) if j % <<N>> == <<I>>]


def script():"""


def build_driver(ctx: r.ScenarioContext, shard: tuple[int, int] = SHARD) -> str:
    body = _DRIVER_TEMPLATE
    for old, new in (
            ("    for tool, args, stages in TOOLS:", "    for tool, args, stages in mine(TOOLS):"),
            ("    for tool, args, _ in TOOLS:\n        prepare(tool)\n        yield from answer(",
             "    for tool, args, _ in mine(TOOLS):\n        prepare(tool)\n        yield from answer("),
            ("    for name, tool, args, raises, setup in cases:",
             "    for name, tool, args, raises, setup in mine(cases):")):
        assert old in body, old
        body = body.replace(old, new)
    assert body.count("def script():") == 1
    body = body.replace("def script():", _MINE.replace("<<N>>", str(shard[1])).replace("<<I>>", str(shard[0])), 1)
    if shard[0] != 0:
        # D and F, which do not loop over the tools, run in the first share.
        d0 = body.index("    # D. A call queued behind a staged one.")
        d1 = body.index("    # E. An edit between two slices.")
        body = body[:d0] + body[d1:]
        f0 = body.index("    # F. A file loaded while a call encodes.")
        f1 = body.index("def refusals():")
        body = body[:f0] + "\n\n" + body[f1:]
        # Nor do G and H, which are generators of their own after it.
        assert body.count("_steps = whole()") == 1
        body = body.replace("_steps = whole()", "_steps = script()")
    return body


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
