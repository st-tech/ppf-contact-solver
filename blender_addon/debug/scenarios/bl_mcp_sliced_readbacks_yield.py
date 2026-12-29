# File: scenarios/bl_mcp_sliced_readbacks_yield.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The interface keeps turning while an MCP tool reads the scene around the
# operator it runs.
#
# add_pin_keyframe and delete_pin_keyframes read every pinned curve for their
# reply (0.3 s and 0.6 s at 20k pinned), the repair tools measure every mesh
# before and after (0.2 s at two 100k meshes), and resnap_merge_pair,
# triangulate_degenerate_faces and bake_all_single_frame ran their whole
# operator inside the one call (2.9 s to re-snap 100k). Each of those stages is
# slowed here, one step at a time, and the event loop must tick between its
# steps.
#
# Subtests. "Inline" is the same handler called directly, which runs the whole
# of it inside the call; each case starts from the same file:
#   A. ticks_during_every_stage: each tool, the event loop seen to turn during
#      every run of each of its stages, with the reply and the scene of the
#      inline call, and one undo step.
#   B. a_cancel_in_the_first_read_writes_nothing.
#   C. a_cancel_in_the_last_read_keeps_what_was_done, with its undo step.
#   D. a_failing_read_reads_as_an_error, with its undo step.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

# Tools and mesh edits only; nothing is sent to a server.
BACKENDS = ("real",)

# The subject is Blender's event loop, which `--background` has none of.
NEEDS_EVENT_LOOP = True


_DRIVER_BODY = r"""
import os
import time

import numpy

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})


def imp(name):
    return __import__(pkg + name, fromlist=["_"])


dh = DriverHelpers(pkg, result)
task_system = imp(".mcp.task_system")
integration = imp(".mcp.integration")
undo_steps = imp(".mcp.undo_steps")
groups_m = imp(".models.groups")
stepped = imp(".core.stepped")
pc2 = imp(".core.pc2")
utils = imp(".core.utils")
pin_enc = imp(".core.encoder.pin")
cleaning_tools = imp(".mcp.handlers.mesh_cleaning")
repairs = imp(".ui.geometry_cleanup_ops")
snap = imp(".mesh_ops.snap_ops")
bake = imp(".ui.dynamics.bake_ops")

DELAY_S = 0.02
PARTS = 6
# A slice shorter than one part, however slow the machine redraws, so a stage
# of PARTS parts spans several slices and the delay can stay small.
stepped.MAX_BUDGET = stepped.SLOW_BUDGET = DELAY_S / 2

# Beats of a timer of its own: several slices can pass between two ticks of
# the driver.
beats = [0]


def beat():
    beats[0] += 1
    return 0.005


bpy.app.timers.register(beat, persistent=True)

# (stage, which run of it, the beat) of every slowed part.
log = []
runs = {}
# The stage run that acts, as (stage, run), and what it does.
hook = [None, None]


def part(stage, run):
    time.sleep(DELAY_S)
    log.append((stage, run, beats[0]))
    if hook[0] == (stage, run):
        hook[0] = None
        hook[1]()


def slow_steps(owner, attribute, stage):
    real = getattr(owner, attribute)

    def steps(*args, **kwargs):
        run = runs[stage] = runs.get(stage, 0) + 1
        for _ in range(PARTS):
            part(stage, run)
            yield
        return (yield from real(*args, **kwargs))
    setattr(owner, attribute, steps)


slow_steps(pin_enc, "_collect_pin_vertex_fcurve_frames_steps", "pin curves")
slow_steps(cleaning_tools, "surface_defect_steps", "measure")
slow_steps(repairs, "_degenerate_tessellation_offenders_steps", "rest shape")
slow_steps(snap, "_snap_point_steps", "snap points")

# Each object's pose is one step of the bake, so the parts are the objects.
_pose = bake._single_frame_pose


def slow_pose(*args, **kwargs):
    part("bake pose", 1)
    return _pose(*args, **kwargs)


bake._single_frame_pose = slow_pose

recorded = []
_record = undo_steps._record_undo_step


def record_step(tool):
    recorded.append(tool)
    _record(tool)


undo_steps._record_undo_step = record_step


def window_context():
    return bpy.context.temp_override(
        window=bpy.context.window_manager.windows[0])


def state():
    return groups_m.get_addon_data(bpy.context.scene).state


def grid(name, z):
    side = 7
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(
        [(x / 3 - 1, y / 3 - 1, 0.0) for y in range(side) for x in range(side)],
        [], [(y * side + x, y * side + x + 1, (y + 1) * side + x + 1,
              (y + 1) * side + x)
             for y in range(side - 1) for x in range(side - 1)])
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    obj.location.z = z
    bpy.context.scene.collection.objects.link(obj)
    return obj


def group_named(name):
    root = groups_m.get_addon_data(bpy.context.scene)
    for i in range(32):
        group = getattr(root, "object_group_%d" % i)
        if group.active and group.name == name:
            return group
    raise RuntimeError("no group " + name)


FILES = {}


def saved(kind):
    path = os.path.join(os.path.dirname(PROBE_DIR), "readbacks_%s.blend" % kind)
    bpy.ops.wm.save_as_mainfile(filepath=path)
    FILES[kind] = path


def empty():
    bpy.ops.wm.read_homefile(use_factory_startup=True)
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)


def build_scene():
    empty()
    sheet = grid("Sheet", 0.0)
    # One face wound against its neighbors, for the normals repair.
    sheet.data.polygons[10].flip()
    sheet.data.update()
    grid("Sheet2", 0.05)
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add("Sheet")
    cloth.add("Sheet2")
    vg = sheet.vertex_groups.new(name="pin")
    vg.add(list(range(len(sheet.data.vertices))), 1.0, "REPLACE")
    cloth.create_pin("Sheet", "pin")
    # One quad with a corner on the line between its neighbors.
    mesh = bpy.data.meshes.new("Flat")
    mesh.from_pydata([(3, 0, 0), (4, 0, 0), (5, 0, 0), (4, 1, 0)], [],
                     [(0, 1, 2, 3)])
    mesh.update()
    flat = bpy.data.objects.new("Flat", mesh)
    bpy.context.scene.collection.objects.link(flat)
    cloth.add("Flat")
    saved("tools")


def build_bake():
    empty()
    saved("bake")
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    for i in range(PARTS):
        mesh = bpy.data.meshes.new("M%d" % i)
        mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [],
                         [(0, 1, 2, 3)])
        mesh.update()
        obj = bpy.data.objects.new("M%d" % i, mesh)
        obj.location = (2 * i, 0, 0)
        bpy.context.scene.collection.objects.link(obj)
        cloth.add(obj.name)
        rest = numpy.array([v.co for v in mesh.vertices], dtype=numpy.float32)
        path = pc2.get_pc2_path(pc2.object_pc2_key(obj))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        pc2.write_pc2(path, [rest + numpy.float32(0.1 * (f + 1) + i)
                             for f in range(3)])
        pc2.setup_mesh_cache_modifier(obj, path, frame_start=1)
    bpy.context.scene.frame_end = 3
    bpy.context.scene.frame_set(2)
    bpy.ops.wm.save_mainfile()


# The bake deletes the caches the saved file names.
CACHES = {}


def keep_caches():
    for obj in bpy.data.objects:
        path = pc2.get_pc2_path(pc2.object_pc2_key_readonly(obj))
        with open(path, "rb") as handle:
            CACHES[path] = handle.read()


def restore_caches():
    for path, data in CACHES.items():
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as handle:
            handle.write(data)


def load(kind):
    if kind == "bake":
        restore_caches()
    with window_context():
        bpy.ops.wm.open_mainfile(filepath=FILES[kind])


def digest():
    out = {}
    for obj in sorted(bpy.data.objects, key=lambda o: o.name):
        mesh = obj.data
        out[obj.name] = (
            tuple(tuple(round(c, 5) for c in v.co) for v in mesh.vertices),
            tuple(tuple(p.vertices) for p in mesh.polygons),
            len(utils.get_id_fcurves(mesh)),
            tuple(m.name for m in obj.modifiers),
        )
    out["pairs"] = [(p.object_a, p.object_b, p.cross_stitch_json)
                    for p in state().merge_pairs]
    out["members"] = sorted(a.name for a in group_named("Cloth").assigned_objects)
    return out


def pin_args():
    return {"group_uuid": group_named("Cloth").uuid,
            "vertex_group_identifier": "Sheet::pin"}


def inline(tool, args):
    with window_context():
        return integration.get_integrated_handlers()[tool](args)


def keyed():
    reply = inline("add_pin_keyframe", pin_args())
    assert reply["status"] == "success", reply


def snapped():
    reply = inline("snap_to_vertices", {"object_a": "Sheet2", "object_b": "Sheet"})
    assert reply["status"] == "success", reply
    bpy.data.objects["Sheet2"].location.z += 0.2
    bpy.context.view_layer.update()


# tool -> (file, what to do to it first, arguments, the runs of its stages)
CASES = {
    "add_pin_keyframe": ("tools", None, pin_args, [("pin curves", 1)]),
    "delete_pin_keyframes": (
        "tools", keyed, pin_args, [("pin curves", 1), ("pin curves", 2)]),
    "recalculate_normals_outside": (
        "tools", None, lambda: {"object_names": ["Sheet", "Sheet2"]},
        [("measure", 1), ("measure", 3)]),
    "resnap_merge_pair": (
        "tools", snapped, lambda: {"object_a": "Sheet2", "object_b": "Sheet"},
        [("snap points", 1), ("snap points", 2)]),
    # The first read of the rest shapes decides a refusal, before the
    # operator is pressed; the operator's two and the reply's follow.
    "triangulate_degenerate_faces": (
        "tools", None, lambda: {},
        [("rest shape", 2), ("rest shape", 3), ("rest shape", 4)]),
    "bake_all_single_frame": ("bake", None, lambda: {}, [("bake pose", 1)]),
}


def start(tool):
    kind, setup, args, _stages = CASES[tool]
    load(kind)
    if setup is not None:
        setup()
    return args()


got = []


def answer(task, limit=30.0):
    start_time = time.monotonic()
    got.clear()
    while True:
        task_system.process_mcp_tasks(deferrable=True)
        found, reply = task_system.try_get_mcp_result(task)
        if found:
            got.append(reply)
            return
        if dropped[0] and idle():
            got.append(None)
            return
        if time.monotonic() - start_time > limit:
            result["errors"].append("a call was not answered")
            got.append(None)
            return
        yield


dropped = [False]


def idle():
    return (not stepped.running_label() and task_system._answering is None
            and not task_system._mcp_task_queue)


def post(tool, args):
    log.clear()
    runs.clear()
    recorded.clear()
    dropped[0] = False
    return task_system.post_mcp_task(tool, args)


def seen(stage, run):
    return [at for s, n, at in log if (s, n) == (stage, run)]


def script():
    build_scene()
    yield
    build_bake()
    keep_caches()
    yield

    rows = {}
    for tool, (_kind, _setup, _args, stages) in CASES.items():
        args = start(tool)
        yield
        runs.clear()
        log.clear()
        expected = inline(tool, args)
        after_inline = digest()
        args = start(tool)
        for _ in range(3):
            yield
        yield from answer(post(tool, args))
        spread = {"%s #%d" % stage: seen(*stage) for stage in stages}
        rows[tool] = {
            "reply": str(got[0])[:200], "same_reply": got[0] == expected,
            "ok": bool(got[0]) and got[0]["status"] == "success",
            "same_scene": digest() == after_inline, "beats": spread,
            "yields": all(len(set(at)) >= 2 and len(at) >= 3
                          for at in spread.values()),
            "steps": list(recorded), "idle": idle(),
        }
    dh.record(
        "A_ticks_during_every_stage",
        all(v["ok"] and v["same_reply"] and v["same_scene"] and v["yields"]
            and v["idle"] and v["steps"] == [tool] for tool, v in rows.items()),
        rows,
    )

    def cancel_at(tool, stage):
        args = start(tool)
        before = digest()
        yield
        task = post(tool, args)

        def cancel():
            dropped[0] = True
            task_system.cancel_mcp_task(task)

        hook[:] = [stage, cancel]
        yield from answer(task)
        return {"reached": hook[0] is None, "unchanged": digest() == before,
                "steps": list(recorded), "idle": idle()}

    first = yield from cancel_at("delete_pin_keyframes", ("pin curves", 1))
    dh.record(
        "B_a_cancel_in_the_first_read_writes_nothing",
        first["reached"] and first["unchanged"] and not first["steps"]
        and first["idle"], first,
    )
    last = yield from cancel_at("delete_pin_keyframes", ("pin curves", 2))
    dh.record(
        "C_a_cancel_in_the_last_read_keeps_what_was_done",
        last["reached"] and not last["unchanged"]
        and last["steps"] == ["delete_pin_keyframes"] and last["idle"], last,
    )

    args = start("add_pin_keyframe")
    before = digest()
    yield

    def fail():
        raise OSError("rig: refused part way")

    task = post("add_pin_keyframe", args)
    hook[:] = [("pin curves", 1), fail]
    yield from answer(task)
    reply = got[0]
    dh.record(
        "D_a_failing_read_reads_as_an_error",
        bool(reply) and reply["status"] == "error"
        and "rig: refused part way" in reply["message"]
        and digest() != before and recorded == ["add_pin_keyframe"] and idle(),
        {"reply": str(reply)[:400], "steps": list(recorded)},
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
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
