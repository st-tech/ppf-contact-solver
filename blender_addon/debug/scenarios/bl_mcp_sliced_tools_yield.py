# File: scenarios/bl_mcp_sliced_tools_yield.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The interface keeps turning while an MCP tool runs a sliced operator.
#
# scan_meshes, the mesh repairs, resolve_intersections, snap_to_vertices and
# add_pin_keyframe pressed their operator inside the one call the task pump
# made, so the interface stood still for the whole of it (3.6 s to key 20k
# pinned vertices, 1.6 s to snap 100k). The pump now lets the operator run its
# slices from its modal and answers when the run ends. The operators' steps
# are slowed here, and the event loop must tick while a run is part done.
#
# Subtests. "Inline" is the same handler called directly, which runs the
# operator inside the call as before; each case starts from the same file:
#   A. ticks_while_running: each tool, with ticks part way, the reply and the
#      scene of the inline call, and one undo step where it edits.
#   B. a_second_call_waits.
#   C. a_cancelled_call_writes_nothing: the client's cancel ends the run.
#   D. a_refusal_reads_as_inline: an ERROR the steps report part way, and a
#      step that raises, answer as the inline call does, with nothing written.
#      A raise carries the traceback; the frames above the operator's own are
#      those of whichever ran it, a drain or the modal.
#   E. a_file_load_ends_it: the call is answered and the queue freed.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

# Tools and mesh edits only; nothing is sent to a server.
BACKENDS = ("real",)

# The subject is Blender's event loop, which `--background` has none of.
NEEDS_EVENT_LOOP = True


_DRIVER_BODY = r"""
import time
import traceback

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
cleaning = imp(".mesh_ops.cleaning_ops")
snap = imp(".mesh_ops.snap_ops")
pin_ops = imp(".ui.dynamics.pin_ops")
rigid = imp(".mesh_ops.intersection_ops")

DELAY_S = 0.02
PARTS = 4
# A slice shorter than one part, however slow the machine redraws, so a run of
# PARTS parts spans several slices and the delay can stay small.
stepped.MAX_BUDGET = stepped.SLOW_BUDGET = DELAY_S / 2
# How many slowed parts have run, and, when not None, after how many of the
# next ones a part raises, and what.
parts = [0]
failing = [None, None]


def slowed(real):
    def steps(*args, **kwargs):
        for _ in range(PARTS):
            if failing[0] is not None:
                if not failing[0]:
                    failing[0] = None
                    raise failing[1]("rig: refused part way")
                failing[0] -= 1
            time.sleep(DELAY_S)
            parts[0] += 1
            yield
        return (yield from real(*args, **kwargs))
    return steps


cleaning.scan_object_steps = slowed(cleaning.scan_object_steps)
cleaning.MESH_OT_PPFRecalcNormals.repair_steps = slowed(
    cleaning.MESH_OT_PPFRecalcNormals.repair_steps)
snap._snap_point_steps = slowed(snap._snap_point_steps)
pin_ops._linear_fcurve_steps = slowed(pin_ops._linear_fcurve_steps)
rigid.run_rigid_steps = slowed(rigid.run_rigid_steps)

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


def build_scene():
    dh.reset_scene_to_pinned_plane(name="Spare")
    bpy.data.objects.remove(bpy.data.objects["Spare"])
    dh.save_blend(PROBE_DIR, "mcp_sliced.blend")
    made = []
    for name, z in (("Sheet", 0.0), ("Sheet2", 0.05)):
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=8, y_subdivisions=8,
                                        location=(0.0, 0.0, z))
        obj = bpy.context.active_object
        obj.name = name
        made.append(obj)
    # One face wound against its neighbors, for the normals repair.
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(made[0].data)
    bm.faces.ensure_lookup_table()
    bm.faces[10].normal_flip()
    bm.to_mesh(made[0].data)
    bm.free()
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add("Sheet")
    cloth.add("Sheet2")
    vg = made[0].vertex_groups.new(name="pin")
    vg.add(list(range(len(made[0].data.vertices))), 1.0, "REPLACE")
    cloth.create_pin("Sheet", "pin")
    solid = dh.api.solver.create_group("Solid", "SOLID")
    for name, x in (("Cube", 4.0), ("Cube2", 5.5)):
        bpy.ops.mesh.primitive_cube_add(location=(x, 0.0, 0.0))
        bpy.context.active_object.name = name
        solid.add(name)
    bpy.ops.wm.save_mainfile()


def load():
    with window_context():
        bpy.ops.wm.open_mainfile(filepath=bpy.data.filepath)


def digest():
    out = {}
    for name in ("Sheet", "Sheet2", "Cube", "Cube2"):
        obj = bpy.data.objects[name]
        mesh = obj.data
        action = mesh.animation_data.action if mesh.animation_data else None
        out[name] = (
            tuple(round(c, 5) for c in obj.location),
            tuple(tuple(round(c, 5) for c in v.co) for v in mesh.vertices),
            tuple(tuple(p.vertices) for p in mesh.polygons),
            0 if action is None else len(undo_steps_curves(mesh)),
        )
    out["pairs"] = [(p.object_a, p.object_b, p.cross_stitch_json)
                    for p in state().merge_pairs]
    return out


def undo_steps_curves(mesh):
    return imp(".core.utils").get_id_fcurves(mesh)


def group_uuid():
    root = groups_m.get_addon_data(bpy.context.scene)
    for i in range(32):
        group = getattr(root, "object_group_%d" % i)
        if group.active and group.name == "Cloth":
            return group.uuid
    raise RuntimeError("no Cloth group")


TOOLS = {
    "scan_meshes": lambda: {"object_names": ["Sheet", "Sheet2"]},
    "recalculate_normals_outside": lambda: {"object_names": ["Sheet", "Sheet2"]},
    "resolve_intersections": lambda: {},
    "snap_to_vertices": lambda: {"object_a": "Sheet2", "object_b": "Sheet"},
    "add_pin_keyframe": lambda: {
        "group_uuid": group_uuid(), "vertex_group_identifier": "Sheet::pin"},
}


def inline(tool):
    with window_context():
        return integration.get_integrated_handlers()[tool](TOOLS[tool]())


got = []


def answer(task, at=None, limit=30.0, dropped=False):
    # Tick until *task* is answered. ``at()`` acts once, at the first tick
    # with a run part done. Leaves in ``got`` the reply and the number of
    # ticks that found a run part done. A *dropped* call, one its client
    # cancels, has no reply: it ends when the queue is free.
    start = time.monotonic()
    part_way = 0
    acted = False
    got.clear()
    while True:
        task_system.process_mcp_tasks(deferrable=True)
        found, reply = task_system.try_get_mcp_result(task)
        if found:
            got.extend((reply, part_way))
            return
        if stepped.running_label() and parts[0] > 0:
            part_way += 1
            if at is not None and not acted:
                acted = True
                at()
        if dropped and acted and idle():
            got.extend((None, part_way))
            return
        if time.monotonic() - start > limit:
            result["errors"].append("a call was not answered")
            got.extend((None, part_way))
            return
        yield


def post(tool):
    parts[0] = 0
    return task_system.post_mcp_task(tool, TOOLS[tool]())


def idle():
    return (not stepped.running_label() and task_system._answering is None
            and not task_system._mcp_task_queue)


def script():
    build_scene()
    yield
    load()
    yield
    start = digest()

    rows = {}
    for tool in TOOLS:
        load()
        yield
        expected = inline(tool)
        after_inline = digest()
        load()
        for _ in range(3):
            yield
        recorded.clear()
        yield from answer(post(tool))
        reply, part_way = got
        row = {
            "reply": reply, "inline": expected, "part_way": part_way,
            "same_reply": reply == expected,
            "same_scene": digest() == after_inline,
            "edits": after_inline != start, "steps": list(recorded),
            "idle": idle(),
        }
        if row["edits"]:
            with window_context():
                bpy.ops.ed.undo()
            yield
            row["undone"] = digest() == start
        rows[tool] = row
    dh.record(
        "A_ticks_while_running",
        all(v["same_reply"] and v["same_scene"] and v["idle"]
            and v["reply"]["status"] == "success" and v["part_way"] >= 2
            and v["steps"] == ([] if tool == "scan_meshes" else [tool])
            and v.get("undone", True) for tool, v in rows.items())
        and all(rows[t]["edits"] for t in (
            "recalculate_normals_outside", "snap_to_vertices",
            "add_pin_keyframe", "resolve_intersections")),
        {t: dict(v, reply=None, inline=None, message=str(v["reply"])[:300])
         for t, v in rows.items()},
    )

    # B. A call queued behind a running one.
    load()
    yield
    first = post("add_pin_keyframe")
    second = task_system.post_mcp_task("get_scene_info", {})
    early = []

    def look():
        early.append(task_system.try_get_mcp_result(second)[0])
        early.append(task_system.mcp_task_pending(second))

    yield from answer(first, at=look)
    reply_first = got[0]
    yield from answer(second)
    dh.record(
        "B_a_second_call_waits",
        early == [False, True] and reply_first["status"] == "success"
        and got[0]["status"] == "success",
        {"early": early, "first": str(reply_first)[:200], "second": str(got[0])[:200]},
    )

    # C. The client cancels.
    rows = {}
    for tool in TOOLS:
        load()
        yield
        recorded.clear()
        task = post(tool)
        yield from answer(task, at=lambda: task_system.cancel_mcp_task(task),
                          dropped=True)
        rows[tool] = {
            "part_way": got[1], "idle": idle(), "unchanged": digest() == start,
            "replied": task_system.try_get_mcp_result(task)[0] or got[0] is not None,
            "steps": list(recorded),
        }
    dh.record(
        "C_a_cancelled_call_writes_nothing",
        all(v["part_way"] >= 1 and v["idle"] and v["unchanged"]
            and not v["replied"] and not v["steps"] for v in rows.values()),
        rows,
    )

    # D. Refusals part way.
    rows = {}
    for name, tool, kind in (("error report", "scan_meshes", ValueError),
                             ("raise", "recalculate_normals_outside", OSError),
                             ("raise", "add_pin_keyframe", OSError)):
        load()
        yield
        failing[:] = [2, kind]
        expected = inline(tool)
        load()
        yield
        recorded.clear()
        failing[:] = [2, kind]
        yield from answer(post(tool))
        failing[0] = None
        rows[tool] = {"reply": got[0], "inline": expected,
                      "part_way": got[1], "unchanged": digest() == start,
                      "steps": list(recorded), "idle": idle(), "case": name}
    # The snap's own refusal, reported after its first slice.
    load()
    yield
    yield from answer(
        post("snap_to_vertices"),
        at=lambda: bpy.context.scene.frame_set(bpy.context.scene.frame_current + 1))
    rows["frame changed"] = {
        "reply": got[0], "part_way": got[1], "idle": idle(),
        "unchanged": digest() == start, "steps": list(recorded), "case": "frame"}

    def operator_text(reply):
        # The message without the frames of what ran the operator's steps.
        kept, dropping = [], False
        for line in str(reply["message"]).split("\n"):
            if line.startswith('  File "'):
                path = line.split('"')[1].replace("\\", "/")
                dropping = path.endswith((
                    "/core/availability.py", "/core/stepped.py",
                    "/core/stepped_op.py"))
            elif not line.startswith("    "):
                dropping = False
            if not dropping:
                kept.append(line)
        return "\n".join(kept)

    def reads(row):
        reply = row["reply"] or {}
        if reply.get("status") != "error":
            return False
        if row["case"] == "error report":
            return reply == row["inline"] and "rig: refused part way" in reply["message"]
        if row["case"] == "frame":
            return "frame changed" in reply["message"]
        text = operator_text(reply)
        return (text == operator_text(row["inline"])
                and "Python: Traceback" in text
                and "OSError: rig: refused part way" in text
                and "/mcp/handlers/" in text.split("Location: ")[-1].replace(
                    "\\", "/"))

    dh.record(
        "D_a_refusal_reads_as_inline",
        all(reads(v) and v["part_way"] >= 1 and v["unchanged"] and v["idle"]
            and not v["steps"] for v in rows.values()),
        rows,
    )

    # E. A file loaded while a run is under way.
    load()
    yield
    yield from answer(post("snap_to_vertices"), at=load)
    reply = got[0]
    for _ in range(5):
        yield
    left = idle()
    yield from answer(task_system.post_mcp_task("get_scene_info", {}))
    dh.record(
        "E_a_file_load_ends_it",
        bool(reply) and reply["status"] == "error" and left
        and got[0]["status"] == "success" and digest() == start,
        {"reply": reply, "idle": left, "next": str(got[0])[:200]},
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
