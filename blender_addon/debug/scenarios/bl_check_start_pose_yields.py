# File: scenarios/bl_check_start_pose_yields.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The interface keeps turning while the start pose is checked.
#
# Check Start Pose read every piece and judged every triangle pair inside one
# call (39 s on 160k triangles), so Blender stood still for the whole of it.
# Each stage is slowed here: reading the pieces, the edge lengths against the
# pattern, the Strain Limit and the triangle pairs, the last three on a worker
# thread.
#
#   A. button_yields: the button goes modal, the event loop ticks during every
#      stage, and the report and marks are those of one call.
#   B. tool_yields: the MCP tool does too, and replies as the call made
#      directly does.
#   C. a_cancelled_call_marks_nothing.
#   D. a_refusal_reads_as_inline: a refusal from the reading stage.
#   E. a_failure_reads_as_the_call_did: an exception part way, from either
#      path, answers with its own words, not those bpy.ops puts around it.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True
# Nothing is sent to a server.
BACKENDS = ("real",)
# The subject is Blender's event loop, which `--background` has none of.
NEEDS_EVENT_LOOP = True


_DRIVER_BODY = r"""
import json
import time

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})


def imp(name):
    return __import__(pkg + name, fromlist=["_"])


dh = DriverHelpers(pkg, result)
check = imp(".core.start_check")
marks = imp(".core.start_marks")
stepped = imp(".core.stepped")
pattern = imp(".core.pattern")
task_system = imp(".mcp.task_system")
integration = imp(".mcp.integration")

DELAY_S = 0.1
# A slice shorter than one delay, so that each delayed piece ends a slice.
stepped.MAX_BUDGET = stepped.SLOW_BUDGET = DELAY_S / 2
# The stage running now, for the ticks to be counted against.
stage = [""]
ticks = {}


def slowed(name, real, delay):
    def run(*args, **kwargs):
        stage[0] = name
        time.sleep(delay)
        return real(*args, **kwargs)
    return run


marks.signature = slowed("pieces", marks.signature, DELAY_S)
pattern.edge_stretch = slowed("pattern", pattern.edge_stretch, 4 * DELAY_S)
check.rest_stretch = slowed("strain", check.rest_stretch, 4 * DELAY_S)
check.candidate_pairs = slowed("pairs", check.candidate_pairs, 4 * DELAY_S)


def tick():
    if stepped.running_label():
        ticks[stage[0]] = ticks.get(stage[0], 0) + 1


def window_context():
    return bpy.context.temp_override(
        window=bpy.context.window_manager.windows[0])


def build_scene():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    for i in range(3):
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=24, y_subdivisions=24,
                                        location=(0.0, 0.0, 0.0005 * i))
        obj = bpy.context.active_object
        obj.name = "Sheet%d" % i
        cloth.add(obj.name)
        # The second sheet crosses the others.
        obj.rotation_euler.x = 0.01 if i == 1 else 0.0
    # A flat pattern from the grid's own UVs, stretched past the limit.
    group_uuid = cloth.uuid
    for i in range(3):
        dh.api.solver.set_rest_shape_source(
            group_uuid=group_uuid, object_name="Sheet%d" % i,
            source="UV_PATTERN", pattern_scale=0.3)
    cloth.param.enable_strain_limit = True
    cloth.param.strain_limit_percent = 5.0
    bpy.context.view_layer.update()
    bpy.context.scene.frame_set(bpy.context.scene.frame_start)


def found(report):
    return json.dumps([report, marks.records()], sort_keys=True)


def wait(limit=60.0):
    start = time.monotonic()
    while True:
        tick()
        if not stepped.running_label():
            return
        if time.monotonic() - start > limit:
            result["errors"].append("the run did not end")
            return
        yield


got = []


def answer(task, at=None, dropped=False, limit=60.0):
    start = time.monotonic()
    acted = False
    got.clear()
    while True:
        task_system.process_mcp_tasks(deferrable=True)
        done, reply = task_system.try_get_mcp_result(task)
        if done:
            got.append(reply)
            return
        tick()
        if at is not None and not acted and stepped.running_label():
            acted = True
            at()
        if dropped and acted and not stepped.running_label():
            got.append(None)
            return
        if time.monotonic() - start > limit:
            result["errors"].append("a call was not answered")
            got.append(None)
            return
        yield


def inline():
    with window_context():
        return integration.get_integrated_handlers()["check_start_pose"]({})


def script():
    build_scene()
    yield
    expected = check.check_start_pose(bpy.context)
    want = found(expected)
    faults = (expected["crossing_pairs_total"] + expected["too_close_pairs_total"],
              len(expected["over_strain"]), len(expected["off_pattern"]))

    marks.clear()
    ticks.clear()
    with window_context():
        returned = bpy.ops.solver.check_start_pose("INVOKE_DEFAULT")
    yield from wait()
    seen = dict(ticks)
    dh.record(
        "A_button_yields",
        returned == {"RUNNING_MODAL"} and all(n > 0 for n in faults)
        and all(seen.get(s, 0) >= 2 for s in ("pieces", "pattern", "strain", "pairs"))
        and found(getattr(check, "last_report", {})) == want,
        {"returned": str(returned), "ticks": seen, "faults": faults,
         "same": found(getattr(check, "last_report", {})) == want},
    )

    marks.clear()
    direct = inline()
    marks.clear()
    ticks.clear()
    yield from answer(task_system.post_mcp_task("check_start_pose", {}))
    seen = dict(ticks)
    dh.record(
        "B_tool_yields",
        got[0] == direct and direct["status"] == "success"
        and all(seen.get(s, 0) >= 2 for s in ("pieces", "pattern", "strain", "pairs")),
        {"ticks": seen, "same": got[0] == direct, "reply": str(got[0])[:300]},
    )

    marks.clear()
    task = task_system.post_mcp_task("check_start_pose", {})
    yield from answer(task, at=lambda: task_system.cancel_mcp_task(task),
                      dropped=True)
    dh.record(
        "C_a_cancelled_call_marks_nothing",
        got[0] is None and not marks.records() and not stepped.running_label(),
        {"reply": str(got[0])[:200], "marks": len(marks.records())},
    )

    bpy.context.scene.frame_set(bpy.context.scene.frame_start + 1)
    direct = inline()
    yield from answer(task_system.post_mcp_task("check_start_pose", {}))
    dh.record(
        "D_a_refusal_reads_as_inline",
        got[0] == direct and direct["status"] == "error"
        and "Go to frame" in direct["message"],
        {"reply": str(got[0])[:300], "direct": str(direct)[:300]},
    )

    bpy.context.scene.frame_set(bpy.context.scene.frame_start)

    def broken(*_args):
        stage[0] = "strain"
        raise OSError("rig: broke part way")

    check.rest_stretch = broken
    direct = inline()
    ticks.clear()
    yield from answer(task_system.post_mcp_task("check_start_pose", {}))
    want = {"status": "error",
            "message": "check_start_pose failed: rig: broke part way"}
    dh.record(
        "E_a_failure_reads_as_the_call_did",
        got[0] == direct == want and ticks.get("pieces", 0) >= 2,
        {"reply": str(got[0])[:300], "direct": str(direct)[:300], "ticks": ticks},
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
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 120.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
