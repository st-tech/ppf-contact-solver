# File: scenarios/bl_check_start_pose_slides_yields.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The interface keeps turning while check_start_pose measures what slides.
#
# The tape round the body was laid after the check's slices, inside one call.
# Each height is slowed here.
#
#   A. tool_yields: the event loop ticks while heights are measured, and the
#      reply is that of the call made directly.
#   B. a_cancelled_call_marks_nothing.
#   C. a_failure_reads_as_the_call_did.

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
import math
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
girth = imp(".core.girth")
task_system = imp(".mcp.task_system")
integration = imp(".mcp.integration")

DELAY_S = 0.02
# A slice shorter than one delay, so that each delayed piece ends a slice.
stepped.MAX_BUDGET = stepped.SLOW_BUDGET = DELAY_S / 2
# The stage running now, for the ticks to be counted against.
stage = [""]
ticks = {}


real_girth = girth._girth


def slow_girth(*args):
    stage[0] = "slides"
    time.sleep(DELAY_S)
    return real_girth(*args)


girth._girth = slow_girth

def tick():
    if stepped.running_label():
        ticks[stage[0]] = ticks.get(stage[0], 0) + 1


def window_context():
    return bpy.context.temp_override(
        window=bpy.context.window_manager.windows[0])


WAIST, HIP, WAIST_Z, HIP_Z = 0.10, 0.16, 1.0, 0.8
SIDES, ROWS = 12, 10


def link(name, verts, faces):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    return obj


def figure():
    # Narrow at the waist, straight below the hip.
    levels = [(0.0, HIP), (HIP_Z, HIP), (WAIST_Z, WAIST), (1.1, 0.12), (1.5, 0.12)]
    n = 48
    verts = [(ra * math.cos(2 * math.pi * k / n), ra * math.sin(2 * math.pi * k / n), z) for z, ra in levels for k in range(n)]
    faces = [(i * n + k, i * n + (k + 1) % n, (i + 1) * n + (k + 1) % n, (i + 1) * n + k)
             for i in range(len(levels) - 1) for k in range(n)]
    faces += [tuple(range(n))[::-1], tuple(range((len(levels) - 1) * n, len(levels) * n))]
    return link("Figure", verts, faces)


def half(name, side, waist, apart=0.0015):
    # Half a skirt, from its waist down to its hem.
    verts = []
    for i in range(ROWS + 1):
        z = WAIST_Z - 0.4 * i / ROWS
        ra = waist + 0.10 * min(1.0, i / 4)
        for k in range(SIDES + 1):
            t = math.pi * k / SIDES
            verts.append((side * ra * math.cos(t), side * (ra * math.sin(t) + apart / 2), z))
    at = lambda i, k: i * (SIDES + 1) + k
    faces = [(at(i, k), at(i + 1, k), at(i + 1, k + 1), at(i, k + 1)) for i in range(ROWS) for k in range(SIDES)]
    return link(name, verts, faces)


TOP = list(range(SIDES + 1))
HEM = [ROWS * (SIDES + 1) + k for k in range(SIDES + 1)]
RIGHT = [i * (SIDES + 1) for i in range(ROWS + 1)]
LEFT = [i * (SIDES + 1) + SIDES for i in range(ROWS + 1)]


def skirt(waist, apart=0.0015):
    for name in ("Front", "Back"):
        obj = bpy.data.objects.get(name)
        if obj is not None:
            cloth.remove(name)
            bpy.data.objects.remove(obj)
    pair = half("Front", 1, waist, apart), half("Back", -1, waist, apart)
    for obj in pair:
        cloth.add(obj.name)
    bpy.context.view_layer.update()
    dh.api.solver.sew_seam("Front", RIGHT, "Back", LEFT, weld=True)
    dh.api.solver.sew_seam("Front", LEFT, "Back", RIGHT, weld=True)
    return pair


def build_scene():
    global scene, cloth
    scene = bpy.context.scene
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    figure()
    dh.api.solver.create_group("Body", "STATIC").add("Figure")
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    skirt(0.12)
    bpy.context.scene.frame_set(bpy.context.scene.frame_start)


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


def forget():
    girth._ways.clear()
    marks.clear()
    ticks.clear()


def script():
    build_scene()
    yield
    forget()
    direct = inline()
    forget()
    yield from answer(task_system.post_mcp_task("check_start_pose", {}))
    seen = dict(ticks)
    dh.record(
        "A_tool_yields",
        got[0] == direct and direct["status"] == "success" and len(direct["slides"]) == 1
        and seen.get("slides", 0) >= 5,
        {"ticks": seen, "same": got[0] == direct, "reply": str(got[0])[:300]},
    )

    forget()
    stage[0] = ""
    task = task_system.post_mcp_task("check_start_pose", {})
    yield from answer(task, at=lambda: task_system.cancel_mcp_task(task),
                      dropped=True)
    dh.record(
        "B_a_cancelled_call_marks_nothing",
        got[0] is None and stage[0] == "slides" and not marks.records() and not stepped.running_label(),
        {"reply": str(got[0])[:200], "marks": len(marks.records()), "stage": stage[0]},
    )

    def broken(*_args):
        raise OSError("rig: broke part way")

    forget()
    girth._girth = broken
    direct = inline()
    forget()
    yield from answer(task_system.post_mcp_task("check_start_pose", {}))
    want = {"status": "error",
            "message": "check_start_pose failed: rig: broke part way"}
    dh.record(
        "C_a_failure_reads_as_the_call_did",
        got[0] == direct == want,
        {"reply": str(got[0])[:300], "direct": str(direct)[:300]},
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
