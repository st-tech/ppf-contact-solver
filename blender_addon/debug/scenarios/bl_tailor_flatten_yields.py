# File: scenarios/bl_tailor_flatten_yields.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The interface keeps turning while a piece is laid flat.
#
# Flatten to Pattern did all its work inside one call (56 s on 40k vertices). Its
# stages run on a worker thread: the order the vertices are taken in, the two systems
# that are taken apart, and the rounds. Here each waits for the event loop to turn
# twice, however slow the machine; in one call it never would, and the wait gives up.
#
#   A. button_yields: the button goes modal, the event loop ticks during every stage,
#      and the UV map is the one of one call.
#   B. tool_yields: the MCP tool does too, for a piece that is not the active one, and
#      replies as the call made directly does.
#   C. a_canceled_run_writes_nothing.
#   D. a_refusal_reads_as_inline: one of the reading and one of the maths, which comes
#      part way. Neither makes a UV map.
#   E. a_failure_reads_as_the_call_did: an exception part way answers with its own
#      words, and the button works after it.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True
# Nothing is sent to a server.
BACKENDS = ("real",)
# The subject is Blender's event loop, which `--background` has none of.
NEEDS_EVENT_LOOP = True


_DRIVER_BODY = r"""
import time

import numpy as np

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})


def imp(name):
    return __import__(pkg + name, fromlist=["_"])


dh = DriverHelpers(pkg, result)
maths = imp(".core.flatten")
ops = imp(".mesh_ops.flatten_ops")
stepped = imp(".core.stepped")
task_system = imp(".mcp.task_system")
integration = imp(".mcp.integration")

STAGES = ("order", "systems", "rounds")
TURNS = 2
stage = [""]
ticks = {}
# The stages still to be waited in; empty for a call made directly.
awaited = set()


def held(name, real):
    def run(*args, **kwargs):
        stage[0] = name
        if name in awaited:
            end = time.monotonic() + 5.0
            while ticks.get(name, 0) < TURNS and time.monotonic() < end:
                time.sleep(0.005)
            awaited.discard(name)
        return real(*args, **kwargs)
    return run


def hold_stages():
    maths._levels = held("order", maths._levels)
    maths._laplacian = held("systems", maths._laplacian)
    maths._Direct.solve = held("rounds", maths._Direct.solve)


def watch():
    ticks.clear()
    stage[0] = ""
    awaited.update(STAGES)


def tick():
    if stepped.running_label():
        ticks[stage[0]] = ticks.get(stage[0], 0) + 1


def window_context():
    return bpy.context.temp_override(
        window=bpy.context.window_manager.windows[0])


def sheet(name, bend):
    n = 9
    xs = np.linspace(0.0, 0.5, n)
    verts = [(x, y, bend * (x * x + 0.5 * x * y)) for y in xs for x in xs]
    faces = [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i)
             for j in range(n - 1) for i in range(n - 1)]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def places(obj, name="UVMap"):
    layer = obj.data.uv_layers.get(name)
    if layer is None:
        return None
    out = np.empty(2 * len(obj.data.loops), dtype=np.float32)
    layer.uv.foreach_get("vector", out)
    return out.tolist()


def ticked(seen):
    return all(seen.get(name, 0) >= TURNS for name in STAGES)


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


def inline(name, uv_map="UVMap"):
    with window_context():
        return integration.get_integrated_handlers()["flatten_to_pattern"](
            {"object_name": name, "uv_map": uv_map})


def posted(name, uv_map="UVMap"):
    return task_system.post_mcp_task("flatten_to_pattern", {"object_name": name, "uv_map": uv_map})


def press():
    try:
        with window_context():
            return bpy.ops.object.tailor_flatten("INVOKE_DEFAULT")
    except RuntimeError as exc:
        return str(exc)


def script():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    one, two, cut = sheet("One", 0.6), sheet("Two", 0.6), sheet("Cut", 0.6)
    ring = sheet("Ring", 0.0)
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(ring.data)
    bm.faces.ensure_lookup_table()
    bm.faces.remove(bm.faces[27])
    bm.to_mesh(ring.data)
    bm.free()
    bpy.context.view_layer.objects.active = one
    bpy.context.view_layer.update()
    yield
    worst = ops.flatten_to_pattern(bpy.context.scene, two)
    want = places(two)
    direct = inline("Two")
    two.data.uv_layers.remove(two.data.uv_layers["UVMap"])
    hold_stages()

    watch()
    returned = press()
    yield from wait()
    seen = dict(ticks)
    dh.record(
        "A_button_yields",
        returned == {"RUNNING_MODAL"} and ticked(seen) and want is not None
        and places(one) == want and ops.last_flattened.get("worst") == worst,
        {"returned": str(returned), "ticks": seen, "same": places(one) == want},
    )

    watch()
    yield from answer(posted("Two"))
    seen = dict(ticks)
    dh.record(
        "B_tool_yields",
        got[0] == direct and direct["status"] == "success" and ticked(seen)
        and places(two) == want and "asked" not in ops.last_flattened,
        {"ticks": seen, "reply": str(got[0])[:300], "direct": str(direct)[:300]},
    )

    watch()
    task = posted("Cut")
    yield from answer(task, at=lambda: task_system.cancel_mcp_task(task), dropped=True)
    dh.record(
        "C_a_canceled_run_writes_nothing",
        got[0] is None and places(cut) is None and not stepped.running_label()
        and "asked" not in ops.last_flattened,
        {"reply": str(got[0])[:200], "maps": len(cut.data.uv_layers)},
    )

    awaited.clear()
    refused = {}
    real = maths.thin_triangles
    for label, name in (("maths first", "Ring"), ("maths last", "Cut"), ("reading", "Cut")):
        uv_map = " " if label == "reading" else "UVMap"
        if label == "maths last":
            calls = [0]

            def folded(points, tri):
                calls[0] += 1
                return np.arange(3) if calls[0] % 2 == 0 else real(points, tri)

            maths.thin_triangles = folded
        direct = inline(name, uv_map)
        yield from answer(posted(name, uv_map))
        maths.thin_triangles = real
        refused[label] = [got[0] == direct, direct["status"], direct["message"],
                          len(bpy.data.objects[name].data.uv_layers)]
    dh.record(
        "D_a_refusal_reads_as_inline",
        all(row[0] and row[1] == "error" and row[3] == 0 for row in refused.values())
        and len({row[2] for row in refused.values()}) == 3,
        refused,
    )

    kept = maths._laplacian

    def broken(*_args):
        stage[0] = "systems"
        raise OSError("rig: broke part way")

    maths._laplacian = broken
    direct = inline("Cut")
    yield from answer(posted("Cut"))
    maths._laplacian = kept
    watch()
    after = press()
    yield from wait()
    dh.record(
        "E_a_failure_reads_as_the_call_did",
        got[0] == direct and direct["status"] == "error"
        and "rig: broke part way" in direct["message"] and places(cut) is None
        and after == {"RUNNING_MODAL"} and places(one) == want,
        {"reply": str(got[0])[:300], "direct": str(direct)[:300], "after": str(after)},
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
