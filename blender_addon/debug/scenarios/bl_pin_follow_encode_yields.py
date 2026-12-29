# File: scenarios/bl_pin_follow_encode_yields.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The staged encode keeps handing back while a pin's followed motion is worked
# out. It yielded every 16 frames, about 0.3 s a step at 10,000 pinned points,
# and now computes the frames on a worker thread. Each frame is slowed here.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True
# Encodes only; nothing is sent to a server.
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import time

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})


def imp(name):
    return __import__(pkg + name, fromlist=["_"])


dh = DriverHelpers(pkg, result)
follow = imp(".core.pin_follow")
params = imp(".core.encoder.params")
sliced = imp(".core.sliced_run")

FRAMES, DELAY_S = 180, 0.01

for obj in list(bpy.data.objects):
    bpy.data.objects.remove(obj)
scene = bpy.context.scene
scene.frame_start, scene.frame_end = 1, FRAMES
made = {}
for name, z in (("Cloth", 0.05), ("Body", 0.0)):
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=8, y_subdivisions=8, location=(0.0, 0.0, z))
    made[name] = bpy.context.active_object
    made[name].name = name
made["Body"].keyframe_insert("location", frame=1)
made["Body"].location.z = 0.5
made["Body"].keyframe_insert("location", frame=FRAMES)
scene.frame_set(1)
made["Cloth"].vertex_groups.new(name="pin").add(
    list(range(len(made["Cloth"].data.vertices))), 1.0, "REPLACE")
cloth = dh.api.solver.create_group("Cloth", "SHELL")
cloth.add("Cloth")
body = dh.api.solver.create_group("Body", "STATIC")
body.add("Body")
cloth.create_pin("Cloth", "pin")
imp(".mcp.integration").get_integrated_handlers()["set_pin_settings"](
    {"group_uuid": cloth.uuid, "vertex_group_identifier": "Cloth::pin",
     "follow_surface": "Body"})
bpy.context.view_layer.update()

real_at = follow.Binding.at
slowed = [0]


def at(self, pose):
    slowed[0] += 1
    time.sleep(DELAY_S)
    return real_at(self, pose)


want = params.encode_param_steps(bpy.context)
while True:
    try:
        next(want)
    except StopIteration as done:
        want = done.value
        break

follow.Binding.at = at
watch = sliced.SceneWatch(bpy.context)
run = sliced.SlicedRun(watch, params.encode_param_steps(bpy.context))
longest, turns = 0.0, 0
try:
    while True:
        start = time.monotonic()
        done = run.advance()
        longest = max(longest, time.monotonic() - start)
        if done:
            break
        turns += 1
finally:
    watch.close()
    follow.Binding.at = real_at

dh.record(
    "A_the_followed_motion_is_worked_out_between_turns",
    slowed[0] >= FRAMES and turns >= FRAMES * DELAY_S / sliced.SLICE_SECONDS / 2
    and run.result == want,
    {"frames_computed": slowed[0], "turns": turns,
     "longest_turn_s": round(longest, 3), "same": run.result == want},
)
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 120.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
