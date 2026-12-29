# File: scenarios/bl_mcp_capture_record_refusals.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A captured deformation is shipped only into the solve it was captured for.
#
# A STATIC collider's capture and a pin's capture are played by row: row k is
# shipped as the pose k frames after the solve's starting frame. Nothing
# recorded which frame row 0 was, so moving the Starting Frame after a capture
# (or Update Params after moving it) replayed the old rows out of time, and
# moving the object or lengthening the motion the capture walked replayed them
# in the old place or cut short, with no word. Each capture now records the
# starting frame, its frames and the transform it was placed with; every
# encode that ships or relies on it refuses once one of them changed, naming
# the capture and Re-capture.
#
# One pinned sheet and one collider, a ten-frame solve on the rig's server.
# The collider is captured through the capture job's own functions (the
# driver holds the event loop the modal operator would tick on); the pin is
# animated over MCP with set_pin_animation.
#
#   A. start_frame_is_read_back: get_static_deformation_status and
#      get_pin_deformation_status report the starting frame each capture was
#      made from, and transfer_data uploads and builds (accept).
#   B. moved_start_frame_is_refused: with the Starting Frame moved, both
#      update_params and transfer_data refuse naming the collider's capture
#      and the two frames; with the collider left out of the solve, the pin's
#      capture is refused the same way. Nothing reaches the server (its data
#      hash is unchanged).
#   C. legacy_capture_is_refused: a capture with no record (as an earlier
#      version wrote it) is refused naming it.
#   D. moved_object_and_longer_motion_are_refused: the collider moved after
#      its capture, and its motion keyed past the last captured frame, are
#      each refused naming it.
#   E. recapture_is_accepted: captured again at the new starting frame (and
#      the pin written again), transfer_data uploads and builds, and the
#      status reports the new starting frame.
#   F. reshaped_object_is_refused: a point of the collider moved after its
#      capture, the count unchanged. Both encodes refuse by name, and the
#      Tailor panel's next button is Capture Body until it is captured again.
#   G. later_motion_is_compared: the starting frame is as captured and a later one
#      is not. Refused naming that frame, for a shape key and for a driver that
#      reads the scene; unchanged motion is let through, the timeline stays, and
#      no scene is left behind.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True

# headless-ok: no window, no GL, no popups; the capture is stepped by hand.
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import os
import time
import traceback
import numpy as np

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
PROJECT = "mcp_capture_record"


try:
    dh = DriverHelpers(pkg, result)
    decorators = __import__(pkg + ".mcp.decorators", fromlist=["get_handler_registry"])
    registry = decorators.get_handler_registry()
    pc2 = __import__(pkg + ".core.pc2", fromlist=["x"])
    static_ops = __import__(pkg + ".ui.dynamics.static_deform_ops", fromlist=["x"])

    def tool(name, arguments=None):
        return registry[name]["func"](arguments or {})

    def refused(answer, *needles):
        text = answer.get("message", "")
        return answer.get("status") == "error" and all(n in text for n in needles)

    def wait(predicate, timeout):
        deadline = time.time() + timeout
        while time.time() < deadline:
            dh.facade.engine.dispatch(dh.events.PollTick())
            dh.facade.tick()
            if predicate():
                return True
            time.sleep(0.05)
        return False

    def settled():
        # Whatever a call started (an upload it was wrongly let through)
        # ends before the next call, which would otherwise be refused for it.
        wait(lambda: not dh.com.busy(), 120.0)
        dh.settle_idle(timeout=20.0)
        dh.com.set_error("")

    def send(name):
        answer = tool(name)
        settled()
        return answer

    def transfer():
        sent = tool("transfer_data")
        built = sent.get("status") == "success" and wait(
            lambda: not dh.com.busy()
            and dh.facade.engine.state.solver.name == "READY", 120.0)
        settled()
        return sent, built

    def server_hash():
        return dh.facade.engine.state.server_data_hash

    def capture(obj):
        ok, why = static_ops.start_capture_for_objects(bpy.context, [obj])
        while ok:
            more, aborted, error = static_ops.advance_capture(bpy.context)
            if aborted:
                ok, why = False, error
            if not more:
                break
        if ok:
            static_ops.finalize_capture(bpy.context)
        static_ops.cleanup_capture(bpy.context)
        return ok, why

    plane = dh.reset_scene_to_pinned_plane(name="Sheet")
    plane.vertex_groups["AllPin"].remove([2, 3])
    root = dh.configure_state(project_name=PROJECT, frame_count=10)
    state = root.state
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add(plane.name)
    cloth.create_pin(plane.name, "AllPin")

    bpy.ops.mesh.primitive_cube_add(size=0.5, location=(0.0, 0.0, -2.0))
    wall = bpy.context.active_object
    wall.name = "Wall"
    wall.shape_key_add(name="Basis")
    lift = wall.shape_key_add(name="Lift")
    for point in lift.data:
        point.co.z += 0.1
    lift.value = 0.0
    lift.keyframe_insert("value", frame=1)
    lift.value = 1.0
    lift.keyframe_insert("value", frame=5)
    walls = dh.api.solver.create_group("Walls", "STATIC")
    walls.add(wall.name)
    wall_args = {"group_uuid": walls.uuid, "object_name": "Wall"}
    pin_args = {"group_uuid": cloth.uuid,
                "vertex_group_identifier": "Sheet::AllPin"}

    def write_pin():
        rest = [list(v.co) for v in plane.data.vertices]
        rows = [[[x, y, z + 0.01 * k] for x, y, z in rest] for k in range(4)]
        return tool("set_pin_animation", dict(pin_args, positions=rows))

    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=PROJECT)
    captured = capture(wall)
    pinned = write_pin()

    # ----- A -----------------------------------------------------------------
    wall_status = tool("get_static_deformation_status", wall_args)
    pin_status = tool("get_pin_deformation_status", pin_args)
    sent, built = transfer()
    dh.record("A_start_frame_is_read_back",
              captured[0] and pinned.get("status") == "success"
              and wall_status.get("start_frame") == 1
              and wall_status.get("frame_count") == 5
              and pin_status.get("start_frame") == 1 and built,
              {"captured": captured, "pinned": pinned, "wall": wall_status,
               "pin": pin_status, "sent": sent})
    uploaded = server_hash()

    # ----- B -----------------------------------------------------------------
    state.frame_start = 3
    params = send("update_params")
    moved = send("transfer_data")
    rows = {"update_params": params, "transfer_data": moved}
    ok_wall = all(refused(a, "'Wall'", "frame 1", "frame 3", "Capture it again")
                  for a in rows.values())
    # The collider left out of the solve, so the pin's capture is the one
    # the encode reaches.
    excluded = tool("set_object_included", dict(wall_args, included=False))
    pin_refused = send("transfer_data")
    tool("set_object_included", dict(wall_args, included=True))
    dh.record("B_moved_start_frame_is_refused",
              ok_wall and excluded.get("status") == "success"
              and refused(pin_refused, "pin 'AllPin' on 'Sheet'", "frame 1",
                          "frame 3", "Write it again")
              and server_hash() == uploaded,
              {"wall": rows, "excluded": excluded, "pin": pin_refused})

    # ----- C -----------------------------------------------------------------
    state.frame_start = 1
    path = pc2.get_pc2_path(pc2.static_deform_pc2_key(wall))
    pc2.write_pc2(path, [np.zeros((len(wall.data.vertices), 3), np.float32)] * 5)
    pc2.unload_static_deform_cache(pc2.static_deform_pc2_key(wall))
    legacy_status = tool("get_static_deformation_status", wall_args)
    legacy = send("transfer_data")
    dh.record("C_legacy_capture_is_refused",
              refused(legacy, "'Wall'", "earlier version", "Capture it again")
              and legacy_status.get("has_cache") is True
              and legacy_status.get("start_frame") is None,
              {"reply": legacy, "status": legacy_status})

    # ----- D -----------------------------------------------------------------
    captured_again = capture(wall)
    wall.location.x += 0.5
    shifted = send("transfer_data")
    wall.location.x -= 0.5
    lift.value = 0.5
    lift.keyframe_insert("value", frame=8)
    longer = send("transfer_data")
    dh.record("D_moved_object_and_longer_motion_are_refused",
              captured_again[0]
              and refused(shifted, "'Wall'", "moved, rotated or scaled")
              and refused(longer, "'Wall'", "frames 1-5", "frames 1-8"),
              {"captured": captured_again, "moved": shifted, "longer": longer})

    # ----- E -----------------------------------------------------------------
    state.frame_start = 3
    recaptured = capture(wall)
    rewritten = write_pin()
    sent, built = transfer()
    wall_status = tool("get_static_deformation_status", wall_args)
    pin_status = tool("get_pin_deformation_status", pin_args)
    dh.record("E_recapture_is_accepted",
              recaptured[0] and rewritten.get("status") == "success" and built
              and wall_status.get("start_frame") == 3
              and wall_status.get("frame_count") == 6
              and pin_status.get("start_frame") == 3
              and server_hash() != uploaded,
              {"captured": recaptured, "pinned": rewritten, "sent": sent,
               "wall": wall_status, "pin": pin_status})

    # ----- F -----------------------------------------------------------------
    panel = __import__(pkg + ".ui.dynamics.tailor_panel", fromlist=["x"])
    uploaded = server_hash()
    calm = panel._uncaptured_body(bpy.context)
    for key in wall.data.shape_keys.key_blocks:
        key.data[0].co.x += 0.05
    edited = {name: send(name) for name in ("update_params", "transfer_data")}
    asked, kept = panel._uncaptured_body(bpy.context), server_hash() == uploaded
    captured_last = capture(wall)
    done = panel._uncaptured_body(bpy.context)
    sent, built = transfer()
    dh.record("F_reshaped_object_is_refused",
              all(refused(a, "'Wall'", "older than its shape", "Capture it again") for a in edited.values())
              and kept and (calm, asked, done) == (False, True, False)
              and captured_last[0] and built and server_hash() != uploaded,
              {"replies": edited, "nothing sent": kept, "panel asks to capture": [calm, asked, done],
               "captured": captured_last, "sent": sent})

    # ----- G -----------------------------------------------------------------
    scene = bpy.context.scene

    def straight(owner):
        # Straight between keys, so that a key changes no frame before its neighbor.
        for layer in owner.animation_data.action.layers:
            for strip in layer.strips:
                for bag in strip.channelbags:
                    for curve in bag.fcurves:
                        for key in curve.keyframe_points:
                            key.interpolation = "LINEAR"

    keys = wall.data.shape_keys
    straight(keys)
    sway = wall.shape_key_add(name="Sway")
    for point in sway.data:
        point.co.x += 0.2
    asks = sway.driver_add("value").driver
    asks.type, variable = "SUM", asks.variables.new()
    variable.type = "CONTEXT_PROP"
    variable.targets[0].context_property = "ACTIVE_SCENE"
    variable.targets[0].data_path = '["sway"]'
    for frame, value in ((1, 0.0), (5, 0.4), (8, 0.7)):
        scene["sway"] = value
        scene.keyframe_insert('["sway"]', frame=frame)
    straight(scene)
    # Its subdivided shape has other points, so the capture is made without it.
    wall.modifiers.new("Round", "SUBSURF")
    scene.frame_set(2)
    again = capture(wall)
    same, same_built = transfer()
    later = {}
    lift.value = 0.9
    lift.keyframe_insert("value", frame=7)
    straight(keys)
    scene.frame_set(2)
    later["shape key"] = send("transfer_data")
    asked = panel._uncaptured_body(bpy.context)
    after_key = capture(wall)
    scene["sway"] = 0.1
    scene.keyframe_insert('["sway"]', frame=7)
    straight(scene)
    scene.frame_set(2)
    later["scene driver"] = send("transfer_data")
    after_driver = capture(wall)
    last, last_built = transfer()
    dh.record("G_later_motion_is_compared",
              again[0] and same_built and asked and after_key[0] and after_driver[0] and last_built
              and refused(later["shape key"], "'Wall'", "older than its motion", "at frame 6", "Capture it again")
              and refused(later["scene driver"], "'Wall'", "older than its motion", "at frame 6")
              and scene.frame_current == 2 and len(bpy.data.scenes) == 1,
              {"captured": [again, after_key, after_driver], "unchanged": same, "later": later, "last": last,
               "asked": asked, "frame": scene.frame_current, "scenes": [s.name for s in bpy.data.scenes]})

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return dl.DRIVER_LIB + (
        _DRIVER_BODY
        .replace("<<LOCAL_PATH>>", REPO_ROOT_POSIX)
        .replace("<<SERVER_PORT>>", str(ctx.server_port))
    )


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 300.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
