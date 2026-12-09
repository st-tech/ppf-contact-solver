# File: scenarios/bl_mcp_pose_writes_while_busy.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Make Keyframe, Snap and Re-snap are refused while a job walks the frame.
#
# A deformation capture and a bake step the scene's current frame. Make
# Keyframe records the mesh at the current frame and a snap places an object
# from the pose at that frame, so pressed mid-job they act on a frame nobody
# chose; a key on the captured pin would also leave it with both a capture and
# manual keys, which neither tool allows on its own.
#
#   A. add_pin_keyframe, snap_to_vertices and resnap_merge_pair are refused
#      while a pin capture runs, naming it, with nothing keyed or moved; the
#      Make Keyframe, Snap and Re-snap buttons are greyed.
#   B. With the job ended all three succeed.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

BACKENDS = ("real",)

NEEDS_BLENDER = True

# macOS GitHub-hosted runners block loopback HTTP from urllib to Blender's
# in-process MCP server, so the rig does not select this scenario there.
PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    pc = __import__(pkg + ".ui.dynamics.pin_capture_ops",
                    fromlist=["start_capture_for_pins"])
    groups = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for name, x in (("Cloth", 0.0), ("Other", 3.0)):
        bpy.ops.mesh.primitive_grid_add(
            x_subdivisions=3, y_subdivisions=3, size=1.0,
            location=(x, 0.0, 0.0))
        bpy.context.active_object.name = name
    cloth = bpy.data.objects["Cloth"]
    cloth.modifiers.new("Wave", "WAVE")
    cloth.vertex_groups.new(name="Held").add([0, 1], 1.0, "REPLACE")
    cloth.vertex_groups.new(name="Free").add([2], 1.0, "REPLACE")

    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    counter = [0]

    def call(tool, **arguments):
        counter[0] += 1
        payload, _raw = mcp_tool(
            pkg, url, tool, arguments, request_id=counter[0])
        return payload

    shell = call("create_group", type="SHELL")["group_uuid"]
    call("add_objects_to_group", group_uuid=shell,
         object_names=["Cloth", "Other"])
    for vg in ("Held", "Free"):
        call("add_pin_vertex_group", group_uuid=shell,
             vertex_group_identifier="Cloth::" + vg)
    pairing = call("snap_to_vertices", object_a="Other", object_b="Cloth")
    bpy.data.objects["Other"].location = (3.0, 0.0, 0.0)
    bpy.context.view_layer.update()

    def keys():
        action = cloth.data.animation_data and cloth.data.animation_data.action
        return action is not None

    def place():
        return [round(c, 5) for c in bpy.data.objects["Other"].location]

    def polls():
        # Read through bpy.ops, which is what greys a button.
        return [
            bool(bpy.ops.object.make_pin_keyframe.poll()),
            bool(bpy.ops.object.snap_to_vertices.poll()),
            bool(bpy.ops.object.resnap_merge_pair.poll()),
        ]

    state = groups.get_addon_data(bpy.context.scene).state
    registry = __import__(pkg + ".core.uuid_registry",
                          fromlist=["get_object_uuid"])
    state.snap_object_a = registry.get_object_uuid(bpy.data.objects["Other"])
    state.snap_object_b = registry.get_object_uuid(cloth)
    state.merge_pairs_index = 0

    def three():
        return [
            call("add_pin_keyframe", group_uuid=shell,
                 vertex_group_identifier="Cloth::Free"),
            call("snap_to_vertices", object_a="Other", object_b="Cloth"),
            call("resnap_merge_pair", object_a="Other", object_b="Cloth"),
        ]

    ok, err = pc.start_capture_for_pins(bpy.context, pc.collect_capturable_pins(
        bpy.context)[:1])
    try:
        before = place()
        busy = three()
        greyed = polls()
        untouched = [keys(), place() == before]
    finally:
        pc.cleanup_pin_capture(bpy.context)
    mcp_check(
        result, "A_refused_while_a_capture_runs",
        pairing.get("status") == "success" and ok
        and all(p.get("status") == "error"
                and "capture is in progress" in p.get("message", "")
                for p in busy)
        and greyed == [False, False, False]
        and untouched == [False, True],
        {"pairing": pairing, "started": [ok, err],
         "busy": [p.get("message") for p in busy], "polls": greyed,
         "untouched": untouched})

    idle_polls = polls()
    idle = three()
    mcp_check(
        result, "B_accepted_when_idle",
        idle_polls == [True, True, True]
        and all(p.get("status") == "success" for p in idle)
        and keys() and place() != [3.0, 0.0, 0.0],
        {"polls": idle_polls, "idle": [p.get("message") for p in idle],
         "keys": keys(), "place": place()})

    mcp_mod.stop_mcp_server()

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = ml.MCP_LIB + "\nimport traceback\n" + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
