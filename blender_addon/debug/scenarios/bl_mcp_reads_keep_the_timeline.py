# File: scenarios/bl_mcp_reads_keep_the_timeline.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A read tool leaves the timeline alone.
#
# Stepping the frame re-applies the animation over every change the user has
# made and not keyed, and a read answers at any moment, with no undo step to
# bring the change back. get_static_deformation_status stepped the timeline to
# see whether a mesh deforms.
#
#   A. static_status_keeps_unkeyed_changes: the status of a parented, a driven
#      and a rigid STATIC mesh changes no frame, and an unkeyed move of an
#      animated object stays.
#   B. every_read_keeps_the_timeline: the same for every tool classed READS.
#   C. capture_is_offered_as_the_panel_offers_it: is_deforming is the panel's
#      button, which a mesh moved only by a driven shape key gets too (Transfer
#      requires its capture), with the capture accepted for it and refused for
#      the rigid mesh.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

# It drives the add-on's in-process MCP server and never steps the solver.
BACKENDS = ("real",)

NEEDS_BLENDER = True

# macOS GitHub-hosted runners block loopback HTTP from urllib to Blender's
# in-process MCP server.
PLATFORMS = ("linux", "win32")

# Its driver hands the main thread back to Blender's event loop (DEFERRED), so
# it is left out where Blender runs without one (PPF_BLENDER_HEADLESS=1, the
# Windows CI leg).
NEEDS_EVENT_LOOP = True


_DRIVER_BODY = r"""
import os
import tempfile
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    port, mcp_mod = mcp_start_server(pkg, mcp_alloc_free_port())
    url = "http://127.0.0.1:%d/mcp" % port
    undo_steps = __import__(pkg + ".mcp.undo_steps", fromlist=["_"])
    integration = __import__(pkg + ".mcp.integration", fromlist=["_"])
    sd = __import__(pkg + ".ui.dynamics.static_deform_ops", fromlist=["_"])
    utils = __import__(pkg + ".core.utils", fromlist=["_"])

    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 1, 10
    mover = bpy.data.objects["Cube"]
    mover.name = "Mover"
    for frame, x in ((1, 0.0), (10, 2.0)):
        mover.location.x = x
        mover.keyframe_insert("location", frame=frame)

    def plane(name, at):
        bpy.ops.mesh.primitive_plane_add(location=at)
        obj = bpy.context.object
        obj.name = name
        return obj

    carried = plane("Carried", (3, 0, 0))
    carried.parent = mover
    rigid = plane("Rigid", (6, 0, 0))
    driven = plane("Driven", (9, 0, 0))
    driven.shape_key_add(name="Basis")
    lifted = driven.shape_key_add(name="Lift")
    for point in lifted.data:
        point.co.z += 1.0
    driver = lifted.driver_add("value").driver
    driver.type = "SCRIPTED"
    variable = driver.variables.new()
    variable.name = "x"
    variable.type = "TRANSFORMS"
    variable.targets[0].id = mover
    variable.targets[0].transform_type = "LOC_X"
    driver.expression = "x * 0.5"
    cloth = plane("Cloth", (0, 0, 3))
    cloth.vertex_groups.new(name="hold").add([0, 1], 1.0, "REPLACE")
    scene.frame_set(5)

    counter = {"id": 0}

    def tool(name, arguments):
        counter["id"] += 1
        envelope, _ = mcp_call(
            pkg, url, "tools/call", {"name": name, "arguments": arguments},
            request_id=counter["id"], timeout=60.0)
        return mcp_tool_payload(envelope) or envelope

    static = tool("create_group", {"type": "STATIC"})["group_uuid"]
    shell = tool("create_group", {"type": "SHELL"})["group_uuid"]
    tool("add_objects_to_group",
         {"group_uuid": static, "object_names": ["Carried", "Rigid", "Driven"]})
    tool("add_objects_to_group",
         {"group_uuid": shell, "object_names": ["Cloth"]})
    tool("add_pin_vertex_group",
         {"group_uuid": shell, "vertex_group_identifier": "Cloth::hold"})

    stepped = []

    def on_frame(*_):
        stepped.append(scene.frame_current)

    bpy.app.handlers.frame_change_post.append(on_frame)

    def leaves(name, arguments):
        # An unkeyed move of the animated object, then the call.
        mover.location.z = 99.0
        bpy.context.view_layer.update()
        del stepped[:]
        reply = tool(name, arguments)
        return reply, (not stepped and abs(mover.location.z - 99.0) < 1e-4
                       and scene.frame_current == 5)

    statuses, kept = {}, {}
    for name in ("Carried", "Rigid", "Driven"):
        statuses[name], kept[name] = leaves(
            "get_static_deformation_status",
            {"group_uuid": static, "object_name": name})
    mcp_check(result, "A_static_status_keeps_unkeyed_changes",
              all(kept.values())
              and all(s.get("status") == "success" for s in statuses.values()),
              {"kept": kept, "statuses": statuses})

    tool("create_node_graph", {"name": "Graph"})
    folder = tempfile.mkdtemp()
    samples = {
        "group_uuid": shell, "object_name": "Cloth", "object_names": ["Cloth"],
        "vertex_group_identifier": "Cloth::hold",
        "filepath": os.path.join(folder, "shot.png"), "kind": "MATERIAL",
        "channels": ["x"], "channel": "x", "value": "x", "job_id": "none",
        "param_type": "GRAVITY", "index": 0, "frame": 1,
        "name": "Graph", "type": "math",
    }
    schemas = {s["name"]: s["inputSchema"]
               for s in integration.get_integrated_tools_list()}
    moved, unsampled, answered = [], [], 0
    for name in sorted(undo_steps.READS):
        needed = schemas[name].get("required", [])
        if any(p not in samples for p in needed):
            unsampled.append(name)
            continue
        arguments = {p: samples[p] for p in needed}
        if name == "list_static_ops" or name.startswith("get_static"):
            arguments.update(group_uuid=static, object_name="Carried")
        reply, same = leaves(name, arguments)
        answered += reply.get("status") == "success"
        if not same:
            moved.append(name)
    mcp_check(result, "B_every_read_keeps_the_timeline",
              not moved and not unsampled
              and answered >= len(undo_steps.READS) // 2,
              {"moved": moved, "unsampled": unsampled, "answered": answered})
    bpy.app.handlers.frame_change_post.remove(on_frame)

    offered = {n: statuses[n].get("is_deforming") for n in statuses}
    buttons = {n: sd.object_needs_deformation_capture(
        bpy.data.objects[n], bpy.context) for n in statuses}
    notes = [n["text"] for n in statuses["Driven"].get("notes", [])]
    # The other two kinds of animated data, and a keyed transform, which is none.
    wave = plane("Subdivided", (12, 0, 0))
    wave.modifiers.new("Solid", "SOLIDIFY").thickness = 0.1
    wave.modifiers["Solid"].keyframe_insert("thickness", frame=1)
    vertex = plane("Keyed", (15, 0, 0))
    vertex.data.vertices[0].keyframe_insert("co", frame=1)
    kinds = (utils.has_animated_mesh_data(wave),
             utils.has_animated_mesh_data(vertex),
             utils.has_animated_mesh_data(mover))
    taken = tool("capture_static_deformation",
                 {"group_uuid": static, "object_name": "Driven"})
    refused = {}

    def after_capture():
        status = tool("get_static_deformation_status",
                      {"group_uuid": static, "object_name": "Driven"})
        refused.update(tool("capture_static_deformation",
                            {"group_uuid": static, "object_name": "Rigid"}))
        mcp_check(result, "C_capture_is_offered_as_the_panel_offers_it",
                  offered == {"Carried": True, "Rigid": False, "Driven": True}
                  and offered == buttons
                  and notes == ["Animated mesh data detected; capture if it "
                                "moves the mesh"]
                  and kinds == (True, True, False)
                  and taken.get("status") == "success"
                  and status.get("frame_count", 0) > 0
                  and refused.get("status") == "error",
                  {"offered": offered, "buttons": buttons, "notes": notes,
                   "kinds": kinds, "taken": taken, "after": status,
                   "refused": refused})

    waited = [0.0]

    def advance():
        jobs = __import__(pkg + ".mcp.handlers.simulation", fromlist=["_"])
        waited[0] += 0.2
        try:
            if jobs.get_modal_job_status({})["running_jobs"] and waited[0] < 30:
                return 0.2
            after_capture()
        except Exception as exc:
            result["errors"].append(traceback.format_exc())
        mcp_mod.stop_mcp_server()
        return None

    DEFERRED = advance
except Exception:
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return ml.MCP_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    checks = dict(result.get("checks", {}))
    for name in ("A_static_status_keeps_unkeyed_changes",
                 "B_every_read_keeps_the_timeline",
                 "C_capture_is_offered_as_the_panel_offers_it"):
        checks.setdefault(name, {"ok": False, "details": "not recorded"})
    verdict = r.report_named_checks(checks)
    if result.get("errors"):
        verdict["status"] = "fail"
        verdict.setdefault("violations", []).extend(result["errors"][:2])
    return verdict
