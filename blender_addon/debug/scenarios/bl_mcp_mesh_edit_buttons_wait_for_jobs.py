# File: scenarios/bl_mcp_mesh_edit_buttons_wait_for_jobs.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Every button that rewrites a mesh waits for a job that reads the meshes
# across timer ticks, and so does its MCP tool.
#
# Background: the repairs of the Mesh Cleaning box and both Resolve buttons
# were made to wait for a bake, a capture, an encode, Render Animation and a
# Resolve run, and the MCP repair tools refused then. Four other buttons that
# rewrite a mesh did not: Symmetric Triangulate (adds a vertex per face), the
# two repairs drawn beside a refused Transfer (Remove Isolated Vertices,
# Triangulate Faces) and Convert to Particle Mesh (discards the faces). Their
# MCP tools disagreed with them: symmetric_triangulate,
# remove_isolated_static_vertices and triangulate_degenerate_faces refused
# while the buttons ran, and convert_to_particle_mesh converted under a
# running capture like its button.
#
#   A. buttons_wait_for_a_job -- while a pin capture runs, the polls of the
#      four operators are false and Symmetric Triangulate run through bpy.ops
#      leaves the mesh as it was.
#   B. tools_wait_for_a_job -- over MCP, convert_to_particle_mesh and
#      symmetric_triangulate are refused naming the capture, and the meshes
#      read back from Blender are untouched.
#   C. buttons_free_after -- with the job over, the four polls are true.
#   D. tools_free_after -- convert_to_particle_mesh and symmetric_triangulate
#      over MCP change the meshes, read back from Blender.
#
# No server, no solver.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)

# macOS GitHub-hosted runners block loopback HTTP from urllib to Blender's
# in-process MCP server, so the rig does not select this scenario there.
PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
import traceback
result.setdefault("errors", [])
result.setdefault("checks", {})


def call(url, name, arguments, request_id):
    # (payload, refused, text) of one tools/call.
    envelope, _resp = mcp_call(pkg, url, "tools/call",
                               {"name": name, "arguments": arguments},
                               request_id=request_id, timeout=60.0)
    if "error" in envelope:
        return {}, True, str(envelope["error"])
    res = envelope.get("result") or {}
    text = " ".join(c.get("text", "") for c in res.get("content") or []
                    if isinstance(c, dict))
    return mcp_tool_payload(envelope), bool(res.get("isError")), text


def mesh_state(name):
    obj = bpy.data.objects[name]
    return {"verts": len(obj.data.vertices), "faces": len(obj.data.polygons),
            "particle_mesh": bool(obj.get("particle_mesh"))}


try:
    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    pins = imp(".ui.dynamics.pin_capture_ops")
    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(3.0, 0.0, 0.0))
    bpy.context.active_object.name = "PokeCube"
    bpy.ops.mesh.primitive_cube_add(size=1.0)
    grains = bpy.context.active_object
    grains.name = "GrainCube"
    grains.select_set(True)
    bpy.data.objects["PokeCube"].select_set(True)
    bpy.context.view_layer.update()

    OPS = (
        ("object", "symmetric_triangulate"),
        ("ssh", "remove_isolated_vertices"),
        ("ssh", "triangulate_degenerate_faces"),
        ("ppf", "convert_to_particle_mesh"),
    )

    def polls():
        return {"%s.%s" % op: bool(getattr(getattr(bpy.ops, op[0]), op[1]).poll())
                for op in OPS}

    before = {name: mesh_state(name) for name in ("PokeCube", "GrainCube")}
    pins._capture_job["active"] = True
    try:
        busy_polls = polls()
        try:
            bpy.ops.object.symmetric_triangulate()
            op_error = ""
        except RuntimeError as exc:
            op_error = str(exc)
        after_op = mesh_state("PokeCube")
        _p, conv_refused, conv_text = call(
            url, "convert_to_particle_mesh",
            {"object_name": "GrainCube", "grain_radius": 0.1}, 2)
        _p, poke_refused, poke_text = call(
            url, "symmetric_triangulate", {"object_names": ["PokeCube"]}, 3)
        busy_meshes = {name: mesh_state(name) for name in ("PokeCube", "GrainCube")}
    finally:
        pins._reset_job()

    mcp_check(result, "A_buttons_wait_for_a_job",
              not any(busy_polls.values()) and op_error != ""
              and after_op == before["PokeCube"],
              {"polls": busy_polls, "operator_error": op_error,
               "mesh": after_op, "before": before["PokeCube"]})
    mcp_check(result, "B_tools_wait_for_a_job",
              conv_refused and poke_refused
              and "pin" in conv_text.lower() and "pin" in poke_text.lower()
              and busy_meshes == before,
              {"convert": [conv_refused, conv_text[:300]],
               "poke": [poke_refused, poke_text[:300]],
               "meshes": busy_meshes, "before": before})

    free_polls = polls()
    mcp_check(result, "C_buttons_free_after", all(free_polls.values()),
              {"polls": free_polls})

    conv, conv_refused, conv_text = call(
        url, "convert_to_particle_mesh",
        {"object_name": "GrainCube", "grain_radius": 0.1}, 4)
    poke, poke_refused, poke_text = call(
        url, "symmetric_triangulate", {"object_names": ["PokeCube"]}, 5)
    grain_after = mesh_state("GrainCube")
    poke_after = mesh_state("PokeCube")
    mcp_check(result, "D_tools_free_after",
              not conv_refused and not poke_refused
              and grain_after["particle_mesh"] and grain_after["faces"] == 0
              and grain_after["verts"] == conv.get("grain_count")
              and poke_after["verts"] == before["PokeCube"]["verts"] + before["PokeCube"]["faces"],
              {"convert": [conv_refused, conv_text[:300]], "grains": grain_after,
               "poke": [poke_refused, poke_text[:300]], "poked": poke_after})
    mcp_mod.stop_mcp_server()
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return ml.MCP_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
