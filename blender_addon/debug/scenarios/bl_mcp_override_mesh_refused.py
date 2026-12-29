# File: scenarios/bl_mcp_override_mesh_refused.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A local object holding a library override of a linked mesh takes no vertex
# group and is not moved by Resolve Intersections.
#
# WHY. Blender accepts both writes into such a mesh and drops them when the
# file is saved. create_vertex_group reported success for a group that was
# gone on the next open, and Resolve Intersections took the mesh as one it
# could move.
#
# Subtests:
#   A. vertex_group_refused: create_vertex_group over MCP is refused for the
#      override mesh and creates nothing; a local mesh is accepted (control).
#   B. intersections_hold_it: the shell pass holds the override mesh as linked
#      and writes to the local one only.

from __future__ import annotations

from . import _driver_lib as dl
from . import _mcp_lib as ml
from . import _runner as r


NEEDS_BLENDER = True
PLATFORMS = ("darwin", "win32", "linux")
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import os
import tempfile
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    dh = DriverHelpers(pkg, result)
    shell = __import__(pkg + ".mesh_ops.shell_intersection_ops", fromlist=["x"])
    linked = __import__(pkg + ".mesh_ops.intersection_ops", fromlist=["x"])

    lib = os.path.join(tempfile.mkdtemp(prefix="override-mesh-"), "lib.blend")
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4)
    source = bpy.context.view_layer.objects.active
    source.data.name = "LibMesh"
    mesh = source.data
    bpy.data.libraries.write(lib, {mesh}, fake_user=True)
    bpy.data.objects.remove(source)
    bpy.data.meshes.remove(mesh)
    with bpy.data.libraries.load(lib, link=True) as (_, wanted):
        wanted.meshes = ["LibMesh"]
    override = wanted.meshes[0].override_create(remap_local_usages=True)

    def place(name, data):
        obj = bpy.data.objects.new(name, data)
        bpy.context.scene.collection.objects.link(obj)
        return obj

    held = place("Overridden", override)
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4,
                                    location=(5.0, 0.0, 0.0))
    local = bpy.context.view_layer.objects.active
    local.name = "Local"

    mcp_port, mcp_mod = mcp_start_server(pkg, mcp_alloc_free_port())
    url = "http://127.0.0.1:%d/mcp" % mcp_port

    def call(name, args=None):
        payload, _ = mcp_tool(pkg, url, name, args)
        return payload

    refused = call("create_vertex_group", {
        "object_name": "Overridden", "name": "edge", "indices": [0, 1]})
    accepted = call("create_vertex_group", {
        "object_name": "Local", "name": "edge", "indices": [0, 1]})
    dh.record(
        "A_vertex_group_refused",
        override.override_library is not None
        and refused.get("status") == "error"
        and "linked from another .blend" in refused.get("message", "")
        and held.vertex_groups.get("edge") is None
        and accepted.get("status") == "success"
        and local.vertex_groups.get("edge") is not None,
        {"refused": refused, "accepted": accepted},
    )

    group = call("create_group", {"type": "SHELL"})["group_uuid"]
    added = call("add_objects_to_group", {
        "group_uuid": group, "object_names": ["Overridden", "Local"]})
    scene = shell.collect_scene(bpy.context, selected_only=False, clearance=0.5)
    dh.record(
        "B_intersections_hold_it",
        scene.held.get("Overridden") == linked.HELD_LINKED
        and sorted(scene.targets) == ["Local"],
        {"added": added, "held": scene.held, "targets": sorted(scene.targets)},
    )

    mcp_mod.stop_mcp_server()

except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return dl.DRIVER_LIB + ml.MCP_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 120.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
