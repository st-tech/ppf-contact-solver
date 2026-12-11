# File: scenarios/bl_mcp_pin_hash_across_scenes.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A vertex group belongs to the object, and an object linked into two scenes
# is pinned by the groups of both, so rewriting the group's membership while
# one scene is shown re-stamps the pin of the other scene too.
#
# Background: create_vertex_group (replace), add_pin_vertex_group (indices),
# the Create button and the Merge by Distance repair re-stamped the content
# hash of the pins of the SHOWN scene only. The pin of the same object in
# another scene kept the hash of the old membership: the encoder keys the
# pinned set on it, and a later rename is followed by it.
#
#   A. replace_restamps_other_scene: create_vertex_group(replace) shown in
#      scene 1 leaves the pin of scene 2 with the hash of the new membership.
#   B. weld_restamps_other_scene: merge_by_distance run while scene 1 is
#      shown, on a mesh only scene 2's group holds, re-stamps scene 2's pin.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

BACKENDS = ("real",)

NEEDS_BLENDER = True

PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

_rid = [950]


def call(name, args=None):
    _rid[0] += 1
    payload, _raw = mcp_tool(pkg, url, name, args or {}, request_id=_rid[0])
    return payload


try:
    import json
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    s1 = bpy.context.scene
    s2 = bpy.data.scenes.new("second")
    window = bpy.context.window
    mesh = bpy.data.meshes.new("M")
    mesh.from_pydata([(0, 0, 0), (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)],
                     [], [(1, 2, 3, 4)])
    obj = bpy.data.objects.new("A", mesh)
    s1.collection.objects.link(obj)
    s2.collection.objects.link(obj)
    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port

    from importlib import import_module
    uuid_registry = import_module(pkg + ".core.uuid_registry")
    groups_mod = import_module(pkg + ".models.groups")

    def show(scene):
        window.scene = scene
        bpy.context.view_layer.update()

    def stamped(scene):
        pins = [p for g in groups_mod.iterate_object_groups(scene)
                for p in g.pin_vertex_groups]
        return [(p.vg_hash, str(uuid_registry.compute_vg_hash(
            obj, groups_mod.decode_vertex_group_identifier(p.name)[1])))
            for p in pins]

    show(s1)
    call("clear_solver")
    show(s2)
    call("clear_solver")
    made = call("create_vertex_group",
                {"object_name": "A", "name": "P", "indices": [2, 3]})
    g2 = call("create_group", {"type": "SHELL"})["group_uuid"]
    call("add_objects_to_group", {"group_uuid": g2, "object_names": ["A"]})
    added = call("add_pin_vertex_group",
                 {"group_uuid": g2, "vertex_group_identifier": "A::P"})
    show(s1)
    call("create_vertex_group",
         {"object_name": "A", "name": "P", "indices": [2, 3, 4],
          "replace": True})
    show(s2)
    pins = stamped(s2)
    mcp_check(result, "A_replace_restamps_other_scene",
              made.get("status") == "success" and added.get("status") == "success"
              and len(pins) == 1 and pins[0][0] == pins[0][1], {"pins": pins})

    show(s1)
    welded = call("merge_by_distance",
                  {"object_names": ["A"], "acknowledge": True})
    show(s2)
    pins = stamped(s2)
    mcp_check(result, "B_weld_restamps_other_scene",
              welded.get("status") == "success" and len(mesh.vertices) == 4
              and len(pins) == 1 and pins[0][0] == pins[0][1],
              {"welded": welded, "pins": pins, "verts": len(mesh.vertices)})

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
