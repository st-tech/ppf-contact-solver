# File: scenarios/bl_mcp_pin_hash_after_object_rename.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A weld re-stamps the content hash of the pins on the welded object, found by
# the object's UUID. refresh_pin_vg_hashes (the repair operators') found them
# by the object name stored in the pin's identifier, which names the object as
# it was when the pin was made, until a panel draw or a resolve brings it up:
# an object renamed in Blender and welded before then kept the old hash on its
# pin, and the encoder reads a pin whose hash does not match as one whose
# vertices changed.
#
# Assertions:
#   A. ``renamed_object_pin_is_restamped`` -- after the object is renamed and
#      merge_by_distance welds two of its vertices, the pin's stored hash is
#      the hash of the vertex group now.
#   B. ``dependents_count_the_objects_own_pins`` -- vertex_count_dependents
#      names the pins of the edited object only: a group that also holds
#      another object with two pins of its own still reports one.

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
    mesh = bpy.data.meshes.new("M")
    mesh.from_pydata([(0, 0, 0), (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)],
                     [], [(1, 2, 3, 4)])
    obj = bpy.data.objects.new("A", mesh)
    s1.collection.objects.link(obj)
    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port

    from importlib import import_module
    uuid_registry = import_module(pkg + ".core.uuid_registry")
    groups_mod = import_module(pkg + ".models.groups")

    call("clear_solver")
    made = call("create_vertex_group",
                {"object_name": "A", "name": "P", "indices": [0, 1, 2]})
    g = call("create_group", {"type": "SHELL"})["group_uuid"]
    call("add_objects_to_group", {"group_uuid": g, "object_names": ["A"]})
    added = call("add_pin_vertex_group",
                 {"group_uuid": g, "vertex_group_identifier": "A::P"})
    obj.name = "B"
    bpy.context.view_layer.update()
    welded = call("merge_by_distance",
                  {"object_names": ["B"], "acknowledge": True})
    pins = [p for grp in groups_mod.iterate_object_groups(s1)
            for p in grp.pin_vertex_groups]
    fresh = str(uuid_registry.compute_vg_hash(obj, "P"))
    mcp_check(result, "A_renamed_object_pin_is_restamped",
              made.get("status") == "success" and added.get("status") == "success"
              and welded.get("status") == "success" and len(mesh.vertices) == 4
              and len(pins) == 1 and pins[0].vg_hash == fresh,
              {"welded": welded, "stored": [p.vg_hash for p in pins],
               "fresh": fresh, "name": [p.name for p in pins]})

    other_mesh = bpy.data.meshes.new("OM")
    other_mesh.from_pydata([(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)],
                           [], [(0, 1, 2, 3)])
    other = bpy.data.objects.new("C", other_mesh)
    s1.collection.objects.link(other)
    call("add_objects_to_group", {"group_uuid": g, "object_names": ["C"]})
    for vg in ("Q", "R"):
        call("create_vertex_group",
             {"object_name": "C", "name": vg, "indices": [0, 1]})
        call("add_pin_vertex_group",
             {"group_uuid": g, "vertex_group_identifier": "C::" + vg})
    cleaning = import_module(pkg + ".mesh_ops.cleaning_ops")
    deps = cleaning.vertex_count_dependents(obj)
    pin_lines = [d for d in deps if "pin group" in d]
    mcp_check(result, "B_dependents_count_the_objects_own_pins",
              len(pin_lines) == 1 and pin_lines[0].startswith("1 pin group"),
              {"dependents": deps})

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
