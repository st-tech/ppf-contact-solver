# File: scenarios/bl_mcp_linked_objects.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# An object Blender keeps nothing on is not recorded by the add-on.
#
# Background: an identifier written on a library override is gone on the next
# open, so a group that took one pointed at nothing afterwards. A linked
# object that came with an identifier passed the "library-linked" refusal and
# lost its cache modifier on every save. A force field linked from another
# .blend answered success to set_force_field_targets, narrowed nothing and
# left a record under an empty identifier.
#
#   A. override_refused: an override with local data is not assigned, and
#      no identifier is written on it.
#   B. linked_with_identifier_refused: a linked object carrying an identifier
#      is not assigned.
#   C. linked_force_field_refused: narrowing a linked field is refused with
#      nothing recorded; "every group" is accepted and records nothing.
#   D. made_local_accepted: after Make Local both are assigned and the field
#      is narrowed, and the identifiers survive a save and reopen.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

BACKENDS = ("real",)

NEEDS_BLENDER = True

# macOS GitHub-hosted runners block loopback HTTP to Blender's MCP server.
PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
import os, tempfile, traceback
import numpy as np

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    solver = __import__(pkg + ".ops.api", fromlist=["solver"]).solver
    groups_mod = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])
    work = tempfile.mkdtemp()
    for old in list(bpy.data.objects):
        bpy.data.objects.remove(old)

    def link(obj):
        bpy.context.scene.collection.objects.link(obj)
        bpy.context.view_layer.update()
        return obj

    def quad(name, x=0.0):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [],
                         [(0, 1, 2, 3)])
        obj = bpy.data.objects.new(name, mesh)
        obj.location.x = x
        return obj

    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    counter = [100]

    def call(name, arguments=None):
        counter[0] += 1
        envelope, _resp = mcp_call(pkg, url, "tools/call",
                                   {"name": name, "arguments": arguments or {}},
                                   request_id=counter[0], timeout=60.0)
        res = envelope.get("result") or {}
        failed = bool(res.get("isError") or envelope.get("error"))
        payload = envelope.get("error") or mcp_tool_payload(envelope)
        return failed, payload, json.dumps(payload)

    lib, main = os.path.join(work, "lib.blend"), os.path.join(work, "main.blend")
    plain, tagged = quad("Plain"), quad("Tagged", 3.0)
    tagged["_solver_uuid"] = "11111111-2222-3333-4444-555555555555"
    bpy.ops.object.effector_add(type="WIND")
    wind = bpy.context.object
    wind.name = "Wind"
    bpy.data.libraries.write(lib, {plain, tagged, wind}, fake_user=True)
    for old in (plain, tagged, wind):
        bpy.data.objects.remove(old)
    for old in list(bpy.data.meshes):
        bpy.data.meshes.remove(old)

    with bpy.data.libraries.load(lib, link=True) as (src, dst):
        dst.objects = ["Plain", "Tagged", "Wind"]
    plain, tagged, wind = dst.objects
    for obj in (plain, tagged, wind):
        link(obj)
    override = plain.override_create(remap_local_usages=True)
    override.data = override.data.copy()
    bpy.context.view_layer.update()
    bpy.ops.wm.save_as_mainfile(filepath=main)
    uuid = solver.create_group("Cloths", "SHELL").uuid
    state = groups_mod.get_addon_data(bpy.context.scene).state

    def assigned():
        return [a.name for g in groups_mod.iterate_active_object_groups(
            bpy.context.scene) for a in g.assigned_objects]

    def records():
        return [(e.source_uuid, [ref.uuid for ref in e.groups])
                for e in state.force_field_targets]

    failed, _payload, text = call("add_objects_to_group", {
        "group_uuid": uuid, "object_names": ["Plain"]})
    # "Plain" names both the override and its source; the local one wins.
    named = bpy.data.objects["Plain"]
    mcp_check(result, "A_override_refused",
              failed and "library override" in text and assigned() == []
              and named.override_library is not None
              and "_solver_uuid" not in named,
              {"reply": text[:600], "assigned": assigned()})

    failed, _payload, text = call("add_objects_to_group", {
        "group_uuid": uuid, "object_names": ["Tagged"]})
    mcp_check(result, "B_linked_with_identifier_refused",
              failed and "linked from another .blend" in text
              and assigned() == [],
              {"reply": text[:600], "assigned": assigned()})

    failed, _payload, text = call("set_force_field_targets", {
        "source": "Wind", "group_uuids": [uuid]})
    every_failed, _p, every_text = call("set_force_field_targets",
                                        {"source": "Wind"})
    mcp_check(result, "C_linked_force_field_refused",
              failed and "linked from another .blend" in text
              and not every_failed and records() == [],
              {"reply": text[:600], "every": every_text[:300],
               "records": records()})

    bpy.ops.object.select_all(action="SELECT")
    bpy.context.view_layer.objects.active = bpy.data.objects["Plain"]
    bpy.ops.object.make_local(type="SELECT_OBDATA")
    added_failed, _p, added_text = call("add_objects_to_group", {
        "group_uuid": uuid, "object_names": ["Plain", "Tagged"]})
    field_failed, _p, field_text = call("set_force_field_targets", {
        "source": "Wind", "group_uuids": [uuid]})
    narrowed = records()
    bpy.ops.wm.save_mainfile()
    bpy.ops.wm.open_mainfile(filepath=main)
    kept = {a.uuid for g in groups_mod.iterate_active_object_groups(
        bpy.context.scene) for a in g.assigned_objects}
    held = {o.get("_solver_uuid") for o in bpy.context.scene.objects
            if o.type == "MESH"}
    mcp_check(result, "D_made_local_accepted",
              not added_failed and not field_failed and len(kept) == 2
              and kept == held and len(narrowed) == 1 and narrowed[0][0]
              and narrowed[0][1] == [uuid],
              {"add": added_text[:300], "field": field_text[:300],
               "kept": sorted(kept), "held": sorted(map(str, held)),
               "records": narrowed})

    mcp_mod.stop_mcp_server()

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return ml.MCP_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
