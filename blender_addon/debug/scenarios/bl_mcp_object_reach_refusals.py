# File: scenarios/bl_mcp_object_reach_refusals.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Convert To Particle Mesh refuses an object the panel's button cannot reach, and
# the group tools name why an object that never joined a group is not in one.
#
# Background: the tool looked its object up in bpy.data, so it converted an
# object linked from another .blend (the new mesh, the modifier and the
# particle_mesh stamp on it are gone when the file is reopened), a library
# override, and an object the button never offers: one hidden in the
# viewport, carrying Disable Selection, or outside the view layer. The panel
# converts the selected active object only.
#
#   A. linked_refused: a linked cube keeps its mesh, modifiers and keys.
#   B. override_refused: so does a library override.
#   C. unselectable_refused: hidden, Disable Selection and outside the view
#      layer each refuse, and the mesh keeps its faces.
#   D. selectable_accepted: a plain cube still converts, and is a faceless
#      cloud of grains afterwards.
#
# Also: an object no group ever held carries no identifier, and the tools that
# look an object up in a group said only "has no UUID".
#
#   E. never_added_named: set_object_included, remove_object_from_group,
#      set_pin_settings and remove_pin_vertex_group each say the object is
#      not in the group and why it has no identifier; a name that matches no
#      object is "not found", and each leaves the group as it was.
#   F. added_accepted: after the object is added the same calls succeed.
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
import bmesh

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    work = tempfile.mkdtemp()
    for old in list(bpy.data.objects):
        bpy.data.objects.remove(old)

    def link(obj, collection=None):
        (collection or bpy.context.scene.collection).objects.link(obj)
        bpy.context.view_layer.update()
        return obj

    def cube(name):
        mesh = bpy.data.meshes.new(name)
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        bm.to_mesh(mesh)
        bm.free()
        return bpy.data.objects.new(name, mesh)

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

    def state(name):
        obj = bpy.data.objects[name]
        return (len(obj.data.vertices), len(obj.data.polygons),
                [m.name for m in obj.modifiers], sorted(obj.keys()))

    lib = os.path.join(work, "lib.blend")
    lonely = cube("Linked")
    bpy.data.libraries.write(lib, {lonely}, fake_user=True)
    bpy.data.objects.remove(lonely)
    for old in list(bpy.data.meshes):
        bpy.data.meshes.remove(old)
    with bpy.data.libraries.load(lib, link=True) as (src, dst):
        dst.objects = ["Linked"]
    linked = link(dst.objects[0])
    override = linked.override_create(remap_local_usages=True)
    override.name = "Override"
    override.data = override.data.copy()
    bpy.context.view_layer.update()

    hidden = link(cube("Hidden"))
    hidden.hide_set(True)
    unselectable = link(cube("NoSelect"))
    unselectable.hide_select = True
    aside = bpy.data.collections.new("Aside")
    bpy.context.scene.collection.children.link(aside)
    out = link(cube("Outside"), aside)
    bpy.context.view_layer.layer_collection.children["Aside"].exclude = True
    plain = link(cube("Plain"))
    bpy.context.view_layer.update()

    before = {n: state(n) for n in
              ("Linked", "Override", "Hidden", "NoSelect", "Outside", "Plain")}

    failed, _payload, text = call("convert_to_particle_mesh", {
        "object_name": "Linked", "grain_radius": 0.05})
    mcp_check(result, "A_linked_refused",
              failed and "linked from another .blend" in text
              and state("Linked") == before["Linked"],
              {"reply": text[:600], "state": state("Linked")})

    failed, _payload, text = call("convert_to_particle_mesh", {
        "object_name": "Override", "grain_radius": 0.05})
    mcp_check(result, "B_override_refused",
              failed and "library override" in text
              and state("Override") == before["Override"],
              {"reply": text[:600], "state": state("Override")})

    replies = {}
    for name in ("Hidden", "NoSelect", "Outside"):
        failed, _payload, text = call("convert_to_particle_mesh", {
            "object_name": name, "grain_radius": 0.05})
        replies[name] = (failed, text[:300], state(name))
    mcp_check(result, "C_unselectable_refused",
              all(f and state_ == before[n] and (
                  "not selectable in the active view layer" in t
                  or "so its shape cannot be read" in t)
                  for n, (f, t, state_) in replies.items()),
              replies)

    failed, _payload, text = call("convert_to_particle_mesh", {
        "object_name": "Plain", "grain_radius": 0.05})
    after = state("Plain")
    mcp_check(result, "D_selectable_accepted",
              not failed and after[1] == 0 and after[0] > 8
              and "Particle Mesh" in after[2],
              {"reply": text[:300], "state": after})

    # E/F: an object never added to a group.
    quad = bpy.data.meshes.new("Quad")
    quad.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [],
                     [(0, 1, 2, 3)])
    sheet = link(bpy.data.objects.new("Sheet", quad))
    sheet.vertex_groups.new(name="top").add([0, 1], 1.0, "REPLACE")
    failed, payload, text = call("create_group", {"type": "SHELL"})
    group_uuid = payload["group_uuid"]

    def members():
        return json.dumps(call("get_group", {"group_uuid": group_uuid})[1])

    held = members()
    asked = {
        "set_object_included": {"group_uuid": group_uuid,
                                "object_name": "Sheet", "included": False},
        "remove_object_from_group": {"group_uuid": group_uuid,
                                     "object_name": "Sheet"},
        "set_pin_settings": {"group_uuid": group_uuid,
                             "vertex_group_identifier": "Sheet::top",
                             "use_pull": True},
        "remove_pin_vertex_group": {"group_uuid": group_uuid,
                                    "vertex_group_identifier": "Sheet::top"},
    }
    said = {}
    for tool, args in asked.items():
        failed, _payload, text = call(tool, args)
        said[tool] = (failed, text[:300])
    failed, _payload, absent = call("set_pin_settings", {
        "group_uuid": group_uuid, "vertex_group_identifier": "Nowhere::top",
        "use_pull": True})
    mcp_check(result, "E_never_added_named",
              all(f and "not in group" in t and "never added to a group" in t
                  for f, t in said.values())
              and failed and "not found" in absent and "no UUID" not in absent
              and members() == held,
              {"replies": said, "absent": absent[:300]})

    call("add_objects_to_group", {"group_uuid": group_uuid,
                                  "object_names": ["Sheet"]})
    call("add_pin_vertex_group", {"group_uuid": group_uuid,
                                  "vertex_group_identifier": "Sheet::top"})
    ok = [call(t, a)[0] is False for t, a in (
        ("set_object_included", asked["set_object_included"]),
        ("set_pin_settings", asked["set_pin_settings"]),
        ("remove_pin_vertex_group", asked["remove_pin_vertex_group"]),
        ("remove_object_from_group", asked["remove_object_from_group"]))]
    mcp_check(result, "F_added_accepted", all(ok), {"accepted": ok})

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
