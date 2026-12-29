# File: scenarios/bl_mcp_pin_keys_follow_vertex_order.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Pin keyframes name vertices by index, so a mesh whose vertices are
# reordered or deleted afterward is refused instead of shipping (or keying)
# the wrong vertices' motion, and the add-on's own repairs that renumber
# vertices refuse a mesh holding such keys.
#
#   A. appended_vertex_keeps_the_keys: a vertex added at the end moves no
#      index; the pin encodes and a second keyframe is accepted.
#   B. reorder_refused: after the vertices are sorted backward, the encoder
#      and add_pin_keyframe refuse naming the reorder.
#   C. delete_and_rekey_accepted: delete_pin_keyframes then add_pin_keyframe
#      clears the refusal.
#   D. deleted_vertex_refused: deleting the first keyed vertex is refused.
#   E. repairs_refused: a merge_by_distance that would weld vertices, and
#      remove_isolated_static_vertices, refuse a mesh with vertex keys and
#      leave it as it was; a repair that would delete nothing is accepted.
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
import traceback
import bmesh

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    solver = __import__(pkg + ".ops.api", fromlist=["solver"]).solver
    groups_mod = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])
    encoder = __import__(pkg + ".core.encoder.pin",
                         fromlist=["_encode_pin_config"])
    for old in list(bpy.data.objects):
        bpy.data.objects.remove(old)

    def make(name, points, faces):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(points, [], faces)
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.scene.collection.objects.link(obj)
        return obj

    sheet = make("Sheet",
                 [(x, y, 0) for y in range(3) for x in range(3)],
                 [(a, a + 1, a + 4, a + 3) for a in (0, 1, 3, 4)])
    sheet.vertex_groups.new(name="Pin").add([0, 1, 2], 1.0, "REPLACE")
    group = solver.create_group("Cloth", "SHELL")
    group.add("Sheet")
    group.create_pin("Sheet", "Pin")
    uuid = group.uuid
    # A collider with a face, a stray vertex and a vertex key.
    wall = make("Wall", [(0, 0, -1), (1, 0, -1), (0, 1, -1), (5, 5, -1)],
                [(0, 1, 2)])
    wall.data.vertices[0].keyframe_insert(data_path="co")
    collider = solver.create_group("Walls", "STATIC")
    collider.add("Wall")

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
        return failed, json.dumps(envelope.get("error") or mcp_tool_payload(envelope))

    def encode():
        scene = bpy.context.scene
        root = groups_mod.get_addon_data(scene)
        owners = [g for g in groups_mod.iterate_active_object_groups(scene)
                  if g.uuid == uuid]
        try:
            encoder._encode_pin_config(bpy.context, owners, root.state)
        except ValueError as e:
            return str(e)
        return ""

    def reshape(edit):
        bm = bmesh.new()
        bm.from_mesh(sheet.data)
        bm.verts.ensure_lookup_table()
        edit(bm)
        bm.to_mesh(sheet.data)
        bm.free()
        sheet.data.update()

    pin = {"group_uuid": uuid, "vertex_group_identifier": "Sheet::Pin"}
    bpy.context.scene.frame_set(2)
    failed, text = call("add_pin_keyframe", pin)

    reshape(lambda bm: bm.verts.new((3, 3, 0)))
    bpy.context.scene.frame_set(4)
    again_failed, again = call("add_pin_keyframe", pin)
    appended = encode()
    mcp_check(result, "A_appended_vertex_keeps_the_keys",
              not failed and not again_failed and appended == "",
              {"first": text[:300], "second": again[:300], "encode": appended})

    def backward(bm):
        for v in bm.verts:
            v.index = len(bm.verts) - 1 - v.index
        bm.verts.sort()

    reshape(backward)
    group_now = sorted(v.index for v in sheet.data.vertices
                       if any(g.group == 0 for g in v.groups))
    refused = encode()
    key_failed, key_text = call("add_pin_keyframe", pin)
    mcp_check(result, "B_reorder_refused",
              group_now != [0, 1, 2] and "reordered" in refused
              and key_failed and "reordered" in key_text,
              {"pinned_now": group_now, "encode": refused[:300],
               "keyframe": key_text[:300]})

    deleted_failed, deleted = call("delete_pin_keyframes", pin)
    rekey_failed, rekey = call("add_pin_keyframe", pin)
    after = encode()
    mcp_check(result, "C_delete_and_rekey_accepted",
              not deleted_failed and not rekey_failed and after == "",
              {"delete": deleted[:300], "rekey": rekey[:300], "encode": after})

    reshape(lambda bm: bmesh.ops.delete(
        bm, geom=[bm.verts[group_now[0]]], context="VERTS"))
    gone = encode()
    mcp_check(result, "D_deleted_vertex_refused", "reordered" in gone,
              {"encode": gone[:300]})

    counts = (len(sheet.data.vertices), len(wall.data.vertices))
    merge_failed, merge = call("merge_by_distance", {
        "object_names": ["Sheet"], "merge_threshold": 1.5,
        "acknowledge": True})
    strip_failed, strip = call("remove_isolated_static_vertices")
    idle_failed, idle = call("merge_by_distance", {
        "object_names": ["Sheet"], "merge_threshold": 0.0,
        "acknowledge": True})
    mcp_check(result, "E_repairs_refused",
              not idle_failed and merge_failed and "vertex keyframes" in merge
              and strip_failed and "vertex keyframes" in strip
              and counts == (len(sheet.data.vertices), len(wall.data.vertices)),
              {"merge": merge[:300], "isolated": strip[:300],
               "idle": idle[:300]})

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
