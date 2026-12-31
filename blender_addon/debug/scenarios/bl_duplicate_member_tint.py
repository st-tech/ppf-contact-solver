# File: scenarios/bl_duplicate_member_tint.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A copy of a group's member is in no group, so it must not keep the group's
# viewport tint.
#
# Background: Blender copies object.color with the object. A Shift+D, Alt+D
# or Separate of a member showed the new piece in the group's color while the
# solver never saw it, and nothing ever cleared the color again.
#
#   A. duplicated_member_is_untinted: Shift+D (and Alt+D) of a member: the
#      copy takes the default color, the member keeps the tint.
#   B. separated_piece_is_untinted: Edit Mode > Separate of a member.
#   C. own_color_is_kept: a copy of an object in no group keeps its color.
#   D. full_copy_scene_stays_tinted: Scene > Full Copy hands the copy the
#      group's membership, so its tint stays.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

BACKENDS = ("real",)

NEEDS_BLENDER = True

# Switches the window's scene between the two, which Blender --background
# has no window for.
NEEDS_EVENT_LOOP = True

PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
import traceback
result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

_rid = [2600]


def call(name, args=None):
    _rid[0] += 1
    payload, _raw = mcp_tool(pkg, url, name, args or {}, request_id=_rid[0])
    return payload


try:
    registry = __import__(pkg + ".core.uuid_registry", fromlist=["x"])
    WHITE = (1.0, 1.0, 1.0, 1.0)

    def window():
        return bpy.context.window_manager.windows[0]

    def color(obj):
        return tuple(round(c, 4) for c in obj.color)

    def sheet(name, z):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata([(0, 0, z), (1, 0, z), (1, 1, z), (0, 1, z), (2, 0, z), (2, 1, z)],
                         [], [(0, 1, 2, 3), (1, 4, 5, 2)])
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.scene.collection.objects.link(obj)
        return obj

    def select_only(obj):
        for other in bpy.context.view_layer.objects:
            other.select_set(other == obj)
        bpy.context.view_layer.objects.active = obj

    def duplicate(obj, linked):
        select_only(obj)
        with bpy.context.temp_override(window=window()):
            bpy.ops.object.duplicate(linked=linked)
        copy = bpy.context.view_layer.objects.active
        bpy.context.view_layer.update()
        registry.settle_shared_uuids()
        return copy

    for old in list(bpy.data.objects):
        bpy.data.objects.remove(old)
    member = sheet("Member", 0.0)
    plain = sheet("Plain", 1.0)
    plain.color = (0.9, 0.1, 0.1, 1.0)
    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    call("clear_solver")
    shell = call("create_group", {"type": "SHELL"})["group_uuid"]
    call("add_objects_to_group", {"group_uuid": shell, "object_names": ["Member"]})
    bpy.context.view_layer.update()
    tint = color(member)

    shift = duplicate(member, False)
    alt = duplicate(member, True)
    s = {"tint": tint, "member": color(member), "shift_d": color(shift), "alt_d": color(alt)}
    mcp_check(result, "A_duplicated_member_is_untinted",
              tint != WHITE and s["member"] == tint
              and s["shift_d"] == WHITE and s["alt_d"] == WHITE, s)

    before = set(bpy.data.objects.keys())
    select_only(member)
    with bpy.context.temp_override(window=window()):
        bpy.ops.object.mode_set(mode="EDIT")
    import bmesh
    bm = bmesh.from_edit_mesh(member.data)
    bm.faces.ensure_lookup_table()
    for face in bm.faces:
        face.select_set(False)
    bm.faces[1].select_set(True)
    bmesh.update_edit_mesh(member.data)
    with bpy.context.temp_override(window=window()):
        bpy.ops.mesh.separate(type="SELECTED")
        bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()
    registry.settle_shared_uuids()
    pieces = [bpy.data.objects[n] for n in set(bpy.data.objects.keys()) - before]
    s = {"pieces": [color(p) for p in pieces], "member": color(member)}
    mcp_check(result, "B_separated_piece_is_untinted",
              s["pieces"] == [WHITE] and s["member"] == tint, s)

    own = color(plain)
    other = duplicate(plain, False)
    s = {"own": own, "copy": color(other)}
    mcp_check(result, "C_own_color_is_kept", s["copy"] == own, s)

    with bpy.context.temp_override(window=window()):
        bpy.ops.scene.new(type="FULL_COPY")
    copy_scene = window().scene
    bpy.context.view_layer.update()
    registry.settle_shared_uuids()
    copied = [o for o in copy_scene.objects if o.name.startswith("Member.")
              and o.get("_solver_uuid")]
    s = {"handed": [color(o) for o in copied]}
    mcp_check(result, "D_full_copy_scene_stays_tinted", s["handed"] == [tint], s)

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
