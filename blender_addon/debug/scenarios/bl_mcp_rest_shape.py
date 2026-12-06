# File: scenarios/bl_mcp_rest_shape.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The MCP set_rest_shape_source surface, against a real Blender (issue #169).
#
# An assigned object's elastic rest shape is its Starting Pose, or its own
# shape-key mix, which the rest shape then follows over time. The tool writes
# AssignedObject.rest_shape_source; get_group_objects reports it. Each check
# reads three things back: what the call reported, what get_group_objects
# reports, and what the PropertyGroup holds.
#
# The scene holds a flat grid with a Basis and a "Shrunk" key in a SHELL group,
# a grid with no shape keys in the same group, and a cube with shape keys in a
# SOLID group.
#
# Assertions:
#   A. ``default_is_starting_pose`` -- a freshly assigned object reports
#      INITIAL, and so does its PropertyGroup.
#   B. ``shape_key_mix_assigned_and_reported`` -- SHAPE_KEY_MIX is stored and
#      reported by the call and by get_group_objects.
#   C. ``unknown_source_refused`` -- a source outside the two names is refused
#      by name, and B's state is untouched.
#   D. ``object_without_shape_keys_refused`` -- a mesh with no shape keys is
#      refused naming it, and nothing is stored.
#   E. ``solid_group_accepted`` -- a SOLID group takes SHAPE_KEY_MIX too (the
#      scene build carries the mix onto its tetrahedra), stored and reported.
#   F. ``starting_pose_switches_back`` -- INITIAL is stored and reported again.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

# It drives the add-on's in-process MCP server and never asks the solver to
# step, so nothing in it is backend-specific.
BACKENDS = ("real",)

NEEDS_BLENDER = True

# macOS GitHub-hosted runners block loopback HTTP from urllib to Blender's
# in-process MCP server, as for the other MCP scenarios.
PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

SHEET = "RestSheet"
PLAIN = "RestPlain"
BLOCK = "RestBlock"

try:
    groups = __import__(
        pkg + ".models.groups", fromlist=["get_active_group_by_uuid"]
    )

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    bpy.ops.mesh.primitive_grid_add(
        x_subdivisions=6, y_subdivisions=6, size=2.0, location=(0.0, 0.0, 0.0)
    )
    sheet = bpy.context.active_object
    sheet.name = SHEET
    sheet.shape_key_add(name="Basis", from_mix=False)
    shrunk = sheet.shape_key_add(name="Shrunk", from_mix=False)
    for point in shrunk.data:
        point.co.x *= 0.6

    bpy.ops.mesh.primitive_grid_add(
        x_subdivisions=6, y_subdivisions=6, size=2.0, location=(4.0, 0.0, 0.0)
    )
    plain = bpy.context.active_object
    plain.name = PLAIN

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 4.0, 0.0))
    block = bpy.context.active_object
    block.name = BLOCK
    block.shape_key_add(name="Basis", from_mix=False)
    block.shape_key_add(name="Grown", from_mix=False)

    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    result["phases"].append((time.time(), "mcp_started port=%d" % actual_port))

    def call(request_id, name, arguments):
        payload, raw = mcp_tool(pkg, url, name, arguments, request_id=request_id)
        return payload, raw

    def refuse(request_id, name, arguments):
        envelope, _resp = mcp_call(
            pkg, url, "tools/call",
            {"name": name, "arguments": arguments},
            request_id=request_id,
        )
        return mcp_tool_payload(envelope), (envelope.get("result") or {})

    def stored(group_uuid, object_name):
        group = groups.get_active_group_by_uuid(bpy.context.scene, group_uuid)
        if group is None:
            raise RuntimeError("group %s is not active" % group_uuid)
        for assigned in group.assigned_objects:
            if assigned.name == object_name:
                return assigned.rest_shape_source
        raise RuntimeError(
            "'%s' is not assigned to group %s" % (object_name, group_uuid)
        )

    def reported(request_id, group_uuid, object_name):
        listing, _ = call(
            request_id, "get_group_objects", {"group_uuid": group_uuid}
        )
        if listing.get("status") != "success":
            raise RuntimeError("get_group_objects: %r" % (listing,))
        for entry in listing.get("objects") or []:
            if entry.get("name") == object_name:
                return entry.get("rest_shape_source")
        raise RuntimeError(
            "get_group_objects did not report '%s': %r" % (object_name, listing)
        )

    def args(group_uuid, object_name, source):
        return {
            "group_uuid": group_uuid,
            "object_name": object_name,
            "source": source,
        }

    shell_created, _ = call(1, "create_group", {"name": "Sheets", "type": "SHELL"})
    shell_uuid = shell_created.get("group_uuid") or ""
    if shell_created.get("status") != "success" or not shell_uuid:
        raise RuntimeError("create_group SHELL: %r" % (shell_created,))
    solid_created, _ = call(2, "create_group", {"name": "Blocks", "type": "SOLID"})
    solid_uuid = solid_created.get("group_uuid") or ""
    if solid_created.get("status") != "success" or not solid_uuid:
        raise RuntimeError("create_group SOLID: %r" % (solid_created,))
    for request_id, group_uuid, names in (
        (3, shell_uuid, [SHEET, PLAIN]),
        (4, solid_uuid, [BLOCK]),
    ):
        added, _ = call(
            request_id, "add_objects_to_group",
            {"group_uuid": group_uuid, "object_names": names},
        )
        if added.get("status") != "success" or not added.get("added_objects"):
            raise RuntimeError("add_objects_to_group: %r" % (added,))

    # ----- A. the default ------------------------------------------
    rep_a = reported(5, shell_uuid, SHEET)
    mcp_check(
        result, "A_default_is_starting_pose",
        rep_a == "INITIAL" and stored(shell_uuid, SHEET) == "INITIAL",
        {"reported": rep_a, "stored": stored(shell_uuid, SHEET)},
    )

    # ----- B. the shape-key mix ------------------------------------
    set_b, _ = call(6, "set_rest_shape_source", args(shell_uuid, SHEET, "SHAPE_KEY_MIX"))
    rep_b = reported(7, shell_uuid, SHEET)
    mcp_check(
        result, "B_shape_key_mix_assigned_and_reported",
        set_b.get("status") == "success"
        and set_b.get("rest_shape_source") == "SHAPE_KEY_MIX"
        and rep_b == "SHAPE_KEY_MIX"
        and stored(shell_uuid, SHEET) == "SHAPE_KEY_MIX",
        {"reply": set_b, "reported": rep_b},
    )

    # ----- C. an unknown source ------------------------------------
    refuse_c, raw_c = refuse(8, "set_rest_shape_source", args(shell_uuid, SHEET, "BOGUS"))
    message_c = refuse_c.get("message") or ""
    mcp_check(
        result, "C_unknown_source_refused",
        refuse_c.get("status") == "error"
        and raw_c.get("isError") is True
        and "BOGUS" in message_c
        and stored(shell_uuid, SHEET) == "SHAPE_KEY_MIX",
        {"message": message_c},
    )

    # ----- D. an object with no shape keys -------------------------
    refuse_d, raw_d = refuse(9, "set_rest_shape_source", args(shell_uuid, PLAIN, "SHAPE_KEY_MIX"))
    message_d = refuse_d.get("message") or ""
    mcp_check(
        result, "D_object_without_shape_keys_refused",
        refuse_d.get("status") == "error"
        and raw_d.get("isError") is True
        and PLAIN in message_d
        and stored(shell_uuid, PLAIN) == "INITIAL",
        {"message": message_d},
    )

    # ----- E. a SOLID group ----------------------------------------
    set_e, _ = call(10, "set_rest_shape_source", args(solid_uuid, BLOCK, "SHAPE_KEY_MIX"))
    rep_e = reported(13, solid_uuid, BLOCK)
    mcp_check(
        result, "E_solid_group_accepted",
        set_e.get("status") == "success"
        and rep_e == "SHAPE_KEY_MIX"
        and stored(solid_uuid, BLOCK) == "SHAPE_KEY_MIX",
        {"reply": set_e, "reported": rep_e},
    )

    # ----- F. back to the starting pose ----------------------------
    set_f, _ = call(11, "set_rest_shape_source", args(shell_uuid, SHEET, "INITIAL"))
    rep_f = reported(12, shell_uuid, SHEET)
    mcp_check(
        result, "F_starting_pose_switches_back",
        set_f.get("status") == "success"
        and rep_f == "INITIAL"
        and stored(shell_uuid, SHEET) == "INITIAL",
        {"reply": set_f, "reported": rep_f},
    )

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
