# File: scenarios/bl_mcp_display_names.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Names the user reads and picks by are held to one rule over MCP and in the
# panel (core/display_names.py): not blank, and no line break, control
# character or bidirectional control. Every refusal is read back from
# Blender: nothing was made or renamed.
#
#   A. group_names: create_group refuses "a\nb" and "   " and makes no group;
#      "" makes an unnamed group; rename_group refuses "x‮y" and keeps
#      the name; "Cloth 布" is stored as given.
#   B. the_panel_field_keeps_a_readable_group_name: writing "p\nq" to the
#      group's name property (what the panel's field does) leaves the name
#      as it was; "" (unnamed) is kept.
#   C. collider_names: set_collider_properties refuses name "\t" and keeps
#      the old one; the property itself refuses "a b".
#   D. pin_and_vertex_group_names: create_vertex_group refuses "v\ng" and
#      makes no group; rename_pin_vertex_group refuses "a⁦b" and keeps
#      the pin.
#   E. object_and_curve_names: rename_group_object refuses "o‮b" and
#      create_curve refuses "c\nd"; the object keeps its name and no builder
#      is made.
#   F. profile_entry_names: save_profile refuses "a\nb" and writes no file;
#      the panel's Save Scene Profile refuses "" and "NONE" and writes none.
#   G. map_source_and_project_names: add_material_map and set_material_map
#      refuse a source name with a line break or bidi control and store none;
#      the map's Name field keeps "pin" when "r\ns" is written to it;
#      set_scene_parameters refuses project_name "pr\noj" and keeps the old
#      name, while "bad name" is stored as the panel's field stores it (the
#      project-name rule refuses it when it is used).
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)

# macOS runners block loopback HTTP to Blender's in-process MCP server.
PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
import os
import tempfile
import traceback

import bpy

result.setdefault("errors", [])
result.setdefault("checks", {})


def call(name, arguments):
    # (refused, payload) of one tool call.
    envelope, resp = mcp_call(pkg, url, "tools/call",
                              {"name": name, "arguments": arguments}, timeout=30.0)
    if "error" in envelope:
        return True, envelope["error"]
    payload = mcp_tool_payload(envelope)
    if not isinstance(payload, dict):
        return bool(envelope.get("result", {}).get("isError")), payload
    return payload.get("status") == "error", payload


def groups():
    root = __import__(pkg + ".models.groups", fromlist=["_"])
    return {g.uuid: g.name for g in root.iterate_active_object_groups(bpy.context.scene)}


try:
    port, _ = mcp_start_server(pkg, mcp_alloc_free_port())
    url = "http://127.0.0.1:%d/mcp" % port

    # ----- A ---------------------------------------------------------
    before = groups()
    refused_newline, _ = call("create_group", {"name": "a\nb"})
    refused_blank, _ = call("create_group", {"name": "   "})
    after_refusals = groups()
    ok, unnamed = call("create_group", {"name": ""})
    uuid = unnamed.get("group_uuid")
    refused_bidi, _ = call("rename_group", {"group_uuid": uuid, "name": "x‮y"})
    kept = groups().get(uuid)
    renamed_ok, _ = call("rename_group", {"group_uuid": uuid, "name": "Cloth 布"})
    details = {"newline": refused_newline, "blank": refused_blank,
               "made by refusals": len(after_refusals) - len(before),
               "unnamed": (ok, kept),
               "bidi": refused_bidi, "renamed": (renamed_ok, groups().get(uuid))}
    mcp_check(result, "A_group_names",
              refused_newline and refused_blank and after_refusals == before
              and not ok and kept == "" and refused_bidi
              and not renamed_ok and groups().get(uuid) == "Cloth 布", details)

    # ----- B ---------------------------------------------------------
    group = __import__(pkg + ".models.groups", fromlist=["_"]).get_active_group_by_uuid(
        bpy.context.scene, uuid)
    group.name = "p\nq"
    after_bad = group.name
    group.name = ""
    after_empty = group.name
    group.name = "Cloth 布"
    mcp_check(result, "B_the_panel_field_keeps_a_readable_group_name",
              after_bad == "Cloth 布" and after_empty == "",
              {"after bad": after_bad, "after empty": after_empty})

    # ----- C ---------------------------------------------------------
    added, wall = call("add_invisible_wall", {"position": [0, 0, 0], "normal": [0, 0, 1]})
    state = __import__(pkg + ".models.groups", fromlist=["_"]).get_addon_data(
        bpy.context.scene).state
    index = len(state.invisible_colliders) - 1
    name_before = state.invisible_colliders[index].name
    refused_tab, _ = call("set_collider_properties", {"index": index, "name": "\t"})
    name_after_tool = state.invisible_colliders[index].name
    state.invisible_colliders[index].name = "a b"
    name_after_field = state.invisible_colliders[index].name
    mcp_check(result, "C_collider_names",
              not added and refused_tab and name_before
              and name_after_tool == name_before and name_after_field == name_before,
              {"before": name_before, "after tool": name_after_tool,
               "after field": name_after_field, "refused": refused_tab})

    # ----- D ---------------------------------------------------------
    bpy.ops.mesh.primitive_plane_add()
    plane = bpy.context.active_object
    plane.name = "NamesPlane"
    refused_vg, _ = call("create_vertex_group",
                         {"object_name": plane.name, "name": "v\ng", "indices": [0]})
    made_vg = [vg.name for vg in plane.vertex_groups]
    call("create_vertex_group", {"object_name": plane.name, "name": "pin", "indices": [0]})
    call("add_objects_to_group", {"group_uuid": uuid, "object_names": [plane.name]})
    call("set_group_type", {"group_uuid": uuid, "type": "SHELL"})
    pinned, _ = call("add_pin_vertex_group",
                     {"group_uuid": uuid, "vertex_group_identifier": plane.name + "::pin"})
    refused_pin, _ = call("rename_pin_vertex_group",
                          {"group_uuid": uuid, "vertex_group_identifier": plane.name + "::pin",
                           "new_name": "a⁦b"})
    names_after = [vg.name for vg in plane.vertex_groups]
    mcp_check(result, "D_pin_and_vertex_group_names",
              refused_vg and made_vg == [] and not pinned and refused_pin
              and names_after == ["pin"],
              {"vg refused": refused_vg, "made": made_vg, "pinned": not pinned,
               "pin refused": refused_pin, "after": names_after})

    # ----- E ---------------------------------------------------------
    refused_obj, _ = call("rename_group_object",
                          {"group_uuid": uuid, "object_name": plane.name,
                           "new_name": "o‮b"})
    refused_curve, _ = call("create_curve", {"name": "c\nd"})
    handlers = __import__(pkg + ".mcp.blender_handlers", fromlist=["_"])
    mcp_check(result, "E_object_and_curve_names",
              refused_obj and plane.name == "NamesPlane" and refused_curve
              and "c\nd" not in handlers._PENDING_CURVE_BUILDERS
              and bpy.data.objects.get("c\nd") is None,
              {"object": (refused_obj, plane.name), "curve": refused_curve})

    # ----- F ---------------------------------------------------------
    folder = tempfile.mkdtemp(prefix="ppf_names_")
    tool_path = os.path.join(folder, "tool.toml")
    refused_entry, _ = call("save_profile", {"kind": "SCENE", "name": "a\nb",
                                             "path": tool_path})
    panel = {}
    for entry in ("", "NONE"):
        panel_path = os.path.join(folder, "panel_%d.toml" % len(panel))
        try:
            outcome = sorted(bpy.ops.scene.save_scene_profile(
                filepath=panel_path, entry_name=entry))
        except RuntimeError as exc:
            # The operator's ERROR report, raised to a script that calls it.
            outcome = ["refused: " + str(exc)[:80]]
        panel[entry] = (outcome, os.path.exists(panel_path))
    mcp_check(result, "F_profile_entry_names",
              refused_entry and not os.path.exists(tool_path)
              and all(o[0].startswith("refused") and not written
                      for o, written in panel.values()),
              {"tool": refused_entry, "panel": panel})

    # ----- G ---------------------------------------------------------
    grp = next(g for g in __import__(pkg + ".models.groups", fromlist=["_"])
               .iterate_active_object_groups(bpy.context.scene) if g.uuid == uuid)
    refused_map, _ = call("add_material_map", {
        "group_uuid": uuid, "parameter": "bend", "source_type": "VERTEX_GROUP",
        "source_name": "w\ng", "target_value": 0.5})
    maps_after_refusal = len(grp.material_maps)
    map_refused, _ = call("add_material_map", {
        "group_uuid": uuid, "parameter": "bend", "source_type": "VERTEX_GROUP",
        "source_name": "pin", "target_value": 0.5})
    refused_set, _ = call("set_material_map", {"group_uuid": uuid, "index": 0,
                                               "source_name": "p\u202eq"})
    item = grp.material_maps[0] if len(grp.material_maps) else None
    if item is not None:
        item.source_name = "r\ns"   # what the panel's field does
    state = __import__(pkg + ".models.groups", fromlist=["_"]).get_addon_data(
        bpy.context.scene).state
    before_project = state.project_name
    refused_project, _ = call("set_scene_parameters", {"project_name": "pr\noj"})
    kept_project = state.project_name
    stored_project, _ = call("set_scene_parameters", {"project_name": "bad name"})
    mcp_check(result, "G_map_source_and_project_names",
              refused_map and maps_after_refusal == 0 and not map_refused
              and refused_set and item is not None and item.source_name == "pin"
              and refused_project and kept_project == before_project
              and not stored_project and state.project_name == "bad name",
              {"map": (refused_map, maps_after_refusal, map_refused),
               "set": refused_set, "source": None if item is None else item.source_name,
               "project": (refused_project, before_project, kept_project,
                           stored_project, state.project_name)})
except BaseException as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
finally:
    try:
        __import__(pkg + ".mcp.mcp_server", fromlist=["_"]).stop_mcp_server()
    except Exception:
        pass
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return ml.MCP_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 120.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
