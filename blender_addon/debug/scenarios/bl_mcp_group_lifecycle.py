# File: scenarios/bl_mcp_group_lifecycle.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The dynamics group lifecycle over MCP, from create to clear_solver. A group
# is the unit the solver simulates, so this is the arc every agent-driven
# scene walks before anything else can happen.
#
# Assertions:
#   A. ``create_rename_and_type`` -- a new group is SOLID, renaming reports
#      both names, and set_group_type accepts a valid type.
#   B. ``invalid_type_names_the_valid_ones`` -- an unknown type is refused
#      with every accepted type listed.
#   C. ``assignment_and_inclusion`` -- objects assign to the group, get_group
#      reports them, and set_object_included flips one without unassigning it.
#   D. ``unknown_group_is_refused_on_every_path`` -- get_group, rename_group
#      and duplicate_group each refuse an unknown uuid with the same wording.
#   E. ``geometry_queries_answer_and_refuse`` -- get_average_edge_length and
#      get_object_bounding_box_diagonal measure a real object, and each names
#      an object that is not in the scene.
#   F. ``duplicate_copies_settings_not_membership`` -- duplicate_group makes a
#      group with its own uuid, a derived name and the source's type, and
#      leaves the objects where they were: an object belongs to one group, so
#      a copy that took the membership would empty the original.
#   G. ``get_active_groups_does_not_write`` -- the listing is annotated
#      readOnlyHint, which is a factual claim, so a call must leave the
#      groups' stored display indices exactly as it found them.
#   H. ``removal_and_clear_solver`` -- removing an object twice refuses the
#      second time, remove_all reports the count, and clear_solver leaves no
#      active group.
#   I. ``keyframes_leave_with_their_group`` -- deleting a group takes its
#      material keyframes, so the next group made in its slot is not animated;
#      another group's keyframes stay; delete_all_groups takes theirs, and
#      clear_solver takes the scene settings' keyframes too.
#   J. ``deleted_and_renamed_members`` -- before the deferred cleanup has run
#      (it acts only on the scene shown, so a change made from another scene
#      waits for the next edit), a deleted member reads as "missing" next to
#      the live ones, a renamed one reads by its present name, and
#      remove_object_from_group takes the missing row out by its name, as the
#      panel's Remove button does on its "(Missing)" row. The deleted object's
#      pin and merge pair are removed by the names their listings report, as
#      the panel's Remove buttons take out those rows.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

# RUNS ON THE REAL BACKEND, established by RUNNING it rather than by reading
# it. It drives the addon's in-process MCP server and never asks the solver to
# step, so nothing in it is backend-specific. A rig run against a CPU build
# passed it, and that run is the evidence this line rests on.
BACKENDS = ("real",)

NEEDS_BLENDER = True

# macOS runners block loopback HTTP to Blender's in-process MCP server, so the
# rig does not select this scenario there.
PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

_rid = [500]


def call(name, args=None):
    _rid[0] += 1
    payload, _raw = mcp_tool(pkg, url, name, args or {}, request_id=_rid[0])
    return payload


def stored_indices():
    # Read the groups' own display indices straight off the RNA, which is what
    # a readOnly claim is measured against.
    groups_mod = __import__(pkg + ".models.groups",
                           fromlist=["iterate_active_object_groups"])
    return [g.index for g in groups_mod.iterate_active_object_groups(bpy.context.scene)]


try:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    for name, loc in (("Alpha", (0, 0, 0)), ("Beta", (3, 0, 0))):
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4,
                                        size=2, location=loc)
        bpy.context.object.name = name

    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    call("clear_solver")
    result["phases"].append((time.time(), "scene_built"))

    # ----- A --------------------------------------------------------
    created = call("create_group")
    group = created["group_uuid"]
    renamed = call("rename_group", {"group_uuid": group, "name": "Cloth"})
    typed = call("set_group_type", {"group_uuid": group, "type": "SHELL"})
    mcp_check(result, "A_create_rename_and_type",
              created.get("status") == "success"
              and (created.get("group") or {}).get("object_type") == "SOLID"
              and renamed.get("status") == "success" and renamed.get("name") == "Cloth"
              and typed.get("status") == "success" and typed.get("type") == "SHELL",
              {"created": created.get("group"), "renamed": renamed, "typed": typed})

    # ----- B --------------------------------------------------------
    bad_type = call("set_group_type", {"group_uuid": group, "type": "BOGUS"})
    message_b = bad_type.get("message", "")
    mcp_check(result, "B_invalid_type_names_the_valid_ones",
              bad_type.get("status") == "error" and "BOGUS" in message_b
              and all(t in message_b for t in
                      ("SOLID", "SHELL", "ROD", "STATIC", "PDRD", "SAND")),
              {"reply": bad_type})

    # ----- C --------------------------------------------------------
    assigned = call("add_objects_to_group",
                    {"group_uuid": group, "object_names": ["Alpha", "Beta"]})
    fetched = call("get_group", {"group_uuid": group}).get("group") or {}
    excluded = call("set_object_included",
                    {"group_uuid": group, "object_name": "Beta", "included": False})
    after_c = call("get_group", {"group_uuid": group}).get("group") or {}
    flags = {o.get("name"): o.get("included") for o in (after_c.get("assigned_objects") or [])}
    mcp_check(result, "C_assignment_and_inclusion",
              assigned.get("status") == "success" and len(assigned.get("added_objects") or []) == 2
              and fetched.get("object_count") == 2
              and excluded.get("status") == "success" and excluded.get("included") is False
              # Excluding does not unassign: the object stays in the group.
              and after_c.get("object_count") == 2
              and flags == {"Alpha": True, "Beta": False},
              {"assigned": assigned, "flags": flags, "count": after_c.get("object_count")})

    # ----- D --------------------------------------------------------
    refusals = {
        "get_group": call("get_group", {"group_uuid": "nope"}),
        "rename_group": call("rename_group", {"group_uuid": "nope", "name": "x"}),
        "duplicate_group": call("duplicate_group", {"group_uuid": "nope"}),
    }
    mcp_check(result, "D_unknown_group_is_refused_on_every_path",
              all(v.get("status") == "error" and "nope" in v.get("message", "")
                  and "not found" in v.get("message", "")
                  for v in refusals.values()),
              {k: v.get("message") for k, v in refusals.items()})

    # ----- E --------------------------------------------------------
    edge = call("get_average_edge_length", {"object_name": "Alpha"})
    diag = call("get_object_bounding_box_diagonal", {"object_name": "Alpha"})
    edge_missing = call("get_average_edge_length", {"object_name": "Ghost"})
    diag_missing = call("get_object_bounding_box_diagonal", {"object_name": "Ghost"})
    mcp_check(result, "E_geometry_queries_answer_and_refuse",
              edge.get("status") == "success" and edge.get("average_edge_length", 0) > 0
              and edge.get("total_vertices", 0) > 0
              and diag.get("status") == "success"
              and diag.get("largest_diagonal_distance", 0) > 0
              # The box around the vertices lies inside the box around the
              # corners of the local bounding box, so its diagonal is no longer.
              and 0 < diag.get("contact_length_diagonal", 0)
              <= diag.get("largest_diagonal_distance", 0) * (1.0 + 1.0e-6)
              and edge_missing.get("status") == "error" and "Ghost" in edge_missing.get("message", "")
              and diag_missing.get("status") == "error" and "Ghost" in diag_missing.get("message", ""),
              {"edge": edge.get("average_edge_length"),
               "diagonal": diag.get("largest_diagonal_distance"),
               "contact_length_diagonal": diag.get("contact_length_diagonal"),
               "edge_missing": edge_missing.get("message"),
               "diag_missing": diag_missing.get("message")})

    # An object with no geometry has no extent, so no diagonal is made up for it.
    bpy.data.objects.new("Marker", None)
    bpy.context.scene.collection.objects.link(bpy.data.objects["Marker"])
    marker = call("get_object_bounding_box_diagonal", {"object_name": "Marker"})
    mcp_check(result, "E2_object_without_extent_is_refused",
              marker.get("status") == "error" and "Marker" in marker.get("message", "")
              and "EMPTY" in marker.get("message", "")
              and "largest_diagonal_distance" not in marker,
              {"reply": marker})

    # ----- F --------------------------------------------------------
    copy = call("duplicate_group", {"group_uuid": group})
    copy_uuid = copy.get("group_uuid")
    copy_group = call("get_group", {"group_uuid": copy_uuid}).get("group") or {}
    source_after = call("get_group", {"group_uuid": group}).get("group") or {}
    mcp_check(result, "F_duplicate_copies_settings_not_membership",
              copy.get("status") == "success"
              and copy_uuid and copy_uuid != group
              and copy.get("group_name") != "Cloth"
              and copy_group.get("object_type") == "SHELL"
              # An object belongs to one group, so the copy starts empty and
              # the source keeps everything it had.
              and copy_group.get("object_count") == 0
              and source_after.get("object_count") == 2,
              {"copy": copy, "copy_group": copy_group,
               "source_after": source_after.get("object_count")})

    # ----- G --------------------------------------------------------
    # Scramble the stored indices first: if the listing renumbers them, this
    # is where it shows.
    groups_mod = __import__(pkg + ".models.groups",
                           fromlist=["iterate_active_object_groups"])
    for g in groups_mod.iterate_active_object_groups(bpy.context.scene):
        g.index = 99
    before_g = stored_indices()
    listing = call("get_active_groups")
    after_g = stored_indices()
    mcp_check(result, "G_get_active_groups_does_not_write",
              listing.get("status") == "success"
              and listing.get("group_count") == 2
              and before_g == after_g and set(after_g) == {99},
              {"before": before_g, "after": after_g,
               "group_count": listing.get("group_count")})

    # ----- H --------------------------------------------------------
    rm = call("remove_object_from_group", {"group_uuid": group, "object_name": "Alpha"})
    rm_again = call("remove_object_from_group", {"group_uuid": group, "object_name": "Alpha"})
    rm_all = call("remove_all_objects_from_group", {"group_uuid": group})
    call("clear_solver")
    final = call("get_active_groups")
    mcp_check(result, "H_removal_and_clear_solver",
              rm.get("status") == "success"
              and rm_again.get("status") == "error" and "Alpha" in rm_again.get("message", "")
              and rm_all.get("status") == "success" and rm_all.get("objects_removed") == 1
              and final.get("group_count") == 0 and final.get("groups") == [],
              {"removed": rm, "again": rm_again, "removed_all": rm_all, "final": final})

    # ----- I --------------------------------------------------------
    scene = bpy.context.scene
    core_utils = __import__(pkg + ".core.utils", fromlist=["get_id_fcurves"])

    def curve_paths():
        return sorted(f.data_path for f in core_utils.get_id_fcurves(scene))

    def keyed_group():
        uuid = call("create_group", {"type": "SHELL"})["group_uuid"]
        call("set_group_material_keyframe",
             {"group_uuid": uuid, "property_name": "friction",
              "frame": 5, "value": 0.2})
        return uuid

    def keys(uuid):
        return call("list_group_material_keyframes",
                    {"group_uuid": uuid}).get("keyframes")

    first, second = keyed_group(), keyed_group()
    both = len(curve_paths())
    call("delete_group", {"group_uuid": first})
    reused = call("create_group", {"type": "SHELL"})["group_uuid"]
    after_delete = (keys(reused), keys(second), len(curve_paths()))
    call("delete_all_groups")
    after_all = curve_paths()
    keyed_group()
    # A keyed wind strength needs a direction (a zero one is refused).
    call("set_scene_parameters", {"wind_direction": [1.0, 0.0, 0.0]})
    call("set_scene_keyframe",
         {"setting": "wind_strength", "frame": 3, "value": 2.0})
    before_clear = len(curve_paths())
    call("clear_solver")
    after_clear = curve_paths()
    mcp_check(result, "I_keyframes_leave_with_their_group",
              both == 2 and after_delete[0] == {} and after_delete[1]
              and after_delete[2] == 1 and after_all == []
              and before_clear == 2 and after_clear == [],
              {"both": both, "after_delete": after_delete,
               "after_all": after_all, "before_clear": before_clear,
               "after_clear": after_clear})

    # ----- J --------------------------------------------------------
    # The driver holds the main thread, so the cleanup timer a depsgraph
    # update schedules has not run when these calls are answered.
    for name in ("Gone", "Stays", "Old"):
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=2, y_subdivisions=2)
        bpy.context.object.name = name
    member_group = call("create_group", {"type": "SHELL"})["group_uuid"]
    call("add_objects_to_group",
         {"group_uuid": member_group, "object_names": ["Gone", "Stays", "Old"]})
    gone_object = bpy.data.objects["Gone"]
    gone_object.vertex_groups.new(name="hold").add([0], 1.0, "ADD")
    call("add_pin_vertex_group",
         {"group_uuid": member_group, "vertex_group_identifier": "Gone::hold"})
    call("add_merge_pair", {"object_a": "Gone", "object_b": "Stays"})
    bpy.data.objects.remove(gone_object)
    bpy.data.objects["Old"].name = "New"
    listed = call("get_group", {"group_uuid": member_group}).get("group") or {}
    rows = [(o.get("name"), o.get("missing"))
            for o in (listed.get("assigned_objects") or [])]
    detail = call("get_group_objects", {"group_uuid": member_group})
    detail_rows = [(o.get("name"), o.get("missing"), o.get("vertex_count"))
                   for o in (detail.get("objects") or [])]
    info = call("get_scene_info")
    info_group = [g for g in (info.get("groups") or [])
                  if g.get("uuid") == member_group]
    in_group = {o.get("name"): o.get("in_group") for o in (info.get("objects") or [])}
    no_pin = call("remove_pin_vertex_group",
                  {"group_uuid": member_group,
                   "vertex_group_identifier": "Gone::other"})
    no_pair = call("remove_merge_pair", {"object_a": "Gone", "object_b": "New"})
    pin_gone = call("remove_pin_vertex_group",
                    {"group_uuid": member_group,
                     "vertex_group_identifier": "Gone::hold"})
    pair_gone = call("remove_merge_pair",
                     {"object_a": "Stays", "object_b": "Gone"})
    dependents = (
        call("list_pins", {"group_uuid": member_group}).get("pins"),
        call("list_merge_pairs").get("pairs"),
    )
    not_there = call("remove_object_from_group",
                     {"group_uuid": member_group, "object_name": "Never"})
    gone = call("remove_object_from_group",
                {"group_uuid": member_group, "object_name": "Gone"})
    left = [o.get("name") for o in (call(
        "get_group", {"group_uuid": member_group}
    ).get("group") or {}).get("assigned_objects") or []]
    mcp_check(result, "J_deleted_and_renamed_members",
              rows == [("Gone", True), ("Stays", False), ("New", False)]
              and detail.get("status") == "success"
              and detail_rows == [("Gone", True, None), ("Stays", False, 9),
                                  ("New", False, 9)]
              and info_group
              and info_group[0].get("object_names") == ["Gone", "Stays", "New"]
              and info_group[0].get("missing_object_names") == ["Gone"]
              and in_group.get("New") is True and in_group.get("Stays") is True
              and not_there.get("status") == "error"
              and "Never" in not_there.get("message", "")
              and gone.get("status") == "success"
              and left == ["Stays", "New"]
              and no_pin.get("status") == "error"
              and no_pair.get("status") == "error"
              and pin_gone.get("status") == "success"
              and pair_gone.get("status") == "success"
              and dependents == ([], []),
              {"rows": rows, "detail": detail_rows or detail,
               "info": info_group, "in_group": in_group,
               "not_there": not_there, "gone": gone, "left": left,
               "no_pin": no_pin, "no_pair": no_pair, "pin_gone": pin_gone,
               "pair_gone": pair_gone, "dependents": dependents})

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
