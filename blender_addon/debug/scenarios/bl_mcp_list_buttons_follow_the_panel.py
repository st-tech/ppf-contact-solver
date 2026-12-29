# File: scenarios/bl_mcp_list_buttons_follow_the_panel.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# get_ui_element_status reports the greying of a list's Remove and move
# buttons that the panel shows.
#
# The panels grey those buttons with can_remove / can_move on the list's
# selected row. The operators had no poll of their own, so the tool reported
# clickable=true for a button with no row behind it. Each now polls the same
# test, for the scene (a poll sees no group_index).
#
#   A. ``no_rows_means_no_clickable_button`` -- with a group and no row in any
#      list, every Remove and move button reports clickable=false.
#   B. ``a_row_lights_remove_not_move`` -- with one row in each list, the
#      Remove buttons report true and the move buttons stay false: one row has
#      no neighbour to swap with.
#   C. ``two_rows_light_move`` -- with two rows the move buttons report true.
#   D. ``emptied_lists_grey_again`` -- removing the rows greys all of them.
#
# Assertion-only: no server / build / run.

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

REMOVE = (
    "object.remove_velocity_keyframe", "object.remove_collision_window",
    "object.remove_static_op", "object.remove_pin_operation",
    "object.ppf_remove_material_map", "object.ppf_remove_material_map_sample",
    "scene.force_field_remove_group",
)
MOVE = (
    "object.move_static_op", "object.move_pin_operation",
    "object.move_pin_vertex_group",
)

try:
    for existing in list(bpy.data.objects):
        bpy.data.objects.remove(existing, do_unlink=True)
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=3, y_subdivisions=3, size=2)
    bpy.context.object.name = "Sheet"
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=3, y_subdivisions=3, size=2,
                                    location=(4, 0, 0))
    bpy.context.object.name = "Floor"

    bpy.ops.object.effector_add(type="TURBULENCE")
    bpy.context.object.name = "FFTurb"
    bpy.context.object.field.size = 1.0

    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    rid = [0]

    def call(name, arguments=None):
        rid[0] += 1
        payload, _raw = mcp_tool(pkg, url, name, arguments or {}, request_id=rid[0])
        return payload

    def must(name, arguments=None):
        payload = call(name, arguments)
        if payload.get("status") != "success":
            raise RuntimeError("%s(%r): %r" % (name, arguments, payload))
        return payload

    def clickable():
        ops = must("get_ui_element_status", {"element_type": "operator"})[
            "elements"]["operators"]
        by = {o["bl_idname"]: o["clickable"] for o in ops}
        return {k: by[k] for k in REMOVE + MOVE}

    groups = __import__(pkg + ".models.groups", fromlist=["x"])
    shell = must("create_group", {"name": "Cloth", "type": "SHELL"})["group_uuid"]
    must("add_objects_to_group", {"group_uuid": shell, "object_names": ["Sheet"]})
    static = must("create_group", {"name": "Wall", "type": "STATIC"})["group_uuid"]
    must("add_objects_to_group", {"group_uuid": static, "object_names": ["Floor"]})
    must("create_vertex_group", {"object_name": "Sheet", "name": "Hold",
                                 "indices": [0, 1]})
    must("create_vertex_group", {"object_name": "Sheet", "name": "Hold2",
                                 "indices": [2, 3]})
    must("set_use_collision_windows", {"group_uuid": shell, "enable": True})
    scene = bpy.context.scene

    # ----- A --------------------------------------------------------
    first = clickable()
    mcp_check(result, "A_no_rows_means_no_clickable_button",
              not any(first.values()), {"clickable": first})

    # ----- B --------------------------------------------------------
    pin1 = {"group_uuid": shell, "vertex_group_identifier": "Sheet::Hold"}
    pin2 = {"group_uuid": shell, "vertex_group_identifier": "Sheet::Hold2"}
    must("add_pin_vertex_group", pin1)
    must("add_pin_operation", dict(pin1, op_type="MOVE_BY", frame_start=1,
                                   frame_end=5, delta=[1, 0, 0]))
    must("add_velocity_keyframe", {"group_uuid": shell, "object_name": "Sheet",
                                   "frame": 3, "direction": [1, 0, 0], "speed": 1.0})
    must("add_collision_window", {"group_uuid": shell, "object_name": "Sheet",
                                  "frame_start": 1, "frame_end": 10})
    must("add_static_op", {"group_uuid": static, "object_name": "Floor",
                           "op_type": "MOVE_BY", "frame_start": 1, "frame_end": 5,
                           "delta": [1, 0, 0]})
    must("add_material_map", {"group_uuid": shell, "parameter": "young-mod",
                              "source_type": "VERTEX_GROUP", "source_name": "Hold",
                              "target_value": 2000.0})
    must("add_material_map_sample", {"group_uuid": shell, "index": 0, "frame": 10,
                                     "source_name": "Hold2"})
    must("set_force_field_targets", {"source": "FFTurb", "group_uuids": [shell]})
    for g in groups.iterate_active_object_groups(scene):
        # What a click on the object's row in each list selects.
        if g.uuid == shell:
            g.velocity_object_selection = g.assigned_objects[0].uuid
            g.collision_window_object_selection = g.assigned_objects[0].uuid
        else:
            g.assigned_objects_index = 0
    targets = __import__(pkg + ".models.force_field_targets", fromlist=["x"])
    state = groups.get_addon_data(scene).state
    targets.entry_for(state, bpy.data.objects["FFTurb"]).groups_index = 0
    one = clickable()
    mcp_check(result, "B_a_row_lights_remove_not_move",
              all(one[k] for k in REMOVE) and not any(one[k] for k in MOVE),
              {"clickable": one})

    # ----- C --------------------------------------------------------
    must("add_pin_vertex_group", pin2)
    must("add_pin_operation", dict(pin1, op_type="SPIN", frame_start=6,
                                   frame_end=9, spin_axis=[0, 0, 1],
                                   spin_angular_velocity=90.0))
    must("add_static_op", {"group_uuid": static, "object_name": "Floor",
                           "op_type": "SCALE", "frame_start": 6, "frame_end": 9,
                           "scale_factor": 2.0})
    for g in groups.iterate_active_object_groups(scene):
        if g.uuid == shell:
            g.pin_vertex_groups_index = 0  # the pin holding two steps
    two = clickable()
    mcp_check(result, "C_two_rows_light_move", all(two[k] for k in MOVE),
              {"clickable": two})

    # ----- D --------------------------------------------------------
    must("clear_pin_operations", pin1)
    must("remove_pin_vertex_group", pin2)
    must("remove_pin_vertex_group", pin1)
    must("clear_static_ops", {"group_uuid": static, "object_name": "Floor"})
    must("clear_velocity_keyframes", {"group_uuid": shell, "object_name": "Sheet"})
    must("clear_collision_windows", {"group_uuid": shell, "object_name": "Sheet"})
    must("remove_material_map", {"group_uuid": shell, "index": 0})
    must("set_force_field_targets", {"source": "FFTurb", "group_uuids": None})
    last = clickable()
    mcp_check(result, "D_emptied_lists_grey_again", not any(last.values()),
              {"clickable": last})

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
