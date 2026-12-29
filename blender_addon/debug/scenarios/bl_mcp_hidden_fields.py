# File: scenarios/bl_mcp_hidden_fields.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# An MCP tool takes what the panel offers, against a real Blender.
#
# A value the panel hides or greys out is read by nothing, so a tool that
# stores one reports success for a change that never reaches the solver. Each
# check below asks for such a value, requires the refusal to name it and to
# leave the whole add-on state untouched, and then makes the accepted form of
# the same request and reads it back.
#
# It also holds the tools to the side effects of the buttons beside them: an
# added invisible collider is previewed, deleting a group does not move the
# current-group handle, and Delete All with no group is refused.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

BACKENDS = ("real",)

NEEDS_BLENDER = True

# macOS GitHub-hosted runners block loopback HTTP from urllib to Blender's
# in-process MCP server, so the rig does not select this scenario there.
PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    groups = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    def mesh(name, kind, x):
        if kind == "cube":
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(x, 0.0, 0.0))
        else:
            bpy.ops.mesh.primitive_grid_add(
                x_subdivisions=3, y_subdivisions=3, size=1.0,
                location=(x, 0.0, 0.0))
        bpy.context.active_object.name = name

    mesh("Solid", "cube", 0.0)
    mesh("Cloth", "grid", 3.0)
    mesh("Cloth2", "grid", 6.0)
    mesh("Hard", "cube", 12.0)
    bpy.ops.object.effector_add(type="WIND", location=(0.0, 0.0, 3.0))
    bpy.context.active_object.name = "Wind"
    bpy.ops.object.select_all(action="DESELECT")

    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port

    counter = [0]

    def call(tool, **arguments):
        counter[0] += 1
        payload, _raw = mcp_tool(
            pkg, url, tool, arguments, request_id=counter[0])
        return payload

    def must(tool, **arguments):
        payload = call(tool, **arguments)
        if payload.get("status") != "success":
            # Recorded and not raised, so one wrong refusal leaves every
            # other check still measured.
            mcp_check(result, "accepted_%d_%s" % (counter[0], tool), False,
                      {"arguments": arguments, "payload": payload})
        return payload

    def walk(owner, path, out):
        for prop in owner.bl_rna.properties:
            key = prop.identifier
            if key == "rna_type":
                continue
            value = getattr(owner, key)
            here = path + "." + key
            if prop.type == "COLLECTION":
                out[here + "#"] = len(value)
                for index, item in enumerate(value):
                    walk(item, "%s[%d]" % (here, index), out)
            elif prop.type == "POINTER":
                if isinstance(value, bpy.types.PropertyGroup):
                    walk(value, here, out)
                else:
                    out[here] = None if value is None else value.name
            elif isinstance(value, (str, int, float, bool)):
                out[here] = value
            elif isinstance(value, set):
                out[here] = sorted(value)
            else:
                out[here] = repr(tuple(value))

    def data():
        return groups.get_addon_data(bpy.context.scene)

    def snapshot():
        out = {}
        walk(data(), "A", out)
        out.pop("A.state.overlay_version", None)
        return out

    def refused(label, needle, tool, **arguments):
        before = snapshot()
        payload = call(tool, **arguments)
        after = snapshot()
        changed = sorted(
            k for k in set(before) | set(after)
            if before.get(k) != after.get(k))
        message = payload.get("message") or ""
        mcp_check(
            result, "refused_" + label,
            payload.get("status") == "error" and needle in message
            and not changed,
            {"status": payload.get("status"), "message": message,
             "changed": changed[:8]})

    def holds(label, value, expected):
        mcp_check(result, label, value == expected,
                  {"value": value, "expected": expected})

    ids = {}
    for kind, names in (("SOLID", ["Solid"]), ("SHELL", ["Cloth", "Cloth2"]),
                        ("PDRD", ["Hard"])):
        ids[kind] = must("create_group", type=kind)["group_uuid"]
        must("add_objects_to_group", group_uuid=ids[kind], object_names=names)

    def group(kind):
        return next(
            g for g in groups.iterate_active_object_groups(bpy.context.scene)
            if g.uuid == ids[kind])

    S = ids["SHELL"]
    V = ids["SOLID"]

    # ----- material fields behind a switch -------------------------
    refused("strain_limit_off", "enable_strain_limit",
            "set_group_material_properties", group_uuid=S,
            properties={"strain_limit_percent": 4.0})
    refused("keyframe_strain_limit_off", "enable_strain_limit",
            "set_group_material_keyframe", group_uuid=S,
            property_name="strain_limit_percent", frame=5, value=3.0)
    refused("stitch_stiffness_without_stitch", "stitch_stiffness",
            "set_group_material_properties", group_uuid=S,
            properties={"stitch_stiffness": 2.0})
    refused("ratio_gap_against_stated_switch", "contact_gap_rat",
            "set_group_material_properties", group_uuid=S,
            properties={"use_group_bounding_box_diagonal": False,
                        "contact_gap_rat": 0.01})
    refused("keyframe_ratio_gap_without_ratio", "contact_gap",
            "set_group_material_keyframe", group_uuid=S,
            property_name="contact_gap", frame=5, value=0.002)
    must("set_group_material_properties", group_uuid=S,
         properties={"enable_strain_limit": True, "strain_limit_percent": 4.0})
    must("set_group_material_keyframe", group_uuid=S,
         property_name="strain_limit_percent", frame=5, value=3.0)
    holds("strain_limit_written_with_switch",
          group("SHELL").enable_strain_limit, True)
    # The skin's own strain limit is drawn inside the skin box, so it is
    # offered only while both switches are on.
    refused("skin_strain_limit_without_limit_switch", "enable_skin_strain_limit",
            "set_group_material_properties", group_uuid=V,
            properties={"enable_skin": True, "skin_strain_limit_percent": 7.0})
    must("set_group_material_properties", group_uuid=V,
         properties={"enable_skin": True, "enable_skin_strain_limit": True,
                     "skin_strain_limit_percent": 7.0})
    must("set_group_material_properties", group_uuid=V,
         properties={"enable_skin": False})
    refused("skin_strain_limit_with_skin_off", "enable_skin",
            "set_group_material_properties", group_uuid=V,
            properties={"skin_strain_limit_percent": 9.0})
    must("set_group_material_properties", group_uuid=V,
         properties={"enable_skin": True, "skin_strain_limit_percent": 9.0})
    holds("skin_strain_limit_written_with_both_switches",
          group("SOLID").skin_strain_limit_percent, 9.0)
    refused("allowance_list_off", "allow_self_intersection",
            "set_intersection_allowance_objects", group_uuid=S,
            allowance="self", object_names=["Cloth"])
    must("set_group_material_properties", group_uuid=S,
         properties={"allow_self_intersection": True})
    must("set_intersection_allowance_objects", group_uuid=S,
         allowance="self", object_names=["Cloth"])

    # ----- velocity keyframes --------------------------------------
    refused("custom_axis_unread", "angular_axis_custom",
            "add_velocity_keyframe", group_uuid=S, object_name="Cloth",
            frame=2, direction=[0, 0, 1], speed=1.0,
            angular_axis_custom=[1, 0, 0])
    refused("angular_speed_with_angular_off", "angular_speed",
            "add_velocity_keyframe", group_uuid=S, object_name="Cloth",
            frame=2, direction=[0, 0, 1], speed=1.0, angular_speed=90.0,
            enable_angular=False)
    must("add_velocity_keyframe", group_uuid=S, object_name="Cloth", frame=2,
         direction=[0, 0, 1], speed=1.0, angular_speed=90.0,
         angular_axis="CUSTOM", angular_axis_custom=[1, 0, 0])
    refused("direction_with_translation_off", "direction",
            "set_velocity_keyframe", group_uuid=S, object_name="Cloth",
            index=0, enable_translational=False, direction=[1, 0, 0])
    must("set_velocity_keyframe", group_uuid=S, object_name="Cloth",
         index=0, enable_translational=False)
    refused("spin_with_angular_off", "angular_speed",
            "set_velocity_keyframe", group_uuid=S, object_name="Cloth",
            index=0, enable_angular=False, angular_speed=10.0)

    # The Python API drops the custom vector only where the tool would
    # refuse it, so it keeps one whose axis is spelled in lower case.
    api = __import__(pkg + ".ops.api", fromlist=["solver"]).solver
    api.get_group(S).set_velocity(
        "Cloth2", direction=(0, 0, 1), speed=1.0, angular_speed=30.0,
        angular_axis="custom", angular_axis_custom=(1.0, 0.0, 0.0))
    second = next(
        a for a in group("SHELL").assigned_objects
        if len(a.velocity_keyframes) and a.name == "Cloth2")
    holds("api_lower_case_custom_axis_kept",
          [second.velocity_keyframes[0].angular_axis,
           [round(c, 4) for c in second.velocity_keyframes[0].angular_axis_custom]],
          ["CUSTOM", [1.0, 0.0, 0.0]])

    # ----- collision windows, locks, tet backend -------------------
    refused("window_while_off", "collision window", "add_collision_window",
            group_uuid=V, object_name="Solid", frame_start=1, frame_end=5)
    must("set_use_collision_windows", group_uuid=V, enable=True)
    must("add_collision_window", group_uuid=V, object_name="Solid",
         frame_start=1, frame_end=5)
    must("set_use_collision_windows", group_uuid=V, enable=False)
    refused("edit_window_while_off", "collision window",
            "set_collision_window", group_uuid=V, object_name="Solid",
            index=0, frame_end=9)
    refused("lock_field_while_off", "lock_rotation_prohibit_axis",
            "set_object_locks", group_uuid=V, object_name="Solid",
            lock_rotation_prohibit_axis=True)
    must("set_object_locks", group_uuid=V, object_name="Solid",
         lock_rotation_enable=True, lock_rotation_axis=[0, 0, 1],
         lock_rotation_prohibit_axis=True)
    refused("other_backend_value", "tetgen_min_ratio",
            "set_object_tet_settings", group_uuid=V, object_name="Solid",
            tetgen_min_ratio=2.0)
    must("set_object_tet_settings", group_uuid=V, object_name="Solid",
         tet_backend="TETGEN", tetgen_min_ratio=2.0)
    refused("ftetwild_value_on_tetgen", "ftetwild_epsilon",
            "set_object_tet_settings", group_uuid=V, object_name="Solid",
            ftetwild_epsilon=0.001)

    # ----- pin operation centers -----------------------------------
    must("create_vertex_group", object_name="Cloth", name="Hem",
         indices=[0, 1])
    must("add_pin_vertex_group", group_uuid=S,
         vertex_group_identifier="Cloth::Hem")
    pin = dict(group_uuid=S, vertex_group_identifier="Cloth::Hem")
    refused("center_unread_by_mode", "spin_center", "add_pin_operation",
            op_type="SPIN", spin_center_mode="CENTROID",
            spin_center=[1, 2, 3], **pin)
    refused("two_centers", "spin_center_vertex", "add_pin_operation",
            op_type="SPIN", spin_center=[1, 2, 3], spin_center_vertex=1, **pin)
    must("add_pin_operation", op_type="SPIN", spin_center=[1, 2, 3], **pin)
    op = group("SHELL").pin_vertex_groups[0].operations[0]
    holds("position_selects_absolute",
          [op.spin_center_mode, [round(c, 4) for c in op.spin_center]],
          ["ABSOLUTE", [1.0, 2.0, 3.0]])
    refused("vertex_on_absolute", "spin_center_vertex", "set_pin_operation",
            index=0, spin_center_vertex=1, **pin)
    must("set_pin_operation", index=0, spin_center_mode="VERTEX",
         spin_center_vertex=1, **pin)
    must("add_pin_operation", op_type="SCALE",
         scale_center_direction=[1, 0, 0], **pin)
    holds("direction_selects_max_towards",
          group("SHELL").pin_vertex_groups[0].operations[0].scale_center_mode,
          "MAX_TOWARDS")

    # ----- colliders and dynamic parameters ------------------------
    must("add_invisible_sphere", position=[0, 0, -3], radius=0.5)
    must("add_invisible_wall", position=[0, 0, -5], normal=[0, 0, 1])
    colliders = data().state.invisible_colliders
    holds("added_colliders_previewed",
          [c.show_preview for c in colliders], [True, True])
    refused("duration_while_off", "active_duration",
            "set_collider_properties", index=0, active_duration=9)
    must("set_collider_properties", index=0, enable_active_duration=True,
         active_duration=9)
    refused("held_collider_radius", "radius", "add_collider_keyframe",
            index=0, frame=10, use_hold=True, radius=0.9)
    must("add_collider_keyframe", index=0, frame=10, use_hold=True)
    must("add_dynamic_param", param_type="GRAVITY")
    refused("held_gravity", "gravity", "add_dynamic_param_keyframe",
            param_type="GRAVITY", frame=10, use_hold=True, gravity=[0, 0, 1])
    must("add_dynamic_param_keyframe", param_type="GRAVITY", frame=10,
         use_hold=True)

    # ----- scene parameters, merge pair, force fields --------------
    refused("schwarz_levels_without_schwarz", "schwarz_levels",
            "set_scene_parameters", schwarz_levels=1)
    must("set_scene_parameters", precond="SCHWARZ", schwarz_levels=1)
    holds("schwarz_levels_written", data().state.schwarz_levels, "LEVEL_1")
    must("add_merge_pair", object_a="Cloth2", object_b="Solid")
    must("set_group_type", group_uuid=V, type="PDRD")
    refused("stiffness_on_unstitchable", "stitch_stiffness",
            "set_merge_pair_properties", object_a="Cloth2", object_b="Solid",
            stitch_stiffness=3.0)
    must("set_merge_pair_properties", object_a="Cloth2", object_b="Solid",
         show_stitch=False)
    refused("preview_resolution_hidden", "preview_resolution",
            "set_force_field_settings", preview_resolution=[4, 4, 4])
    refused("script_targets_without_script", "SCRIPT",
            "set_force_field_targets", source="SCRIPT", group_uuids=[S])
    must("set_force_field_targets", source="SCRIPT")
    must("set_force_field_settings", new_script=True)
    must("set_force_field_targets", source="SCRIPT", group_uuids=[S])
    listed = bpy.data.collections.new("Fields")
    bpy.context.scene.collection.children.link(listed)
    must("set_force_field_settings", collection="Fields")
    refused("unlisted_field", "Wind", "set_force_field_targets",
            source="Wind", group_uuids=[S])
    listed.objects.link(bpy.data.objects["Wind"])
    must("set_force_field_targets", source="Wind", group_uuids=[S])
    bpy.data.objects["Wind"].field.type = "BOID"
    refused("unsendable_field", "Wind", "set_force_field_targets",
            source="Wind", group_uuids=[S])

    # ----- group buttons -------------------------------------------
    current = data().state.current_group_uuid
    must("delete_group", group_uuid=S)
    holds("delete_keeps_current_group",
          data().state.current_group_uuid, current)
    must("delete_all_groups")
    refused("delete_all_with_none", "no group", "delete_all_groups")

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
