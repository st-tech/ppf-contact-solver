# File: scenarios/bl_mcp_readback_roundtrip.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What a get_* or list_* tool reports is taken back by the set_* tool it is
# the read half of, and changes nothing.
#
# Background: a client that reads a setting and writes it back, to copy it, to
# restore it or to change one value of many, hands the writer every value the
# reader gave. The readers report fields the panel hides or greys out beside
# the ones it shows (the strain limit while the limit is off, a pin's pull
# strength on a hard pin, the ratio contact pair in absolute mode), and the
# writers refused those values, so the report could not be written back whole:
# set_group_material_properties refused a SHELL group's own report, both
# contact pairs of it among the first refusals, and a SAND group's grain
# radius.
#
# Every reply is read as a client reads it, with each float a C float widened
# to a double given as the decimal it was written with (0.02, not
# 0.019999999552965164): the old in-process reading let a SAND group's grain
# radius through that a client writing the report back had refused.
#
# A value a field already holds is not a change to it, so a writer leaves such
# a value out of the checks that exist to keep an unshown field from being
# changed. A value that DIFFERS is refused as before; each check below pairs
# the accepted write-back with the refusal of a changed value, so a guard that
# was loosened past this is caught.
#
#   A. material_report_written_back -- for a group of each of the six types,
#      the whole report of get_group_material_properties, in both contact
#      modes and with the switches on and off, is accepted and the report is
#      the same afterwards; a padlocked parameter and a keyframed one are
#      taken at the value they hold and refused at another.
#      A2. every bundled preset's parameters, written as properties of a group
#      of its type.
#   B. material_unshown_change_refused -- a changed value of a hidden field,
#      of the idle contact pair, and of a fixed parameter is still refused,
#      and the group is untouched.
#   C. scene_report_written_back -- get_scene_parameters' parameters, less the
#      three derived keys it adds, in each state of its switches.
#   D. force_field_and_connection_written_back -- the settings of both.
#   E. pin_and_object_reports_written_back -- list_pins, get_group_objects
#      (locks, hinge, rest shape), list_pin_operations, list_static_ops,
#      list_velocity_keyframes, list_invisible_colliders,
#      list_collision_windows, list_merge_pairs, list_material_maps, get_group
#      and get_viewport_previews, each into its writer.
#   F. every_reader_is_classified -- every get_* and list_* tool is either in
#      this scenario's table of read/write pairs or named as a read with no
#      writer, so a reader added without a decision fails here.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    groups_mod = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])
    dec = __import__(pkg + ".mcp.decorators", fromlist=["get_handler_registry"])
    registry = dec.get_handler_registry()

    wire = __import__(pkg + ".core.float_text", fromlist=["decimal_floats"])

    def call(tool, **args):
        # The reply as a client reads it: http_handler gives every float a C
        # float widened to a double as the decimal it was written with
        # (0.02, not 0.019999999552965164), and that is what a client writes
        # back.
        return wire.decimal_floats(registry[tool]["func"](args))

    def ok(reply):
        return reply.get("status") == "success"

    def check(name, good, details):
        result["checks"][name] = {"ok": bool(good), "details": details}

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    for name in "ABCDEF":
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4)
        bpy.context.active_object.name = name

    groups = {}
    for kind, objects in (
        ("SHELL", ["A", "B"]), ("SOLID", ["C"]), ("ROD", []),
        ("STATIC", ["D"]), ("PDRD", ["E"]), ("SAND", []),
    ):
        made = call("create_group", name="G" + kind, type=kind)
        groups[kind] = made["group_uuid"]
        if objects:
            added = call("add_objects_to_group", group_uuid=groups[kind],
                         object_names=objects)
            assert ok(added), added

    def report(uuid):
        return call("get_group_material_properties", group_uuid=uuid)["properties"]

    def values(uuid):
        return {name: entry["value"] for name, entry in report(uuid).items()}

    # ---------------------------------------------------------------- A
    failures_a = []
    for kind, uuid in groups.items():
        modes = [None]
        if "use_group_bounding_box_diagonal" in report(uuid):
            modes = [True, False]
        for mode in modes:
            if mode is not None:
                set_mode = call("set_group_material_properties", group_uuid=uuid,
                                properties={"use_group_bounding_box_diagonal": mode,
                                            **({"contact_gap": 0.002}
                                               if not mode else
                                               {"contact_gap_rat": 0.002})})
                if not ok(set_mode):
                    failures_a.append((kind, mode, "set mode", set_mode))
                    continue
            before = values(uuid)
            written = call("set_group_material_properties", group_uuid=uuid,
                           properties=before)
            after = values(uuid)
            if not ok(written) or before != after:
                failures_a.append((kind, mode, written.get("message"),
                                   {k: (before[k], after[k]) for k in before
                                    if before[k] != after[k]}))
    # The switches the report hides fields behind, turned on.
    for kind, switch in (("SHELL", "enable_strain_limit"),
                         ("SHELL", "enable_plasticity"),
                         ("SHELL", "enable_inflate"),
                         ("SHELL", "enable_bend_plasticity"),
                         ("SOLID", "enable_skin"),
                         ("SOLID", "allow_rest_proximity"),
                         ("STATIC", "enable_soft_constraint")):
        uuid = groups[kind]
        turned = call("set_group_material_properties", group_uuid=uuid,
                      properties={switch: True})
        before = values(uuid)
        written = call("set_group_material_properties", group_uuid=uuid,
                       properties=before)
        if not ok(turned) or not ok(written) or before != values(uuid):
            failures_a.append((kind, switch, written.get("message")))
        call("set_group_material_properties", group_uuid=uuid,
             properties={switch: False})
    # A padlocked and a keyframed parameter, reported with their value.
    gu = groups["SHELL"]
    call("set_group_material_locks", group_uuid=gu, locks={"friction": True})
    call("set_group_material_keyframe", group_uuid=gu, property_name="bend",
         frame=5, value=1.5)
    held_report = report(gu)
    flagged = (held_report["friction"].get("locked") is True
               and held_report["bend"].get("animated") is True)
    before = values(gu)
    written = call("set_group_material_properties", group_uuid=gu, properties=before)
    changed_lock = call("set_group_material_properties", group_uuid=gu,
                        properties={"friction": before["friction"] + 0.1})
    changed_key = call("set_group_material_properties", group_uuid=gu,
                       properties={"bend": before["bend"] + 1.0})
    if not (flagged and ok(written) and values(gu) == before
            and changed_lock.get("status") == "error"
            and changed_key.get("status") == "error"):
        failures_a.append(("locked and keyed", flagged, written.get("message"),
                           changed_lock.get("message"), changed_key.get("message")))
    call("set_group_material_locks", group_uuid=gu, locks={"friction": False})
    call("remove_group_material_keyframe", group_uuid=gu, property_name="bend", frame=5)
    check("A_material_report_written_back", not failures_a, failures_a)

    failures_p = []
    for preset in call("list_material_presets")["presets"]:
        written = call("set_group_material_properties",
                       group_uuid=groups[preset["object_type"]],
                       properties=preset["parameters"])
        if not ok(written):
            failures_p.append((preset["name"], written.get("message")))
    check("A2_presets_written_as_properties", not failures_p, failures_p)

    # ---------------------------------------------------------------- B
    refused = {}
    shell = groups["SHELL"]
    # The presets of A2 turned some switches on; B needs the strain limit off.
    call("set_group_material_properties", group_uuid=shell,
         properties={"enable_strain_limit": False})
    base = values(shell)
    refused["hidden_changed"] = call(
        "set_group_material_properties", group_uuid=shell,
        properties={"strain_limit_percent": 7.0})
    refused["idle_pair_changed"] = call(
        "set_group_material_properties", group_uuid=shell,
        properties={"use_group_bounding_box_diagonal": True,
                    "contact_gap_rat": base["contact_gap_rat"],
                    "contact_offset_rat": base["contact_offset_rat"],
                    "contact_gap": 0.004, "contact_offset": 0.001})
    refused["both_pairs_no_switch"] = call(
        "set_group_material_properties", group_uuid=shell,
        properties={"contact_gap": base["contact_gap"],
                    "contact_gap_rat": base["contact_gap_rat"]})
    refused["switch_against_pair"] = call(
        "set_group_material_properties", group_uuid=shell,
        properties={"use_group_bounding_box_diagonal": False,
                    "contact_gap_rat": 0.003})
    sand = groups["SAND"]
    radius = values(sand)["sand_grain_radius"]
    refused["sand_radius_changed"] = call(
        "set_group_material_properties", group_uuid=sand,
        properties={"sand_grain_radius": radius * 2})
    refused["static_self_off"] = call(
        "set_group_material_properties", group_uuid=groups["STATIC"],
        properties={"allow_self_intersection": False})
    untouched = values(shell) == base and values(sand)["sand_grain_radius"] == radius
    check("B_material_unshown_change_refused",
          all(reply.get("status") == "error" for reply in refused.values())
          and untouched,
          {k: v.get("message") for k, v in refused.items()})

    # ---------------------------------------------------------------- C
    def scene_values():
        params = call("get_scene_parameters")["parameters"]
        return {k: v for k, v in params.items() if not k.startswith("effective_")}

    failures_c = []
    for label, flags in (
        ("default", {}),
        ("scene_sources", {"use_scene_fps": True, "use_scene_gravity": True,
                           "use_scene_unit_scale": True,
                           "use_scene_frame_start": True}),
        ("schwarz", {"precond": "SCHWARZ"}),
        ("autosave", {"auto_save": True}),
        ("plain_again", {"use_scene_fps": False, "use_scene_gravity": False,
                         "use_scene_unit_scale": False,
                         "use_scene_frame_start": False,
                         "precond": "BLOCK_JACOBI", "auto_save": False}),
    ):
        if flags:
            setup = call("set_scene_parameters", **flags)
            if not ok(setup):
                failures_c.append((label, "setup", setup))
                continue
        before = scene_values()
        written = call("set_scene_parameters", **before)
        if not ok(written) or scene_values() != before:
            failures_c.append((label, written.get("message")))
    # A changed value of a greyed field is still refused.
    changed = call("set_scene_parameters", auto_save_interval=33)
    greyed_kept = (changed.get("status") == "error"
                   and scene_values()["auto_save_interval"] != 33)
    check("C_scene_report_written_back", not failures_c and greyed_kept,
          {"failures": failures_c, "changed": changed.get("message")})

    # ---------------------------------------------------------------- D
    failures_d = []
    ff_before = call("get_force_field_settings")["settings"]
    ff_written = call("set_force_field_settings", **ff_before)
    if not ok(ff_written) or call("get_force_field_settings")["settings"] != ff_before:
        failures_d.append(("force_field", ff_written.get("message")))
    ff_changed = call("set_force_field_settings", preview_resolution=[5, 5, 5])
    if ff_changed.get("status") != "error":
        failures_d.append(("force_field_changed_accepted", ff_changed))
    conn = call("get_connection_settings")["settings"]
    conn_values = {k: v["value"] for k, v in conn.items()}
    conn_written = call("set_connection_settings", settings=conn_values)
    conn_after = {k: v["value"] for k, v in
                  call("get_connection_settings")["settings"].items()}
    if not ok(conn_written) or conn_after != conn_values:
        failures_d.append(("connection", conn_written.get("message")))
    vis = call("get_visualization_settings")["settings"]
    vis_written = call("set_visualization_settings", **vis)
    if not ok(vis_written) or call("get_visualization_settings")["settings"] != vis:
        failures_d.append(("visualization", vis_written.get("message")))
    check("D_force_field_and_connection_written_back", not failures_d, failures_d)

    # ---------------------------------------------------------------- E
    failures_e = []

    def roundtrip(label, writer, args, reread):
        before = reread()
        reply = call(writer, **args)
        if not ok(reply) or reread() != before:
            failures_e.append((label, reply.get("message")))

    shell, solid, static, pdrd = (groups[k] for k in ("SHELL", "SOLID", "STATIC", "PDRD"))
    for obj, grp in (("A", shell), ("E", pdrd)):
        call("create_vertex_group", object_name=obj, name="pin", indices=[0, 1, 2])
        call("add_pin_vertex_group", group_uuid=grp,
             vertex_group_identifier=obj + "::pin")
    for t in ("MOVE_BY", "SPIN", "SCALE"):
        call("add_pin_operation", group_uuid=shell,
             vertex_group_identifier="A::pin", op_type=t)
        call("add_static_op", group_uuid=static, object_name="D", op_type=t)
    call("add_pin_operation", group_uuid=shell,
         vertex_group_identifier="A::pin", op_type="SPIN",
         spin_center_mode="VERTEX", spin_center_vertex=1)
    for t in ("SPIN", "MOVE_BY"):
        call("add_pin_operation", group_uuid=pdrd,
             vertex_group_identifier="E::pin", op_type=t)
    call("add_velocity_keyframe", group_uuid=solid, object_name="C", frame=1,
         direction=[1, 0, 0], speed=1.0)
    call("add_velocity_keyframe", group_uuid=solid, object_name="C", frame=10,
         direction=[1, 0, 0], speed=1.0, angular_axis="CUSTOM", angular_speed=20)
    call("add_invisible_sphere", position=[0, 0, 0], radius=1.0)
    call("add_invisible_wall", position=[0, 0, 0], normal=[0, 0, 1])
    call("set_use_collision_windows", group_uuid=shell, enable=True)
    call("add_collision_window", group_uuid=shell, object_name="A",
         frame_start=1, frame_end=10)
    call("add_merge_pair", object_a="A", object_b="B")
    call("create_vertex_group", object_name="A", name="vg", indices=[0, 1, 2])
    call("add_material_map", group_uuid=shell, parameter="friction",
         source_type="VERTEX_GROUP", source_name="vg", target_value=0.5)

    def pins(grp):
        return call("list_pins", group_uuid=grp)["pins"]

    def pin_ops(grp, ident):
        return call("list_pin_operations", group_uuid=grp,
                    vertex_group_identifier=ident)["operations"]

    for grp in (shell, pdrd):
        for pin in pins(grp):
            keys = ("use_pin_duration", "pin_duration", "use_pull", "pull_strength",
                    "fix_weight_threshold", "track_rest_pose_deformation",
                    "allow_intersection")
            roundtrip("pin " + pin["vertex_group_identifier"], "set_pin_settings",
                      dict({k: pin[k] for k in keys}, group_uuid=grp,
                           vertex_group_identifier=pin["vertex_group_identifier"]),
                      lambda grp=grp: pins(grp))
    for grp, ident in ((shell, "A::pin"), (pdrd, "E::pin")):
        for index, op in enumerate(pin_ops(grp, ident)):
            fields = {k: v for k, v in op.items() if k != "op_type"}
            roundtrip("pin op %s %d" % (ident, index), "set_pin_operation",
                      dict(fields, group_uuid=grp, vertex_group_identifier=ident,
                           index=index),
                      lambda grp=grp, ident=ident: pin_ops(grp, ident))
    for index, op in enumerate(call("list_static_ops", group_uuid=static,
                                    object_name="D")["static_ops"]):
        fields = {k: v for k, v in op.items() if k != "op_type"}
        roundtrip("static op %d" % index, "set_static_op",
                  dict(fields, group_uuid=static, object_name="D", index=index),
                  lambda: call("list_static_ops", group_uuid=static,
                               object_name="D")["static_ops"])
    for index, kf in enumerate(call("list_velocity_keyframes", group_uuid=solid,
                                    object_name="C")["keyframes"]):
        roundtrip("velocity keyframe %d" % index, "set_velocity_keyframe",
                  dict(kf, group_uuid=solid, object_name="C", index=index),
                  lambda: call("list_velocity_keyframes", group_uuid=solid,
                               object_name="C")["keyframes"])
    for collider in call("list_invisible_colliders")["colliders"]:
        fields = {k: v for k, v in collider.items() if k not in ("index", "type")}
        roundtrip("collider %d" % collider["index"], "set_collider_properties",
                  dict(fields, index=collider["index"]),
                  lambda: call("list_invisible_colliders")["colliders"])
    for index, window in enumerate(call("list_collision_windows", group_uuid=shell,
                                        object_name="A")["windows"]):
        roundtrip("window %d" % index, "set_collision_window",
                  dict(window, group_uuid=shell, object_name="A", index=index),
                  lambda: call("list_collision_windows", group_uuid=shell,
                               object_name="A")["windows"])
    for pair in call("list_merge_pairs")["pairs"]:
        roundtrip("merge pair", "set_merge_pair_properties",
                  {"object_a": pair["object_a"], "object_b": pair["object_b"],
                   "stitch_stiffness": pair["stitch_stiffness"],
                   "show_stitch": pair["show_stitch"]},
                  lambda: call("list_merge_pairs")["pairs"])
    for index, entry in enumerate(call("list_material_maps",
                                       group_uuid=shell)["maps"]):
        roundtrip("material map %d" % index, "set_material_map",
                  {"group_uuid": shell, "index": index,
                   **{k: entry[k] for k in ("parameter", "source_type",
                                            "source_name", "target_value",
                                            "enabled")}},
                  lambda: call("list_material_maps", group_uuid=shell)["maps"])
    for kind, uuid in groups.items():
        info = call("get_group", group_uuid=uuid)["group"]
        color = info["color"]
        roundtrip("overlay " + kind, "set_group_overlay_color",
                  {"group_uuid": uuid, "r": color[0], "g": color[1],
                   "b": color[2], "a": color[3], "show": info["show_overlay_color"]},
                  lambda uuid=uuid: call("get_group", group_uuid=uuid)["group"])
        roundtrip("windows switch " + kind, "set_use_collision_windows",
                  {"group_uuid": uuid, "enable": info["use_collision_windows"]},
                  lambda uuid=uuid: call("get_group", group_uuid=uuid)["group"])
        for item in call("get_group_objects", group_uuid=uuid)["objects"]:
            name = item["name"]
            roundtrip("included " + name, "set_object_included",
                      {"group_uuid": uuid, "object_name": name,
                       "included": item["included"]},
                      lambda uuid=uuid: call("get_group_objects", group_uuid=uuid))
            roundtrip("rest shape " + name, "set_rest_shape_source",
                      {"group_uuid": uuid, "object_name": name,
                       "source": item["rest_shape_source"]},
                      lambda uuid=uuid: call("get_group_objects", group_uuid=uuid))
            if kind == "SHELL":
                roundtrip("refine " + name, "set_object_refine_in_passes",
                          {"group_uuid": uuid, "object_name": name,
                           "refine_in_passes": item["refine_in_passes"]},
                          lambda uuid=uuid: call("get_group_objects", group_uuid=uuid))
                roundtrip("grain " + name, "set_grain_angle",
                          {"group_uuid": uuid, "object_name": name,
                           "angle": item["grain_angle"]},
                          lambda uuid=uuid: call("get_group_objects", group_uuid=uuid))
            if kind not in ("STATIC",):
                roundtrip("locks " + name, "set_object_locks",
                          dict(item["locks"], group_uuid=uuid, object_name=name),
                          lambda uuid=uuid: call("get_group_objects",
                                                 group_uuid=uuid))
            if kind == "PDRD":
                roundtrip("hinge " + name, "set_pdrd_hinge",
                          {"group_uuid": uuid, "object_name": name,
                           "enable": item["pdrd_hinge"]["enabled"],
                           "pca_axis": item["pdrd_hinge"]["pca_axis"]},
                          lambda uuid=uuid: call("get_group_objects",
                                                 group_uuid=uuid))
    for entry in call("get_viewport_previews")["groups"]:
        fields = {k: v for k, v in entry.items()
                  if k in ("velocity", "lock_translation", "pdrd_hinge", "pin_size")}
        if fields:
            roundtrip("preview " + entry["name"], "set_viewport_preview",
                      dict(fields, group_uuid=entry["group_uuid"]),
                      lambda: call("get_viewport_previews"))
    checkpoints = call("set_save_checkpoint_frames", frames=[5, 10])
    roundtrip("checkpoint frames", "set_save_checkpoint_frames",
              {"frames": call("list_save_checkpoint_frames")["frames"]},
              lambda: call("list_save_checkpoint_frames"))
    check("E_pin_and_object_reports_written_back",
          ok(checkpoints) and not failures_e, failures_e)

    # A changed value of a field the panel hides is still refused, on each.
    held = {k: call("get_group_objects", group_uuid=shell)["objects"][0]["locks"][k]
            for k in ("lock_translation_all", "lock_translation_axis")}
    still = {
        "lock_axis": call("set_object_locks", group_uuid=shell, object_name="A",
                          lock_translation_axis=[0.0, 1.0, 0.0]),
        "hinge_axle": call("set_pdrd_hinge", group_uuid=pdrd, object_name="E",
                           enable=False, pca_axis=1),
        "pin_duration": call("set_pin_settings", group_uuid=shell,
                             vertex_group_identifier="A::pin", pin_duration=99),
        "spin_center": call("set_pin_operation", group_uuid=shell,
                            vertex_group_identifier="A::pin", index=0,
                            spin_center=[1.0, 2.0, 3.0]),
        "active_duration": call("set_collider_properties", index=0,
                                active_duration=77),
    }
    check("E2_changed_hidden_values_still_refused",
          all(reply.get("status") == "error" for reply in still.values()),
          {k: v.get("message") for k, v in still.items()})

    # ---------------------------------------------------------------- F
    PAIRS = {
        "get_group_material_properties": "set_group_material_properties",
        "get_scene_parameters": "set_scene_parameters",
        "get_force_field_settings": "set_force_field_settings",
        "get_connection_settings": "set_connection_settings",
        "get_visualization_settings": "set_visualization_settings",
        "get_viewport_previews": "set_viewport_preview",
        "get_group": "set_group_overlay_color",
        "get_group_objects": "set_object_locks",
        "list_pins": "set_pin_settings",
        "list_pin_operations": "set_pin_operation",
        "list_static_ops": "set_static_op",
        "list_velocity_keyframes": "set_velocity_keyframe",
        "list_invisible_colliders": "set_collider_properties",
        "list_collision_windows": "set_collision_window",
        "list_merge_pairs": "set_merge_pair_properties",
        "list_material_maps": "set_material_map",
        "list_save_checkpoint_frames": "set_save_checkpoint_frames",
        "list_material_presets": "set_group_material_properties",
    }
    # Reads with no writer taking their report back, and why.
    NO_WRITER = {
        "get_active_groups": "a summary of the groups, which create_group and rename_group author",
        "get_average_edge_length": "a measurement",
        "get_cache_status": "status of the on-disk caches",
        "get_connection_info": "status",
        "get_console_lines": "a log",
        "get_debug_operation_results": "a debug log",
        "get_fetch_status": "status",
        "get_install_status": "status",
        "get_latest_error": "status",
        "get_modal_job_status": "status",
        "get_mesh_scan_reports": "the panel's held scan reports, which scan_meshes writes (read back in bl_mcp_scan_reports_readback)",
        "get_node_actions_status": "status",
        "get_node_graph": "a graph, which create_node_graph takes back (bl_nodes_graph_tools)",
        "get_node_maps": "values a graph evaluates to",
        "get_node_type": "a catalogue",
        "get_edge_run": "a measurement of the mesh's edges; sew_seam takes its vertices",
        "get_object_bounding_box_diagonal": "a measurement",
        "get_object_statistics": "a recorded result",
        "get_object_statistics_series": "a recorded result",
        "get_object_vertices": "mesh data, written by Blender's own tools",
        "get_pin_deformation_status": "status",
        "get_remote_status": "status",
        "get_resolve_intersections_report": "a recorded result",
        "get_render_animation_status": "status",
        "get_scene_info": "an overview of the scene",
        "get_shell_command_result": "a log",
        "get_static_deformation_status": "status",
        "get_ui_element_status": "the panel's own state, written by its buttons",
        "list_checkpoint_frames": "checkpoints the solver wrote",
        "list_collider_keyframes": "rows add_collider_keyframe appends, one frame once",
        "list_dynamic_params": "rows add_dynamic_param_keyframe appends, one frame once",
        "list_examples": "a catalogue",
        "list_held_edges": "the pins that hold_edge makes and release_edge drops; bl_tailor_hold reads them back",
        "list_tacks": "the tacks that tack makes and remove_tack drops; bl_tailor_tack reads them back",
        "get_flow_view_settings": "what set_flow_view_settings writes; bl_flow_view reads it back",
        "get_fluid_grid": "the grid worked out from the settings and the objects; bl_fluid_sim_panel checks it",
        "list_fluid_sims": "the simulators set_fluid_sim and set_fluid_emitter write; bl_fluid_sim_panel reads them back",
        "list_turned_edges": "the runs turn_edge writes; bl_tailor_finished_look reads them back",
        "list_fastened": "the trimmings fasten places and unfasten frees; bl_tailor_fasten reads them back",
        "list_group_material_keyframes": "keys set_group_material_keyframe writes (a key replaces the one at its frame)",
        "list_map_recipes": "a catalogue",
        "list_node_graphs": "a listing of the file's graphs",
        "list_node_types": "a catalogue",
        "list_profiles": "entries of a file, which load_profile takes by name",
        "list_finished_views": "the views make_finished_view builds; bl_mcp_tailor_presses reads them back",
        "list_fold_lines": "the fold lines set_fold_lines writes; bl_fold_lines reads them back",
        "list_seams": "the seams sew_seam and update_seam write; bl_tailor_seam reads them back",
        "list_stitch_lines": "the lines add_stitch_line draws; bl_stitch_lines reads them back",
        "list_rest_angle_maps": "the maps add_rest_angle_map makes; bl_rest_angle_maps reads them back",
        "list_scene_keyframes": "keys set_scene_keyframe writes (a key replaces the one at its frame)",
        "list_solver_builds": "a listing of the solver host",
        "list_solver_gpus": "a listing of the solver host, which set_solver_gpu takes one of",
        "list_statistics_objects": "a recorded result",
        "list_vertex_groups": "vertex groups, which create_vertex_group authors",
    }
    readers = sorted(n for n in registry if n.startswith(("get_", "list_")))
    unclassified = [n for n in readers if n not in PAIRS and n not in NO_WRITER]
    stale = [n for n in list(PAIRS) + list(NO_WRITER) if n not in registry]
    writers_missing = [w for w in PAIRS.values() if w not in registry]
    check("F_every_reader_is_classified",
          not unclassified and not stale and not writers_missing,
          {"unclassified": unclassified, "stale": stale,
           "writers_missing": writers_missing})
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    if result.get("errors"):
        return r.failed(result["errors"])
    return r.report_named_checks(result.get("checks", {}))
