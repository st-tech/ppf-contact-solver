# File: scenarios/bl_mcp_property_coverage.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Every knob of the add-on has an MCP route, and every route agrees with the
# property it reaches.
#
# The knobs are found AT RUN TIME, not listed here: every PropertyGroup the
# add-on registers is enumerated through its RNA, and every add-on panel is
# drawn into a recording layout, once with every switch off, once with every
# switch on and again per enum value, so the scenario sees each property a
# panel shows for each group type. A property added to the add-on later is
# therefore measured the day it is added, whether or not anyone remembers MCP.
#
# A property's route is one of the add-on's own MCP declarations, read from the
# running server rather than restated here:
#
#   - an argument mcp.rna_bindings.TOOL_PROPERTY_BINDINGS binds to it, which
#     also states its limits in the tool's schema and refuses a value past them;
#   - an entry of mcp.rna_bindings.PROPERTY_ROUTES (a collection, a reference
#     by name, a value a tool translates), each held to a real tool argument;
#   - a material parameter get_group_material_properties reports for a group
#     of some type, or its padlock;
#   - a connection setting get_connection_settings reports;
#   - a switch get_visualization_settings reports.
#
# What has no route is named in _EXCLUDED below with the reason it must not
# have one, and an exclusion that names a property the add-on no longer
# registers, or one that has a route after all, fails as stale.
#
# Assertions:
#   A. every_property_is_routed_or_excluded -- no add-on property is neither.
#   B. exclusions_are_current -- every excluded property exists and has no route.
#   C. routes_name_real_arguments -- every binding and route names a tool, and an
#      argument, that tools/list carries, and a property the add-on registers.
#   D. panel_knobs_are_routed -- every property an add-on panel draws is routed,
#      or excluded as panel-only or as a local server's port, never as internal.
#   E. group_panel_matches_material_report -- per group type, the material
#      parameters the group panel draws are exactly those
#      get_group_material_properties reports, and the padlocks drawn are exactly
#      the drawn parameters it reports "locked" for.
#   F. bound_schemas_match_properties -- every bound argument's JSON type is its
#      property's, its minimum/maximum/enum/minItems are the property's, and a
#      default it declares is the property's default.
#   G. readers_report_written_values -- every writing tool's reader reports each
#      bound property under the argument's or the property's name.
#   H. values_past_a_limit_are_refused -- a number past its property's limit is
#      refused by name through four different tools, and nothing is written.
#   I. material_locks_round_trip -- a padlock set over MCP is reported, refuses
#      a write, survives a preset, and lifts.
#   J. material_keyframes_round_trip -- a keyframe added over MCP is listed and
#      reported, refuses a static write, reaches the encoder's schedule, and a
#      parameter the solver cannot key is refused.
#   K. connection_settings_round_trip -- every SSHState knob but the GPU and
#      the profile is reported, Compute Device, the idle stop and the command
#      are written and read back, and bad names, types, ranges and enums are
#      refused.
#   L. visualization_round_trip -- the viewport switches write and read back.
#   M. rod_and_sand_contact_settings -- a ROD is refused the ratio pair and a
#      SAND the offset, and SAND's grain radius is reported fixed at the radius
#      it was converted at and refused as a write.
#   N. solver_gpu_clear_is_automatic -- clearing the GPU selection stores -1.

from __future__ import annotations

from . import _driver_lib as dl
from . import _mcp_lib as ml
from . import _runner as r

# RUNS ON THE REAL BACKEND, established by RUNNING it rather than by reading
# it. It drives the add-on's in-process MCP server and encodes a scene without
# a server, and never asks the solver to step. A rig run against a CPU build
# passed it, and that run is the evidence this line rests on.
BACKENDS = ("real",)

NEEDS_BLENDER = True

# macOS GitHub-hosted runners block loopback HTTP from urllib to Blender's
# in-process MCP server, so the rig does not select this scenario there.
PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

import traceback

# ---------------------------------------------------------------------------
# Properties that must NOT have an MCP route, and why. (struct, property) ->
# (category, reason). The categories:
#
#   "panel"    steers only what a panel or the viewport shows: a disclosure
#              triangle, a list's selected row, an object picker whose choice
#              a tool takes as an argument instead. A panel may draw it.
#   "port"     the port of a server the add-on starts on this machine from a
#              panel button (the MCP server itself, the debug reload server),
#              which no tool starts. A panel draws it.
#   "internal" never drawn: identity, caches, migration records, and
#              PropertyGroup's own built-in name where nothing uses it.
#
# The property "*" excludes a whole struct.
# ---------------------------------------------------------------------------
_EXCLUDED = {
    # The Examples browser (window manager): a form that loads a bundled
    # example scene into a new file. A person's picker, not a scene setting.
    ("EXAMPLES_PG_State", "*"): ("panel", "the Examples browser's form"),
    ("EXAMPLES_PG_Param", "*"): ("panel", "a field of the Examples browser's form"),
    # SceneRoot holds the containers every other struct here hangs from.
    ("SceneRoot", "*"): ("internal", "the containers of the scene state and groups"),
    ("RefinedMesh", "*"): ("internal", "the coarse mesh restore_original_meshes puts back"),
    ("FetchedFrameItem", "*"): ("internal", "a fetched frame; get_fetch_status reports them"),

    # ----- State: disclosure triangles of the scene panels
    ("State", "show_wind"): ("panel", "disclosure of the wind rows"),
    ("State", "show_real_air"): ("panel", "disclosure of the values of Real Air"),
    ("State", "show_force_field"): ("panel", "disclosure of the force field box"),
    ("State", "show_save_and_checkpoints"): ("panel", "disclosure"),
    ("State", "show_auto_save"): ("panel", "disclosure"),
    ("State", "show_checkpoints"): ("panel", "disclosure"),
    ("State", "show_advanced_parameters"): ("panel", "disclosure"),
    ("State", "show_statistics"): ("panel", "disclosure"),
    ("State", "show_scene_info"): ("panel", "disclosure"),
    ("State", "show_hardware"): ("panel", "disclosure"),
    ("State", "show_connection"): ("panel", "disclosure"),
    ("State", "show_connection_advanced"): ("panel", "disclosure"),
    ("State", "show_mcp"): ("panel", "disclosure"),
    ("State", "show_jupyter"): ("panel", "disclosure"),
    ("State", "show_passes"): ("panel", "disclosure"),
    ("State", "show_dyn_params"): ("panel", "disclosure"),
    ("State", "show_invisible_colliders"): ("panel", "disclosure"),
    ("State", "show_linear_system_solver"): ("panel", "disclosure"),
    ("State", "show_fluid_grid_expert"): ("panel", "disclosure"),
    ("State", "show_fluid_pressure"): ("panel", "disclosure"),
    ("State", "show_fluid_work"): ("panel", "disclosure"),
    ("State", "debug_mode"): ("panel", "reveals the Debug panel"),
    # ----- State: selected rows and pickers
    ("State", "force_field_script_groups_index"): ("panel", "selected row"),
    ("State", "save_checkpoint_frames_index"): ("panel", "selected row"),
    ("State", "checkpoint_frames_index"): ("panel", "selected row"),
    ("State", "merge_pairs_index"): ("panel", "selected row"),
    ("State", "tacks_index"): ("panel", "selected row"),
    ("State", "refine_objects_index"): ("panel", "selected row"),
    ("State", "fluid_sims_index"): ("panel", "selected row"),
    ("FluidSimItem", "uuid"): ("internal", "identity of the simulator, which its name stands for"),
    ("FluidSimItem", "emitters_index"): ("panel", "selected row"),
    ("FluidEmitterItem", "uuid"): ("internal", "identity of the object"),
    ("ObjectGroup", "fluid_sim_uuid"): ("internal", "identity of the simulator fluid_sim names"),
    ("ObjectGroup", "fluid_sim_name"): ("internal", "the name fluid_sim had, for a simulator that is gone"),
    ("TackItem", "object_a_uuid"): ("internal", "identity of object_a"),
    ("TackItem", "object_b_uuid"): ("internal", "identity of object_b"),
    ("State", "dyn_params_index"): ("panel", "selected row"),
    ("State", "invisible_colliders_index"): ("panel", "selected row"),
    ("State", "statistics_object_uuid"): (
        "panel", "the Statistics panel's object; get_object_statistics names one"),
    ("State", "scene_gravity_display"): (
        "panel", "read-only mirror of Scene > Gravity; get_scene_parameters "
        "reports effective_gravity"),
    # ----- State: ports of the add-on's own local servers
    ("State", "mcp_port"): ("port", "the MCP server a client is already talking to"),
    ("State", "reload_port"): ("port", "the debug reload server"),
    # ----- State: internal records
    ("State", "name"): ("internal", "PropertyGroup's built-in name, unused"),
    ("State", "current_group_uuid"): ("internal", "the panel's current group"),
    ("State", "tailor_picks"): ("internal", "the picks of the running Tailor Mode, for undo"),
    ("State", "uuid_migration_result"): ("internal", "record of a one-time migration"),
    ("State", "jupyter_last_export"): ("internal", "path of the last notebook export; get_connection_info reports it"),
    ("State", "jupyter_last_export_server"): ("internal", "the server the last notebook was written through; get_connection_info reports it"),
    ("State", "fetched_frame"): ("internal", "frames fetched; get_fetch_status reports them"),
    ("State", "overlay_version"): ("internal", "viewport redraw counter"),
    ("State", "last_session_id"): ("internal", "session the last transfer built"),
    ("State", "dropped_caches"): ("internal", "objects whose animation cache was removed"),
    ("State", "mesh_hash_json"): ("internal", "topology hashes of the last transfer"),
    ("State", "sent_upload_json"): ("internal", "which upload this file sent, which a fetch is judged against"),
    ("State", "start_not_sent"): ("internal", "cloth moved to another start since the last transfer"),
    ("State", "transfer_world_json"): ("internal", "world matrices at the last transfer"),
    ("State", "pending_transfer_world_json"): ("internal", "world matrices of a transfer in flight"),
    ("State", "transfer_edits_json"): ("internal", "edit digests at the last transfer"),
    ("State", "pending_transfer_edits_json"): ("internal", "edit digests of a transfer in flight"),
    ("State", "pending_mesh_hash_json"): ("internal", "hashes of a transfer in flight"),

    # ----- ObjectGroup
    ("ObjectGroup", "uuid"): ("internal", "identity, reported as group_uuid"),
    ("ObjectGroup", "index"): ("internal", "display index of the active groups"),
    ("ObjectGroup", "show_group"): ("panel", "disclosure"),
    ("ObjectGroup", "show_parameters"): ("panel", "disclosure"),
    ("ObjectGroup", "show_stats"): ("panel", "disclosure"),
    ("ObjectGroup", "show_pin"): ("panel", "disclosure"),
    ("ObjectGroup", "show_pdrd_hinge"): ("panel", "disclosure"),
    ("ObjectGroup", "assigned_objects_index"): ("panel", "selected row"),
    ("ObjectGroup", "pin_vertex_groups_index"): ("panel", "selected row"),
    ("ObjectGroup", "material_maps_index"): ("panel", "selected row"),
    ("ObjectGroup", "allow_self_intersection_objects_index"): ("panel", "selected row"),
    ("ObjectGroup", "allow_inter_object_intersection_objects_index"): ("panel", "selected row"),
    ("ObjectGroup", "allow_inter_group_intersection_objects_index"): ("panel", "selected row"),
    ("ObjectGroup", "allow_existing_intersection_objects_index"): ("panel", "selected row"),
    ("ObjectGroup", "pin_vertex_group_items"): (
        "panel", "the pin picker; list_vertex_groups reports its names and "
        "tools take vertex_group_identifier"),
    ("ObjectGroup", "velocity_object_selection"): (
        "panel", "object picker; tools take object_name"),
    ("ObjectGroup", "collision_window_object_selection"): ("panel", "object picker"),
    ("ObjectGroup", "tet_object_selection"): ("panel", "object picker"),
    ("ObjectGroup", "pdrd_hinge_object_selection"): ("panel", "object picker"),
    ("ObjectGroup", "lock_translation_object_selection"): ("panel", "object picker"),
    ("ObjectGroup", "bend_ref_object_selection"): ("panel", "object picker"),
    ("ObjectGroup", "rest_shape_object_selection"): ("panel", "object picker"),
    # ----- per-object, per-pin and per-row panel state
    ("AssignedObject", "velocity_keyframes_index"): ("panel", "selected row"),
    ("AssignedObject", "collision_windows_index"): ("panel", "selected row"),
    ("AssignedObject", "static_ops_index"): ("panel", "selected row"),
    ("PinVertexGroupItem", "operations_index"): ("panel", "selected row"),
    ("PinVertexGroupItem", "object_uuid"): ("internal", "identity of the pinned object"),
    ("PinVertexGroupItem", "vg_hash"): ("internal", "identity of the vertex group"),
    ("PinVertexGroupItem", "has_captured_anim"): (
        "internal", "cache; get_pin_deformation_status reports it"),
    ("PinVertexGroupItem", "full_pin_checked"): ("internal", "cache"),
    ("PinVertexGroupItem", "full_pin_cached"): ("internal", "cache"),
    ("PinOperation", "name"): ("internal", "PropertyGroup's built-in name, unused"),
    ("PinOperation", "from_graph"): ("internal", "which entries the node editor's Apply wrote"),
    ("StaticOpItem", "name"): ("internal", "PropertyGroup's built-in name, unused"),
    ("StaticOpItem", "from_graph"): ("internal", "which entries the node editor's Apply wrote"),
    ("InvisibleColliderItem", "keyframes_index"): ("panel", "selected row"),
    ("InvisibleColliderKeyframe", "name"): ("internal", "built-in name, unused"),
    ("DynParamItem", "name"): ("internal", "built-in name, unused"),
    ("DynParamItem", "keyframes_index"): ("panel", "selected row"),
    ("DynParamKeyframe", "name"): ("internal", "built-in name, unused"),
    ("VelocityKeyframe", "name"): ("internal", "built-in name, unused"),
    ("VelocityKeyframe", "from_graph"): ("internal", "which entries the node editor's Apply wrote"),
    ("VelocityKeyframe", "preview"): ("internal", "drawn by no panel, read by nothing"),
    ("CollisionWindowEntry", "name"): ("internal", "built-in name, unused"),
    ("CollisionWindowEntry", "from_graph"): ("internal", "which entries the node editor's Apply wrote"),
    ("MergePairItem", "name"): ("internal", "built-in name, unused"),
    ("MergePairItem", "object_a_uuid"): ("internal", "identity of object_a"),
    ("MergePairItem", "object_b_uuid"): ("internal", "identity of object_b"),
    ("MergePairItem", "cross_stitch_json"): (
        "internal", "stitch rows snap_to_vertices and resnap_merge_pair record"),
    ("MergePairItem", "seams_json"): (
        "internal", "the seams sew_seam and update_seam write; list_seams reports them"),
    ("MergePairItem", "seam_fold"): (
        "panel", "the fold of the selected seam; update_seam's fold_angle sets it by number"),
    ("State", "fold_line_angle"): (
        "panel", "the angle the Fold button gives the selected edges; set_fold_lines takes it as angle"),
    ("MergePairItem", "seam_allowance"): ("panel", "of the selected seam; update_seam sets it as allowance"),
    ("MergePairItem", "seam_allowance_width"): ("panel", "of the selected seam; update_seam sets it as allowance_width"),
    ("MergePairItem", "seam_allowance_on"): ("panel", "of the selected seam; update_seam sets it as allowance_on"),
    ("MergePairItem", "seams_index"): ("panel", "selected row; bring_pieces_together index -1 takes it"),
    ("StitchLineItem", "line_id"): ("internal", "the number the mesh's edges carry"),
    ("StitchLineItem", "drawn_along"): ("internal", "the path the line was cut along"),
    ("StitchLineItem", "path_length"): ("internal", "the length the line had when it was made"),
    ("TailorPiece", "name"): ("internal", "built-in name, unused"),
    ("FinishedLook", "name"): ("internal", "built-in name, unused"),
    ("MaterialMapItem", "name"): ("internal", "built-in name, unused"),
    ("MaterialMapItem", "samples_index"): ("panel", "selected row"),
    ("MaterialMapSample", "name"): ("internal", "built-in name, unused"),
    ("ForceFieldTarget", "name"): ("internal", "built-in name, unused"),
    ("ForceFieldTarget", "source_uuid"): (
        "internal", "identity of the source set_force_field_targets names"),
    ("ForceFieldTarget", "source_name"): ("internal", "the source's last known name"),
    ("ForceFieldTarget", "groups_index"): ("panel", "selected row"),
    ("ForceFieldGroupRef", "name"): ("internal", "the group's last known name"),
    ("SaveCheckpointFrameItem", "name"): ("internal", "built-in name, unused"),
    ("CheckpointFrameItem", "name"): ("internal", "built-in name, unused"),
    ("SSHState", "name"): ("internal", "built-in name, unused"),

    # ----- rows a node draws; each is a view of a text input of the graph
    ("ObjectRow", "name"): ("internal", "built-in name, unused"),
    ("ObjectRow", "object"): ("internal", "edit_node_graph sets the node's list of names"),
    ("ObjectRow", "stored"): ("internal", "the name kept for a row whose object is gone"),
    ("SolverKeyRow", "name"): ("internal", "built-in name, unused"),
    ("SolverKeyRow", "frame"): ("internal", "edit_node_graph sets the node's keys"),
    ("SolverKeyRow", "value"): ("internal", "edit_node_graph sets the node's keys"),
    ("SolverKeyRow", "vector"): ("internal", "edit_node_graph sets the node's keys"),

    # ----- SceneNodes: the graph that manages the scene
    ("SceneNodes", "name"): ("internal", "built-in name, unused"),
    ("SceneNodes", "record"): ("internal", "what the last apply_node_graph wrote"),
    ("SceneNodes", "tree"): (
        "panel", "set by apply_node_graph and node_graph_from_scene; list_node_graphs reports it"),
}

# The ObjectGroup properties the group panel draws that are not material
# parameters, with the tool that owns each. Everything else the panel draws
# on a group is a material parameter, and E holds it to the report.
_GROUP_LEVEL = {
    "name": "rename_group",
    "object_type": "set_group_type",
    "color": "set_group_overlay_color",
    "show_overlay_color": "set_group_overlay_color",
    "use_collision_windows": "set_use_collision_windows",
    "material_preset_selection": "apply_material_preset",
    "preview_velocity": "set_viewport_preview",
    "preview_lock_translation": "set_viewport_preview",
    "pdrd_hinge_visualize": "set_viewport_preview",
    "pin_overlay_size": "set_viewport_preview",
}

# Material parameters a type carries that its panel does not draw, and why.
_UNDRAWN_MATERIAL = {
    # A one-item enum: the panel has no choice to offer.
    ("ROD", "rod_model"): "single option",
}

# Material parameters the panel draws for a type only while the group holds
# them on, which the every-switch-on pass reaches and the report lists only
# when the group really holds them (bl_sand_switches_can_turn_off drives that).
_DRAWN_ONLY_WHILE_ON = {
    ("SAND", "allow_existing_intersection"),
    ("SAND", "allow_rest_proximity"),
}

# Every writing tool and the reader that reports what it wrote.
_READERS = {
    "set_viewport_preview": "get_viewport_previews",
    "set_scene_parameters": "get_scene_parameters",
    "set_force_field_settings": "get_force_field_settings",
    "set_visualization_settings": "get_visualization_settings",
    "set_flow_view_settings": "get_flow_view_settings",
    "set_pin_settings": "list_pins",
    "add_pin_operation": "list_pin_operations",
    "set_pin_operation": "list_pin_operations",
    "add_static_op": "list_static_ops",
    "set_static_op": "list_static_ops",
    "add_invisible_sphere": "list_invisible_colliders",
    "set_collider_properties": "list_invisible_colliders",
    "add_collider_keyframe": "list_collider_keyframes",
    "add_dynamic_param": "list_dynamic_params",
    "add_dynamic_param_keyframe": "list_dynamic_params",
    "add_velocity_keyframe": "list_velocity_keyframes",
    "set_velocity_keyframe": "list_velocity_keyframes",
    "add_collision_window": "list_collision_windows",
    "set_collision_window": "list_collision_windows",
    "set_object_locks": "get_group_objects",
    "set_object_included": "get_group_objects",
    "set_object_refine_in_passes": "get_group_objects",
    "set_pdrd_hinge": "get_group_objects",
    "set_object_tet_settings": "get_group_objects",
    "set_rest_shape_source": "get_group_objects",
    "set_grain_angle": "get_group_objects",
    "set_merge_pair_properties": "list_merge_pairs",
    "add_merge_pair": "list_merge_pairs",
    "set_fluid_sim": "list_fluid_sims",
    "set_fluid_emitter": "list_fluid_sims",
    "add_material_map": "list_material_maps",
    "set_material_map": "list_material_maps",
    "add_material_map_sample": "list_material_maps",
    "add_rest_angle_map": "list_rest_angle_maps",
    "set_rest_angle_map": "list_rest_angle_maps",
    "key_rest_angle_map": "list_rest_angle_maps",
    "set_group_overlay_color": "get_active_groups",
    "rename_group": "get_active_groups",
    "create_group": "get_active_groups",
    "set_group_type": "get_active_groups",
    "set_use_collision_windows": "get_group",
    "connect_ssh": "get_connection_settings",
    "connect_docker": "get_connection_settings",
    "connect_linux_native": "get_connection_settings",
    "connect_win_native": "get_connection_settings",
    "connect_mac_native": "get_connection_settings",
    "set_console_max_lines": "get_ui_element_status",
    "set_console_log_path": "get_ui_element_status",
}

# The tools whose omitted argument takes the property's own default.
_ROW_MAKERS = ("add_", "create_", "connect_", "resolve_")

# Readers that report a written value under a name of their own, as
# (tool, argument) -> the reader's key.
_READ_AS = {
    ("set_pdrd_hinge", "enable"): "enabled",
    ("set_object_tet_settings", "tet_backend"): "backend",
}

# Tools whose bound arguments are inputs of one call rather than settings a
# reader reports: the intersection tools take the panel's settings as
# arguments, and the debug tools take the Debug panel's fields.
_NOT_STORED = {
    "resolve_intersections", "resolve_all_intersections", "arrange_on",
    "execute_server_command", "execute_shell_command", "debug_data_send",
    "remove_dynamic_param",
    # A filter on the bundled presets: the group type it names is not stored.
    "list_material_presets",
    # Settings of one refinement: the panel's own stay as they are.
    "refine_shells", "run_simulation",
}

try:
    groups_mod = __import__(
        pkg + ".models.groups",
        fromlist=["get_addon_data", "get_active_group_by_uuid"],
    )
    lockable = __import__(
        pkg + ".models.material_locks", fromlist=["LOCKABLE_MATERIAL_PROPS"],
    ).LOCKABLE_MATERIAL_PROPS
    bindings_mod = __import__(
        pkg + ".mcp.rna_bindings",
        fromlist=["TOOL_PROPERTY_BINDINGS", "PROPERTY_ROUTES"],
    )
    decorators = __import__(pkg + ".mcp.decorators", fromlist=["get_handler_registry"])

    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    result["phases"].append((time.time(), "mcp_started port=%d" % actual_port))

    request_ids = [0]

    def next_id():
        request_ids[0] += 1
        return request_ids[0]

    def call(name, arguments):
        return mcp_tool(pkg, url, name, arguments, request_id=next_id())

    def expect(name, arguments):
        payload, _raw = call(name, arguments)
        if payload.get("status") != "success":
            raise RuntimeError("%s(%r): %r" % (name, arguments, payload))
        return payload

    def refused(name, arguments):
        payload, raw = call(name, arguments)
        return (
            payload.get("status") == "error" and raw.get("isError") is True,
            payload.get("message") or "",
        )

    env, _ = mcp_call(pkg, url, "tools/list", {}, request_id=next_id())
    tools = {
        tool["name"]: tool
        for tool in (env.get("result") or {}).get("tools") or []
    }
    registry = decorators.get_handler_registry()

    def original(tool_name):
        func = registry[tool_name]["func"]
        return getattr(func, "_original_func", func)

    def tool_arguments(tool_name):
        return (tools[tool_name].get("inputSchema") or {}).get("properties") or {}

    # ----- the add-on's PropertyGroups -------------------------------------
    def subclasses(cls):
        out = []
        for sub in cls.__subclasses__():
            out.append(sub)
            out.extend(subclasses(sub))
        return out

    structs = {}
    for cls in subclasses(bpy.types.PropertyGroup):
        if cls.__module__.startswith(pkg + ".") and getattr(cls, "is_registered", False):
            structs[cls.__name__] = cls.bl_rna

    all_props = {
        (name, prop.identifier): prop
        for name, rna in structs.items()
        for prop in rna.properties
        if prop.identifier != "rna_type"
    }

    def excluded(key):
        return _EXCLUDED.get(key) or _EXCLUDED.get((key[0], "*"))

    # ----- the scene: one object per group type, and a row of each list ----
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    made = {}
    for i, kind in enumerate(("SOLID", "SHELL", "ROD", "STATIC", "PDRD", "SAND")):
        location = (3.0 * i, 0.0, 0.0)
        if kind == "ROD":
            bpy.ops.mesh.primitive_plane_add(size=1.0, location=location)
            bpy.ops.object.mode_set(mode="EDIT")
            bpy.ops.mesh.delete(type="ONLY_FACE")
            bpy.ops.object.mode_set(mode="OBJECT")
        elif kind == "SHELL":
            bpy.ops.mesh.primitive_plane_add(size=1.0, location=location)
        else:
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=location)
        obj = bpy.context.active_object
        obj.name = "Obj" + kind
        if kind == "SAND":
            expect("convert_to_particle_mesh",
                   {"object_name": obj.name, "grain_radius": 0.2})
        group = expect("create_group", {"name": "G" + kind, "type": kind})
        expect("add_objects_to_group",
               {"group_uuid": group["group_uuid"], "object_names": [obj.name]})
        made[kind] = (group["group_uuid"], obj.name)

    shell_uuid, shell_obj = made["SHELL"]
    solid_uuid, solid_obj = made["SOLID"]
    static_uuid, static_obj = made["STATIC"]
    expect("create_vertex_group",
           {"object_name": shell_obj, "name": "Hem", "indices": [0]})
    pin_id = shell_obj + "::Hem"
    expect("add_pin_vertex_group",
           {"group_uuid": shell_uuid, "vertex_group_identifier": pin_id})
    for op_type in ("MOVE_BY", "SPIN", "SCALE"):
        expect("add_pin_operation", {
            "group_uuid": shell_uuid, "vertex_group_identifier": pin_id,
            "op_type": op_type,
        })
    # A torque cannot share a pin with a move, so it gets one of its own.
    expect("create_vertex_group",
           {"object_name": shell_obj, "name": "Cuff", "indices": [1, 2, 3]})
    expect("add_pin_vertex_group",
           {"group_uuid": shell_uuid, "vertex_group_identifier": shell_obj + "::Cuff"})
    expect("add_pin_operation", {
        "group_uuid": shell_uuid, "vertex_group_identifier": shell_obj + "::Cuff",
        "op_type": "TORQUE",
    })
    expect("add_material_map", {
        "group_uuid": shell_uuid, "parameter": "friction",
        "source_type": "VERTEX_GROUP", "source_name": "Hem", "target_value": 0.2,
    })
    expect("add_rest_angle_map", {"object_name": shell_obj, "name": "Soft"})
    expect("add_material_map_sample", {
        "group_uuid": shell_uuid, "index": 0, "frame": 10, "source_name": "Hem",
    })
    expect("add_velocity_keyframe", {
        "group_uuid": solid_uuid, "object_name": solid_obj, "frame": 1,
        "direction": [0, 0, 1], "speed": 1.0,
    })
    expect("set_use_collision_windows", {"group_uuid": solid_uuid, "enable": True})
    expect("add_collision_window", {
        "group_uuid": solid_uuid, "object_name": solid_obj,
        "frame_start": 1, "frame_end": 10,
    })
    for op_type in ("MOVE_BY", "SPIN", "SCALE"):
        expect("add_static_op", {
            "group_uuid": static_uuid, "object_name": static_obj, "op_type": op_type,
        })
    expect("add_invisible_wall", {"position": [0, 0, -2], "normal": [0, 0, 1]})
    expect("add_invisible_sphere", {"position": [0, 0, 5], "radius": 0.5})
    expect("add_collider_keyframe", {"index": 1, "frame": 10, "radius": 0.7})
    for param_type, keyed in (
        ("GRAVITY", {"gravity": [0, 0, -5]}),
        ("WIND", {"wind_direction": [1, 0, 0], "wind_strength": 2.0}),
        ("AIR_DENSITY", {"value": 0.002}),
    ):
        expect("add_dynamic_param", {"param_type": param_type})
        expect("add_dynamic_param_keyframe",
               dict({"param_type": param_type, "frame": 10}, **keyed))
    # Every override on, so the reader reports each one.
    # One call per backend, each taking only its own values; FTETWILD last, so
    # the object is left on it.
    expect("set_object_tet_settings", {
        "group_uuid": solid_uuid, "object_name": solid_obj,
        "tet_backend": "TETGEN", "tetgen_min_ratio": 1.5,
        "tetgen_max_volume": 0.1,
    })
    expect("set_object_tet_settings", {
        "group_uuid": solid_uuid, "object_name": solid_obj,
        "tet_backend": "FTETWILD",
        "ftetwild_edge_length_fac": 0.04, "ftetwild_epsilon": 0.002,
        "ftetwild_stop_energy": 12.0, "ftetwild_num_opt_iter": 40,
        "ftetwild_optimize": True, "ftetwild_simplify": True,
        "ftetwild_coarsen": False,
    })
    expect("add_merge_pair", {"object_a": shell_obj, "object_b": solid_obj})
    expect("set_save_checkpoint_frames", {"frames": [20]})
    bpy.ops.object.effector_add(type="WIND", location=(0.0, 0.0, 3.0))
    bpy.context.active_object.name = "Wind"
    expect("set_force_field_targets", {"source": "Wind", "group_uuids": [shell_uuid]})

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 6.0, 0.0))
    bpy.context.active_object.name = "Chimney"
    expect("add_fluid_sim", {"name": "Air"})
    expect("set_fluid_emitter", {"fluid_sim": "Air", "object_name": "Chimney"})

    root = groups_mod.get_addon_data(bpy.context.scene)
    state = root.state

    def group_rna(uuid):
        return groups_mod.get_active_group_by_uuid(bpy.context.scene, uuid)

    # ----- draw every add-on panel into a recording layout -----------------
    drawn = {}
    draw_errors = []

    def record(data, name):
        try:
            key = (type(data).bl_rna.identifier, name)
        except Exception:
            key = (type(data).__name__, name)
        pointer = data.as_pointer() if hasattr(data, "as_pointer") else 0
        drawn.setdefault(key, set()).add(pointer)

    class Recorder:
        # Answers every layout call so a draw runs end to end, returns another
        # recorder for whatever it is asked for, and records each property
        # drawn with the struct it was drawn from.
        def __init__(self):
            object.__setattr__(self, "_attrs", {})

        def __setattr__(self, key, value):
            self._attrs[key] = value

        def __getattr__(self, key):
            if key.startswith("__"):
                raise AttributeError(key)
            return lambda *a, **k: Recorder()

        def prop(self, data, name, *a, **k):
            record(data, name)
            return Recorder()

        prop_search = prop
        prop_enum = prop
        props_enum = prop
        prop_menu_enum = prop
        prop_tabs_enum = prop

        def prop_decorator(self, *a, **k):
            return Recorder()

        def panel(self, *a, **k):
            return Recorder(), Recorder()

        panel_prop = panel

        def template_list(self, listtype, list_id, dataptr, propname,
                          active_data, active_propname, *a, **k):
            record(active_data, active_propname)
            cls = getattr(bpy.types, listtype, None)
            for index, item in enumerate(getattr(dataptr, propname)):
                if cls is None or not hasattr(cls, "draw_item"):
                    continue
                try:
                    cls.draw_item(Recorder(), bpy.context, Recorder(), dataptr,
                                  item, 0, active_data, active_propname, index)
                except Exception as exc:
                    draw_errors.append("%s.draw_item: %s" % (listtype, exc))
            return Recorder()

    def ui_region():
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                if area.type == "VIEW_3D":
                    for region in area.regions:
                        if region.type == "UI":
                            return {"window": window, "area": area, "region": region}
        return {}

    panels = [cls for cls in subclasses(bpy.types.Panel)
              if cls.__module__.startswith(pkg + ".")]
    region = ui_region()

    def draw_all():
        with bpy.context.temp_override(**region):
            for cls in panels:
                fake = Recorder()
                object.__setattr__(fake, "layout", Recorder())
                try:
                    cls.draw(fake, bpy.context)
                except Exception as exc:
                    draw_errors.append(
                        "%s: %s: %s" % (cls.__name__, type(exc).__name__, exc))

    # The switches that remove or retype what is drawn are left alone: a
    # group stays active and typed, an object stays included.
    _KEEP = {"active", "included", "object_type", "rna_type"}

    def visit(struct, apply, seen):
        if struct is None or struct.as_pointer() in seen:
            return
        seen.add(struct.as_pointer())
        for prop in struct.bl_rna.properties:
            if prop.identifier in _KEEP:
                continue
            if prop.type == "POINTER":
                child = getattr(struct, prop.identifier, None)
                if isinstance(child, bpy.types.PropertyGroup):
                    visit(child, apply, seen)
            elif prop.type == "COLLECTION":
                for item in getattr(struct, prop.identifier):
                    visit(item, apply, seen)
            elif not prop.is_readonly:
                apply(struct, prop)

    def set_switches(value):
        def apply(struct, prop):
            if prop.type == "BOOLEAN" and not prop.array_length:
                # A disclosure stays open, or nothing under it is drawn.
                on = True if prop.identifier.startswith("show_") else value
                try:
                    setattr(struct, prop.identifier, on)
                except Exception:
                    pass
        visit(root, apply, set())

    def set_enums(position):
        def apply(struct, prop):
            if prop.type != "ENUM" or prop.is_enum_flag:
                return
            offered = [item.identifier for item in prop.enum_items if item.name]
            if len(offered) > position:
                try:
                    setattr(struct, prop.identifier, offered[position])
                except Exception:
                    pass
        visit(root, apply, set())

    def open_groups():
        for group in groups_mod.iterate_active_object_groups(bpy.context.scene):
            group.show_group = True
            group.assigned_objects_index = 0
            group.pin_vertex_groups_index = 0

    # Every switch and enum the passes below turn, so the scene can be put
    # back exactly as the setup built it for the round trips that follow.
    snapshot = []

    def remember(struct, prop):
        if prop.type in ("BOOLEAN", "ENUM") and not getattr(prop, "array_length", 0):
            snapshot.append((struct, prop.identifier, getattr(struct, prop.identifier)))

    visit(root, remember, set())
    # The cloth to refine is listed for more than one pass.
    passes_before, root.state.run_passes = root.state.run_passes, 2
    # The strand diameter is drawn once the group names a fluid simulator.
    hair = group_rna(made["ROD"][0])
    sim_before, hair.fluid_sim = hair.fluid_sim, "Air"
    for value in (False, True):
        set_switches(value)
        open_groups()
        draw_all()
    # Keeps Folds stands in for the Bend Plasticity rows, which show without it.
    for group in groups_mod.iterate_active_object_groups(bpy.context.scene):
        group.keep_folds = False
    draw_all()
    for position in range(8):
        set_enums(position)
        open_groups()
        draw_all()
    root.state.run_passes = passes_before
    hair.fluid_sim = sim_before
    for struct, name, value in reversed(snapshot):
        try:
            setattr(struct, name, value)
        except Exception:
            pass
    result["phases"].append((time.time(), "panels drawn: %d keys" % len(drawn)))

    # ----- the routes ------------------------------------------------------
    routed = {}

    def route(key, how):
        routed.setdefault(key, []).append(how)

    bound = {}
    for tool_name, (struct_name, _renamed) in bindings_mod.TOOL_PROPERTY_BINDINGS.items():
        # One of Blender's own structs is no surface of the add-on.
        if tool_name not in registry or struct_name.startswith("bpy.types."):
            continue
        for argument, prop in bindings_mod.tool_bindings(
                tool_name, original(tool_name)).items():
            key = (struct_name, prop.identifier)
            bound[(tool_name, argument)] = key
            route(key, "%s.%s" % (tool_name, argument))
    for key, how in bindings_mod.PROPERTY_ROUTES.items():
        route(key, how)

    material_locked = {}
    for kind, (uuid, _obj) in made.items():
        entries = expect("get_group_material_properties",
                         {"group_uuid": uuid}).get("properties") or {}
        material_locked[kind] = {n for n, e in entries.items() if "locked" in e}
        for name in entries:
            route(("ObjectGroup", name), "get_group_material_properties")
        for name in material_locked[kind]:
            route(("ObjectGroup", "lock_" + name), "set_group_material_locks")

    connection = expect("get_connection_settings", {}).get("settings") or {}
    for name in connection:
        route(("SSHState", name), "set_connection_settings")
    visualization = expect("get_visualization_settings", {}).get("settings") or {}
    for name in visualization:
        route(("State", name), "set_visualization_settings")

    # ----- A. every property is routed or excluded --------------------------
    unrouted = sorted(
        "%s.%s" % key for key in all_props
        if key not in routed and not excluded(key)
    )
    mcp_check(
        result, "A_every_property_is_routed_or_excluded",
        not unrouted and len(all_props) > 300,
        {"unrouted": unrouted, "property_count": len(all_props),
         "struct_count": len(structs)},
    )

    # ----- B. exclusions are current ---------------------------------------
    def exists(key):
        if key[1] == "*":
            return key[0] in structs
        return key in all_props

    missing = sorted("%s.%s" % key for key in _EXCLUDED if not exists(key))
    routed_anyway = sorted(
        "%s.%s -> %s" % (key + (routed[key],))
        for key in _EXCLUDED if key in routed
    )
    mcp_check(
        result, "B_exclusions_are_current",
        not missing and not routed_anyway,
        {"no_such_property": missing, "excluded_but_routed": routed_anyway},
    )

    # ----- C. routes name real tools, arguments and properties --------------
    broken = []
    for tool_name, (struct_name, renamed) in bindings_mod.TOOL_PROPERTY_BINDINGS.items():
        if tool_name not in tools:
            broken.append("binding names no tool %s" % tool_name)
            continue
        if struct_name.startswith("bpy.types."):
            # Not a surface of the add-on, so only the binding itself is
            # held to it.
            if not bindings_mod.tool_bindings(tool_name, original(tool_name)):
                broken.append("%s binds no argument" % tool_name)
            continue
        if struct_name not in structs:
            broken.append("%s binds to no struct %s" % (tool_name, struct_name))
            continue
        arguments = tool_arguments(tool_name)
        for argument, target in renamed.items():
            if argument not in arguments:
                broken.append("%s has no argument %s" % (tool_name, argument))
            elif target is not None and (struct_name, target) not in all_props:
                broken.append("%s.%s binds to no %s.%s"
                              % (tool_name, argument, struct_name, target))
        if not any(k[0] == tool_name for k in bound):
            broken.append("%s binds no argument" % tool_name)
    bound_keys = set(bound.values())
    for key, how in bindings_mod.PROPERTY_ROUTES.items():
        if key not in all_props:
            broken.append("route for no property %s.%s" % key)
        tool_name, _, argument = how.partition(".")
        if tool_name not in tools:
            broken.append("%s.%s routes to no tool %s" % (key + (tool_name,)))
        elif argument and argument not in tool_arguments(tool_name):
            broken.append("%s.%s routes to no argument %s" % (key + (how,)))
        if key in bound_keys:
            broken.append("%s.%s is bound and routed both" % key)
    mcp_check(result, "C_routes_name_real_arguments", not broken, {"broken": broken})

    # ----- D. every knob a panel draws is routed ---------------------------
    ours = {key for key in drawn if key[0] in structs}
    unrouted_drawn = sorted(
        "%s.%s" % key for key in ours
        if key not in routed
        and (not excluded(key) or excluded(key)[0] == "internal")
    )
    mcp_check(
        result, "D_panel_knobs_are_routed",
        not unrouted_drawn and len(ours) > 150 and not draw_errors,
        {"drawn_without_route": unrouted_drawn, "drawn_count": len(ours),
         "draw_errors": draw_errors[:10]},
    )

    # ----- E. the group panel and the material report agree, per type ------
    disagreements = {}
    for kind, (uuid, _obj) in made.items():
        pointer = group_rna(uuid).as_pointer()
        on_panel = {
            name for (struct_name, name), pointers in drawn.items()
            if struct_name == "ObjectGroup" and pointer in pointers
        }
        locks_drawn = {p for p in lockable if "lock_" + p in on_panel}
        lock_names = {"lock_" + p for p in lockable}
        params_drawn = {
            n for n in on_panel
            if n not in lock_names and n not in _GROUP_LEVEL
            and (kind, n) not in _DRAWN_ONLY_WHILE_ON
            and not excluded(("ObjectGroup", n))
        }
        entries = expect("get_group_material_properties",
                         {"group_uuid": uuid}).get("properties") or {}
        reportable = {
            n for n, e in entries.items()
            if not e.get("fixed") and (kind, n) not in _UNDRAWN_MATERIAL
        }
        problems = {}
        if params_drawn - set(entries):
            problems["drawn_not_reported"] = sorted(params_drawn - set(entries))
        if reportable - params_drawn:
            problems["reported_not_drawn"] = sorted(reportable - params_drawn)
        lockable_drawn = {n for n in material_locked[kind] if n in params_drawn}
        if locks_drawn != lockable_drawn:
            problems["padlocks"] = {
                "drawn": sorted(locks_drawn), "reported": sorted(lockable_drawn),
            }
        if problems:
            disagreements[kind] = problems
    mcp_check(result, "E_group_panel_matches_material_report",
              not disagreements, disagreements)

    # ----- F. bound schemas state what their properties hold ---------------
    json_types = {"FLOAT": "number", "INT": "integer", "BOOLEAN": "boolean",
                  "STRING": "string", "ENUM": "string"}
    schema_problems = []
    for (tool_name, argument), key in sorted(bound.items()):
        prop = all_props[key]
        schema = tool_arguments(tool_name).get(argument) or {}
        label = "%s.%s (%s.%s)" % ((tool_name, argument) + key)
        kind = json_types.get(prop.type)
        declared = schema.get("type")
        length = getattr(prop, "array_length", 0)
        if length:
            item_type = (schema.get("items") or {}).get("type")
            if declared != "array" or item_type not in (kind, "number"):
                schema_problems.append("%s: type %r of %r, property %s[%d]" % (
                    label, declared, item_type, prop.type, length))
        elif declared != kind and not (kind == "integer" and declared == "number"):
            schema_problems.append("%s: type %r, property %s" % (label, declared, prop.type))
        for fact, value in bindings_mod.schema_facts(prop).items():
            if fact == "items":
                for sub, subvalue in value.items():
                    stated = (schema.get("items") or {}).get(sub)
                    if stated != subvalue:
                        schema_problems.append("%s: items.%s %r, property %r" % (
                            label, sub, stated, subvalue))
            elif schema.get(fact) != value:
                schema_problems.append("%s: %s %r, property %r" % (
                    label, fact, schema.get(fact), value))
        # A tool that creates a row (add_, create_), connects, or runs a
        # panel tool gives an omitted argument the property's own default;
        # a set_ tool's default is the action it takes when called bare
        # (set_pdrd_hinge enables the hinge), so it is not compared.
        default = schema.get("default")
        if (default is not None and prop.type in json_types
                and tool_name.startswith(_ROW_MAKERS)):
            if length:
                rna_default = list(prop.default_array)
                same = (isinstance(default, list) and len(default) == len(rna_default)
                        and all(abs(a - b) < 1e-6 for a, b in zip(default, rna_default)))
            elif prop.type == "FLOAT":
                same = abs(float(default) - prop.default) <= 1e-6 * max(1.0, abs(prop.default))
            else:
                same = default == prop.default
            if not same:
                schema_problems.append("%s: default %r, property default %r" % (
                    label, default,
                    list(prop.default_array) if length else prop.default))
    mcp_check(result, "F_bound_schemas_match_properties",
              not schema_problems and len(bound) > 100,
              {"problems": schema_problems, "bound_count": len(bound)})

    # ----- G. every writer's reader reports what it writes ------------------
    def keys_of(value, out):
        if isinstance(value, dict):
            for k, v in value.items():
                out.add(k)
                keys_of(v, out)
        elif isinstance(value, list):
            for v in value:
                keys_of(v, out)
        return out

    reader_args = {
        "get_scene_parameters": {},
        "get_force_field_settings": {},
        "get_visualization_settings": {},
        "get_flow_view_settings": {},
        "list_pins": {"group_uuid": shell_uuid},
        "list_pin_operations": [
            {"group_uuid": shell_uuid, "vertex_group_identifier": pin_id},
            {"group_uuid": shell_uuid,
             "vertex_group_identifier": shell_obj + "::Cuff"},
        ],
        "list_static_ops": {"group_uuid": static_uuid, "object_name": static_obj},
        "list_invisible_colliders": {},
        "list_collider_keyframes": {"index": 1},
        "list_dynamic_params": {},
        "list_velocity_keyframes": {"group_uuid": solid_uuid, "object_name": solid_obj},
        "list_collision_windows": {"group_uuid": solid_uuid, "object_name": solid_obj},
        "get_group_objects": {"group_uuid": solid_uuid},
        "list_merge_pairs": {},
        "list_fluid_sims": {},
        "list_material_maps": {"group_uuid": shell_uuid},
        "list_rest_angle_maps": {"object_name": shell_obj},
        "get_active_groups": {},
        "get_group": {"group_uuid": solid_uuid},
        "get_connection_settings": {},
        "get_viewport_previews": {},
        "get_ui_element_status": {"element_type": "property"},
    }
    reader_keys = {}
    for reader, calls in reader_args.items():
        found = set()
        for arguments in calls if isinstance(calls, list) else [calls]:
            payload = expect(reader, arguments)
            keys_of(payload, found)
            if reader == "get_ui_element_status":
                found |= {p.get("name") for p in
                          (payload.get("elements") or {}).get("properties") or []}
        reader_keys[reader] = found
    unreported = []
    for (tool_name, argument), key in sorted(bound.items()):
        if tool_name in _NOT_STORED:
            continue
        reader = _READERS.get(tool_name)
        if reader is None:
            unreported.append("%s has no reader" % tool_name)
            continue
        names = reader_keys.get(reader, set())
        if (argument not in names and key[1] not in names
                and "state_" + key[1] not in names
                and _READ_AS.get((tool_name, argument)) not in names):
            unreported.append("%s.%s (%s.%s) is not in %s" % (
                (tool_name, argument) + key + (reader,)))
    mcp_check(result, "G_readers_report_written_values", not unreported,
              {"unreported": unreported})

    # ----- H. a number past its property's limit is refused ----------------
    step_before = state.step_size
    frames_before = state.frame_count
    ok_step, msg_step = refused("set_scene_parameters",
                                {"step_size": 0.5, "frame_count": 333})
    friction_before = state.invisible_colliders[0].friction
    ok_friction, msg_friction = refused("set_collider_properties",
                                        {"index": 0, "friction": 2.0})
    pin = group_rna(shell_uuid).pin_vertex_groups[0]
    threshold_before = pin.fix_weight_threshold
    ok_pin, msg_pin = refused("set_pin_settings", {
        "group_uuid": shell_uuid, "vertex_group_identifier": pin_id,
        "fix_weight_threshold": 1.5,
    })
    resolution_before = list(state.force_field_preview_resolution)
    ok_res, msg_res = refused("set_force_field_settings",
                              {"preview_resolution": [49, 8, 8]})
    mcp_check(
        result, "H_values_past_a_limit_are_refused",
        ok_step and "step_size" in msg_step and state.step_size == step_before
        and state.frame_count == frames_before
        and ok_friction and "friction" in msg_friction
        and state.invisible_colliders[0].friction == friction_before
        and ok_pin and "fix_weight_threshold" in msg_pin
        and pin.fix_weight_threshold == threshold_before
        and ok_res and "preview_resolution" in msg_res
        and list(state.force_field_preview_resolution) == resolution_before,
        {"step_size": msg_step, "friction": msg_friction,
         "fix_weight_threshold": msg_pin, "preview_resolution": msg_res},
    )

    # ----- I. padlocks ------------------------------------------------------
    shell = group_rna(shell_uuid)
    expect("set_group_material_properties",
           {"group_uuid": shell_uuid, "properties": {"friction": 0.3}})
    locked = expect("set_group_material_locks",
                    {"group_uuid": shell_uuid, "locks": {"friction": True}})
    report_i = expect("get_group_material_properties", {"group_uuid": shell_uuid})
    ok_write, msg_write = refused("set_group_material_properties",
                                  {"group_uuid": shell_uuid, "properties": {"friction": 0.6}})
    presets = expect("list_material_presets", {"object_type": "SHELL"})
    preset_name = ((presets.get("presets") or [{}])[0]).get("name")
    applied = (expect("apply_material_preset",
                      {"group_uuid": shell_uuid, "preset_name": preset_name})
               if preset_name else {})
    friction_after_preset = round(float(shell.friction), 6)
    ok_unknown, msg_unknown = refused("set_group_material_locks",
                                      {"group_uuid": shell_uuid, "locks": {"solid_density": True}})
    ok_type, _msg_type = refused("set_group_material_locks",
                                 {"group_uuid": shell_uuid, "locks": {"bend": "yes"}})
    expect("set_group_material_locks",
           {"group_uuid": shell_uuid, "locks": {"friction": False}})
    unlocked_write = expect("set_group_material_properties",
                            {"group_uuid": shell_uuid, "properties": {"friction": 0.6}})
    mcp_check(
        result, "I_material_locks_round_trip",
        locked.get("locks") == {"friction": True}
        and ((report_i.get("properties") or {}).get("friction") or {}).get("locked") is True
        and ok_write and "Locked" in msg_write and "friction" in msg_write
        and bool(preset_name) and "friction" in (applied.get("kept_locked") or [])
        and friction_after_preset == round(0.3, 6)
        and ok_unknown and "solid_density" in msg_unknown
        and ok_type
        and shell.lock_friction is False
        and unlocked_write.get("properties_set") == ["friction"]
        and abs(shell.friction - 0.6) < 1e-6,
        {"locked": locked, "write_refusal": msg_write, "preset": preset_name,
         "kept_locked": applied.get("kept_locked"),
         "friction_after_preset": friction_after_preset,
         "unknown_lock": msg_unknown},
    )

    # ----- J. keyframes ------------------------------------------------------
    # A keyed shrink is refused beside a strain limit or any plasticity, by the
    # keyframe tool as by Transfer, and the preset I applied may have turned
    # those on.
    expect("set_group_material_properties", {"group_uuid": shell_uuid, "properties": {
        "enable_strain_limit": False, "enable_plasticity": False}})
    expect("set_group_material_properties", {"group_uuid": solid_uuid, "properties": {
        "enable_plasticity": False}})
    expect("set_group_material_keyframe", {
        "group_uuid": shell_uuid, "property_name": "shrink_x", "frame": 1, "value": 1.0})
    keyed = expect("set_group_material_keyframe", {
        "group_uuid": shell_uuid, "property_name": "shrink_x", "frame": 20, "value": 0.8})
    listing = expect("list_group_material_keyframes", {"group_uuid": shell_uuid})
    report_j = (expect("get_group_material_properties", {"group_uuid": shell_uuid})
                .get("properties") or {}).get("shrink_x") or {}
    ok_static, msg_static = refused("set_group_material_properties",
                                    {"group_uuid": shell_uuid, "properties": {"shrink_x": 0.9}})
    ok_density, msg_density = refused("set_group_material_keyframe", {
        "group_uuid": shell_uuid, "property_name": "shell_density", "frame": 5, "value": 2.0})
    ok_range, msg_range = refused("set_group_material_keyframe", {
        "group_uuid": shell_uuid, "property_name": "shrink_x", "frame": 5, "value": 0.01})
    ok_absent, msg_absent = refused("remove_group_material_keyframe", {
        "group_uuid": shell_uuid, "property_name": "shrink_x", "frame": 7})
    # The encoder samples the curve MCP inserted into the shell's schedule.
    # The merge pair was registered without a snap, which the encoder refuses,
    # and every reader is done with it by now.
    expect("remove_merge_pair", {"object_a": shell_obj, "object_b": solid_obj})
    dh = DriverHelpers(pkg, result)
    state.frame_count = 30
    _data, param_bytes = dh.encode_payload()
    schedule = None
    for params, objects, _uuids in dh.decode_addon_blob(param_bytes)["group"]:
        if shell_obj in objects:
            schedule = (params.get("param-anim") or {}).get("shrink-x")
    removed = expect("remove_group_material_keyframe", {
        "group_uuid": shell_uuid, "property_name": "shrink_x", "frame": 20})
    expect("remove_group_material_keyframe", {
        "group_uuid": shell_uuid, "property_name": "shrink_x", "frame": 1})
    after = expect("list_group_material_keyframes", {"group_uuid": shell_uuid})
    keyed_frames = [k.get("frame") for k in keyed.get("keyframes") or []]
    keyed_values = [k.get("value") for k in keyed.get("keyframes") or []]
    mcp_check(
        result, "J_material_keyframes_round_trip",
        keyed_frames == [1.0, 20.0]
        and len(keyed_values) == 2 and abs(keyed_values[1] - 0.8) < 1e-6
        and sorted(listing.get("keyframes") or {}) == ["shrink_x"]
        and report_j.get("animated") is True and report_j.get("animatable") is True
        and ok_static and "Keyframed" in msg_static
        and ok_density and "shell_density" in msg_density
        and ok_range and "shrink_x" in msg_range
        and ok_absent and "frame 7" in msg_absent
        and schedule is not None
        and [k.get("frame") for k in removed.get("keyframes") or []] == [1.0]
        and not (after.get("keyframes") or {}),
        {"keyed": keyed.get("keyframes"), "listing": listing.get("keyframes"),
         "report": report_j, "static_refusal": msg_static,
         "density_refusal": msg_density, "range_refusal": msg_range,
         "absent_refusal": msg_absent,
         "schedule_reached_encoder": schedule is not None},
    )

    # ----- K. connection settings ------------------------------------------
    ssh = root.ssh_state
    expected_names = {
        p.identifier for p in ssh.bl_rna.properties
        if p.identifier not in ("rna_type", "name", "profile_path",
                                "profile_selection", "solver_gpu",
                                "solver_gpu_index", "solver_gpu_uuid")
    }
    written = expect("set_connection_settings", {"settings": {
        "native_device": "CPU", "server_idle_timeout": 120, "ping_interval": 5,
        "server_type": "COMMAND", "command": "ssh -p 2222 me@host",
    }})
    read_k = expect("get_connection_settings", {}).get("settings") or {}
    ok_unknown_k, msg_unknown_k = refused("set_connection_settings",
                                          {"settings": {"solver_gpu_index": 1}})
    ok_range_k, msg_range_k = refused("set_connection_settings",
                                      {"settings": {"ping_interval": 0}})
    ok_enum_k, msg_enum_k = refused("set_connection_settings",
                                    {"settings": {"native_device": "TPU"}})
    ok_type_k, _msg_type_k = refused("set_connection_settings",
                                     {"settings": {"port": "22"}})
    warned = expect("set_connection_settings",
                    {"settings": {"ping_interval": 200}}).get("warnings") or []
    mcp_check(
        result, "K_connection_settings_round_trip",
        set(read_k) == expected_names
        and ssh.native_device == "CPU" and ssh.server_idle_timeout == 120
        and ssh.server_type == "COMMAND" and ssh.command == "ssh -p 2222 me@host"
        and (read_k.get("native_device") or {}).get("value") == "CPU"
        and (read_k.get("native_device") or {}).get("options") == ["GPU", "CPU"]
        and (read_k.get("ping_interval") or {}).get("max") == 3600
        and ok_unknown_k and "set_solver_gpu" in msg_unknown_k
        and ok_range_k and "ping_interval" in msg_range_k
        and ok_enum_k and "TPU" in msg_enum_k and ssh.native_device == "CPU"
        and ok_type_k and ssh.ping_interval == 200 and len(warned) == 1,
        {"reported": sorted(read_k), "expected": sorted(expected_names),
         "written": written.get("settings"), "unknown": msg_unknown_k,
         "range": msg_range_k, "enum": msg_enum_k, "warnings": warned},
    )

    # ----- L. visualization ------------------------------------------------
    expect("set_visualization_settings",
           {"hide_pins": True, "preview_wind_direction": True})
    read_l = expect("get_visualization_settings", {}).get("settings") or {}
    ok_empty, _msg_empty = refused("set_visualization_settings", {})
    mcp_check(
        result, "L_visualization_round_trip",
        read_l.get("hide_pins") is True and read_l.get("preview_wind_direction") is True
        and state.hide_pins is True and state.preview_wind_direction is True
        and ok_empty,
        {"read": read_l},
    )

    # ----- M. ROD and SAND contact settings --------------------------------
    rod_uuid, _rod_obj = made["ROD"]
    sand_uuid, sand_obj = made["SAND"]
    rod = group_rna(rod_uuid)
    rod_switch = rod.use_group_bounding_box_diagonal
    ok_rod, msg_rod = refused("set_group_material_properties",
                              {"group_uuid": rod_uuid, "properties": {"contact_gap_rat": 0.01}})
    rod_gap = expect("set_group_material_properties",
                     {"group_uuid": rod_uuid, "properties": {"contact_gap": 0.002}})
    ok_offset, msg_offset = refused("set_group_material_properties",
                                    {"group_uuid": sand_uuid, "properties": {"contact_offset": 0.01}})
    sand_gap = expect("set_group_material_properties",
                      {"group_uuid": sand_uuid, "properties": {"contact_gap": 0.002}})
    sand_radius = ((expect("get_group_material_properties", {"group_uuid": sand_uuid})
                    .get("properties") or {}).get("sand_grain_radius") or {})
    ok_radius, msg_radius = refused("set_group_material_properties",
                                    {"group_uuid": sand_uuid, "properties": {"sand_grain_radius": 0.1}})
    stamped = float(bpy.data.objects[sand_obj]["grain_radius"])
    mcp_check(
        result, "M_rod_and_sand_contact_settings",
        ok_rod and "contact_gap_rat" in msg_rod
        and rod.use_group_bounding_box_diagonal == rod_switch
        and rod_gap.get("properties_set") == ["contact_gap"]
        and ok_offset and "contact_offset" in msg_offset
        and sand_gap.get("properties_set") == ["contact_gap"]
        and sand_radius.get("fixed") is True
        and abs(sand_radius.get("value", 0.0) - stamped) < 1e-6
        and ok_radius and "convert_to_particle_mesh" in msg_radius,
        {"rod": msg_rod, "rod_switch": rod.use_group_bounding_box_diagonal,
         "sand_offset": msg_offset, "sand_radius": sand_radius,
         "stamped": stamped, "radius_refusal": msg_radius},
    )

    # ----- N. clearing the GPU selection is Automatic ------------------------
    ssh.solver_gpu_index = 1
    cleared = expect("set_solver_gpu", {})
    listed = expect("list_solver_gpus", {})
    mcp_check(
        result, "N_solver_gpu_clear_is_automatic",
        ssh.solver_gpu_index == -1 and ssh.solver_gpu_uuid == ""
        and listed.get("selected_index") == -1,
        {"cleared": cleared, "listed_index": listed.get("selected_index")},
    )

    mcp_mod.stop_mcp_server()

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + ml.MCP_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
