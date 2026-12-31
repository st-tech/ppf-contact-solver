# File: mcp/undo_steps.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Which MCP tools leave a Blender undo step.
#
# A panel button or field that edits the file leaves an undo step. A tool call
# runs from a timer, where Blender pushes nothing by itself, so without one
# Ctrl+Z takes back the user's last edit and keeps what the tool did: undo
# restores only what changed between two steps, and a write no step recorded
# is not part of that. Every tool is therefore named in exactly one class
# below, and a tool named in none is refused rather than run unrecorded.
#
# An unfinished interaction of the user (a transform being dragged, a stroke,
# a knife cut) is refused a tool that edits: the step would hold the half-done
# edit, and Ctrl+Z after the user confirmed it would land on a pose they never
# chose. No panel button can be pressed at that moment either, so the tools
# that leave no step but read or change the scene all the same
# (``NO_STEP_WAITS``) are refused too.
#
# A new tool goes in the class that says what the panel control doing the same
# job does. The host test holds the classes to the registered tools, and
# bl_mcp_undo holds READS to a file left as it was, and NO_STEP to panel
# operators that push no step either.

from __future__ import annotations

from collections.abc import Callable

# Writes nothing the file holds. No step.
READS = frozenset({
    "capture_viewport_image", "check_start_pose", "detect_isolated_static_vertices",
    "get_active_groups", "get_average_edge_length", "get_cache_status",
    "get_connection_info", "get_connection_settings", "get_console_lines",
    "get_debug_operation_results", "get_edge_run", "get_fetch_status",
    "get_flow_view_settings", "get_fluid_grid", "get_force_field_settings", "get_group", "get_group_material_properties",
    "get_group_objects", "get_install_status", "get_latest_error", "get_mesh_scan_reports",
    "get_modal_job_status", "get_object_bounding_box_diagonal",
    "get_object_statistics", "get_object_statistics_series",
    "get_object_vertices", "get_pin_deformation_status",
    "get_remote_status", "get_resolve_intersections_report", "get_render_animation_status",
    "get_scene_info", "get_scene_parameters", "get_shell_command_result",
    "get_static_deformation_status", "get_ui_element_status",
    "get_viewport_previews", "get_visualization_settings", "is_remote_server_running",
    "list_checkpoint_frames", "list_collider_keyframes",
    "list_collision_windows", "list_dynamic_params", "list_examples",
    "list_group_material_keyframes", "list_invisible_colliders",
    "list_material_maps", "list_material_presets", "list_merge_pairs",
    "list_fastened", "list_finished_views", "list_fluid_sims", "list_fold_lines", "list_held_edges", "list_tacks", "list_turned_edges", "list_pin_operations", "list_pins",
    "list_profiles", "list_rest_angle_maps", "list_seams",
    "list_save_checkpoint_frames", "list_scene_keyframes",
    "list_solver_builds", "list_solver_gpus", "list_static_ops",
    "list_statistics_objects", "list_stitch_lines", "list_velocity_keyframes",
    "list_vertex_groups", "refresh_ui",
    "check_node_graph", "get_node_actions_status", "get_node_graph",
    "get_node_maps", "get_node_type", "list_map_recipes", "list_node_graphs",
    "list_node_types",
})

# Acts on the connection, the solver, files on disk, the clipboard or the
# selection. The panel control doing the same job pushes no step, so neither
# does the tool. A value names that panel operator where there is one.
NO_STEP: dict[str, str] = {
    # Connection and server.
    "connect": "ssh.run_command",
    "disconnect": "ssh.disconnect",
    "stop_remote_server": "ssh.stop_server",
    "force_terminate_server": "solver.force_terminate_port",
    "update_remote_status": "solver.update_status",
    "refresh_solver_gpus": "ssh.refresh_gpu_devices",
    "abort_operation": "ssh.abort",
    "install_paramiko": "ssh.install_paramiko",
    "install_docker": "ssh.install_docker",
    "install_cbor2": "ssh.install_cbor2",
    # Simulation and its frames. clear_local_animation deletes the frame
    # files, which no undo step could bring back.
    "transfer_data": "solver.transfer",
    "run_simulation": "solver.run",
    "resume_simulation": "solver.resume",
    "resume_simulation_from": "solver.resume_from",
    "terminate_simulation": "solver.terminate",
    "save_and_quit_simulation": "solver.save_quit",
    "kill_other_solvers": "solver.kill_other_solvers",
    "update_params": "solver.update_params",
    "delete_remote_data": "solver.delete_remote_data",
    "fetch_animation": "solver.fetch_remote_data",
    "clear_local_animation": "solver.clear_animation",
    "export_usd": "solver.export_usd",
    "export_alembic": "solver.export_alembic",
    "export_statistics_csv": "solver.export_statistics_csv",
    "save_flow_pictures": "flow.save_pictures",
    # Turns the 3D view only.
    "look_at_flow_slice": "flow.look_at_slice",
    # Stopping a background job.
    "abort_bake": "solver.bake_abort",
    "abort_static_deformation_capture": "solver.capture_abort",
    "abort_pin_deformation_capture": "solver.pin_capture_abort",
    "abort_resolve_intersections": "object.resolve_all_intersections_abort",
    "stop_render_animation": "debug.stop_render_animation",
    # Debug panel.
    "debug_data_receive": "debug.data_receive",
    "git_pull_remote": "debug.git_pull",
    "git_pull_local": "debug.git_pull_local",
    "compile_project": "debug.compile",
    "delete_log_file": "debug.delete_log",
    "debug_transfer_without_build": "debug.transfer_without_build",
    "build_remote_scene": "debug.build",
    "render_animation": "debug.render_animation",
    # The timeline. Scrubbing it is no edit of the file.
    "set_current_frame": "",
    # Console, notebooks, clipboard, selection, profile files.
    "show_console": "solver.show_console",
    "export_jupyter_notebook": "solver.jupyter_export",
    "delete_jupyter_notebook": "solver.jupyter_delete",
    "check_force_field_script": "solver.force_field_check",
    "copy_material_parameters": "object.copy_material_params",
    "copy_pin_operations": "object.copy_pin_ops",
    "copy_velocity_keyframes": "object.copy_velocity_keyframes",
    # Gives an object it reports on its identifier, as the Scan button does.
    "scan_meshes": "object.scan_mesh_defects",
    "save_profile": "object.save_material_profile",
    "select_pin_vertices": "object.select_pin_vertices",
    # Each action's own call records its step.
    "run_node_actions": "ppf_nodes.run_actions",
    "stop_node_actions": "ppf_nodes.stop_actions",
    # Colors the 3D View only.
    "show_node_map": "ppf_nodes.show_map",
    # A pending curve is not part of the scene until finalize_curve, whose
    # step holds everything these two put on it.
    "add_curve_spline": "",
    "set_curve_material": "",
}

# The NO_STEP tools split by whether they wait for the user's unfinished
# interaction. These move the timeline, change the frames, the selection or
# the objects of the file, or read its geometry into something that is kept,
# so one run mid-drag acts on a pose the user has not chosen.
NO_STEP_WAITS = frozenset({
    "clear_local_animation", "debug_transfer_without_build", "export_alembic",
    "export_usd", "fetch_animation", "render_animation", "resume_simulation",
    "resume_simulation_from", "run_simulation", "save_flow_pictures", "scan_meshes",
    "select_pin_vertices", "set_current_frame", "transfer_data",
    "update_params",
})

# The rest touch none of that and answer at any moment, the stop buttons among
# them.
NO_STEP_ANYTIME = frozenset({
    "abort_bake", "abort_operation", "abort_pin_deformation_capture",
    "abort_resolve_intersections", "abort_static_deformation_capture",
    "add_curve_spline",
    "build_remote_scene", "check_force_field_script", "compile_project",
    "connect", "copy_material_parameters", "copy_pin_operations",
    "copy_velocity_keyframes", "debug_data_receive",
    "delete_jupyter_notebook", "delete_log_file", "delete_remote_data",
    "disconnect", "export_jupyter_notebook", "export_statistics_csv",
    "force_terminate_server", "git_pull_local", "git_pull_remote",
    "install_cbor2", "install_docker", "install_paramiko",
    "kill_other_solvers", "look_at_flow_slice", "refresh_solver_gpus", "save_and_quit_simulation",
    "save_profile", "set_curve_material", "show_console", "show_node_map",
    "run_node_actions", "stop_node_actions",
    "stop_remote_server", "stop_render_animation", "terminate_simulation",
    "update_remote_status",
})

# Starts a background job whose own operator pushes the step when it ends.
# The value names that operator.
JOB: dict[str, str] = {
    "bake_all_animation": "solver.bake_all_animation",
    "bake_group_animation": "object.bake_animation",
    "capture_pin_deformation": "object.capture_pin_deformation",
    "capture_static_deformation": "object.capture_static_deformation",
    "recapture_all_deformations": "solver.recapture_all_deformations",
    "start_from_frame": "object.start_from_frame",
}

# Writes panel fields and then presses the button that reads them. A step only
# when a field changed, as the panel pushes one for each field edited and none
# for the button.
FIELDS_THEN_ACTS = frozenset({
    "connect_docker", "connect_linux_native", "connect_mac_native",
    "connect_ssh", "connect_win_native", "debug_data_send",
    "execute_server_command", "execute_shell_command", "start_remote_server",
})

# The fields of the add-on's scene state those tools write, besides every
# connection field.
_STATE_FIELDS = ("data_size", "server_script", "shell_command", "use_shell")

# Arbitrary code: a step whenever it ran, finished or not, as the Text
# editor's Run Script leaves one.
SCRIPT = frozenset({"run_python_script"})

# Starts a pending curve, which touches the scene only when it removes the
# object of the same name.
NEW_CURVE = frozenset({"create_curve"})

# Edits the file: one step for a call that succeeded, and for one that failed
# after it wrote (``mark_written``).
EDITS = frozenset({
    "add_stitch_line", "remove_stitch_line", "set_stitch_line",
    "make_body", "make_cloth", "select_fold_lines", "select_node_objects", "select_seam", "select_stitch_line",
    "refine_shells", "restore_original_meshes",
    "add_rest_angle_map", "key_rest_angle_map", "remove_rest_angle_map", "set_rest_angle_map",
    "add_collider_keyframe", "add_collision_window", "add_dynamic_param",
    "add_dynamic_param_keyframe", "add_invisible_sphere", "add_invisible_wall",
    "add_material_map", "add_material_map_sample", "add_merge_pair",
    "add_objects_to_group", "add_pin_keyframe", "add_pin_operation",
    "add_pin_vertex_group", "add_static_op", "add_velocity_keyframe",
    "apply_material_preset", "apply_node_graph", "create_node_graph",
    "delete_node_graph", "detach_node_graph", "edit_node_graph", "node_graph_from_scene",
    "add_fluid_sim", "set_fluid_sim", "remove_fluid_sim", "add_air_nozzle", "aim_air_nozzle", "resize_air_nozzle", "set_fluid_emitter", "remove_fluid_emitter",
    "set_node_graph", "set_node_graph_auto_apply", "rename_node_graph", "bake_all_single_frame",
    "bake_group_single_frame", "clear_all_deformations",
    "clear_collision_windows", "clear_invisible_colliders",
    "clear_merge_pairs", "clear_pin_deformation", "clear_pin_operations",
    "clear_profile_path", "clear_save_checkpoint_frames", "clear_solver",
    "clear_static_deformation", "clear_static_ops",
    "clear_velocity_keyframes", "convert_to_particle_mesh", "create_group",
    "create_vertex_group", "delete_all_groups", "delete_duplicate_faces",
    "delete_group", "delete_pin_keyframes", "dissolve_degenerate_faces",
    "duplicate_group", "finalize_curve", "load_profile", "merge_by_distance",
    "migrate_pc2_cache", "move_pin_operation", "move_pin_vertex_group",
    "dismiss_removed_pins_note", "move_static_op", "paste_material_parameters", "paste_pin_operations",
    "paste_velocity_keyframes", "populate_example",
    "recalculate_normals_outside", "refresh_full_pin_state",
    "remove_all_objects_from_group", "remove_collider_keyframe",
    "remove_collision_window", "remove_dynamic_param",
    "remove_dynamic_param_keyframe", "remove_group_material_keyframe",
    "remove_invisible_collider", "remove_isolated_static_vertices",
    "remove_loose_vertices", "remove_material_map",
    "remove_material_map_sample", "remove_merge_pair",
    "remove_object_from_group", "remove_pin_operation",
    "remove_pin_vertex_group", "remove_scene_keyframe", "remove_seam", "remove_stale_caches",
    "remove_static_op", "remove_velocity_keyframe", "rename_group",
    "rebuild_seams", "add_finished_view", "remove_finished_view", "fasten", "sew_trimming", "unfasten", "topstitch", "bar_tack", "buttonhole", "turn_edge", "tack", "remove_tack", "hold_edge", "release_edge", "back_to_first_start", "bring_pieces_together", "arrange_on", "flatten_to_pattern", "suggest_seams", "rename_group_object", "rename_pin_vertex_group", "resnap_merge_pair",
    "resolve_all_intersections", "resolve_intersections",
    "run_uuid_migration", "set_bend_reference",
    "set_bend_reference_shape_key", "set_bend_reference_shape_key_mix",
    "set_collider_properties", "set_collision_window",
    "set_connection_settings", "set_console_log_path",
    "set_console_max_lines", "set_fold_lines", "set_force_field_settings", "set_grain_angle",
    "set_force_field_targets", "set_group_material_keyframe",
    "set_group_material_locks", "set_group_material_properties",
    "set_group_overlay_color", "set_group_type",
    "set_intersection_allowance_objects", "set_material_map",
    "set_merge_pair_properties", "set_object_included", "set_object_locks",
    "set_object_refine_in_passes",
    "set_object_tet_settings", "set_pdrd_hinge", "set_pin_animation",
    "set_pin_operation", "set_pin_settings", "set_rest_shape_source",
    "set_save_checkpoint_frames", "set_scene_keyframe",
    "set_scene_parameters", "set_solver_gpu", "set_static_op",
    "set_use_collision_windows", "set_velocity_keyframe",
    "set_flow_view_settings", "set_viewport_preview", "set_visualization_settings", "sew_seam", "snap_to_vertices", "symmetric_triangulate",
    "triangulate_degenerate_faces", "triangulate_for_solver", "update_seam",
})

# Counts the undos, redos and file loads since the add-on was registered.
_history_moves = 0


# Whether the running call has written something that stays if it fails.
_wrote = False


def mark_written() -> None:
    """Say that what the running call wrote stays even if it fails.

    A handler calls this where a failure leaves the file changed (a script
    that ran, a repair that could not finish), so the call still leaves the
    step that takes the writes back.
    """
    global _wrote
    _wrote = True


def note_history_moved() -> None:
    global _history_moves
    _history_moves += 1


def history_moves() -> int:
    """How many undos, redos and file loads there have been."""
    return _history_moves


def classes() -> tuple:
    return (READS, NO_STEP, JOB, FIELDS_THEN_ACTS, SCRIPT, NEW_CURVE, EDITS)


def is_classified(tool: str) -> bool:
    return any(tool in names for names in classes())


def operator_pushes_undo(tool: str) -> bool:
    """Whether the generated operator of *tool* declares UNDO.

    It does where this module pushes the step for an MCP call, so invoking it
    from Blender behaves as the panel operator does.
    """
    if not is_classified(tool):
        raise LookupError(f"{tool} is in no class of mcp.undo_steps")
    return any(tool in names for names in (FIELDS_THEN_ACTS, SCRIPT, NEW_CURVE, EDITS))


def _panel_fields() -> dict:
    import bpy  # pyright: ignore

    from ..models.groups import get_addon_data

    addon_data = get_addon_data(bpy.context.scene)
    props = addon_data.ssh_state
    fields = {
        prop.identifier: getattr(props, prop.identifier)
        for prop in props.bl_rna.properties
        if prop.type in {"BOOLEAN", "INT", "FLOAT", "STRING", "ENUM"}
        and not prop.is_readonly
    }
    for name in _STATE_FIELDS:
        fields[name] = getattr(addon_data.state, name)
    return fields


# Editors where a running operator without UNDO only moves the view or the
# window layout.
_NAVIGATION = ("view2d", "view3d", "screen")


def _paths_being_chosen(windows) -> set:
    """The operators a File Browser is choosing a path for, by address.

    Blender lists each among its window's modal operators until the path is
    given or the browser closed. It has changed nothing yet and the panel
    stays usable beside it, so it is no unfinished interaction.
    """
    pending = set()
    for window in windows:
        for area in window.screen.areas:
            if area.type != "FILE_BROWSER":
                continue
            operator = area.spaces.active.active_operator
            if operator is not None:
                pending.add(operator.as_pointer())
    return pending


def user_operator_running() -> str | None:
    """The unfinished interaction of the user, as ``module.name``, or None.

    That is a modal operator that will leave an undo step or has taken over
    the input. The add-on's own jobs run modal too and are not one: what may
    run beside them is for each tool to say. Nor is an operator waiting for a
    File Browser (an open import dialog).
    """
    import bpy  # pyright: ignore

    addon = __package__.rsplit(".", 1)[0] + "."
    windows = bpy.context.window_manager.windows
    choosing = _paths_being_chosen(windows)
    for window in windows:
        for operator in window.modal_operators:
            # An operator whose class was unregistered while it ran (this
            # add-on's own job when the add-on is disabled and enabled) is
            # listed as None: it can no longer run modal(), holds no input and
            # leaves no step, and it never leaves the list, so naming it
            # would refuse every tool for the rest of the session.
            if operator is None:
                continue
            # An operator of the add-on running in slices holds the input, and
            # a tool must not edit under it.
            ours = type(operator).__module__.startswith(addon)
            if operator.as_pointer() in choosing \
                    or ours and not getattr(operator, "holds_input", False):
                continue
            module, _, name = operator.bl_idname.partition("_OT_")
            module = module.lower()
            options = set(operator.bl_options)
            if module in _NAVIGATION and "UNDO" not in options:
                continue
            if ours or options & {"UNDO", "UNDO_GROUPED", "MACRO", "BLOCKING"}:
                return f"{module}.{name}"
    return None


def _removes_an_object(args: dict) -> bool:
    import bpy  # pyright: ignore

    from .decorators import parse_bool_text

    clear = args.get("clear_existing", True)
    if isinstance(clear, str):
        clear = parse_bool_text(clear)
    name = args.get("name")
    # Compared, not looked up: this runs before the arguments are checked, and
    # a lookup cuts a name at a NUL and raises on a lone surrogate.
    return bool(clear is None or clear) and isinstance(name, str) \
        and any(obj.name == name for obj in bpy.data.objects)


def _identifiers(tool: str):
    """Every object's identifier before an edit, or None for another tool.

    Read for EDITS only: those answer a refusal with no undo step, and a
    handler checking object after object stamps each with its identifier as
    it goes (a stamp can also renew the identifier of a copy that shared
    one), so the third object refused would leave the first two stamped.
    """
    if tool not in EDITS:
        return None
    import bpy  # pyright: ignore

    from ..core.uuid_registry import identifiers_of
    return identifiers_of(bpy.data.objects)


def _restore_identifiers(stamps) -> None:
    from ..core.uuid_registry import restore_identifiers
    restore_identifiers(stamps)


def _record_undo_step(tool: str) -> None:
    import bpy  # pyright: ignore

    from ..core.uuid_registry import refresh_edited_pin_hashes

    window = bpy.context.window or bpy.context.window_manager.windows[0]
    with bpy.context.temp_override(window=window):
        # A tool that edited vertex groups leaves its pins' content hashes
        # current in the step, and in a file saved next; the settle timer may
        # not run before either.
        bpy.context.view_layer.update()
        refresh_edited_pin_hashes()
        bpy.ops.ed.undo_push(message=f"MCP: {tool}")


# NO_STEP tools that keep what they did in the scene's add-on state (the
# upload record, the fetched frames, the notebook written, the profile file
# and entry the panel shows selected), which a linked scene drops. Every
# caller of ``commit_transfer`` (an upload that landed) is here:
# debug_transfer_without_build records its upload as transfer_data does.
_RECORDS_ON_SCENE = frozenset({
    "clear_local_animation", "debug_transfer_without_build",
    "delete_jupyter_notebook",
    "export_jupyter_notebook", "fetch_animation", "resume_simulation",
    "resume_simulation_from", "run_simulation", "save_profile",
    "transfer_data", "update_params",
})


def _builds_a_new_scene(tool: str, args: dict | None) -> bool:
    """Whether *tool* is a populate_example that builds a scene of its own.

    That call writes nothing to the scene shown (the panel's Populate does
    the same from a linked one): it makes a local scene, shows it, and builds
    there. Its target is read as the handler reads it, case and surrounding
    spaces ignored, and NEW when left out.
    """
    if tool != "populate_example" or not isinstance(args, dict):
        return False
    target = args.get("target", "NEW")
    return isinstance(target, str) and target.strip().upper() == "NEW"


def scene_not_editable(tool: str, args: dict | None = None) -> str | None:
    """Why *tool*, which edits the file, cannot run on the scene shown, or
    None when it can.

    A scene linked from another .blend keeps nothing written to it: Blender
    takes the write and drops it when the file is saved, so every field a
    tool wrote there, and every group it made, was gone on the next open
    while the reply said it was done. The panel greys those fields; a tool
    refuses by name instead. A script (``SCRIPT``) is not refused: it is how
    a client moves to a scene that can be edited.
    """
    if tool not in EDITS and tool not in FIELDS_THEN_ACTS \
            and tool not in NEW_CURVE and tool not in JOB \
            and tool not in _RECORDS_ON_SCENE:
        return None
    if _builds_a_new_scene(tool, args):
        return None
    import bpy  # pyright: ignore

    scene = bpy.context.scene
    if scene is None or scene.is_editable:
        return None
    source = scene.library.filepath if scene.library is not None else ""
    return (
        f"{tool} was not run: the scene shown, '{scene.name}', is "
        + (f"linked from {source!r}" if source else "not editable")
        + " and cannot be edited, so what the call wrote would be lost when "
        "the file is reopened. Show a scene of this file, or make this one "
        "local (Outliner > Blender File > Scenes > right-click > Make Local), "
        "first."
    )


def run_recorded(tool: str, handler: Callable, args: dict) -> dict:
    """Run *handler* on Blender's main thread and record what it changed."""
    global _wrote
    if not is_classified(tool):
        return {
            "status": "error",
            "message": f"{tool} is in no class of mcp.undo_steps, so it was "
            "not run",
        }
    locked = scene_not_editable(tool, args)
    if locked is not None:
        return {"status": "error", "message": locked}
    waits = tool in JOB or tool in NO_STEP_WAITS or operator_pushes_undo(tool)
    running = user_operator_running() if waits else None
    if running is not None:
        return {
            "status": "error",
            "message": f"{tool} was not run: the user is in the middle of "
            f"{running} in Blender, and this call would edit or read the "
            "scene half way through it. Call again once that has been "
            "confirmed or canceled.",
        }
    fields = _panel_fields() if tool in FIELDS_THEN_ACTS else None
    removes = tool in NEW_CURVE and _removes_an_object(args)
    moves = _history_moves
    _wrote = False
    stamps = _identifiers(tool)

    def record(result, raised):
        """Record what the call changed, once it has ended."""
        # A refused edit gives back the identifiers it stamped on objects
        # while it checked them: it leaves no undo step to take them back.
        if stamps is not None and not _wrote and (
                raised is not None or result is None
                or result.get("status") == "error"):
            _restore_identifiers(stamps)
        # Also on the way out of a SystemExit, which leaves the writes made
        # before it. An undo, redo or file load during the call (a script can
        # do each) has moved the history; a step pushed now would cut off its
        # redo side.
        unrecorded = None
        if _history_moves == moves:
            succeeded = isinstance(result, dict) and result.get("status") != "error"
            if tool in EDITS:
                changed = succeeded or _wrote
            elif tool in FIELDS_THEN_ACTS:
                changed = _panel_fields() != fields
            elif tool in SCRIPT:
                changed = _wrote
            elif tool in NEW_CURVE:
                changed = removes and succeeded
            else:
                changed = False
            if changed:
                # A step that cannot be pushed does not undo what the call
                # did: the call's own answer is kept and says so.
                try:
                    _record_undo_step(tool)
                except Exception as exc:  # noqa: BLE001 - reported below
                    unrecorded = (
                        f"no undo step was recorded for what {tool} changed "
                        f"({type(exc).__name__}: {exc}); Ctrl+Z will not "
                        "take it back as one step")
        if unrecorded is not None:
            if raised is None:
                result = {**result, "undo_step_error": unrecorded}
            elif isinstance(raised, Exception):
                raise RuntimeError(
                    f"{type(raised).__name__}: {raised}; and {unrecorded}"
                ) from raised
            else:
                raised.add_note(unrecorded)
        return result

    try:
        result = handler(args)
    except BaseException as exc:
        record(None, exc)
        raise
    # A call that answers later (``deferred.Deferred``, told by its ``map`` so
    # this module loads alone) is recorded when its work has ended; the pump
    # runs no other call meanwhile (``task_system``).
    if hasattr(result, "map"):
        return result.map(lambda reply: record(reply, None))
    return record(result, None)
