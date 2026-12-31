# File: scenarios/bl_mcp_operator_coverage.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# EVERY FUNCTION OF THE ADD-ON IS CALLABLE OVER MCP, or is listed here with
# the reason it is not.
#
# The add-on grows functions in two places an MCP client cannot see: the
# operators its panels draw (``bpy.ops.object.*``, ``solver.*``, ``ssh.*``
# and the rest) and the public Python API (``ops/api``). A function added to
# either without a tool is invisible to an agent, and nothing else fails when
# that happens: the panel works, the API works, and ``tools/list`` simply
# lacks it. This scenario is the gate on that. It enumerates both surfaces AT
# RUN TIME, from what Blender registered and what the API package defines, and
# requires an MCP route for every member, so a new operator or API method
# fails here until it is given a tool or a written reason.
#
# A route is found from the handler sources where it can be: a tool whose
# implementation names ``bpy.ops.<operator>`` runs that operator, and an API
# method that calls ``bpy.ops.zozo_contact_solver.<tool>`` or
# ``_handler_result(<module>.<tool>, ...)`` runs that tool's handler. Read
# with ``ast`` off the live functions, never by matching text. Where the
# implementation is shared another way (a ``core`` function both call, or a
# tool that does what a selection-driven button does by naming its target),
# the route is the explicit table below, which names the tool. Everything
# else is the exclusion table, each entry with its reason.
#
# Assertions:
#   A. ``every_operator_has_an_mcp_route`` -- every operator class of the
#      add-on that Blender registered, other than the generated
#      ``zozo_contact_solver.*`` ones, is run by a tool, is routed by
#      OPERATOR_ROUTES, or is in OPERATOR_EXCLUDED.
#   B. ``operator_tables_are_current`` -- every key of the two operator tables
#      is a registered add-on operator, every routed tool is served, no
#      operator is in both tables, and neither table repeats what the handler
#      sources already show (a route the source shows needs no entry, and an
#      exclusion the source contradicts is wrong).
#   C. ``every_api_function_has_an_mcp_route`` -- every member of the public
#      Python API (each method marked ``@blender_api`` in a marked class of
#      ``ops/api``, which is what the API reference documents) calls a tool,
#      is routed by API_ROUTES, or is in API_EXCLUDED.
#   D. ``api_tables_are_current`` -- the same four properties as B, for the
#      two API tables.
#   E. ``every_tool_is_an_operator_with_matching_properties`` -- every served
#      tool is ``bpy.ops.zozo_contact_solver.<name>``, which the Python API's
#      ``solver.<name>()`` falls through to, and each of its arguments is an
#      operator property of the kind its schema type needs: integer INT,
#      number FLOAT, boolean BOOLEAN, everything else STRING (a list or an
#      object travels as JSON text). A ``T | None`` argument read as a plain
#      type became a STRING that was never decoded, so the handler got a list
#      as text and a boolean could not be passed at all.
#   G. ``ui_element_status_reports_every_operator`` -- get_ui_element_status
#      reports every operator of A but those of UI_STATUS_EXCLUDED, which no
#      panel draws, and nothing that is not an add-on operator: its table of
#      operator modules is a list a new module can be left out of.
#   H. ``every_facade_function_has_an_mcp_route`` -- every public member of
#      the communicator facade (``core/facade.py``), which the operators and
#      panels drive the engine through, is reached by a tool (through the
#      ``communicator`` or a ``core.services`` function, read off the handler
#      sources), is routed by FACADE_ROUTES, or is in FACADE_EXCLUDED; both
#      tables name members that exist and are not reached already, and every
#      routed tool is served.
#   F. ``optional_arguments_reach_the_handler_typed`` -- through the generated
#      operators, a ``bool | None`` argument passed False arrives as False
#      (set_material_map's ``enabled``) and a ``list[float] | None`` passed as
#      JSON text arrives as a list (add_velocity_keyframe's
#      ``angular_axis_custom``), read back through the MCP list tools.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

# RUNS ON THE REAL BACKEND, established by RUNNING it rather than by reading
# it. It drives the addon's in-process MCP server and never asks the solver to
# step, so nothing in it is backend-specific. A rig run against a CPU build
# passed it, and that run is the evidence this line rests on.
BACKENDS = ("real",)

NEEDS_BLENDER = True

# macOS GitHub-hosted runners block loopback HTTP from urllib to Blender's
# in-process MCP server, so the rig does not select this scenario there.
# Declaring it here rather than returning a pass from run() keeps a
# scenario that never executed from being counted as one that passed.
PLATFORMS = ("linux", "win32")


# Operators whose MCP route the handler sources do not show, mapped to the
# tool that does what the operator does. Most are panel buttons that act on
# what the panel has selected (a group slot, the active list row, the viewport
# selection); the tool names its target instead and runs the same core
# function, or sets the state the button edits.
OPERATOR_ROUTES = {
    # Node editor.
    "ppf_nodes.add_setting": "edit_node_graph",  # set, with a value
    "ppf_nodes.remove_setting": "edit_node_graph",  # set, with null
    "ppf_nodes.use_selected": "edit_node_graph",  # add an objects node
    "ppf_nodes.add_objects": "edit_node_graph",  # set names
    "ppf_nodes.select_objects": "select_node_objects",  # runs the operator class's body
    "ppf_nodes.add_object_row": "edit_node_graph",  # set names, once picked
    "ppf_nodes.set_value": "edit_node_graph",  # set a value
    "ppf_nodes.remove_object": "edit_node_graph",  # set names
    "ppf_nodes.add_starter": "create_node_graph",  # the same nodes, as JSON
    "ppf_nodes.detach": "detach_node_graph",
    "ppf_nodes.check": "check_node_graph",
    "ppf_nodes.apply": "apply_node_graph",
    "ppf_nodes.show_map": "show_node_map",
    "ppf_nodes.add_recipe": "edit_node_graph",
    "ppf_nodes.add_force": "edit_node_graph",
    "ppf_nodes.graph_from_scene": "node_graph_from_scene",
    "ppf_nodes.run_actions": "run_node_actions",
    "ppf_nodes.stop_actions": "stop_node_actions",
    "ppf_nodes.pin_from_selection": "create_vertex_group",  # then edit_node_graph names it
    "ppf_nodes.pick_from_selection": "edit_node_graph",  # writes the numbers into the node
    "ppf_nodes.pick_center": "edit_node_graph",
    "ppf_nodes.animate_input": "edit_node_graph",  # add a keyframes node and link it
    "ppf_nodes.place_collider": "edit_node_graph",  # place
    "ppf_nodes.add_checkpoint_frame": "edit_node_graph",
    "ppf_nodes.add_key": "edit_node_graph",
    "ppf_nodes.remove_key": "edit_node_graph",
    "ppf_nodes.cancel_actions": "abort_operation",
    "ppf_nodes.copy_results": "get_node_actions_status",
    "ppf_nodes.add_actions": "edit_node_graph",
    "ppf_nodes.add_nozzle": "add_air_nozzle",  # then edit_node_graph wires it
    # Connection panel.
    "ssh.run_command": "connect",  # connect and every connect_* press it via _press_connect
    "ssh.disconnect": "disconnect",
    "ssh.cancel_connect": "disconnect",  # disconnect also cancels a connect in progress
    "ssh.abort": "abort_operation",
    "ssh.refresh_gpu_devices": "refresh_solver_gpus",
    "ssh.open_profile": "load_profile",  # kind CONNECTION, with path
    "ssh.save_profile": "save_profile",
    "ssh.reload_profile": "load_profile",
    "ssh.clear_profile": "clear_profile_path",
    "ssh.remove_isolated_vertices": "remove_isolated_static_vertices",
    "main.project_name_from_file": "set_scene_parameters",  # project_name
    # Solver panel.
    "solver.update_status": "update_remote_status",
    "solver.terminate": "terminate_simulation",
    "solver.save_quit": "save_and_quit_simulation",
    "solver.show_console": "show_console",
    "solver.force_field_check": "check_force_field_script",
    "scene.select_statistics_object": "get_object_statistics",  # names the object
    # Groups and their objects.
    "object.remove_object_from_group": "remove_object_from_group",
    "object.add_collision_window": "add_collision_window",
    "object.remove_collision_window": "remove_collision_window",
    "object.add_intersection_allowance_objects": "set_intersection_allowance_objects",
    "object.remove_intersection_allowance_object": "set_intersection_allowance_objects",
    "object.clear_intersection_allowance_objects": "set_intersection_allowance_objects",
    "object.add_velocity_keyframe": "add_velocity_keyframe",
    "object.remove_velocity_keyframe": "remove_velocity_keyframe",
    "object.add_static_op": "add_static_op",
    "object.remove_static_op": "remove_static_op",
    "object.move_static_op": "move_static_op",
    "object.pick_bend_reference": "set_bend_reference",
    "object.clear_bend_reference": "set_bend_reference",  # an empty reference clears
    "ppf.convert_to_particle_mesh": "convert_to_particle_mesh",
    # Pins.
    "object.add_pin_vertex_group": "add_pin_vertex_group",
    # get_object_vertices(selected=True) reads what Create pins; a curve or
    # Hair Curves object takes it through add_pin_vertex_group instead.
    "object.create_pin_vertex_group": "create_vertex_group",  # then add_pin_vertex_group
    "object.remove_pin_vertex_group": "remove_pin_vertex_group",
    "object.add_pin_operation": "add_pin_operation",
    "object.remove_pin_operation": "remove_pin_operation",
    "object.move_pin_operation": "move_pin_operation",
    # get_object_vertices(selected=True) reads what the pickers read.
    "object.pick_center_from_selected": "set_pin_operation",  # spin/scale center
    "object.pick_vertex_center": "set_pin_operation",  # spin/scale center vertex
    # Materials, maps and profiles.
    "object.ppf_add_material_map": "add_material_map",
    "object.ppf_remove_material_map": "remove_material_map",
    "object.ppf_add_material_map_sample": "add_material_map_sample",
    "object.ppf_remove_material_map_sample": "remove_material_map_sample",
    "object.open_material_profile": "load_profile",
    "object.reload_material_profile": "load_profile",
    "object.save_material_profile": "save_profile",
    "object.clear_material_profile": "clear_profile_path",
    "object.open_pin_profile": "load_profile",
    "object.reload_pin_profile": "load_profile",
    "object.save_pin_profile": "save_profile",
    "object.clear_pin_profile": "clear_profile_path",
    "scene.open_scene_profile": "load_profile",
    "scene.reload_scene_profile": "load_profile",
    "scene.save_scene_profile": "save_profile",
    "scene.clear_scene_profile": "clear_profile_path",
    # Scene: colliders, dynamic parameters, checkpoints, force fields.
    "scene.add_invisible_collider": "add_invisible_wall",  # or add_invisible_sphere
    "scene.remove_invisible_collider": "remove_invisible_collider",
    "scene.add_collider_keyframe": "add_collider_keyframe",
    "scene.remove_collider_keyframe": "remove_collider_keyframe",
    "scene.add_dyn_param": "add_dynamic_param",
    "scene.remove_dyn_param": "remove_dynamic_param",
    "scene.add_dyn_param_keyframe": "add_dynamic_param_keyframe",
    "scene.remove_dyn_param_keyframe": "remove_dynamic_param_keyframe",
    "scene.add_save_checkpoint": "set_save_checkpoint_frames",
    "scene.remove_save_checkpoint": "set_save_checkpoint_frames",
    "scene.force_field_add_group": "set_force_field_targets",
    "scene.force_field_remove_group": "set_force_field_targets",
    "scene.force_field_choose_groups": "set_force_field_targets",
    "scene.fluid_sim_add": "add_fluid_sim",
    "scene.fluid_sim_remove": "remove_fluid_sim",
    "scene.fluid_emitter_add": "set_fluid_emitter",
    "scene.fluid_nozzle_add": "add_air_nozzle",
    "scene.fluid_nozzle_aim": "aim_air_nozzle",
    "scene.fluid_nozzle_drag": "set_fluid_emitter",
    "scene.fluid_emitter_remove": "remove_fluid_emitter",
    "scene.force_field_builtins": "get_force_field_settings",  # script_reference
    # Mesh repair and snapping.
    "object.snap_to_vertices": "snap_to_vertices",
    "object.pick_snap_object": "snap_to_vertices",  # names both objects
    "object.remove_merge_pair": "remove_merge_pair",
    # Debug panel.
    "debug.execute_shell": "execute_shell_command",
    "debug.git_pull": "git_pull_remote",
    "debug.compile": "compile_project",
    "debug.delete_log": "delete_log_file",
    "debug.browse_log_path": "set_console_log_path",  # the path as an argument
    "debug.clear_log_path": "set_console_log_path",  # with an empty path
    # JupyterLab, whose two buttons share their functions with the tools.
    "solver.jupyter_export": "export_jupyter_notebook",
    "solver.jupyter_delete": "delete_jupyter_notebook",
    "solver.jupyter_open": "get_connection_info",  # jupyter.url
    # Tailoring: the seam tools take the pair and seam by name and number
    # where the panel's buttons act on the selected seam.
    "object.tailor_trim_thread": "fasten",  # its thread and thread_as_placed arguments
    "solver.select_start_finding": "check_start_pose",  # its rows name the vertices
    "solver.select_squeezed": "check_start_pose",  # its rows name the patch's vertices
    "object.tailor_sew_selected": "sew_seam",  # the runs named, not the edge selection
    "object.tailor_remove_seam": "remove_seam",
    "object.tailor_reverse_seam": "update_seam",  # reverse
    "object.tailor_set_pleated": "update_seam",  # pleated
    "object.tailor_add_notch": "update_seam",  # notches
    "object.tailor_clear_notches": "update_seam",  # notches, empty
    "object.tailor_remove_notch": "update_seam",  # notches without the pair
    "object.tailor_set_ease": "update_seam",  # ease, ease_power
    "object.tailor_auto_notch": "update_seam",  # auto_notch
    "object.tailor_step_stride": "update_seam",  # stride
    "object.tailor_set_stride": "update_seam",  # stride
    "object.tailor_rename_seam": "update_seam",  # name
    "object.tailor_set_fold_lines": "set_fold_lines",  # the runs named, not the edge selection
    "object.tailor_flip_fold_lines": "set_fold_lines",  # the other sign
    "object.tailor_remove_fold_lines": "set_fold_lines",  # angle 0
    "object.tailor_flip_fold": "update_seam",  # fold_angle
    "object.tailor_weld_seam": "update_seam",  # welded
    "object.tailor_fold_from_pose": "update_seam",  # fold_from_start
    "object.tailor_finished_view": "add_finished_view",
    "object.tailor_firm_edge": "add_finished_view",
    "object.tailor_pick_garment": "add_finished_view",  # the pieces named, not the selection
    "object.tailor_remove_finished_view": "remove_finished_view",
    "object.tailor_fasten": "fasten",
    "object.tailor_fasten_bend": "fasten",
    "object.tailor_fasten_simulate": "fasten",
    "object.tailor_unfasten": "unfasten",
    "object.tailor_bar_tack": "bar_tack",  # two places on the pattern, not two vertices
    "object.tailor_buttonhole": "buttonhole",
    "object.tailor_topstitch": "topstitch",  # the runs named, not the edge selection
    "object.tailor_turn_edge": "turn_edge",  # the runs named, not the edge selection
    "object.tailor_plain_edge": "turn_edge",  # width 0
    "object.tailor_tack": "tack",
    "object.tailor_remove_tack": "remove_tack",
    "object.tailor_sew_first": "set_scene_parameters",  # sew_first_frames; the button starts with one second
    "object.tailor_hold": "hold_edge",  # the vertices named; release_edge lets go
    "object.back_to_first_start": "back_to_first_start",
    "object.tailor_find_seams": "suggest_seams",  # accept sews them
    "object.tailor_rebuild_seams": "rebuild_seams",
    "object.tailor_remove_pair_seams": "remove_seam",  # once per seam of the pair
    # Stitch Lines and Rest Angle Maps panels.
    "object.stitch_line_from_selection": "add_stitch_line",  # edges
    "object.stitch_line_from_curve": "add_stitch_line",  # curve_name
    "object.stitch_line_preset": "set_stitch_line",  # preset
    "object.stitch_line_thread": "topstitch",  # stitch_line; remove takes it off
    "object.stitch_line_remove": "remove_stitch_line",
    "object.run_shell_passes": "run_simulation",
    "object.angle_map_add": "add_rest_angle_map",
    "object.angle_map_remove": "remove_rest_angle_map",
    "object.angle_map_new_seed": "set_rest_angle_map",  # seed
    "object.angle_map_ease_in": "set_rest_angle_map",  # strength_keys
    # Examples panel.
    "examples.populate": "populate_example",
    "examples.refresh": "list_examples",  # reads the scripts fresh every call
}

# Operators with no MCP tool, and why. Each is one of: a dialog or a file or
# web browser that only a person can answer; viewport interaction with no
# effect on the scene; the MCP server's own lifecycle; the add-on's developer
# reload tooling; or an internal operator no panel draws.
OPERATOR_EXCLUDED = {
    "ppf_nodes.select_nozzle": "selects the nozzle for its viewport handles; set_fluid_emitter sets what they drag",
    "ppf_nodes.show_node": "scrolls the node editor to a node; check_node_graph names the node of each error",
    "object.stitch_line_draw": "an interactive drawing mode in the viewport; add_stitch_line takes the points",
    "object.stitch_line_cut": "internal: the end of object.stitch_line_draw, which presses it",
    "object.tailor_mode": "an interactive picking mode in the viewport; sew_seam names the runs it would pick, and get_edge_run finds them",
    "mcp.start_server": "the MCP server's own lifecycle: a client reaches it only once it is started",
    "mcp.stop_server": "the MCP server's own lifecycle: stopping it would cut the calling client off",
    "addon.start_reload_server": "developer hot-reload tooling, served by its own debug port",
    "addon.stop_reload_server": "developer hot-reload tooling, served by its own debug port",
    "addon.trigger_reload": "developer hot-reload tooling: reloading the add-on unloads the MCP server serving the call",
    "addon.trigger_full_reload": "developer hot-reload tooling: reloading the add-on unloads the MCP server serving the call",
    "wm.open_github_link": "opens a web browser on the project page",
    "solver.open_session_folder": "opens a desktop file browser; get_remote_status reports the folder as session_folder",
    "examples.reset_params": "resets the panel's parameter fields; populate_example takes the parameters per call and an omitted one takes the script's default",
    "ssh.degenerate_tessellation_dialog": "the dialog a refused Transfer opens; its repair is triangulate_degenerate_faces",
    "ppf.frame_pump": "internal modal that drains fetched frames; no panel draws it",
    "ppf.tool_steps": "internal modal that runs a tool's own work in slices (mcp/tool_steps.py)",
    "ppf.report_refusal": "internal modal that carries a profile dropdown's refusal to the Info log; MCP load_profile returns the same refusal as its error",
    "ppf_nodes.show_collider": "a viewport preview of a node with no effect on the scene",
    "zozo_contact_solver.set": "the Python API's generic property setter behind solver.param and group.param; the set_* tools write the same properties",
}

# Members of the communicator facade (``core/facade.py``, the API the
# operators and panels call) that no tool reaches through ``communicator`` or
# ``core.services``, mapped to the tool that reports or does the same.
FACADE_ROUTES = {
    # Writing project_name runs the field's update, which names a connection
    # still coming up.
    "set_project_name": "set_scene_parameters",
    # A rename while connected switches through ui.state.switch_scene_project,
    # which also forgets the scene's fetched-frame record.
    "switch_project": "set_scene_parameters",
    # The connect tools write the connection Type, whose update calls this.
    "connection_type_changed": "connect_ssh",
    "error_kept_on_type_change": "connect_ssh",
    # The connect tools press the Connect button, which calls these.
    "connect_ssh": "connect_ssh",
    "connect_docker": "connect_docker",
    "connect_linux_native": "connect_linux_native",
    "connect_win_native": "connect_win_native",
    "connect_mac_native": "connect_mac_native",
    "message": "get_remote_status",
    "is_server_stopping": "get_remote_status",  # current_status
    "normalized_remote_root": "get_remote_status",  # session_folder is under it
    "is_aborting": "get_remote_status",
    "start_unanswered": "get_remote_status",  # withholds an earlier run's frame
    "data_send": "debug_data_send",  # runs the Data Send button
    "data_receive": "debug_data_receive",  # runs the Data Receive button
    "data": "debug_data_receive",  # the button compares it with what was sent
    "build_pipeline": "transfer_data",  # runs the Transfer button
    "upload_only": "debug_transfer_without_build",
    "build": "build_remote_scene",
    "run": "run_simulation",
    "resume": "resume_simulation",
    "fetch": "fetch_animation",
    "start_server": "start_remote_server",
    "stop_server": "stop_remote_server",
    "kill_server": "force_terminate_server",
    "animation": "get_fetch_status",
    # Every tool that transfers, runs, resumes or fetches first completes a
    # pending rename through ui.solver._check_project_name_sync, which waits
    # on this.
    "project_ready": "resume_simulation_from",
}

# Facade members no tool reaches, and why: the engine's own plumbing.
FACADE_EXCLUDED = {
    "take_one_animation_frame": "the frame pump's queue of fetched frames; get_fetch_status reports what landed",
    "take_fluid_frame": "the same pump's air of a frame; get_flow_view_settings reports the frames that landed",
    "has_pending_animation_frames": "the frame pump's queue of fetched frames; get_fetch_status reports what landed",
    "busy_guard": "an assertion operators make before dispatching",
    "animation_epoch": "the frame pump's bookkeeping: whether the frame it is part way through writing is still wanted",
    "carried_epoch": "the frame pump's bookkeeping: a fetch's scene binding carried across its own epoch moves",
    "applying": "the frame pump's bookkeeping: a frame taken from the queue and not fully written; get_fetch_status reports what landed",
    "set_applying": "the frame pump's bookkeeping: a frame taken from the queue and not fully written; get_fetch_status reports what landed",
    "return_animation_frame": "the frame pump's own: a frame an undo cut short goes back to its queue; get_fetch_status reports what landed",
    "drop_pending_animation": "the frame pump's own: queued frames of a deleted scene are dropped by the apply timer; get_fetch_status reports the fetch as not completed",
    "params_changed_since_run": "the status line's own reading of whether a run is Finished; get_remote_status reports the status",
    "dismiss_violations": "taken by the resolve tools themselves once they move the geometry the violations point at",
    "last_saved_session_id": "the reconnect logic's record of the session a file was saved in",
}

# Operators get_ui_element_status does not report, and why: no panel draws
# them, so there is no button whose availability to ask about.
UI_STATUS_EXCLUDED = {
    "ppf.frame_pump": "internal modal that drains fetched frames",
    "ppf.tool_steps": "internal modal that runs a tool's own work in slices",
    "ppf.report_refusal": "internal modal that reports a profile dropdown's refusal",
    "ppf_nodes.show_collider": "a viewport preview of a node with no effect on the scene",
    "zozo_contact_solver.set": "the Python API's property setter, called from scripts only",
}

# Members of the Python API that call no tool directly, mapped to the tool
# that does the same thing. Several share the implementation outright: the
# merge pair, collider and snap methods and their tools are thin adapters over
# one ``core.mutation`` call each, the force field readers call the functions
# get_force_field_settings calls, and clear_solver calls Solver.clear.
API_ROUTES = {
    "Solver.list_started_pieces": "get_group_objects",  # start_frame of each object
    "Solver.get_group": "get_group",
    "Solver.get_groups": "get_active_groups",
    "Solver.clear": "clear_solver",
    "Solver.get_force_field_targets": "get_force_field_settings",
    "Solver.get_force_fields": "get_force_field_settings",
    "Solver.get_force_field_builtins": "get_force_field_settings",
    "Solver.check_force_field_script": "check_force_field_script",
    "Solver.create_curve": "create_curve",
    "Solver.snap": "snap_to_vertices",
    "Solver.add_merge_pair": "add_merge_pair",
    "Solver.remove_merge_pair": "remove_merge_pair",
    "Solver.get_merge_pairs": "list_merge_pairs",
    "Solver.clear_merge_pairs": "clear_merge_pairs",
    "Solver.add_wall": "add_invisible_wall",
    "Solver.add_sphere": "add_invisible_sphere",
    "Solver.get_invisible_colliders": "list_invisible_colliders",
    "Solver.clear_invisible_colliders": "clear_invisible_colliders",
    "Solver.is_capture_running": "get_modal_job_status",
    "Solver.get_unexportable_curves": "get_fetch_status",  # unexportable_curves
    "Group.uuid": "get_group",
    "Group.name": "get_group",
    "Group.slot": "get_group",
    "Group.type": "get_group",
    "Group.param": "set_group_material_properties",
    "Group.get_pins": "list_pins",
    "Pin.object_name": "list_pins",
    "Pin.vertex_group_name": "list_pins",
    "Pin.pull": "set_pin_settings",
    "Pin.spin": "add_pin_operation",
    "Pin.scale": "add_pin_operation",
    "Pin.torque": "add_pin_operation",
    "Pin.move_by": "add_pin_operation",
    "Pin.set_animation": "set_pin_animation",  # one write_pin_animation
    "Pin.unpin": "set_pin_settings",
    "Pin.follow_surface": "set_pin_settings",
    "Pin.stop_following": "set_pin_settings",
    "Pin.delete": "remove_pin_vertex_group",
    "Curve.name": "create_curve",
    "Curve.add_spline": "add_curve_spline",
    "Curve.set_material": "set_curve_material",
    "Curve.finalize": "finalize_curve",
    "SceneParam.dyn": "add_dynamic_param",
    "DynParam.time": "add_dynamic_param_keyframe",
    "DynParam.hold": "add_dynamic_param_keyframe",
    "DynParam.change": "add_dynamic_param_keyframe",
    "Wall.param": "set_collider_properties",
    "Wall.time": "add_collider_keyframe",
    "Wall.hold": "add_collider_keyframe",
    "Wall.move_to": "add_collider_keyframe",
    "Wall.move_by": "add_collider_keyframe",
    "Wall.delete": "remove_invisible_collider",
    "Sphere.param": "set_collider_properties",
    "Sphere.invert": "set_collider_properties",
    "Sphere.hemisphere": "set_collider_properties",
    "Sphere.time": "add_collider_keyframe",
    "Sphere.hold": "add_collider_keyframe",
    "Sphere.move_to": "add_collider_keyframe",
    "Sphere.radius": "add_collider_keyframe",
    "Sphere.transform_to": "add_collider_keyframe",
    "Sphere.delete": "remove_invisible_collider",
}

# Members of the Python API with no tool, and why. None today: every member
# reaches the scene through something a tool also reaches.
# The older names core/compat/operators keeps for released scripts. Each is
# INTERNAL, no surface draws it, and it runs the operator of the new name,
# which has its tool.
_OLDER_NAMES = {
    "object.ppf_delete_duplicate_faces": "the older name of object.delete_duplicate_faces, kept for released scripts",
    "object.ppf_dissolve_degenerate": "the older name of object.dissolve_degenerate, kept for released scripts",
    "object.ppf_merge_by_distance": "the older name of object.merge_by_distance, kept for released scripts",
    "object.ppf_recalc_normals_outside": "the older name of object.recalc_normals_outside, kept for released scripts",
    "object.ppf_remove_loose_vertices": "the older name of object.remove_loose_vertices, kept for released scripts",
    "object.ppf_scan_mesh_defects": "the older name of object.scan_mesh_defects, kept for released scripts",
    "object.ppf_symmetric_triangulate": "the older name of object.symmetric_triangulate, kept for released scripts",
    "object.ppf_triangulate_for_solver": "the older name of object.triangulate_for_solver, kept for released scripts",
}
OPERATOR_EXCLUDED.update(_OLDER_NAMES)
UI_STATUS_EXCLUDED.update(_OLDER_NAMES)

API_EXCLUDED: dict[str, str] = {}


_DRIVER_BODY = r"""
import ast
import inspect
import textwrap

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

MAX_REPORTED = 12


def offenders(items):
    items = sorted(items)
    return {"count": len(items), "sample": items[:MAX_REPORTED]}


def attr_chain(node):
    # ``a.b.c`` as ["a", "b", "c"], or None for anything that is not a plain
    # dotted name.
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(node.id)
    return parts[::-1]


def source_tree(func):
    try:
        return ast.parse(textwrap.dedent(inspect.getsource(func)))
    except (OSError, TypeError, SyntaxError):
        return None


def operators_named(tree):
    # Every ``bpy.ops.<category>.<name>`` the source refers to, called or
    # passed along (``_run_operator(bpy.ops.object.copy_material_params, ...)``).
    found = set()
    for node in ast.walk(tree):
        chain = attr_chain(node) if isinstance(node, ast.Attribute) else None
        if chain and len(chain) >= 4 and chain[0] == "bpy" and chain[1] == "ops":
            found.add(chain[2] + "." + chain[3])
    return found


def tools_called(tree, tool_names):
    # The tools an API method runs: ``bpy.ops.zozo_contact_solver.<tool>``,
    # or ``_handler_result(<module>.<tool>, ...)``.
    found = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        chain = attr_chain(node.func)
        if chain and len(chain) == 4 and chain[:3] == ["bpy", "ops", "zozo_contact_solver"]:
            found.add(chain[3])
        if chain and chain[-1] == "_handler_result" and node.args:
            target = attr_chain(node.args[0])
            if target and target[-1] in tool_names:
                found.add(target[-1])
    return found


try:
    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    result["phases"].append((time.time(), "mcp_started port=%d" % actual_port))

    env, _resp = mcp_call(pkg, url, "tools/list", request_id=1)
    served = {
        tool["name"]: tool
        for tool in (env.get("result") or {}).get("tools") or []
        if isinstance(tool, dict) and isinstance(tool.get("name"), str)
    }
    if not served:
        raise RuntimeError("tools/list served no tools")
    decorators = __import__(pkg + ".mcp.decorators", fromlist=["get_handler_registry"])
    registry = decorators.get_handler_registry()

    # ----- the operators Blender registered for the add-on --------
    def subclasses(cls):
        for sub in cls.__subclasses__():
            yield sub
            yield from subclasses(sub)

    generated = pkg + ".ops.zozo_contact_solver"
    operators = {}
    for cls in subclasses(bpy.types.Operator):
        module = getattr(cls, "__module__", "") or ""
        idname = getattr(cls, "bl_idname", "") or ""
        if not module.startswith(pkg + ".") or module == generated or not idname:
            continue
        head, _, tail = idname.partition(".")
        if tail and hasattr(getattr(bpy.ops, head, None), tail):
            operators[idname] = module[len(pkg) + 1:]
    result["phases"].append((time.time(), "operators n=%d" % len(operators)))

    # ----- which operators a tool runs, read off the handlers -----
    run_by = {}
    unreadable = []
    for name, entry in registry.items():
        func = getattr(entry["func"], "_original_func", entry["func"])
        tree = source_tree(func)
        if tree is None:
            unreadable.append(name)
            continue
        for idname in operators_named(tree):
            run_by.setdefault(idname, set()).add(name)

    routed = {op for op in operators if op in run_by}
    uncovered = sorted(
        op for op in operators
        if op not in routed and op not in OPERATOR_ROUTES and op not in OPERATOR_EXCLUDED
    )
    result["coverage"] = {
        "operators": len(operators),
        "run_by_a_tool": len(routed),
        "routed_by_table": len([op for op in OPERATOR_ROUTES if op in operators]),
        "excluded": len([op for op in OPERATOR_EXCLUDED if op in operators]),
        "tools": len(served),
    }
    mcp_check(
        result, "A_every_operator_has_an_mcp_route",
        len(operators) > 50 and not uncovered and not unreadable,
        {"uncovered": [[op, operators[op]] for op in uncovered],
         "unreadable_handlers": unreadable},
    )

    stale = sorted(op for op in list(OPERATOR_ROUTES) + list(OPERATOR_EXCLUDED)
                   if op not in operators)
    dangling = sorted("%s -> %s" % (op, tool) for op, tool in OPERATOR_ROUTES.items()
                      if tool not in served)
    both = sorted(set(OPERATOR_ROUTES) & set(OPERATOR_EXCLUDED))
    redundant = sorted("%s (run by %s)" % (op, ", ".join(sorted(run_by[op])))
                       for op in OPERATOR_ROUTES if op in run_by)
    contradicted = sorted("%s (run by %s)" % (op, ", ".join(sorted(run_by[op])))
                          for op in OPERATOR_EXCLUDED if op in run_by)
    mcp_check(
        result, "B_operator_tables_are_current",
        not stale and not dangling and not both and not redundant and not contradicted,
        {"not_a_registered_operator": stale, "routed_to_an_unserved_tool": dangling,
         "in_both_tables": both, "route_the_source_shows": redundant,
         "excluded_but_run_by_a_tool": contradicted},
    )

    # ----- the public Python API -----------------------------------
    api = __import__(pkg + ".ops.api", fromlist=["__all__"])
    public = [name for name in api.__all__ if not name.startswith("_") and name != "solver"]
    members = {}
    api_unreadable = []
    for alias in public:
        cls = getattr(api, alias)
        try:
            module_tree = ast.parse(inspect.getsource(inspect.getmodule(cls)))
        except (OSError, TypeError, SyntaxError):
            api_unreadable.append(alias)
            continue
        node = next((n for n in module_tree.body
                     if isinstance(n, ast.ClassDef) and n.name == cls.__name__), None)
        if node is None:
            api_unreadable.append(alias)
            continue

        def marks(n):
            names = set()
            for dec in n.decorator_list:
                chain = attr_chain(dec.func if isinstance(dec, ast.Call) else dec)
                if chain:
                    names.add(chain[-1])
            return names

        if "blender_api" not in marks(node):
            continue
        for child in node.body:
            if not isinstance(child, ast.FunctionDef):
                continue
            child_marks = marks(child)
            if "blender_api" not in child_marks or "blender_api_hide" in child_marks:
                continue
            # The member must exist at run time too: the source and the
            # class Blender loaded are the same file.
            if not hasattr(cls, child.name):
                api_unreadable.append("%s.%s" % (alias, child.name))
                continue
            members["%s.%s" % (alias, child.name)] = tools_called(child, set(registry))
    result["coverage"]["api_members"] = len(members)

    api_uncovered = sorted(
        m for m, tools in members.items()
        if not tools and m not in API_ROUTES and m not in API_EXCLUDED
    )
    mcp_check(
        result, "C_every_api_function_has_an_mcp_route",
        len(members) > 30 and not api_uncovered and not api_unreadable,
        {"uncovered": api_uncovered, "unreadable": api_unreadable},
    )

    api_stale = sorted(m for m in list(API_ROUTES) + list(API_EXCLUDED) if m not in members)
    api_dangling = sorted("%s -> %s" % (m, tool) for m, tool in API_ROUTES.items()
                          if tool not in served)
    api_both = sorted(set(API_ROUTES) & set(API_EXCLUDED))
    api_redundant = sorted("%s (calls %s)" % (m, ", ".join(sorted(members[m])))
                           for m in API_ROUTES if members.get(m))
    api_contradicted = sorted("%s (calls %s)" % (m, ", ".join(sorted(members[m])))
                              for m in API_EXCLUDED if members.get(m))
    mcp_check(
        result, "D_api_tables_are_current",
        not api_stale and not api_dangling and not api_both
        and not api_redundant and not api_contradicted,
        {"not_an_api_member": api_stale, "routed_to_an_unserved_tool": api_dangling,
         "in_both_tables": api_both, "route_the_source_shows": api_redundant,
         "excluded_but_calls_a_tool": api_contradicted},
    )

    # ----- every tool is an operator, with matching properties ----
    KIND_FOR = {"integer": "INT", "number": "FLOAT", "boolean": "BOOLEAN"}
    no_operator = []
    mismatched = []
    for name, tool in sorted(served.items()):
        op = getattr(bpy.ops.zozo_contact_solver, name, None)
        if op is None:
            no_operator.append(name)
            continue
        rna = op.get_rna_type().properties
        for arg, schema in ((tool.get("inputSchema") or {}).get("properties") or {}).items():
            want = KIND_FOR.get(schema.get("type"), "STRING")
            have = rna[arg].type if arg in rna else None
            if have != want:
                mismatched.append("%s.%s: schema %s, property %s"
                                  % (name, arg, schema.get("type") or schema, have))
    mcp_check(
        result, "E_every_tool_is_an_operator_with_matching_properties",
        not no_operator and not mismatched,
        {"no_operator": no_operator, "mismatched": offenders(mismatched)},
    )

    # ----- H. the communicator facade --------------------------------
    facade = __import__(pkg + ".core.facade", fromlist=["CommunicatorFacade", "communicator"])
    services = __import__(pkg + ".core.services", fromlist=["abort"])
    facade_members = sorted(n for n in vars(facade.CommunicatorFacade) if not n.startswith("_"))

    def facade_reach(func, follow_services=True):
        # The facade members *func* names through the communicator, and,
        # through each core.services function it calls, the ones that names.
        tree = source_tree(func)
        if tree is None:
            return None
        bound = getattr(func, "__globals__", {})
        com_names = {n for n, v in bound.items() if v is facade.communicator}
        service_names = {n for n, v in bound.items() if v is services}
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name == "communicator":
                        com_names.add(alias.asname or alias.name)
                    if alias.name == "services":
                        service_names.add(alias.asname or alias.name)
        found = set()
        for node in ast.walk(tree):
            chain = attr_chain(node) if isinstance(node, ast.Attribute) else None
            if not chain or len(chain) < 2:
                continue
            if chain[0] in com_names:
                found.add(chain[1])
            elif follow_services and chain[0] in service_names:
                target = getattr(services, chain[1], None)
                if callable(target):
                    found |= facade_reach(target, follow_services=False) or set()
        return found

    reached = {}
    for name, entry in registry.items():
        func = getattr(entry["func"], "_original_func", entry["func"])
        for member in facade_reach(func) or ():
            reached.setdefault(member, set()).add(name)
    facade_uncovered = sorted(m for m in facade_members if m not in reached
                              and m not in FACADE_ROUTES and m not in FACADE_EXCLUDED)
    facade_stale = sorted(m for m in list(FACADE_ROUTES) + list(FACADE_EXCLUDED)
                          if m not in facade_members)
    facade_dangling = sorted("%s -> %s" % (m, t) for m, t in FACADE_ROUTES.items()
                             if t not in served)
    facade_redundant = sorted("%s (reached by %s)" % (m, ", ".join(sorted(reached[m])))
                              for m in list(FACADE_ROUTES) + list(FACADE_EXCLUDED)
                              if m in reached)
    result["coverage"]["facade_members"] = len(facade_members)
    mcp_check(
        result, "H_every_facade_function_has_an_mcp_route",
        len(facade_members) > 20 and not facade_uncovered and not facade_stale
        and not facade_dangling and not facade_redundant
        and not (set(FACADE_ROUTES) & set(FACADE_EXCLUDED)),
        {"uncovered": facade_uncovered, "not_a_facade_member": facade_stale,
         "routed_to_an_unserved_tool": facade_dangling,
         "listed_but_reached_by_a_tool": facade_redundant},
    )

    # ----- G. get_ui_element_status reports every operator ---------
    status, _raw = mcp_tool(pkg, url, "get_ui_element_status",
                            {"element_type": "operator"}, request_id=9)
    reported = {entry.get("bl_idname")
                for entry in (status.get("elements") or {}).get("operators") or []}
    unreported = sorted(op for op in operators
                        if op not in reported and op not in UI_STATUS_EXCLUDED)
    foreign = sorted(op for op in reported if op not in operators)
    mcp_check(
        result, "G_ui_element_status_reports_every_operator",
        not unreported and not foreign,
        {"unreported": [[op, operators[op]] for op in unreported],
         "not_an_addon_operator": foreign},
    )

    # ----- F. optional arguments arrive typed through the operators -----
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.ops.mesh.primitive_plane_add(size=1.0)
    plane = bpy.context.active_object
    plane.name = "CoveragePlane"
    plane.vertex_groups.new(name="weights").add([0, 1, 2, 3], 0.5, "REPLACE")
    created, _raw = mcp_tool(pkg, url, "create_group", {"name": "Cloth", "type": "SHELL"},
                             request_id=10)
    shell_uuid = created.get("group_uuid") or (created.get("group") or {}).get("uuid")
    mcp_tool(pkg, url, "add_objects_to_group",
             {"group_uuid": shell_uuid, "object_names": ["CoveragePlane"]}, request_id=11)
    mcp_tool(pkg, url, "add_material_map",
             {"group_uuid": shell_uuid, "parameter": "friction", "source_type": "VERTEX_GROUP",
              "source_name": "weights", "target_value": 0.9}, request_id=12)
    flag_error = None
    try:
        bpy.ops.zozo_contact_solver.set_material_map(group_uuid=shell_uuid, index=0,
                                                     enabled=False)
    except Exception as exc:
        flag_error = "%s: %s" % (type(exc).__name__, exc)
    maps, _raw = mcp_tool(pkg, url, "list_material_maps", {"group_uuid": shell_uuid},
                          request_id=13)
    map_rows = maps.get("material_maps") or maps.get("maps") or []

    created, _raw = mcp_tool(pkg, url, "create_group", {"name": "Body", "type": "SOLID"},
                             request_id=14)
    solid_uuid = created.get("group_uuid") or (created.get("group") or {}).get("uuid")
    bpy.ops.mesh.primitive_cube_add(size=0.5, location=(0.0, 0.0, 2.0))
    cube = bpy.context.active_object
    cube.name = "CoverageCube"
    mcp_tool(pkg, url, "add_objects_to_group",
             {"group_uuid": solid_uuid, "object_names": ["CoverageCube"]}, request_id=15)
    list_error = None
    try:
        bpy.ops.zozo_contact_solver.add_velocity_keyframe(
            group_uuid=solid_uuid, object_name="CoverageCube", frame=1,
            direction="[1.0, 0.0, 0.0]", speed=1.0, angular_axis="CUSTOM",
            angular_speed=90.0, angular_axis_custom="[0.0, 1.0, 0.0]")
    except Exception as exc:
        list_error = "%s: %s" % (type(exc).__name__, exc)
    keys, _raw = mcp_tool(pkg, url, "list_velocity_keyframes",
                          {"group_uuid": solid_uuid, "object_name": "CoverageCube"},
                          request_id=16)
    key_rows = keys.get("keyframes") or keys.get("velocity_keyframes") or []
    axis = [round(float(v), 6) for v in (key_rows[0].get("angular_axis_custom") or [])] \
        if key_rows else None
    mcp_check(
        result, "F_optional_arguments_reach_the_handler_typed",
        flag_error is None and len(map_rows) == 1 and map_rows[0].get("enabled") is False
        and list_error is None and axis == [0.0, 1.0, 0.0],
        {"set_material_map_error": flag_error, "maps": map_rows,
         "add_velocity_keyframe_error": list_error, "keyframes": key_rows},
    )

    mcp_mod.stop_mcp_server()

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    tables = (
        f"OPERATOR_ROUTES = {OPERATOR_ROUTES!r}\n"
        f"OPERATOR_EXCLUDED = {OPERATOR_EXCLUDED!r}\n"
        f"UI_STATUS_EXCLUDED = {UI_STATUS_EXCLUDED!r}\n"
        f"FACADE_ROUTES = {FACADE_ROUTES!r}\n"
        f"FACADE_EXCLUDED = {FACADE_EXCLUDED!r}\n"
        f"API_ROUTES = {API_ROUTES!r}\n"
        f"API_EXCLUDED = {API_EXCLUDED!r}\n"
    )
    return ml.MCP_LIB + "\nimport traceback\n" + tables + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    verdict = r.report_named_checks(result.get("checks", {}))
    verdict.setdefault("notes", []).append(f"coverage: {result.get('coverage')}")
    return verdict
