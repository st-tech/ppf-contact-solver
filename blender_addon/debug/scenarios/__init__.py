# File: scenarios/__init__.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Scenario registry. Each scenario module exports a ``run(ctx) -> dict``
# function that returns ``{"status": "pass"|"fail", "violations": [...]}``.
#
# Protocol-level scenarios talk to the debug server via the same
# JSON-over-TCP wire the addon's communicator uses, so production code on
# the server side (transitions, monitor, response generation, atomic upload)
# is exercised end-to-end. The ``bl_*`` scenarios drive Blender itself and
# exercise the addon UI through the same lifecycle.

import os
import sys


REPO_ROOT_POSIX: str = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
).replace("\\", "/")
"""Repo root with forward-slash separators. Driver string-substitution
on Windows would otherwise emit backslash escapes."""

from . import rig_lock_axes
from . import rig_force_field_sources
from . import rig_force_field_spatial
from . import rig_force_field_script
from . import rig_frame_step
from . import rig_force_field_targets
from . import rig_force_field_noise
from . import rig_force_field_fluid
from . import rig_force_field_fluid_shortfall
from . import rig_force_field_laws
from . import bl_crease_recovery
from . import bl_debug_server_timeout_runs_nothing
from . import bl_force_field_blender_parity
from . import bl_force_field_encode
from . import bl_force_field_fluid_encode
from . import bl_force_field_fluid_parity
from . import bl_force_field_fluid_scaling
from . import bl_force_field_fluid_solve
from . import bl_force_field_fluid_transfer_size
from . import bl_force_field_fluid_volume_solve
from . import bl_force_field_solve
from . import bl_force_field_objects_only
from . import bl_force_field_check
from . import bl_force_field_panel
from . import bl_fluid_nozzle
from . import bl_nodes_new_tools
from . import bl_nodes_nozzle
from . import bl_nodes_nozzle_wiring
from . import bl_fluid_sim_panel
from . import bl_fluid_sim_solve
from . import rig_fluid_sim
from . import bl_force_field_visualize
from . import bl_force_field_visualize_draws
from . import bl_fluid_bake_retry
from . import bl_force_field_targets
from . import bl_mcp_fetch_refuses_linked_object_action
from . import bl_mcp_fluid_air_guards
from . import bl_mcp_nozzle
from . import bl_mcp_force_field
from . import bl_mcp_pin_unfollowable_name
from . import bl_mcp_hold_vertex_range
from . import rig_lock_axes_projector
from . import rig_intersection_allowances
from . import rig_intersection_allowance_isolation
from . import rig_intersection_allowance_contact
from . import rig_intersection_allowance_contact_pins_groups
from . import rig_intersection_allowance_contact_drape
from . import rig_existing_intersection_build
from . import rig_existing_intersection_run
from . import bl_existing_intersection
from . import bl_start_pose_agrees
from . import bl_start_check_follow_up_work
from . import bl_check_start_pose_slides_yields
from . import bl_check_start_pose_yields
from . import bl_pin_follow_encode_yields
from . import bl_start_pose_rigid
from . import bl_start_pose_rod
from . import bl_start_pose_solid
from . import bl_capture_ends_in_steps
from . import bl_capture_walks_yield
from . import bl_capture_reads_each_frame_once
from . import bl_capture_without_wait_in_background
from . import bl_existing_intersection_draws
from . import rig_rest_proximity
from . import bl_allow_rest_proximity
from . import bl_mcp_key_removal_refuses_linked_action
from . import bl_mcp_operator_reports
from . import bl_pdrd_restitution
from . import bl_pdrd_restitution_energy
from . import bl_shrink_keyframes
from . import bl_shrink_keyframe_refusals
from . import bl_protocol_handshake
from . import bl_servers_answer_outside_calls
from . import bl_probe_sampler_phase_change
from . import rig_friction_record_overflow
from . import rig_restitution_rebound
from . import bl_large_scene_reads
from . import bl_local_servers_start
from . import bl_server_stop_is_real
from . import bl_server_ping_keeps_it_up
from . import rig_server_idle_stop
from . import bl_force_terminate_port
from . import rig_collider_coincident_pair
from . import rig_collider_free_edge
from . import rig_pinned_rod_obstacle
from . import rig_rod_fixed_clamp
from . import rig_ease_rest_shape
from . import rig_fold_lines
from . import rig_rest_angle_map
from . import rig_air_drag
from . import rig_bend_friction
from . import rig_compat_frontend
from . import rig_fold_curvature
from . import rig_weld_corner
from . import rig_fold_restart
from . import rig_preset_fold_radius
from . import rig_rigid_trim_stitch
from . import rig_stiff_solid_stop
from . import rig_stitch_lines
from . import rig_seam_rest_angle
from . import rig_stitch_rest_length
from . import rig_woven_shell
from . import rig_bend_creep_at_rest
from . import rig_bend_recovery
from . import rig_repeatable_run
from . import rig_spatial_map_schedule
from . import rig_cosserat
from . import rig_frames_between_steps
from . import rig_opening_folds
from . import rig_stitch_closing
from . import rig_limiting_pair
from . import rig_stitch_join
from . import rig_weld_on_patterns
from . import rig_autosave_resume
from . import rig_sand_rod_point_edge
from . import rig_collider_vertex_rigid_body
from . import rig_degenerate_rest_shape
from . import bl_encode_walks_timeline_once
from . import bl_capture_digest_encode_yields
from . import bl_encode_checks_yield
from . import bl_material_map_encode_yields
from . import bl_pin_curve_points_read_once
from . import bl_fetch_asks_for_frames_once
from . import bl_fetch_frame_discovery
from . import bl_fetch_needs_a_target
from . import bl_new_file_shows_no_old_run
from . import bl_fetch_refuses_a_copys_upload
from . import bl_offline_unfetched_frames_warn
from . import bl_status_notes_wrap
from . import rig_degenerate_tet_rest_shape
from . import rig_coincident_contact_pair
from . import rig_tetgen_volume_cap
from . import rig_backend_cleared_midflight
from . import rig_device_diagnostic_channel
from . import rig_launch_config
from . import rig_log_decoding
from . import rig_solver_log_format
from . import rig_remote_kill_port_scope
from . import rig_session_artifact_identity
from . import rig_slender_pierce
from . import server_smoke
from . import upload_id_changes
from . import bl_connect_linux_native
from . import bl_connect_win_native
from . import bl_connection_path_validation
from . import bl_special_character_paths
from . import bl_remote_paths_quoted
from . import bl_scene_gravity_checkbox
from . import bl_scene_unit_scale
from . import bl_mirrored_shell_outward
from . import bl_hidden_collider_moves
from . import bl_collider_carried_motion
from . import bl_connection_path_relative
from . import bl_connection_failure_reporting
from . import bl_connect_cancel_releases
from . import bl_ssh_stalled_handshake_named
from . import bl_mcp_server_actions_vs_buttons
from . import bl_mcp_server_actions_vs_buttons_part3
from . import bl_mcp_server_actions_vs_buttons_part2
from . import bl_mcp_capture_refusal_names_job
from . import bl_mcp_capture_refuses_before_sampling
from . import bl_mcp_resume_names_ready_status
from . import bl_mcp_job_refusals_name_no_api
from . import bl_remote_device_select
from . import bl_cbor2_missing_reported
from . import bl_docker_connect_gate
from . import bl_connection_default_native
from . import bl_ssh_proxy_jump
from . import bl_win_native_root_resolve
from . import bl_win_native_bundle_layout
from . import bl_mac_native_root_resolve
from . import bl_mac_native_real_solve
from . import bl_mac_native_probe_not_counted
from . import bl_native_attach_build_check
from . import bl_native_foreign_server_refused
from . import bl_mcp_override_mesh_refused
from . import bl_retired_connection_migration
from . import bl_native_device_real_solve
from . import bl_solver_gpu_select
from . import bl_direct_disk_transfer
from . import bl_rust_binary_protocol

# Pin fidelity matrix. Each scenario builds a scene with one pin op
# (or composed ops), runs through the full pipeline, and diffs the
# fetched PC2 against frontend.FixedScene.time(t).
from . import bl_pin_animation_fidelity
from . import bl_driven_pin_frame_exact
from . import bl_pin_spin_centroid
from . import bl_pin_spin_fixed
from . import bl_pin_spin_max_towards
from . import bl_pin_spin_vertex
from . import bl_pin_scale_centroid
from . import bl_pin_scale_fixed
from . import bl_pin_scale_max_towards
from . import bl_pin_torque
from . import bl_pin_torque_curve_hint
from . import bl_pin_compose_move_spin
from . import bl_pin_compose_spin_move
from . import bl_pin_compose_full
from . import bl_pin_op_type_enum_stable
from . import bl_pin_vgroup_enum_ref
from . import bl_enum_items_survive_getter
from . import bl_snap_items_cached
from . import bl_object_index_block_memo
from . import bl_snap_coincident_message
from . import bl_feature_markers_live
from . import bl_list_buttons_follow_poll
from . import bl_transfer_missing_uuid
from . import bl_transfer_without_build_yields
from . import bl_server_type_drops_stale_error
from . import bl_operation_error_survives_polls
from . import bl_ui_texts_and_order
from . import bl_allowance_note_cases
from . import bl_enum_props_guard
from . import bl_i18n_no_leaks
from . import bl_cbor_twin_agrees
from . import bl_solver_crash_kind_localized
from . import bl_solver_crash_open_session_folder
from . import bl_pin_capture_deformation
from . import bl_pin_capture_deformation_persistence
from . import bl_pinned_anim_transform_display
from . import bl_recapture_all_deformations
from . import bl_capture_wait_then_transfer
from . import bl_geonode_deform_input
from . import bl_geonode_capture_range_frame_count
from . import bl_static_smooth_by_angle_no_capture
from . import bl_autosave_modal_residency
from . import bl_cache_placement_heal
from . import bl_static_keyframe_capture_hint
from . import bl_bake_aborts_unfetched
from . import bl_pin_make_keyframe_writes_fcurves
from . import bl_pin_overlay_follows_edit_mode
from . import bl_pin_overlay_follows_object_move
from . import bl_overlay_follows_scene_switch
from . import bl_checkpoint_frames_are_blender_frames
from . import bl_jobs_outlive_a_lost_server
from . import bl_upload_record_and_command_reports
from . import bl_mcp_integer_arguments_exact
from . import bl_mcp_center_vertex_range
from . import bl_mcp_optional_and_float_arguments
from . import bl_mcp_readback_roundtrip
from . import bl_mcp_contract_audit
from . import bl_violation_overlay_rebuilds_on_change
from . import bl_command_reports_carry_their_id
from . import bl_crash_update_params_resume
from . import bl_resume_takes_material_edit
from . import bl_resume_inside_a_step
from . import bl_resume_refuses_added_lock
from . import bl_exiting_solver_terminate_offered
from . import bl_exemption_overlay_follows_records
from . import bl_outside_run_refetches_frames
from . import bl_outside_resume_after_crash
from . import bl_run_ended_between_ticks_told
from . import bl_mcp_resume_refuses_drift
from . import bl_resume_and_foreign_run_frames
from . import bl_run_identity_refetches
from . import bl_mcp_route_honours_refusals
from . import bl_resume_of_known_run_keeps_frames
from . import bl_statistics_csv_unoffered_channel
from . import bl_mcp_statistics_unreadable
from . import bl_flow_view
from . import bl_flow_view_fetch
from . import bl_connection_settings_lock_while_connecting
from . import bl_refused_start_claims_no_run
from . import bl_mcp_capture_bake_honour_refusals
from . import bl_resolve_report_cleared_on_open
from . import bl_start_refusal_shown
from . import bl_mcp_set_current_frame
from . import bl_mcp_resolve_outcomes
from . import bl_mcp_dyn_schedule_on_timeline
from . import bl_mcp_panel_warnings_readable
from . import bl_mcp_shell_only_notes
from . import bl_mcp_triangle_counts
from . import bl_mcp_refused_under_button_run
from . import bl_mcp_export_reports_hidden
from . import bl_mcp_export_reports_cacheless
from . import bl_refused_start_reason_kept
from . import bl_resolve_report_routes_agree
from . import bl_bake_single_frame_refuses_hair_only
from . import bl_i18n_enum_items_in_catalog
from . import bl_open_profile_rechecks_lock
from . import bl_mcp_stop_tools_refuse_offline
from . import bl_refused_transfer_records_nothing
from . import bl_refused_upload_records_nothing
from . import bl_refused_start_keeps_buffer
from . import bl_abandoned_upload_records_landing
from . import bl_refused_resume_keeps_fetched_record
from . import bl_build_pipeline_reports_acceptance
from . import bl_recycled_group_slot_starts_fresh
from . import bl_resume_dialog_rechecks_drift
from . import bl_execute_rechecks_poll
from . import bl_unreadable_files_refuse
from . import bl_mcp_update_status_needs_server
from . import bl_refused_run_keeps_fetched_record
from . import bl_resume_reads_queued_answers
from . import bl_refused_run_operator_keeps_scene
from . import bl_curve_playback_after_open
from . import bl_capture_cache_after_open
from . import bl_captures_follow_save_as
from . import bl_mcp_linked_data_writes
from . import bl_mcp_linked_objects
from . import bl_mcp_linked_scene_refused
from . import bl_modal_failures_end_their_job
from . import bl_mcp_curve_cache_rename
from . import bl_mcp_unevaluated_objects
from . import bl_mcp_object_reach_refusals
from . import bl_frame_pump_unregister_timer
from . import bl_unregister_cancels_deferred_timers
from . import bl_unregister_closes_suspended_apply
from . import bl_mcp_abort_cancels_scene_encode
from . import bl_mcp_refusal_writes_nothing
from . import bl_mcp_show_console_headless
from . import bl_mcp_refusal_snapshot
from . import bl_mcp_refusal_snapshot_part6
from . import bl_mcp_refusal_snapshot_part5
from . import bl_mcp_refusal_snapshot_part4
from . import bl_mcp_refusal_snapshot_part3
from . import bl_mcp_refusal_snapshot_part2
from . import bl_mcp_sequence_fuzz
from . import bl_mcp_sequence_fuzz_part4
from . import bl_mcp_sequence_fuzz_part3
from . import bl_mcp_sequence_fuzz_part2
from . import bl_mcp_unregistered_modal_operator
from . import bl_encoder_unresolved_assigned_object
from . import bl_legacy_dyn_params_settle_values
from . import bl_mcp_accepted_effects
from . import bl_mcp_accepted_effects_part2
from . import bl_mcp_accepted_without_a_window
from . import bl_mcp_accepted_without_a_window_part2
from . import bl_mcp_accepted_without_a_window_part3
from . import bl_mcp_accepted_without_a_window_part4
from . import bl_mcp_reads_without_a_window
from . import bl_mcp_reads_without_a_window_part2
from . import bl_mcp_reads_without_a_window_part3
from . import bl_mcp_reads_without_a_window_part4
from . import bl_mcp_reads_without_a_window_part5
from . import bl_ambient_state_restored
from . import bl_group_removal_scales
from . import bl_pin_create_poll_counts_selection
from . import bl_snap_dropdown_items_scale
from . import bl_pin_keyframe_encode_scales
from . import bl_heal_and_clear_look_up_in_one_walk
from . import bl_mcp_ambient_accepted
from . import bl_mcp_ambient_accepted_part2
from . import bl_mcp_ambient_refusals
from . import bl_mcp_ambient_refusals_part6
from . import bl_mcp_ambient_refusals_part5
from . import bl_mcp_ambient_refusals_part4
from . import bl_mcp_ambient_refusals_part3
from . import bl_mcp_ambient_refusals_part2
from . import bl_panel_ambient_state
from . import bl_mcp_refusal_after_valid_args
from . import bl_mcp_refusal_after_valid_args_part3
from . import bl_mcp_refusal_after_valid_args_part4
from . import bl_mcp_refusal_after_valid_args_part5
from . import bl_mcp_refusal_after_valid_args_part6
from . import bl_mcp_refusal_after_valid_args_part2
from . import bl_mcp_refusal_in_a_stale_scene
from . import bl_mcp_refusal_in_a_stale_scene_part12
from . import bl_mcp_refusal_in_a_stale_scene_part13
from . import bl_mcp_refusal_in_a_stale_scene_part14
from . import bl_mcp_refusal_in_a_stale_scene_part15
from . import bl_mcp_refusal_in_a_stale_scene_part16
from . import bl_mcp_refusal_in_a_stale_scene_part17
from . import bl_mcp_refusal_in_a_stale_scene_part18
from . import bl_mcp_refusal_in_a_stale_scene_part19
from . import bl_mcp_refusal_in_a_stale_scene_part20
from . import bl_mcp_refusal_in_a_stale_scene_part21
from . import bl_mcp_refusal_in_a_stale_scene_part22
from . import bl_mcp_refusal_in_a_stale_scene_part23
from . import bl_mcp_refusal_in_a_stale_scene_part24
from . import bl_mcp_refusal_in_a_stale_scene_part25
from . import bl_mcp_refusal_in_a_stale_scene_part26
from . import bl_mcp_refusal_in_a_stale_scene_part27
from . import bl_mcp_refusal_in_a_stale_scene_part28
from . import bl_mcp_refusal_in_a_stale_scene_part29
from . import bl_mcp_refusal_in_a_stale_scene_part30
from . import bl_mcp_refusal_in_a_stale_scene_part31
from . import bl_mcp_refusal_in_a_stale_scene_part32
from . import bl_mcp_refusal_in_a_stale_scene_part33
from . import bl_mcp_refusal_in_a_stale_scene_part34
from . import bl_mcp_refusal_in_a_stale_scene_part35
from . import bl_mcp_refusal_in_a_stale_scene_part36
from . import bl_mcp_refusal_in_a_stale_scene_part11
from . import bl_mcp_refusal_in_a_stale_scene_part10
from . import bl_mcp_refusal_in_a_stale_scene_part9
from . import bl_mcp_refusal_in_a_stale_scene_part8
from . import bl_mcp_refusal_in_a_stale_scene_part7
from . import bl_mcp_refusal_in_a_stale_scene_part6
from . import bl_mcp_refusal_in_a_stale_scene_part5
from . import bl_mcp_refusal_in_a_stale_scene_part4
from . import bl_mcp_refusal_in_a_stale_scene_part3
from . import bl_mcp_refusal_in_a_stale_scene_part2
from . import bl_mcp_refusal_under_jobs
from . import bl_mcp_refusal_under_jobs_part8
from . import bl_mcp_refusal_under_jobs_part9
from . import bl_mcp_refusal_under_jobs_part10
from . import bl_mcp_refusal_under_jobs_part11
from . import bl_mcp_refusal_under_jobs_part12
from . import bl_mcp_refusal_under_jobs_part13
from . import bl_mcp_refusal_under_jobs_part14
from . import bl_mcp_refusal_under_jobs_part15
from . import bl_mcp_refusal_under_jobs_part16
from . import bl_mcp_refusal_under_jobs_part7
from . import bl_mcp_refusal_under_jobs_part6
from . import bl_mcp_refusal_under_jobs_part5
from . import bl_mcp_refusal_under_jobs_part4
from . import bl_mcp_refusal_under_jobs_part3
from . import bl_mcp_refusal_under_jobs_part2
from . import bl_mcp_undo_every_edit
from . import bl_mcp_undo_every_edit_part3
from . import bl_mcp_undo_every_edit_part4
from . import bl_mcp_undo_every_edit_part5
from . import bl_mcp_undo_every_edit_part6
from . import bl_mcp_undo_every_edit_part2
from . import bl_migrate_every_scene
from . import bl_compat_node_graph
from . import bl_compat_refused_values
from . import bl_compat_mirrored_shell
from . import bl_compat_open_inflation
from . import bl_compat_releases
from . import bl_compat_scripts
from . import bl_compat_surface
from . import bl_mcp_viewport_vs_panel
from . import bl_mcp_kept_text_is_english
from . import bl_mcp_descriptions_state_their_limits
from . import bl_mcp_array_arguments_match_schema
from . import bl_mcp_pin_identifier_roundtrip
from . import bl_handlers_survive_file_load
from . import bl_modal_unregister_teardown
from . import bl_mcp_api_agree
from . import bl_api_mcp_parity
from . import bl_legacy_dyn_params_on_open
from . import bl_snap_mesh_rod_edges
from . import bl_isolated_vertices_shared_mesh
from . import bl_symmetric_triangulate_by_datablock
from . import bl_capture_poll_greys_while_busy
from . import bl_edits_during_jobs
from . import bl_api_param_refusals
from . import bl_api_set_material_properties_operator
from . import bl_api_numeric_arguments
from . import bl_api_refusal_wording
from . import bl_api_surface_matches_tools
from . import bl_bake_refused_while_capture_runs
from . import bl_refused_request_keeps_fetch
from . import bl_stuck_states_resolve
from . import bl_repair_refuses_foreign_edit_mode
from . import bl_known_ui_bugs
from . import bl_pin_capture_follows_moved_pin
from . import bl_job_follows_its_scene
from . import bl_mcp_cancel_waiting_in_batch
from . import bl_mcp_server_lifecycle
from . import bl_servers_restart_on_their_ports
from . import bl_mcp_call_after_file_load
from . import bl_mcp_reload_keeps_outcomes
from . import bl_mcp_capture_outcome_reaches_client
from . import bl_run_end_frames_in_flight
from . import bl_mcp_curve_hair_copy_clear_undo
from . import bl_mcp_capture_zero_area_edit_mode
from . import bl_mcp_profiles_across_files
from . import bl_mcp_connection_identities
from . import bl_mcp_console_reads_current
from . import bl_mcp_recalc_normals_inward
from . import bl_timer_failures_are_loud
from . import bl_mcp_keys_on_locked_curves
from . import bl_mcp_key_interpolation
from . import bl_mcp_key_easing
from . import bl_mcp_example_whole_float
from . import bl_mcp_accept_readback_args
from . import bl_mcp_examples_bounded
from . import bl_mcp_examples_bounded_part3
from . import bl_mcp_examples_bounded_part2
from . import bl_mcp_examples_bounded_part4
from . import bl_mcp_examples_bounded_part5
from . import bl_mcp_examples_bounded_part6
from . import bl_mcp_examples_bounded_part7
from . import bl_mcp_examples_bounded_part8
from . import bl_mcp_examples_bounded_part9
from . import bl_mcp_examples_bounded_part10
from . import bl_mcp_examples_bounded_part11
from . import bl_mcp_frames_stop_at_the_timeline
from . import bl_mcp_force_field_object_named_script
from . import bl_mcp_panel_readouts
from . import bl_mcp_statistics_start_frame
from . import bl_mcp_reads_keep_the_timeline
from . import bl_mcp_graph_tools_yield
from . import bl_mcp_tools_scale_with_objects
from . import bl_mcp_undo
from . import bl_mcp_transport_faults
from . import bl_mcp_stream_and_connection_caps
from . import bl_mcp_request_framing_bounds
from . import bl_mcp_stopped_run_answers_nothing
from . import bl_mcp_reload_at_connection_cap
from . import bl_mcp_wire_edges
from . import bl_mcp_wire_settlements
from . import bl_mcp_display_names
from . import bl_mcp_argument_checks
from . import bl_scan_report_follows_object
from . import bl_api_pin_animation_after_rename
from . import bl_api_collider_builder_after_delete
from . import bl_races_and_stale_jobs
from . import bl_capture_save_keeps_cache_shown
from . import bl_capture_undo_keeps_cache_shown
from . import bl_pin_identity_after_rename
from . import bl_api_dyn_param_after_clear
from . import bl_connect_and_query_races
from . import bl_debug_render_load_and_save
from . import bl_recapture_all_pins_after_edit
from . import bl_project_switch_drops_stale_poll
from . import bl_reselect_after_upload_not_built
from . import bl_server_lifecycle_races
from . import bl_project_name_locked_while_commands
from . import bl_switch_after_queued_answer
from . import bl_transfer_forgets_last_runs_frames
from . import bl_project_rename_while_connecting
from . import bl_switch_drops_held_live_fetch
from . import bl_padlock_wins_over_profile
from . import bl_profile_carries_every_parameter
from . import bl_sand_switches_can_turn_off
from . import bl_sand_unoffered_kept_off
from . import bl_mcp_curve_and_scan_guards
from . import bl_rename_clears_fetched_record
from . import bl_still_pinned_plane_runs_to_end
from . import bl_cleared_animation_stays_cleared
from . import bl_fetched_record_follows_project
from . import rig_teardown_stops_strays
from . import bl_resume_refetches_overwritten_frames
from . import bl_mcp_resume_checkpoints_of_switched_project
from . import bl_fetch_all_ends_with_its_fetch
from . import bl_resume_answer_names_resume_point
from . import bl_verdict_waits_for_its_request
from . import bl_pin_create_clears_stale_membership

# UI / state-machine integration scenarios. These exercise
# overlay invalidation, race-condition surfaces, fetch-clear-refetch,
# geometry hash propagation, and parameter transfer.
from . import bl_overlay_invalidation
from . import bl_overlay_collider_lines
from . import bl_snap_poll_one_walk
from . import bl_overlay_rebuilds_what_moved
from . import bl_overlay_redraw_work
from . import bl_overlay_large_scene
from . import bl_group_resets_scale
from . import bl_stitch_parsed_once
from . import bl_fetch_gap_poses_before_caches
from . import bl_overlay_respects_shading
from . import bl_overlay_respects_user_obj_color
from . import bl_cleanup_respects_user_obj_color
from . import bl_race_state_machine
from . import bl_fetch_clear_refetch
from . import bl_fetch_parent_offset
from . import bl_geometry_hash
from . import bl_param_change
from . import bl_friction_mode
from . import bl_young_mod_density_normalize
from . import bl_save_resume
from . import bl_resume_from_frame
from . import bl_save_state_on_finish
from . import bl_load_disconnect
from . import bl_file_load_forgets_address_keyed_records
from . import bl_open_mainfile_disconnect
from . import bl_param_dirty
from . import bl_run_consistency
from . import bl_drape_ready_to_run
from . import bl_panel_run_readouts
from . import bl_elastic_drape
from . import bl_sand_roundtrip
from . import bl_angular_spin
from . import bl_world_spin
from . import bl_timeline_statistics
from . import bl_stale_statistics_manifest
from . import bl_bend_reference_shell
from . import bl_bend_reference_rod
from . import bl_bend_reference_rod_curve
from . import bl_bend_reference_shape_key
from . import bl_bend_reference_shape_key_anim
from . import bl_rest_shape_shape_key_anim
from . import bl_solid_skin
from . import bl_solid_skin_strain_limit
from . import bl_shallow_copy
from . import bl_shared_object_data
from . import bl_transition_chains
from . import bl_chain_lifecycle
from . import bl_chain_save_resume
from . import bl_chain_param_repeat
from . import bl_chain_abort_recovery
from . import bl_chain_reconnect
from . import bl_chain_data_evolution
from . import bl_chain_server_restart_after_run
from . import bl_pc2_migration
from . import bl_ngon_triangulation
from . import bl_duplicate_face_rejection
from . import bl_hanging_stitch_vertex_rejection
from . import bl_isolated_vertex_rejection
from . import bl_degenerate_tessellation_rejection
from . import bl_degenerate_tessellation_repair
from . import bl_mesh_cleaning
from . import bl_bulk_edits_walk_once
from . import bl_edit_lookups_once
from . import bl_stepped_ops_yield
from . import bl_stepped_ops_yield_part4
from . import bl_stepped_ops_yield_part3
from . import bl_stepped_ops_yield_part2
from . import bl_bake_yields
from . import bl_upload_id_desync_recovery
from . import bl_mesh_cache_self_heal
from . import bl_live_frame_end_tracking
from . import bl_live_run_responsive
from . import bl_artist_session_buttons
from . import bl_fetch_failed_watchdog
from . import bl_server_unknown_recovery
from . import bl_launch_error_unsticks
from . import bl_build_worker_faulthandler
from . import bl_profile_load_batch
from . import bl_profile_row_follows_disk
from . import bl_operator_tooltips_translated
from . import bl_stitch_row_follows_topology_edit
from . import bl_hair_curves_fur
from . import bl_hair_curves_pins
from . import bl_hair_curves_run
from . import bl_hair_curves_scalp
from . import bl_hair_curves_still_head
from . import bl_hair_curves_weights
from . import bl_hair_pin_hints_draw
from . import bl_mcp_hair_pin_weights
from . import bl_pin_rod_curve
from . import bl_static_deform_anim
from . import bl_static_deform_first_frame
from . import bl_static_capture_cache_boundary
from . import bl_static_fcurve_anim
from . import bl_static_op_anim
from . import bl_static_panel_draws
from . import bl_fps_source
from . import bl_step_size_limit
from . import bl_time_scale_encoding
from . import bl_time_scale_kinematic_invariance
from . import bl_frame_start
from . import bl_frame_start_leadin
from . import bl_group_slot_reuse
from . import bl_multi_group
from . import bl_collider_keyframes
from . import bl_stale_solver_kill
from . import bl_stitch_merge
from . import bl_tailor_seam
from . import bl_tailor_trim_thread
from . import bl_tailor_start_squeeze
from . import bl_tailor_start_blocked
from . import bl_tailor_start_lengths
from . import bl_tailor_start_weld_gap
from . import bl_nodes_trim
from . import bl_stitch_line_run
from . import bl_stitch_lines
from . import bl_rest_angle_maps
from . import bl_refine_keeps_start
from . import bl_refine_shells
from . import bl_refine_tailored
from . import bl_seam_fold
from . import bl_fold_lines
from . import bl_dyn_list_is_complete
from . import bl_ease_in
from . import bl_grainline
from . import bl_folds_with_reference
from . import bl_keep_folds
from . import bl_rest_shape_pattern
from . import bl_tailor_dense_reads
from . import bl_tailor_fasten
from . import bl_tailor_trim_run
from . import bl_tailor_seam_layers
from . import bl_tailor_seam_layers_cost
from . import bl_tailor_hold
from . import bl_start_bend_key
from . import bl_start_trims
from . import bl_start_keeps_folds
from . import bl_tailor_start_frame
from . import bl_real_air
from . import bl_run_says_changed
from . import bl_tailor_open_seam
from . import bl_tailor_sew_first
from . import bl_tailor_kept_looks
from . import bl_tailor_tack
from . import bl_tailor_weld_closed
from . import bl_tailor_weld_run
from . import bl_tailor_tack_clicks
from . import bl_undo_modal_tools
from . import bl_load_node_widgets
from . import bl_undo_node_widgets
from . import bl_undo_over_node_field
from . import bl_undo_over_panel_timers
from . import bl_undo_start_frame_modal
from . import bl_undo_over_panel_field
from . import bl_load_over_panel_field
from . import bl_tailor_any_frame
from . import bl_tailor_any_frame_part2
from . import bl_tailor_any_frame_part3
from . import bl_tailor_any_frame_part4
from . import bl_tailor_any_frame_part5
from . import bl_tailor_any_frame_part6
from . import bl_tailor_any_frame_part7
from . import bl_tailor_any_frame_part8
from . import bl_tailor_arrange
from . import bl_tailor_arrange_cut
from . import bl_tailor_arrange_worn
from . import bl_tailor_arrange_steps
from . import bl_tailor_buttons_yield
from . import bl_tailor_buttons_yield_part2
from . import bl_tailor_buttons_yield_part3
from . import bl_tailor_buttons_yield_part4
from . import bl_tailor_figure_steps
from . import bl_tailor_finished_drag
from . import bl_tailor_finished_look
from . import bl_tailor_finished_view
from . import bl_tailor_finished_view_run
from . import bl_tailor_finished_groups_kept
from . import bl_tailor_finished_view_remade
from . import bl_tailor_flatten_yields
from . import bl_tailor_fold_weld_undo
from . import bl_tailor_stitches_read_once
from . import bl_tailor_mode_state
from . import bl_tailor_mode_yields
from . import bl_tailor_render_spikes
from . import bl_tailor_smooth_triangles
from . import bl_tailor_strip_border
from . import bl_tailor_two_garments
from . import bl_tailor_view_without_addon
from . import bl_tailor_panel
from . import bl_tailor_look_work
from . import bl_tailor_many_pieces
from . import bl_tailor_reads
from . import bl_tailor_tack_reads
from . import bl_tailor_idle_edit
from . import bl_tailor_large_pieces
from . import bl_weld_stitch
from . import bl_blender_examples
from . import bl_blender_examples_part8
from . import bl_blender_examples_part9
from . import bl_blender_examples_part10
from . import bl_blender_examples_part11
from . import bl_blender_examples_part7
from . import bl_blender_examples_part6
from . import bl_blender_examples_part5
from . import bl_blender_examples_part4
from . import bl_blender_examples_part3
from . import bl_blender_examples_part2
from . import bl_blender_examples_part23
from . import bl_blender_examples_part24
from . import bl_blender_examples_part25
from . import bl_blender_examples_part26
from . import bl_blender_examples_part27
from . import bl_blender_examples_part28
from . import bl_blender_examples_part29
from . import bl_blender_examples_part22
from . import bl_blender_examples_part21
from . import bl_blender_examples_part20
from . import bl_blender_examples_part19
from . import bl_blender_examples_part18
from . import bl_blender_examples_part17
from . import bl_blender_examples_part16
from . import bl_blender_examples_part15
from . import bl_blender_examples_part14
from . import bl_blender_examples_part13
from . import bl_blender_examples_part12
from . import bl_examples_panel_reads_in_slices
from . import bl_examples_populate
from . import bl_examples_populate_part2
from . import bl_examples_populate_part3
from . import bl_examples_populate_part4
from . import bl_static_transform_sampling
from . import bl_encode_refusals
from . import bl_encode_refusal_language
from . import bl_geometry_bulk_reads
from . import bl_object_lookups_grow_linearly
from . import bl_fluid_grid_reads_what_changed
from . import bl_whole_file_work_is_bounded
from . import bl_script_calls_grow_linearly
from . import bl_large_edits_read_in_bulk
from . import bl_pin_dots_one_product_per_object
from . import bl_rod_start_pose_no_toggle
from . import bl_resolve_all_setup_yields
from . import bl_vertex_group_reads
from . import bl_encode_pins_linear
from . import bl_encode_heavy_mesh_slices
from . import bl_cbor_arrays
from . import bl_mcp_staged_tools_headless
from . import bl_mcp_abort_overtakes_own_encode
from . import bl_mcp_encode_progress
from . import bl_mcp_reload_during_sliced_tool
from . import bl_mcp_reload_during_staged_call
from . import bl_mcp_sliced_readbacks_yield
from . import bl_mcp_sliced_tools_yield
from . import bl_mcp_staged_tools_yield
from . import bl_mcp_staged_tools_interleave
from . import bl_mcp_staged_tools_interleave_part2
from . import bl_mcp_staged_tools_interleave_part3
from . import bl_mcp_staged_tools_interleave_part4
from . import bl_mcp_staged_tools_interleave_part5
from . import bl_mcp_staged_tools_yield_part3
from . import bl_mcp_staged_tools_yield_part2
from . import bl_staged_encode_same_bytes
from . import bl_staged_encode_yields
from . import bl_pc2_append_truncates
from . import bl_manifest_hashes_side_by_side
from . import bl_many_pinned_objects_work
from . import bl_many_caches_read_once
from . import bl_curve_playback_bulk
from . import bl_curve_cache_appends_read_new_frames
from . import bl_mcp_timer_follows_calls
from . import bl_mcp_burst_yields
from . import bl_fetch_gap_frames_unevaluated
from . import bl_fetch_all_stays_responsive
from . import bl_pin_hash_and_fetch_check_sliced
from . import bl_pin_hash_refresh_matches
from . import bl_fetch_all_output
from . import bl_api_force_field
from . import bl_api_stale_pin_proxy
from . import bl_solid_loose_edge_stitch
from . import bl_pin_track_lead_in_and_spin_axis
from . import bl_pin_resolution_refusals
from . import bl_pin_follow_surface
from . import bl_pin_follow_track_yields
from . import bl_pin_rename_keeps_capture
from . import bl_object_bake_and_mcp_reads
from . import bl_lost_server_is_asked_again
from . import bl_aborted_job_stays_aborted
from . import bl_abort_end_lowers_interrupt
from . import bl_stop_settled_by_its_report
from . import bl_fetch_and_run_requests_meet_queued_answers
from . import bl_errors_end_only_their_job
from . import bl_run_settled_at_once_keys_shape
from . import bl_undo_keeps_outside_records
from . import bl_jobs_stop_on_scene_switch
from . import bl_mesh_edits_wait_for_scene_jobs
from . import bl_mcp_mesh_edit_buttons_wait_for_jobs
from . import bl_mcp_pin_keyframe_waits_for_render
from . import bl_mcp_edits_under_pin_capture_and_render
from . import bl_mcp_populate_waits_for_jobs
from . import bl_render_step_failure_ends_render
from . import bl_dropdowns_keep_their_choice
from . import bl_lost_requests_are_reported
from . import bl_late_answers_are_dropped
from . import bl_reload_closes_the_connection
from . import bl_reload_failure_leaves_no_restart_record
from . import bl_console_reports_again_after_a_file_load
from . import bl_dead_transport_goes_offline
from . import bl_disk_read_lets_the_solver_replace
from . import bl_curve_playback_writes_nothing
from . import bl_curve_work_grows_with_points
from . import bl_server_reads_damaged_scene_info
from . import bl_timing_refusals
from . import bl_fallback_refusals
from . import bl_precond_multigrid
from . import bl_animation_and_units
from . import bl_merge_pair_no_stitch_rejection
from . import bl_merge_pairs_read_groups_once
from . import bl_post_snap_toggle
from . import bl_solid_solid_stitch
from . import bl_static_stitch
from . import bl_shell_static_stitch
from . import bl_static_snap_guard
from . import bl_static_soft_constraint
from . import bl_deformed_target_snap
from . import bl_snap_parented_move
from . import bl_transform_translation_roundtrip
from . import bl_velocity_keyframes

# world_scaling coordinate round-trip suite. The Rust solver scales all
# input geometry by state.world_scaling on ingest and divides per-frame
# output back by it, so authored-scale geometry / motion must survive the
# round-trip. Kinematic rigs diff against the scale-agnostic frontend
# reference; scale-invariance rigs run the same scene at two sizes and
# assert the 10x relationship; an encoder rig checks relative-vs-absolute
# gap scaling; a resume rig checks no double-scaling across a checkpoint.
from . import bl_world_scaling_move_by
from . import bl_world_scaling_move_by_shrink
from . import bl_world_scaling_spin
from . import bl_world_scaling_spin_absolute
from . import bl_world_scaling_scale_op
from . import bl_world_scaling_static_pin
from . import bl_world_scaling_shell_drape
from . import bl_world_scaling_velocity
from . import bl_world_scaling_velocity_schedule
from . import bl_world_scaling_solid_tet
from . import bl_world_scaling_rod
from . import bl_world_scaling_sand
from . import bl_world_scaling_multi_group
from . import bl_world_scaling_colliders
from . import bl_world_scaling_encoder_scales
from . import bl_contact_gap_per_object
from . import bl_world_scaling_resume
from . import bl_world_scaling_pdrd

from . import bl_pdrd_hinge
from . import bl_pdrd_surface_winding
from . import bl_contact_gap_unsolvable
from . import bl_build_refusal_survives_polls
from . import bl_refusals_name_objects
from . import bl_resolve_intersections
from . import bl_resolve_all_intersections
from . import bl_resolve_all_intersections_held
from . import bl_resolve_all_intersections_writes
from . import bl_resolve_all_intersections_interface
from . import bl_resolve_all_refuses_moved_held_shell
from . import bl_resolve_all_refuses_changed_lengths
from . import bl_untangle_progress_polled
from . import bl_resolve_intersections_threaded_chain
from . import bl_contact_gap_limit
from . import bl_lock_translation
from . import bl_lock_rotation
from . import bl_lock_rotation_solve
from . import bl_lock_rotation_prohibit
from . import bl_lock_translation_free
from . import bl_lock_translation_pinned
from . import bl_pdrd_anchor_release
from . import bl_pdrd_driven_translate
from . import bl_pdrd_driven_rotate_vertex
from . import bl_pdrd_panel_draws
from . import bl_bake_animation
from . import bl_bake_rod_bulk_keys
from . import bl_bake_rod_finalize
from . import bl_bake_rod_finalize_yields
from . import bl_bake_rod_keys_detached
from . import bl_removed_rows_keep_selection
from . import bl_export_cache
from . import bl_mcp_mesh_cleaning
from . import bl_mcp_roundtrip
from . import bl_mcp_deformation_and_bake
from . import bl_mcp_listener_and_paths_portable
from . import bl_mcp_listens_on_both_loopbacks
from . import bl_mcp_solve_outputs
from . import bl_mcp_solver_sized_values
from . import bl_mcp_job_refusal_reasons
from . import bl_mcp_poll_cause_order
from . import bl_mcp_empty_text_is_not_omitted
from . import bl_mcp_profile_entry_refusals
from . import bl_job_refusal_matrix
from . import bl_job_matrix_real_jobs
from . import bl_frame_range_past_timeline
from . import bl_mcp_real_solve_object_types
from . import bl_mcp_real_solve_runtime
from . import bl_mcp_status_of_an_unanswered_start
from . import bl_mcp_resume_drops_statistics
from . import bl_mcp_resume_waits_for_frames
from . import bl_mcp_staged_jobs_with_frames_queued
from . import bl_mcp_queued_frames_guards_undo_reload
from . import bl_mcp_selected_rows
from . import bl_mcp_capture_available_and_poll_reason
from . import bl_mcp_list_buttons_follow_the_panel
from . import bl_resolve_report_follows_undo
from . import bl_mcp_empty_setters_refuse
from . import bl_mcp_greyed_fields
from . import bl_mcp_object_settings
from . import bl_mcp_authoring_writes
from . import bl_mcp_authoring_guards
from . import bl_mcp_authoring_pairs
from . import bl_mcp_particle_cap
from . import bl_mcp_unbounded_sizes
from . import bl_mcp_paged_vertex_reads
from . import bl_mcp_migrate_undo
from . import bl_mcp_migrate_case_only
from . import bl_mcp_cache_folder_moves
from . import bl_mcp_capture_record_refusals
from . import bl_mcp_collision_windows
from . import bl_mcp_profile_file_kept
from . import bl_mcp_user_paths_refused_cleanly
from . import bl_panel_profile_refused_whole
from . import bl_profile_roundtrip_every_field
from . import bl_user_files_replaced_whole
from . import bl_mcp_pin_motion_kept
from . import bl_mcp_connect_and_paths
from . import bl_mcp_connection_refusals
from . import bl_mcp_unread_arguments
from . import bl_mcp_console_and_diagnostics
from . import bl_mcp_curve_authoring
from . import bl_mcp_dynamic_parameters
from . import bl_mcp_group_lifecycle
from . import bl_mcp_shared_group_cache
from . import bl_mcp_appended_duplicate_uuid
from . import bl_mcp_reads_survive_save_and_reload
from . import bl_mcp_reads_survive_save_and_reload_part3
from . import bl_mcp_reads_survive_save_and_reload_part2
from . import bl_mcp_pin_rename_move_failure
from . import bl_mcp_repair_refuses_malformed_pin
from . import bl_capture_refuses_unhidable_cache
from . import bl_tick_failures_are_reported
from . import bl_scan_cache_does_not_keep_deleted_objects
from . import bl_mcp_clear_solver_resets_pickers
from . import bl_mcp_undo_cache_files
from . import bl_mcp_pin_select_edit_session
from . import bl_pick_vertex_center_other_object
from . import bl_mcp_undo_pin_rename_chain
from . import bl_mcp_undo_restores_exactly
from . import bl_undo_hair_cache_files
from . import bl_mcp_scene_copy_groups
from . import bl_mcp_full_copy_no_update
from . import bl_uuid_original_keeps_its_uuid
from . import bl_duplicate_member_tint
from . import bl_add_selected_says_what_it_skips
from . import bl_removed_pins_are_named
from . import bl_mcp_recover_rebinds_cache
from . import bl_deleted_scene_frames
from . import bl_live_frame_failure_is_reported
from . import bl_mcp_shared_mesh_bake
from . import bl_mcp_captures_across_scenes
from . import bl_mcp_pin_rename_across_scenes
from . import bl_mcp_pin_hash_across_scenes
from . import bl_mcp_pin_hash_after_object_rename
from . import bl_mcp_hidden_fields
from . import bl_mcp_pose_writes_while_busy
from . import bl_mcp_invisible_colliders
from . import bl_mcp_merge_and_snap
from . import bl_mcp_merge_pair_missing
from . import bl_mcp_remove_selection_like_panel
from . import bl_mcp_replies_match_their_claims
from . import bl_mcp_window_and_pair_guards
from . import bl_mcp_float_decimals
from . import bl_mcp_paste_keeps_selected_rows
from . import bl_mcp_vertex_group_view_layer
from . import bl_mcp_presets_and_profiles
from . import bl_mcp_ordered_collections
from . import bl_mcp_geometry_repair
from . import bl_mcp_group_material_readback
from . import bl_mcp_edit_read_backs
from . import bl_mcp_pin_keyframes
from . import bl_mcp_pin_keys_refuse_linked_action
from . import bl_mcp_motion_keys_stay_per_owner
from . import bl_mcp_bake_abort_restores
from . import bl_mcp_bake_prepare_refusal
from . import bl_mcp_bake_undo
from . import bl_mcp_bake_curve_limits
from . import bl_mcp_bake_leaves_the_rest
from . import bl_mcp_recapture_stop_reports_kept
from . import bl_mcp_shared_action_slots
from . import bl_mcp_pin_keys_follow_vertex_order
from . import bl_mcp_pin_motion_and_selection
from . import bl_mcp_bend_reference
from . import bl_mcp_scan_reports_readback
from . import bl_mcp_rest_shape
from . import bl_mcp_modal_jobs
from . import bl_mcp_connection_surface
from . import bl_mcp_error_semantics
from . import bl_mcp_file_browser
from . import bl_mcp_legacy_era
from . import bl_mcp_material_maps
from . import bl_mcp_object_locks
from . import bl_mcp_zero_direction_pairs
from . import bl_nodes_action_menu
from . import bl_nodes_actions_after_render
from . import bl_nodes_actions_clear_fresh
from . import bl_nodes_actions_show_warnings
from . import bl_nodes_actions_command_exit
from . import bl_nodes_actions_new_scene
from . import bl_nodes_actions_start_frame
from . import bl_nodes_action_results
from . import bl_nodes_actions_guard
from . import bl_nodes_actions_solve
from . import bl_nodes_agent
from . import bl_nodes_apply_fields
from . import bl_nodes_coverage
from . import bl_nodes_dynamic_wind
from . import bl_nodes_hand_work
from . import bl_sand_faced_warning
from . import bl_wind_faceless_warning
from . import bl_inflate_sewn_normals
from . import bl_nodes_editor
from . import bl_nodes_examples
from . import bl_nodes_examples_part2
from . import bl_nodes_examples_part3
from . import bl_nodes_examples_part4
from . import bl_nodes_force
from . import bl_nodes_force_solve
from . import bl_nodes_from_scene
from . import bl_nodes_from_scene_keeps
from . import bl_nodes_from_scene_unheld
from . import bl_nodes_built_selection
from . import bl_nodes_connection_port
from . import bl_nodes_fluid_cells
from . import bl_nodes_hidden
from . import bl_nodes_i18n
from . import bl_nodes_scene_revert
from . import bl_nodes_workflow
from . import bl_nodes_graph_tools
from . import bl_nodes_mcp_edits
from . import bl_nodes_held_names
from . import bl_nodes_input_values
from . import bl_nodes_object_lists
from . import bl_nodes_names
from . import bl_nodes_maps
from . import bl_nodes_lookups
from . import bl_nodes_large_graph
from . import bl_nodes_tooltip_writes
from . import bl_nodes_pin_lookups
from . import bl_nodes_repeated_failure
from . import bl_nodes_sliced
from . import bl_nodes_pin_follow
from . import bl_nodes_pins
from . import bl_nodes_from_scene_status
from . import bl_nodes_material
from . import bl_nodes_material_reroute
from . import bl_nodes_muted_output
from . import bl_nodes_status_redraw
from . import bl_nodes_stitch_line_redraw
from . import bl_nodes_weight_map
from . import bl_nodes_tooltips
from . import bl_nodes_widgets
from . import bl_nodes_scene_layout
from . import bl_nodes_undo
from . import bl_nodes_scene_stale
from . import bl_nodes_refusals
from . import bl_nodes_round_trip
from . import bl_nodes_run_state
from . import bl_nodes_tailoring
from . import bl_nodes_tailor_edits
from . import bl_mcp_real_solve_bakes
from . import bl_mcp_real_solve_bakes_part3
from . import bl_mcp_real_solve_bakes_part2
from . import bl_mcp_real_solve_jobs
from . import bl_mcp_bake_across_first_save
from . import bl_shared_mesh_across_group_types
from . import bl_shared_mesh_own_shape
from . import bl_mcp_prompts
from . import bl_mcp_resources
from . import bl_mcp_scene_inspection
from . import bl_mcp_scene_parameters
from . import bl_mcp_seam_refusals
from . import bl_mcp_trim_refusals
from . import bl_mcp_pin_and_line_names
from . import bl_mcp_seam_edits
from . import bl_mcp_tailor_presses
from . import bl_mcp_refused_presses
from . import bl_mcp_statistics
from . import bl_mcp_bake_refuses_misfit_cache
from . import bl_mcp_bake_single_frame_pose
from . import bl_mcp_export_keeps_file
from . import bl_capture_refuses_disabled_object
from . import bl_mcp_streaming_tool_call
from . import bl_mcp_tool_schema_invariants
from . import bl_mcp_ui_element_status
from . import bl_mcp_vertex_groups
from . import bl_mcp_transport_conformance
from . import bl_mcp_meta_shape
from . import bl_mcp_property_coverage
from . import bl_addon_reload_handoff
from . import bl_ftetwild_overrides
from . import bl_project_rename_resync
from . import bl_violation_overlay_classification
from . import bl_intersection_allowances
from . import bl_intersection_allowance_objects
from . import bl_intersection_allowance_objects_run
from . import bl_intersection_allowance_panel_draws
from . import bl_intersection_allowance_matrix_shell_held
from . import bl_intersection_allowance_matrix_shell_held_part7
from . import bl_intersection_allowance_matrix_shell_held_part6
from . import bl_intersection_allowance_matrix_shell_held_part5
from . import bl_intersection_allowance_matrix_shell_held_part4
from . import bl_intersection_allowance_matrix_shell_held_part3
from . import bl_intersection_allowance_matrix_shell_held_part2
from . import bl_intersection_allowance_matrix_solid_held
from . import bl_intersection_allowance_matrix_solid_held_part7
from . import bl_intersection_allowance_matrix_solid_held_part6
from . import bl_intersection_allowance_matrix_solid_held_part5
from . import bl_intersection_allowance_matrix_solid_held_part4
from . import bl_intersection_allowance_matrix_solid_held_part3
from . import bl_intersection_allowance_matrix_solid_held_part2
from . import bl_intersection_allowance_matrix_static_rest
from . import bl_intersection_allowance_matrix_static_rest_part6
from . import bl_intersection_allowance_matrix_static_rest_part5
from . import bl_intersection_allowance_matrix_static_rest_part4
from . import bl_intersection_allowance_matrix_static_rest_part3
from . import bl_intersection_allowance_matrix_static_rest_part2
from . import bl_intersection_allowance_matrix_static_anim
from . import bl_intersection_allowance_matrix_static_anim_part6
from . import bl_intersection_allowance_matrix_static_anim_part5
from . import bl_intersection_allowance_matrix_static_anim_part4
from . import bl_intersection_allowance_matrix_static_anim_part3
from . import bl_intersection_allowance_matrix_static_anim_part2
from . import bl_intersection_allowance_matrix_same_group
from . import bl_intersection_allowance_matrix_same_group_part4
from . import bl_intersection_allowance_matrix_same_group_part3
from . import bl_intersection_allowance_matrix_same_group_part2
from . import bl_intersection_allowance_matrix_self
from . import bl_intersection_allowance_matrix_self_part3
from . import bl_intersection_allowance_matrix_self_part2
from . import bl_self_intersection_build_reject
from . import bl_solid_zero_volume_reject
from . import bl_solid_fix_weight_threshold
from . import bl_tetgen_solid_build
from . import bl_real_solid_smoke
from . import bl_ssh_remote_solve
from . import bl_ssh_remote_solid
from . import bl_real_shell_drape
from . import bl_real_frame_start_drape
from . import bl_solid_overlap_pin_last_wins
from . import bl_solid_spin_flip_per_pin
from . import bl_pin_reorder_and_gating

# Copy/paste roundtrip coverage. Material Params and Pin Operations
# expose COPYDOWN / PASTEDOWN buttons backed by a WindowManager-scoped
# clipboard; the cross-type scenario verifies that the paste filter
# only forwards model-applicable scalars.
from . import bl_copy_paste_material_params
from . import bl_copy_paste_pin_ops
from . import bl_copy_paste_cross_type_material
from . import bl_material_keyframe_animates
from . import bl_material_lock_guards
from . import bl_material_map_animates
from . import bl_material_map_every_key
from . import bl_material_map_refusals
from . import bl_material_map_panel_draws
from . import bl_material_map_sample_ops
from . import bl_solid_spatial_material_map
from . import bl_spatial_material_map
from . import bl_material_preset_apply

# Operator-poll regression: the Transfer button must be disabled in the
# same event-loop tick as Run.execute. A poll that consults only the
# protocol version and the cached server response leaves it clickable
# for that tick, because the cached response still reads READY.
from . import bl_transfer_disabled_during_run
from . import bl_transfer_skip_delete_when_no_data

# UX progress bars: live solver progress during simulation, and the
# fetch-animation download/apply progress sequence.
from . import bl_progress_simulating
from . import bl_progress_fetching

# Realtime Statistics: the live ``summary`` dict the addon panel
# renders inside the "Realtime Statistics" box during a sim.
from . import bl_realtime_stats_shown

# Abort resolution: a pending abort keeps polling until the solver is
# confirmed terminal, so "Aborting..." never sticks (com.busy() clears).
from . import bl_abort_resolves

# Clear-Local-Animation enable signal: stateless, fast object-modifier scan
# (scene_has_solver_cache) that reflects cache presence on every redraw.
from . import bl_clear_anim_poll
from . import bl_rod_loose_vertices
from . import bl_rod_edge_mesh_visible
from . import bl_repair_dialog_nothing_listed
from . import bl_clear_keeps_mesh_animation
from . import bl_orphan_curve_playback
from . import bl_deform_clear_spares_other_sessions

# Every MCP message shape, validated on the host against its revision's schema.
from . import bl_mcp_schema_conformance
# Every operator and Python API function of the add-on has an MCP route, and
# the routes added for the panel functions that had none round-trip.
from . import bl_mcp_operator_coverage
from . import bl_mcp_panel_actions
from . import bl_mcp_connected_actions
from . import bl_mcp_runtime_offline
from . import bl_mcp_runtime_connected
from . import bl_mcp_connection_outcome
from . import bl_mcp_notebook_follows_server
from . import bl_mcp_fetch_across_events
from . import bl_mcp_fetch_across_server_events
from . import bl_mcp_button_parity
from . import bl_mcp_run_control
from . import bl_mcp_resolve_report_readback
from . import bl_mcp_server_killed_mid_job
from . import bl_mcp_request_not_taken_up
from . import bl_mcp_jobs_and_installs
from . import bl_install_reads_child_output
from . import bl_mcp_runtime_actions
from . import bl_mcp_shell_and_connection_info


REGISTRY = {
    # Server-only protocol checks. These don't require a build, so
    # they don't need real addon-encoded data.pickle and run against
    # the real frontend without issue.
    "server_smoke": server_smoke,
    "upload_id_changes": upload_id_changes,

    # Every Lock Translation / Lock Rotation mode at its two gates: the bytes
    # that reach the session directory, and the projector that reads them. The
    # The `bl_lock_*` scenarios cover the addon encoder and the same physics
    # driven through Blender; neither of these needs it.
    "rig_lock_axes": rig_lock_axes,
    "rig_force_field_sources": rig_force_field_sources,
    "rig_force_field_spatial": rig_force_field_spatial,
    "rig_force_field_script": rig_force_field_script,
    "rig_frame_step": rig_frame_step,
    "rig_force_field_targets": rig_force_field_targets,
    "rig_force_field_noise": rig_force_field_noise,
    "rig_force_field_fluid": rig_force_field_fluid,
    "rig_force_field_fluid_shortfall": rig_force_field_fluid_shortfall,
    "rig_force_field_laws": rig_force_field_laws,
    "bl_crease_recovery": bl_crease_recovery,
    "bl_debug_server_timeout_runs_nothing": bl_debug_server_timeout_runs_nothing,
    "bl_force_field_blender_parity": bl_force_field_blender_parity,
    "bl_force_field_encode": bl_force_field_encode,
    "bl_force_field_fluid_encode": bl_force_field_fluid_encode,
    "bl_force_field_fluid_parity": bl_force_field_fluid_parity,
    "bl_force_field_fluid_scaling": bl_force_field_fluid_scaling,
    "bl_force_field_fluid_solve": bl_force_field_fluid_solve,
    "bl_force_field_fluid_transfer_size": bl_force_field_fluid_transfer_size,
    "bl_force_field_fluid_volume_solve": bl_force_field_fluid_volume_solve,
    "bl_force_field_solve": bl_force_field_solve,
    "bl_force_field_objects_only": bl_force_field_objects_only,
    "bl_force_field_check": bl_force_field_check,
    "bl_force_field_panel": bl_force_field_panel,
    "bl_fluid_nozzle": bl_fluid_nozzle,
    "bl_nodes_nozzle": bl_nodes_nozzle,
    "bl_nodes_nozzle_wiring": bl_nodes_nozzle_wiring,
    "bl_nodes_new_tools": bl_nodes_new_tools,
    "bl_fluid_sim_panel": bl_fluid_sim_panel,
    "bl_fluid_sim_solve": bl_fluid_sim_solve,
    "rig_fluid_sim": rig_fluid_sim,
    "bl_force_field_visualize": bl_force_field_visualize,
    "bl_force_field_visualize_draws": bl_force_field_visualize_draws,
    "bl_fluid_bake_retry": bl_fluid_bake_retry,
    "bl_force_field_targets": bl_force_field_targets,
    "bl_mcp_fetch_refuses_linked_object_action": bl_mcp_fetch_refuses_linked_object_action,
    "bl_mcp_fluid_air_guards": bl_mcp_fluid_air_guards,
    "bl_mcp_nozzle": bl_mcp_nozzle,
    "bl_mcp_force_field": bl_mcp_force_field,
    "bl_mcp_pin_unfollowable_name": bl_mcp_pin_unfollowable_name,
    "bl_mcp_hold_vertex_range": bl_mcp_hold_vertex_range,
    "rig_lock_axes_projector": rig_lock_axes_projector,

    # The issue-#138 intersection allowances, at their gates: the solver's
    # live scan, the scene-build check, whether an allowance stays inside the
    # pairs that asked for it, and that an allowed pair gets no contact at
    # all. None needs Blender.
    "rig_intersection_allowances": rig_intersection_allowances,
    "rig_intersection_allowance_isolation": rig_intersection_allowance_isolation,
    "rig_intersection_allowance_contact": rig_intersection_allowance_contact,
    "rig_intersection_allowance_contact_pins_groups":
        rig_intersection_allowance_contact_pins_groups,
    "rig_intersection_allowance_contact_drape":
        rig_intersection_allowance_contact_drape,
    "rig_existing_intersection_build": rig_existing_intersection_build,
    "rig_existing_intersection_run": rig_existing_intersection_run,
    "bl_existing_intersection": bl_existing_intersection,
    "bl_start_pose_agrees": bl_start_pose_agrees,
    "bl_start_check_follow_up_work": bl_start_check_follow_up_work,
    "bl_check_start_pose_slides_yields": bl_check_start_pose_slides_yields,
    "bl_check_start_pose_yields": bl_check_start_pose_yields,
    "bl_pin_follow_encode_yields": bl_pin_follow_encode_yields,
    "bl_start_pose_rigid": bl_start_pose_rigid,
    "bl_start_pose_rod": bl_start_pose_rod,
    "bl_start_pose_solid": bl_start_pose_solid,
    "bl_capture_ends_in_steps": bl_capture_ends_in_steps,
    "bl_capture_walks_yield": bl_capture_walks_yield,
    "bl_capture_reads_each_frame_once": bl_capture_reads_each_frame_once,
    "bl_capture_without_wait_in_background": bl_capture_without_wait_in_background,
    "bl_existing_intersection_draws": bl_existing_intersection_draws,
    "rig_rest_proximity": rig_rest_proximity,
    "bl_allow_rest_proximity": bl_allow_rest_proximity,
    "bl_mcp_key_removal_refuses_linked_action": bl_mcp_key_removal_refuses_linked_action,
    "bl_mcp_operator_reports": bl_mcp_operator_reports,
    "bl_pdrd_restitution": bl_pdrd_restitution,
    "bl_pdrd_restitution_energy": bl_pdrd_restitution_energy,
    "bl_shrink_keyframes": bl_shrink_keyframes,
    "bl_shrink_keyframe_refusals": bl_shrink_keyframe_refusals,
    "bl_protocol_handshake": bl_protocol_handshake,
    "bl_servers_answer_outside_calls": bl_servers_answer_outside_calls,
    "bl_probe_sampler_phase_change": bl_probe_sampler_phase_change,
    "rig_friction_record_overflow": rig_friction_record_overflow,
    "rig_restitution_rebound": rig_restitution_rebound,
    "bl_large_scene_reads": bl_large_scene_reads,
    "bl_local_servers_start": bl_local_servers_start,

    # The solver's build-time rest-shape gate: a near-collinear shell face is
    # finite and invertible, so only its conditioning gives it away (issue
    # #144). `bl_degenerate_tessellation_rejection` covers the addon-side gate
    # that refuses the same geometry a step earlier; both grant the same set.
    "bl_server_stop_is_real": bl_server_stop_is_real,
    "bl_server_ping_keeps_it_up": bl_server_ping_keeps_it_up,
    "rig_server_idle_stop": rig_server_idle_stop,
    # Force Terminate Process: ends the local server from the refused, disconnected
    # state, which is the one state Stop Server cannot reach.
    "bl_force_terminate_port": bl_force_terminate_port,
    "rig_collider_coincident_pair": rig_collider_coincident_pair,
    # A cloth dropped astride the FREE EDGE of a static collision mesh hangs on
    # it. Only the dynamic edge against collider edge pass can see that rim, and
    # the edges it has to act on carry no mass of their own.
    "rig_collider_free_edge": rig_collider_free_edge,
    # A rod pinned at every vertex is a SOLVED obstacle (the collision mesh
    # holds triangles only): a rod, a Cosserat rod, a shell and a solid dropped
    # onto one come to rest on it.
    "rig_pinned_rod_obstacle": rig_pinned_rod_obstacle,
    # SAND grains dropped onto the interior of a dynamic rod segment rest on
    # it. Only the point-edge line-search sweep can bound that pair: the grain
    # owns no edge and the rod edge has no face (issue #154).
    "rig_rod_fixed_clamp": rig_rod_fixed_clamp,
    "rig_ease_rest_shape": rig_ease_rest_shape,
    "rig_fold_lines": rig_fold_lines,
    "rig_rest_angle_map": rig_rest_angle_map,
    "rig_air_drag": rig_air_drag,
    "rig_bend_friction": rig_bend_friction,
    "rig_compat_frontend": rig_compat_frontend,
    "rig_fold_curvature": rig_fold_curvature,
    "rig_weld_corner": rig_weld_corner,
    "rig_fold_restart": rig_fold_restart,
    "rig_preset_fold_radius": rig_preset_fold_radius,
    "rig_rigid_trim_stitch": rig_rigid_trim_stitch,
    "rig_stiff_solid_stop": rig_stiff_solid_stop,
    "rig_woven_shell": rig_woven_shell,
    "rig_stitch_lines": rig_stitch_lines,
    "rig_seam_rest_angle": rig_seam_rest_angle,
    "rig_stitch_rest_length": rig_stitch_rest_length,
    "rig_bend_creep_at_rest": rig_bend_creep_at_rest,
    "rig_bend_recovery": rig_bend_recovery,
    "rig_repeatable_run": rig_repeatable_run,
    "rig_spatial_map_schedule": rig_spatial_map_schedule,
    "rig_cosserat": rig_cosserat,
    # Auto-save writes checkpoints at its cadence, pruned to keep-states, and
    # a resume from one STARTS and reproduces the uninterrupted run, for a
    # friction cloth, a Cosserat rod, a plastic shell and a sliding solid.
    "rig_frames_between_steps": rig_frames_between_steps,
    "rig_opening_folds": rig_opening_folds,
    "rig_stitch_closing": rig_stitch_closing,
    "rig_limiting_pair": rig_limiting_pair,
    "rig_stitch_join": rig_stitch_join,
    "rig_weld_on_patterns": rig_weld_on_patterns,
    "rig_autosave_resume": rig_autosave_resume,
    "rig_sand_rod_point_edge": rig_sand_rod_point_edge,
    # The same contract for the collider vertex against dynamic face pass: a
    # rigid body dropped onto the APEX of a collision mesh rests on it, and a
    # rigid body FACE is the kind that carries no mass of its own.
    "rig_collider_vertex_rigid_body": rig_collider_vertex_rigid_body,
    "rig_degenerate_rest_shape": rig_degenerate_rest_shape,
    "bl_encode_walks_timeline_once": bl_encode_walks_timeline_once,
    "bl_capture_digest_encode_yields": bl_capture_digest_encode_yields,
    "bl_encode_checks_yield": bl_encode_checks_yield,
    "bl_material_map_encode_yields": bl_material_map_encode_yields,
    "bl_pin_curve_points_read_once": bl_pin_curve_points_read_once,
    "bl_fetch_asks_for_frames_once": bl_fetch_asks_for_frames_once,
    "bl_fetch_frame_discovery": bl_fetch_frame_discovery,
    "bl_fetch_needs_a_target": bl_fetch_needs_a_target,
    "bl_new_file_shows_no_old_run": bl_new_file_shows_no_old_run,
    "bl_fetch_refuses_a_copys_upload": bl_fetch_refuses_a_copys_upload,
    "bl_offline_unfetched_frames_warn": bl_offline_unfetched_frames_warn,
    "bl_status_notes_wrap": bl_status_notes_wrap,
    "rig_degenerate_tet_rest_shape": rig_degenerate_tet_rest_shape,
    "rig_coincident_contact_pair": rig_coincident_contact_pair,
    "rig_tetgen_volume_cap": rig_tetgen_volume_cap,

    # A disconnect landing mid-operation is a transport failure, never an
    # AttributeError: disconnect runs on the main thread and the worker does
    # not serialize against it.
    "rig_backend_cleared_midflight": rig_backend_cleared_midflight,

    # A failed DEVICE check reaches the host on this machine's build, which
    # only firing one can settle: a healthy run never touches the channel.
    "rig_device_diagnostic_channel": rig_device_diagnostic_channel,

    # How the rig LAUNCHES Blender (window size, PPF_BLENDER_WINDOW
    # parsing, display probing). Server-only so it does not need the
    # Blender it configures.
    "rig_launch_config": rig_launch_config,

    # How the rig DECODES the logs it collects. Every one of them comes
    # from another process and is UTF-8; reading them under the host's
    # locale killed a whole Windows shard on one byte of a tqdm bar. The
    # check runs in a child under the C locale so it fails on a POSIX rig
    # too, where `open()` defaults to UTF-8 and would agree by accident.
    "rig_log_decoding": rig_log_decoding,

    # The identity the runner's cached session artifacts carry, driven
    # through the real fetch entry points against a fake backend. Needs
    # neither Blender nor a solver, so it runs wherever the rig does.
    "rig_solver_log_format": rig_solver_log_format,
    "rig_session_artifact_identity": rig_session_artifact_identity,
    "rig_slender_pierce": rig_slender_pierce,

    # The remote kill ends the server on the port it was given and no
    # other, checked against stand-in processes. Needs neither Blender nor
    # a solver; the POSIX half is skipped on Windows, where there is no
    # /bin/sh to build a stand-in from.
    "rig_remote_kill_port_scope": rig_remote_kill_port_scope,

    # Blender-driven scenarios. These produce real ``data.pickle`` via
    # the addon's encoder, exercising the full pipeline:
    # addon -> upload -> frontend.populate -> frontend.make ->
    # solver binary -> vert_*.bin -> fetch.
    "bl_connect_linux_native": bl_connect_linux_native,
    "bl_connect_win_native": bl_connect_win_native,
    "bl_connection_path_validation": bl_connection_path_validation,
    # A solver path holding a space or a shell metacharacter connects, and a
    # solve whose session sits under such a folder runs.
    "bl_special_character_paths": bl_special_character_paths,
    # The commands sent to a remote solver host carry such a path intact.
    "bl_remote_paths_quoted": bl_remote_paths_quoted,
    # Take Gravity from Scene uses Blender's Scene > Gravity, and none while its
    # checkbox is off.
    "bl_scene_gravity_checkbox": bl_scene_gravity_checkbox,
    # Take Unit Scale from Scene uses the scene's Unit Scale as World Scaling.
    "bl_scene_unit_scale": bl_scene_unit_scale,
    "bl_mirrored_shell_outward": bl_mirrored_shell_outward,
    "bl_hidden_collider_moves": bl_hidden_collider_moves,
    "bl_collider_carried_motion": bl_collider_carried_motion,
    "bl_connection_path_relative": bl_connection_path_relative,
    "bl_remote_device_select": bl_remote_device_select,
    "bl_connection_failure_reporting": bl_connection_failure_reporting,
    # Cancel frees the add-on, and an attempt the user walked away from
    # closes itself instead of landing.
    "bl_connect_cancel_releases": bl_connect_cancel_releases,
    "bl_ssh_stalled_handshake_named": bl_ssh_stalled_handshake_named,
    "bl_mcp_server_actions_vs_buttons": bl_mcp_server_actions_vs_buttons,
    "bl_mcp_server_actions_vs_buttons_part3": bl_mcp_server_actions_vs_buttons_part3,
    "bl_mcp_server_actions_vs_buttons_part2": bl_mcp_server_actions_vs_buttons_part2,
    "bl_mcp_capture_refusal_names_job": bl_mcp_capture_refusal_names_job,
    "bl_mcp_capture_refuses_before_sampling": bl_mcp_capture_refuses_before_sampling,
    "bl_mcp_resume_names_ready_status": bl_mcp_resume_names_ready_status,
    "bl_mcp_job_refusals_name_no_api": bl_mcp_job_refusals_name_no_api,
    "bl_cbor2_missing_reported": bl_cbor2_missing_reported,
    "bl_docker_connect_gate": bl_docker_connect_gate,
    # A new scene's connection Type is this platform's native type; CI runs
    # it on Windows, macOS and Linux, where the answer differs.
    "bl_connection_default_native": bl_connection_default_native,
    "bl_ssh_proxy_jump": bl_ssh_proxy_jump,
    "bl_win_native_root_resolve": bl_win_native_root_resolve,
    "bl_win_native_bundle_layout": bl_win_native_bundle_layout,
    "bl_mac_native_root_resolve": bl_mac_native_root_resolve,
    "bl_mac_native_real_solve": bl_mac_native_real_solve,
    "bl_mac_native_probe_not_counted": bl_mac_native_probe_not_counted,
    "bl_native_attach_build_check": bl_native_attach_build_check,
    "bl_native_foreign_server_refused": bl_native_foreign_server_refused,
    "bl_mcp_override_mesh_refused": bl_mcp_override_mesh_refused,
    "bl_retired_connection_migration": bl_retired_connection_migration,
    "bl_native_device_real_solve": bl_native_device_real_solve,
    "bl_solver_gpu_select": bl_solver_gpu_select,
    "bl_direct_disk_transfer": bl_direct_disk_transfer,
    "bl_rust_binary_protocol": bl_rust_binary_protocol,

    # Pin-op fidelity matrix. Each scenario cross-checks the Rust
    # solver's per-frame pin trajectory against frontend.FixedScene
    # .time(t) -- the same source of truth that frontend.preview()
    # uses in a Jupyter notebook.
    "bl_pin_animation_fidelity": bl_pin_animation_fidelity,  # MOVE_BY
    # Frame-writer exact-pose gate: output frames fall between substeps and a
    # driven fix pin must still land dead on its prescribed path (the
    # driven-collider jitter regression).
    "bl_driven_pin_frame_exact": bl_driven_pin_frame_exact,
    "bl_pin_spin_centroid": bl_pin_spin_centroid,
    "bl_pin_spin_fixed": bl_pin_spin_fixed,
    "bl_pin_spin_max_towards": bl_pin_spin_max_towards,
    "bl_pin_spin_vertex": bl_pin_spin_vertex,
    "bl_pin_scale_centroid": bl_pin_scale_centroid,
    "bl_pin_scale_fixed": bl_pin_scale_fixed,
    "bl_pin_scale_max_towards": bl_pin_scale_max_towards,
    "bl_pin_torque": bl_pin_torque,
    "bl_pin_torque_curve_hint": bl_pin_torque_curve_hint,
    "bl_pin_compose_move_spin": bl_pin_compose_move_spin,
    "bl_pin_compose_spin_move": bl_pin_compose_spin_move,
    "bl_pin_compose_full": bl_pin_compose_full,
    "bl_pin_op_type_enum_stable": bl_pin_op_type_enum_stable,
    "bl_pin_vgroup_enum_ref": bl_pin_vgroup_enum_ref,
    "bl_enum_items_survive_getter": bl_enum_items_survive_getter,
    "bl_snap_items_cached": bl_snap_items_cached,
    "bl_object_index_block_memo": bl_object_index_block_memo,
    "bl_snap_coincident_message": bl_snap_coincident_message,
    "bl_feature_markers_live": bl_feature_markers_live,
    "bl_list_buttons_follow_poll": bl_list_buttons_follow_poll,
    "bl_transfer_missing_uuid": bl_transfer_missing_uuid,
    "bl_transfer_without_build_yields": bl_transfer_without_build_yields,
    "bl_server_type_drops_stale_error": bl_server_type_drops_stale_error,
    "bl_operation_error_survives_polls": bl_operation_error_survives_polls,
    "bl_ui_texts_and_order": bl_ui_texts_and_order,
    "bl_panel_run_readouts": bl_panel_run_readouts,
    "bl_allowance_note_cases": bl_allowance_note_cases,
    "bl_enum_props_guard": bl_enum_props_guard,
    "bl_i18n_no_leaks": bl_i18n_no_leaks,
    "bl_cbor_twin_agrees": bl_cbor_twin_agrees,
    "bl_solver_crash_kind_localized": bl_solver_crash_kind_localized,
    "bl_solver_crash_open_session_folder": bl_solver_crash_open_session_folder,
    "bl_pin_capture_deformation": bl_pin_capture_deformation,
    "bl_pin_capture_deformation_persistence": bl_pin_capture_deformation_persistence,
    "bl_pinned_anim_transform_display": bl_pinned_anim_transform_display,
    "bl_recapture_all_deformations": bl_recapture_all_deformations,
    "bl_capture_wait_then_transfer": bl_capture_wait_then_transfer,
    "bl_geonode_deform_input": bl_geonode_deform_input,
    "bl_geonode_capture_range_frame_count": bl_geonode_capture_range_frame_count,
    "bl_static_smooth_by_angle_no_capture": bl_static_smooth_by_angle_no_capture,
    "bl_autosave_modal_residency": bl_autosave_modal_residency,
    "bl_cache_placement_heal": bl_cache_placement_heal,
    "bl_static_keyframe_capture_hint": bl_static_keyframe_capture_hint,
    "bl_bake_aborts_unfetched": bl_bake_aborts_unfetched,
    "bl_pin_make_keyframe_writes_fcurves": bl_pin_make_keyframe_writes_fcurves,
    "bl_pin_overlay_follows_edit_mode": bl_pin_overlay_follows_edit_mode,
    "bl_pin_overlay_follows_object_move": bl_pin_overlay_follows_object_move,
    "bl_overlay_follows_scene_switch": bl_overlay_follows_scene_switch,
    "bl_checkpoint_frames_are_blender_frames": bl_checkpoint_frames_are_blender_frames,
    "bl_jobs_outlive_a_lost_server": bl_jobs_outlive_a_lost_server,
    "bl_upload_record_and_command_reports": bl_upload_record_and_command_reports,
    "bl_mcp_integer_arguments_exact": bl_mcp_integer_arguments_exact,
    "bl_mcp_center_vertex_range": bl_mcp_center_vertex_range,
    "bl_mcp_optional_and_float_arguments": bl_mcp_optional_and_float_arguments,
    "bl_mcp_readback_roundtrip": bl_mcp_readback_roundtrip,
    "bl_mcp_contract_audit": bl_mcp_contract_audit,
    "bl_violation_overlay_rebuilds_on_change": bl_violation_overlay_rebuilds_on_change,
    "bl_command_reports_carry_their_id": bl_command_reports_carry_their_id,
    "bl_crash_update_params_resume": bl_crash_update_params_resume,
    "bl_resume_takes_material_edit": bl_resume_takes_material_edit,
    "bl_resume_inside_a_step": bl_resume_inside_a_step,
    "bl_resume_refuses_added_lock": bl_resume_refuses_added_lock,
    "bl_exiting_solver_terminate_offered": bl_exiting_solver_terminate_offered,
    "bl_exemption_overlay_follows_records": bl_exemption_overlay_follows_records,
    "bl_outside_run_refetches_frames": bl_outside_run_refetches_frames,
    "bl_outside_resume_after_crash": bl_outside_resume_after_crash,
    "bl_run_ended_between_ticks_told": bl_run_ended_between_ticks_told,
    "bl_mcp_resume_refuses_drift": bl_mcp_resume_refuses_drift,
    "bl_resume_and_foreign_run_frames": bl_resume_and_foreign_run_frames,
    "bl_run_identity_refetches": bl_run_identity_refetches,
    "bl_mcp_route_honours_refusals": bl_mcp_route_honours_refusals,
    "bl_resume_of_known_run_keeps_frames": bl_resume_of_known_run_keeps_frames,
    "bl_statistics_csv_unoffered_channel": bl_statistics_csv_unoffered_channel,
    "bl_mcp_statistics_unreadable": bl_mcp_statistics_unreadable,
    "bl_flow_view": bl_flow_view,
    "bl_flow_view_fetch": bl_flow_view_fetch,
    "bl_connection_settings_lock_while_connecting": bl_connection_settings_lock_while_connecting,
    "bl_mcp_panel_warnings_readable": bl_mcp_panel_warnings_readable,
    "bl_mcp_shell_only_notes": bl_mcp_shell_only_notes,
    "bl_mcp_triangle_counts": bl_mcp_triangle_counts,
    "bl_mcp_refused_under_button_run": bl_mcp_refused_under_button_run,
    "bl_mcp_export_reports_hidden": bl_mcp_export_reports_hidden,
    "bl_mcp_export_reports_cacheless": bl_mcp_export_reports_cacheless,
    "bl_refused_start_claims_no_run": bl_refused_start_claims_no_run,
    "bl_mcp_capture_bake_honour_refusals": bl_mcp_capture_bake_honour_refusals,
    "bl_resolve_report_cleared_on_open": bl_resolve_report_cleared_on_open,
    "bl_start_refusal_shown": bl_start_refusal_shown,
    "bl_mcp_set_current_frame": bl_mcp_set_current_frame,
    "bl_mcp_resolve_outcomes": bl_mcp_resolve_outcomes,
    "bl_mcp_dyn_schedule_on_timeline": bl_mcp_dyn_schedule_on_timeline,
    "bl_refused_start_reason_kept": bl_refused_start_reason_kept,
    "bl_resolve_report_routes_agree": bl_resolve_report_routes_agree,
    "bl_bake_single_frame_refuses_hair_only": bl_bake_single_frame_refuses_hair_only,
    "bl_i18n_enum_items_in_catalog": bl_i18n_enum_items_in_catalog,
    "bl_open_profile_rechecks_lock": bl_open_profile_rechecks_lock,
    "bl_mcp_stop_tools_refuse_offline": bl_mcp_stop_tools_refuse_offline,
    "bl_refused_transfer_records_nothing": bl_refused_transfer_records_nothing,
    "bl_refused_upload_records_nothing": bl_refused_upload_records_nothing,
    "bl_refused_start_keeps_buffer": bl_refused_start_keeps_buffer,
    "bl_abandoned_upload_records_landing": bl_abandoned_upload_records_landing,
    "bl_refused_resume_keeps_fetched_record": bl_refused_resume_keeps_fetched_record,
    "bl_build_pipeline_reports_acceptance": bl_build_pipeline_reports_acceptance,
    "bl_recycled_group_slot_starts_fresh": bl_recycled_group_slot_starts_fresh,
    "bl_resume_dialog_rechecks_drift": bl_resume_dialog_rechecks_drift,
    "bl_execute_rechecks_poll": bl_execute_rechecks_poll,
    "bl_unreadable_files_refuse": bl_unreadable_files_refuse,
    "bl_mcp_update_status_needs_server": bl_mcp_update_status_needs_server,
    "bl_refused_run_keeps_fetched_record": bl_refused_run_keeps_fetched_record,
    "bl_resume_reads_queued_answers": bl_resume_reads_queued_answers,
    "bl_refused_run_operator_keeps_scene": bl_refused_run_operator_keeps_scene,
    "bl_curve_playback_after_open": bl_curve_playback_after_open,
    "bl_capture_cache_after_open": bl_capture_cache_after_open,
    "bl_captures_follow_save_as": bl_captures_follow_save_as,
    "bl_mcp_linked_data_writes": bl_mcp_linked_data_writes,
    "bl_mcp_linked_objects": bl_mcp_linked_objects,
    "bl_mcp_linked_scene_refused": bl_mcp_linked_scene_refused,
    "bl_modal_failures_end_their_job": bl_modal_failures_end_their_job,
    "bl_mcp_curve_cache_rename": bl_mcp_curve_cache_rename,
    "bl_mcp_unevaluated_objects": bl_mcp_unevaluated_objects,
    "bl_mcp_object_reach_refusals": bl_mcp_object_reach_refusals,
    "bl_frame_pump_unregister_timer": bl_frame_pump_unregister_timer,
    "bl_unregister_cancels_deferred_timers": bl_unregister_cancels_deferred_timers,
    "bl_unregister_closes_suspended_apply": bl_unregister_closes_suspended_apply,
    "bl_mcp_abort_cancels_scene_encode": bl_mcp_abort_cancels_scene_encode,
    "bl_mcp_refusal_writes_nothing": bl_mcp_refusal_writes_nothing,
    "bl_mcp_show_console_headless": bl_mcp_show_console_headless,
    "bl_mcp_refusal_snapshot": bl_mcp_refusal_snapshot,
    "bl_mcp_refusal_snapshot_part6": bl_mcp_refusal_snapshot_part6,
    "bl_mcp_refusal_snapshot_part5": bl_mcp_refusal_snapshot_part5,
    "bl_mcp_refusal_snapshot_part4": bl_mcp_refusal_snapshot_part4,
    "bl_mcp_refusal_snapshot_part3": bl_mcp_refusal_snapshot_part3,
    "bl_mcp_refusal_snapshot_part2": bl_mcp_refusal_snapshot_part2,
    "bl_mcp_sequence_fuzz": bl_mcp_sequence_fuzz,
    "bl_mcp_sequence_fuzz_part4": bl_mcp_sequence_fuzz_part4,
    "bl_mcp_sequence_fuzz_part3": bl_mcp_sequence_fuzz_part3,
    "bl_mcp_sequence_fuzz_part2": bl_mcp_sequence_fuzz_part2,
    "bl_mcp_unregistered_modal_operator": bl_mcp_unregistered_modal_operator,
    "bl_encoder_unresolved_assigned_object": bl_encoder_unresolved_assigned_object,
    "bl_legacy_dyn_params_settle_values": bl_legacy_dyn_params_settle_values,
    "bl_mcp_accepted_effects": bl_mcp_accepted_effects,
    "bl_mcp_accepted_effects_part2": bl_mcp_accepted_effects_part2,
    "bl_mcp_accepted_without_a_window": bl_mcp_accepted_without_a_window,
    "bl_mcp_accepted_without_a_window_part2": bl_mcp_accepted_without_a_window_part2,
    "bl_mcp_accepted_without_a_window_part3": bl_mcp_accepted_without_a_window_part3,
    "bl_mcp_accepted_without_a_window_part4": bl_mcp_accepted_without_a_window_part4,
    "bl_mcp_reads_without_a_window": bl_mcp_reads_without_a_window,
    "bl_mcp_reads_without_a_window_part2": bl_mcp_reads_without_a_window_part2,
    "bl_mcp_reads_without_a_window_part3": bl_mcp_reads_without_a_window_part3,
    "bl_mcp_reads_without_a_window_part4": bl_mcp_reads_without_a_window_part4,
    "bl_mcp_reads_without_a_window_part5": bl_mcp_reads_without_a_window_part5,
    "bl_ambient_state_restored": bl_ambient_state_restored,
    "bl_group_removal_scales": bl_group_removal_scales,
    "bl_pin_create_poll_counts_selection": bl_pin_create_poll_counts_selection,
    "bl_snap_dropdown_items_scale": bl_snap_dropdown_items_scale,
    "bl_pin_keyframe_encode_scales": bl_pin_keyframe_encode_scales,
    "bl_heal_and_clear_look_up_in_one_walk": bl_heal_and_clear_look_up_in_one_walk,
    "bl_mcp_ambient_accepted": bl_mcp_ambient_accepted,
    "bl_mcp_ambient_accepted_part2": bl_mcp_ambient_accepted_part2,
    "bl_mcp_ambient_refusals": bl_mcp_ambient_refusals,
    "bl_mcp_ambient_refusals_part6": bl_mcp_ambient_refusals_part6,
    "bl_mcp_ambient_refusals_part5": bl_mcp_ambient_refusals_part5,
    "bl_mcp_ambient_refusals_part4": bl_mcp_ambient_refusals_part4,
    "bl_mcp_ambient_refusals_part3": bl_mcp_ambient_refusals_part3,
    "bl_mcp_ambient_refusals_part2": bl_mcp_ambient_refusals_part2,
    "bl_panel_ambient_state": bl_panel_ambient_state,
    "bl_mcp_refusal_after_valid_args": bl_mcp_refusal_after_valid_args,
    "bl_mcp_refusal_after_valid_args_part3": bl_mcp_refusal_after_valid_args_part3,
    "bl_mcp_refusal_after_valid_args_part4": bl_mcp_refusal_after_valid_args_part4,
    "bl_mcp_refusal_after_valid_args_part5": bl_mcp_refusal_after_valid_args_part5,
    "bl_mcp_refusal_after_valid_args_part6": bl_mcp_refusal_after_valid_args_part6,
    "bl_mcp_refusal_after_valid_args_part2": bl_mcp_refusal_after_valid_args_part2,
    "bl_mcp_refusal_in_a_stale_scene": bl_mcp_refusal_in_a_stale_scene,
    "bl_mcp_refusal_in_a_stale_scene_part12": bl_mcp_refusal_in_a_stale_scene_part12,
    "bl_mcp_refusal_in_a_stale_scene_part13": bl_mcp_refusal_in_a_stale_scene_part13,
    "bl_mcp_refusal_in_a_stale_scene_part14": bl_mcp_refusal_in_a_stale_scene_part14,
    "bl_mcp_refusal_in_a_stale_scene_part15": bl_mcp_refusal_in_a_stale_scene_part15,
    "bl_mcp_refusal_in_a_stale_scene_part16": bl_mcp_refusal_in_a_stale_scene_part16,
    "bl_mcp_refusal_in_a_stale_scene_part17": bl_mcp_refusal_in_a_stale_scene_part17,
    "bl_mcp_refusal_in_a_stale_scene_part18": bl_mcp_refusal_in_a_stale_scene_part18,
    "bl_mcp_refusal_in_a_stale_scene_part19": bl_mcp_refusal_in_a_stale_scene_part19,
    "bl_mcp_refusal_in_a_stale_scene_part20": bl_mcp_refusal_in_a_stale_scene_part20,
    "bl_mcp_refusal_in_a_stale_scene_part21": bl_mcp_refusal_in_a_stale_scene_part21,
    "bl_mcp_refusal_in_a_stale_scene_part22": bl_mcp_refusal_in_a_stale_scene_part22,
    "bl_mcp_refusal_in_a_stale_scene_part23": bl_mcp_refusal_in_a_stale_scene_part23,
    "bl_mcp_refusal_in_a_stale_scene_part24": bl_mcp_refusal_in_a_stale_scene_part24,
    "bl_mcp_refusal_in_a_stale_scene_part25": bl_mcp_refusal_in_a_stale_scene_part25,
    "bl_mcp_refusal_in_a_stale_scene_part26": bl_mcp_refusal_in_a_stale_scene_part26,
    "bl_mcp_refusal_in_a_stale_scene_part27": bl_mcp_refusal_in_a_stale_scene_part27,
    "bl_mcp_refusal_in_a_stale_scene_part28": bl_mcp_refusal_in_a_stale_scene_part28,
    "bl_mcp_refusal_in_a_stale_scene_part29": bl_mcp_refusal_in_a_stale_scene_part29,
    "bl_mcp_refusal_in_a_stale_scene_part30": bl_mcp_refusal_in_a_stale_scene_part30,
    "bl_mcp_refusal_in_a_stale_scene_part31": bl_mcp_refusal_in_a_stale_scene_part31,
    "bl_mcp_refusal_in_a_stale_scene_part32": bl_mcp_refusal_in_a_stale_scene_part32,
    "bl_mcp_refusal_in_a_stale_scene_part33": bl_mcp_refusal_in_a_stale_scene_part33,
    "bl_mcp_refusal_in_a_stale_scene_part34": bl_mcp_refusal_in_a_stale_scene_part34,
    "bl_mcp_refusal_in_a_stale_scene_part35": bl_mcp_refusal_in_a_stale_scene_part35,
    "bl_mcp_refusal_in_a_stale_scene_part36": bl_mcp_refusal_in_a_stale_scene_part36,
    "bl_mcp_refusal_in_a_stale_scene_part11": bl_mcp_refusal_in_a_stale_scene_part11,
    "bl_mcp_refusal_in_a_stale_scene_part10": bl_mcp_refusal_in_a_stale_scene_part10,
    "bl_mcp_refusal_in_a_stale_scene_part9": bl_mcp_refusal_in_a_stale_scene_part9,
    "bl_mcp_refusal_in_a_stale_scene_part8": bl_mcp_refusal_in_a_stale_scene_part8,
    "bl_mcp_refusal_in_a_stale_scene_part7": bl_mcp_refusal_in_a_stale_scene_part7,
    "bl_mcp_refusal_in_a_stale_scene_part6": bl_mcp_refusal_in_a_stale_scene_part6,
    "bl_mcp_refusal_in_a_stale_scene_part5": bl_mcp_refusal_in_a_stale_scene_part5,
    "bl_mcp_refusal_in_a_stale_scene_part4": bl_mcp_refusal_in_a_stale_scene_part4,
    "bl_mcp_refusal_in_a_stale_scene_part3": bl_mcp_refusal_in_a_stale_scene_part3,
    "bl_mcp_refusal_in_a_stale_scene_part2": bl_mcp_refusal_in_a_stale_scene_part2,
    "bl_mcp_refusal_under_jobs": bl_mcp_refusal_under_jobs,
    "bl_mcp_refusal_under_jobs_part8": bl_mcp_refusal_under_jobs_part8,
    "bl_mcp_refusal_under_jobs_part9": bl_mcp_refusal_under_jobs_part9,
    "bl_mcp_refusal_under_jobs_part10": bl_mcp_refusal_under_jobs_part10,
    "bl_mcp_refusal_under_jobs_part11": bl_mcp_refusal_under_jobs_part11,
    "bl_mcp_refusal_under_jobs_part12": bl_mcp_refusal_under_jobs_part12,
    "bl_mcp_refusal_under_jobs_part13": bl_mcp_refusal_under_jobs_part13,
    "bl_mcp_refusal_under_jobs_part14": bl_mcp_refusal_under_jobs_part14,
    "bl_mcp_refusal_under_jobs_part15": bl_mcp_refusal_under_jobs_part15,
    "bl_mcp_refusal_under_jobs_part16": bl_mcp_refusal_under_jobs_part16,
    "bl_mcp_refusal_under_jobs_part7": bl_mcp_refusal_under_jobs_part7,
    "bl_mcp_refusal_under_jobs_part6": bl_mcp_refusal_under_jobs_part6,
    "bl_mcp_refusal_under_jobs_part5": bl_mcp_refusal_under_jobs_part5,
    "bl_mcp_refusal_under_jobs_part4": bl_mcp_refusal_under_jobs_part4,
    "bl_mcp_refusal_under_jobs_part3": bl_mcp_refusal_under_jobs_part3,
    "bl_mcp_refusal_under_jobs_part2": bl_mcp_refusal_under_jobs_part2,
    "bl_mcp_undo_every_edit": bl_mcp_undo_every_edit,
    "bl_mcp_undo_every_edit_part3": bl_mcp_undo_every_edit_part3,
    "bl_mcp_undo_every_edit_part4": bl_mcp_undo_every_edit_part4,
    "bl_mcp_undo_every_edit_part5": bl_mcp_undo_every_edit_part5,
    "bl_mcp_undo_every_edit_part6": bl_mcp_undo_every_edit_part6,
    "bl_mcp_undo_every_edit_part2": bl_mcp_undo_every_edit_part2,
    "bl_migrate_every_scene": bl_migrate_every_scene,
    "bl_compat_node_graph": bl_compat_node_graph,
    "bl_compat_refused_values": bl_compat_refused_values,
    "bl_compat_mirrored_shell": bl_compat_mirrored_shell,
    "bl_compat_open_inflation": bl_compat_open_inflation,
    "bl_compat_releases": bl_compat_releases,
    "bl_compat_scripts": bl_compat_scripts,
    "bl_compat_surface": bl_compat_surface,
    "bl_mcp_viewport_vs_panel": bl_mcp_viewport_vs_panel,
    "bl_mcp_kept_text_is_english": bl_mcp_kept_text_is_english,
    "bl_mcp_descriptions_state_their_limits": bl_mcp_descriptions_state_their_limits,
    "bl_mcp_array_arguments_match_schema": bl_mcp_array_arguments_match_schema,
    "bl_mcp_pin_identifier_roundtrip": bl_mcp_pin_identifier_roundtrip,
    "bl_handlers_survive_file_load": bl_handlers_survive_file_load,
    "bl_modal_unregister_teardown": bl_modal_unregister_teardown,
    "bl_mcp_api_agree": bl_mcp_api_agree,
    "bl_api_mcp_parity": bl_api_mcp_parity,
    "bl_legacy_dyn_params_on_open": bl_legacy_dyn_params_on_open,
    "bl_snap_mesh_rod_edges": bl_snap_mesh_rod_edges,
    "bl_isolated_vertices_shared_mesh": bl_isolated_vertices_shared_mesh,
    "bl_symmetric_triangulate_by_datablock": bl_symmetric_triangulate_by_datablock,
    "bl_capture_poll_greys_while_busy": bl_capture_poll_greys_while_busy,
    "bl_edits_during_jobs": bl_edits_during_jobs,
    "bl_api_param_refusals": bl_api_param_refusals,
    "bl_api_set_material_properties_operator": bl_api_set_material_properties_operator,
    "bl_api_numeric_arguments": bl_api_numeric_arguments,
    "bl_api_refusal_wording": bl_api_refusal_wording,
    "bl_api_surface_matches_tools": bl_api_surface_matches_tools,
    "bl_bake_refused_while_capture_runs": bl_bake_refused_while_capture_runs,
    "bl_refused_request_keeps_fetch": bl_refused_request_keeps_fetch,
    "bl_stuck_states_resolve": bl_stuck_states_resolve,
    "bl_repair_refuses_foreign_edit_mode": bl_repair_refuses_foreign_edit_mode,
    "bl_known_ui_bugs": bl_known_ui_bugs,
    "bl_pin_capture_follows_moved_pin": bl_pin_capture_follows_moved_pin,
    "bl_job_follows_its_scene": bl_job_follows_its_scene,
    "bl_mcp_cancel_waiting_in_batch": bl_mcp_cancel_waiting_in_batch,
    "bl_mcp_server_lifecycle": bl_mcp_server_lifecycle,
    "bl_servers_restart_on_their_ports": bl_servers_restart_on_their_ports,
    "bl_mcp_call_after_file_load": bl_mcp_call_after_file_load,
    "bl_mcp_reload_keeps_outcomes": bl_mcp_reload_keeps_outcomes,
    "bl_mcp_capture_outcome_reaches_client": bl_mcp_capture_outcome_reaches_client,
    "bl_run_end_frames_in_flight": bl_run_end_frames_in_flight,
    "bl_mcp_capture_zero_area_edit_mode": bl_mcp_capture_zero_area_edit_mode,
    "bl_mcp_curve_hair_copy_clear_undo": bl_mcp_curve_hair_copy_clear_undo,
    "bl_mcp_profiles_across_files": bl_mcp_profiles_across_files,
    "bl_mcp_connection_identities": bl_mcp_connection_identities,
    "bl_mcp_console_reads_current": bl_mcp_console_reads_current,
    "bl_mcp_recalc_normals_inward": bl_mcp_recalc_normals_inward,
    "bl_timer_failures_are_loud": bl_timer_failures_are_loud,
    "bl_mcp_keys_on_locked_curves": bl_mcp_keys_on_locked_curves,
    "bl_mcp_key_interpolation": bl_mcp_key_interpolation,
    "bl_mcp_key_easing": bl_mcp_key_easing,
    "bl_mcp_example_whole_float": bl_mcp_example_whole_float,
    "bl_mcp_accept_readback_args": bl_mcp_accept_readback_args,
    "bl_mcp_examples_bounded": bl_mcp_examples_bounded,
    "bl_mcp_examples_bounded_part3": bl_mcp_examples_bounded_part3,
    "bl_mcp_examples_bounded_part2": bl_mcp_examples_bounded_part2,
    "bl_mcp_examples_bounded_part4": bl_mcp_examples_bounded_part4,
    "bl_mcp_examples_bounded_part5": bl_mcp_examples_bounded_part5,
    "bl_mcp_examples_bounded_part6": bl_mcp_examples_bounded_part6,
    "bl_mcp_examples_bounded_part7": bl_mcp_examples_bounded_part7,
    "bl_mcp_examples_bounded_part8": bl_mcp_examples_bounded_part8,
    "bl_mcp_examples_bounded_part9": bl_mcp_examples_bounded_part9,
    "bl_mcp_examples_bounded_part10": bl_mcp_examples_bounded_part10,
    "bl_mcp_examples_bounded_part11": bl_mcp_examples_bounded_part11,
    "bl_mcp_frames_stop_at_the_timeline": bl_mcp_frames_stop_at_the_timeline,
    "bl_mcp_force_field_object_named_script": bl_mcp_force_field_object_named_script,
    "bl_mcp_panel_readouts": bl_mcp_panel_readouts,
    "bl_mcp_statistics_start_frame": bl_mcp_statistics_start_frame,
    "bl_mcp_reads_keep_the_timeline": bl_mcp_reads_keep_the_timeline,
    "bl_mcp_graph_tools_yield": bl_mcp_graph_tools_yield,
    "bl_mcp_tools_scale_with_objects": bl_mcp_tools_scale_with_objects,
    "bl_mcp_undo": bl_mcp_undo,
    "bl_mcp_transport_faults": bl_mcp_transport_faults,
    "bl_mcp_stream_and_connection_caps": bl_mcp_stream_and_connection_caps,
    "bl_mcp_request_framing_bounds": bl_mcp_request_framing_bounds,
    "bl_mcp_stopped_run_answers_nothing": bl_mcp_stopped_run_answers_nothing,
    "bl_mcp_reload_at_connection_cap": bl_mcp_reload_at_connection_cap,
    "bl_mcp_wire_edges": bl_mcp_wire_edges,
    "bl_mcp_wire_settlements": bl_mcp_wire_settlements,
    "bl_mcp_display_names": bl_mcp_display_names,
    "bl_mcp_argument_checks": bl_mcp_argument_checks,
    "bl_scan_report_follows_object": bl_scan_report_follows_object,
    "bl_api_pin_animation_after_rename": bl_api_pin_animation_after_rename,
    "bl_api_collider_builder_after_delete": bl_api_collider_builder_after_delete,
    "bl_races_and_stale_jobs": bl_races_and_stale_jobs,
    "bl_capture_save_keeps_cache_shown": bl_capture_save_keeps_cache_shown,
    "bl_capture_undo_keeps_cache_shown": bl_capture_undo_keeps_cache_shown,
    "bl_pin_identity_after_rename": bl_pin_identity_after_rename,
    "bl_api_dyn_param_after_clear": bl_api_dyn_param_after_clear,
    "bl_connect_and_query_races": bl_connect_and_query_races,
    "bl_debug_render_load_and_save": bl_debug_render_load_and_save,
    "bl_recapture_all_pins_after_edit": bl_recapture_all_pins_after_edit,
    "bl_project_switch_drops_stale_poll": bl_project_switch_drops_stale_poll,
    "bl_reselect_after_upload_not_built": bl_reselect_after_upload_not_built,
    "bl_server_lifecycle_races": bl_server_lifecycle_races,
    "bl_project_name_locked_while_commands": bl_project_name_locked_while_commands,
    "bl_switch_after_queued_answer": bl_switch_after_queued_answer,
    "bl_transfer_forgets_last_runs_frames": bl_transfer_forgets_last_runs_frames,
    "bl_project_rename_while_connecting": bl_project_rename_while_connecting,
    "bl_switch_drops_held_live_fetch": bl_switch_drops_held_live_fetch,
    "bl_padlock_wins_over_profile": bl_padlock_wins_over_profile,
    "bl_profile_carries_every_parameter": bl_profile_carries_every_parameter,
    "bl_sand_switches_can_turn_off": bl_sand_switches_can_turn_off,
    "bl_sand_unoffered_kept_off": bl_sand_unoffered_kept_off,
    "bl_mcp_curve_and_scan_guards": bl_mcp_curve_and_scan_guards,
    "bl_rename_clears_fetched_record": bl_rename_clears_fetched_record,
    "bl_still_pinned_plane_runs_to_end": bl_still_pinned_plane_runs_to_end,
    "bl_cleared_animation_stays_cleared": bl_cleared_animation_stays_cleared,
    "bl_fetched_record_follows_project": bl_fetched_record_follows_project,
    "rig_teardown_stops_strays": rig_teardown_stops_strays,
    "bl_resume_refetches_overwritten_frames": bl_resume_refetches_overwritten_frames,
    "bl_mcp_resume_checkpoints_of_switched_project": bl_mcp_resume_checkpoints_of_switched_project,
    "bl_fetch_all_ends_with_its_fetch": bl_fetch_all_ends_with_its_fetch,
    "bl_resume_answer_names_resume_point": bl_resume_answer_names_resume_point,
    "bl_verdict_waits_for_its_request": bl_verdict_waits_for_its_request,
    "bl_pin_create_clears_stale_membership": bl_pin_create_clears_stale_membership,

    # UI / state-machine integration
    "bl_overlay_invalidation": bl_overlay_invalidation,
    "bl_overlay_rebuilds_what_moved": bl_overlay_rebuilds_what_moved,
    "bl_overlay_redraw_work": bl_overlay_redraw_work,
    "bl_overlay_collider_lines": bl_overlay_collider_lines,
    "bl_snap_poll_one_walk": bl_snap_poll_one_walk,
    "bl_overlay_large_scene": bl_overlay_large_scene,
    "bl_group_resets_scale": bl_group_resets_scale,
    "bl_stitch_parsed_once": bl_stitch_parsed_once,
    "bl_fetch_gap_poses_before_caches": bl_fetch_gap_poses_before_caches,
    "bl_overlay_respects_shading": bl_overlay_respects_shading,
    "bl_overlay_respects_user_obj_color": bl_overlay_respects_user_obj_color,
    "bl_cleanup_respects_user_obj_color": bl_cleanup_respects_user_obj_color,
    "bl_race_state_machine": bl_race_state_machine,
    "bl_fetch_clear_refetch": bl_fetch_clear_refetch,
    # Issue #167: Fetch All after moving a parent Empty keeps the parent's offset.
    "bl_fetch_parent_offset": bl_fetch_parent_offset,
    "bl_geometry_hash": bl_geometry_hash,
    "bl_param_change": bl_param_change,
    "bl_friction_mode": bl_friction_mode,
    "bl_young_mod_density_normalize": bl_young_mod_density_normalize,
    "bl_save_resume": bl_save_resume,
    "bl_resume_from_frame": bl_resume_from_frame,
    "bl_save_state_on_finish": bl_save_state_on_finish,
    "bl_load_disconnect": bl_load_disconnect,
    "bl_file_load_forgets_address_keyed_records": bl_file_load_forgets_address_keyed_records,
    "bl_open_mainfile_disconnect": bl_open_mainfile_disconnect,
    "bl_param_dirty": bl_param_dirty,
    "bl_run_consistency": bl_run_consistency,
    "bl_drape_ready_to_run": bl_drape_ready_to_run,
    "bl_elastic_drape": bl_elastic_drape,
    "bl_sand_roundtrip": bl_sand_roundtrip,
    "bl_angular_spin": bl_angular_spin,
    "bl_world_spin": bl_world_spin,
    "bl_timeline_statistics": bl_timeline_statistics,
    "bl_stale_statistics_manifest": bl_stale_statistics_manifest,
    "bl_bend_reference_shell": bl_bend_reference_shell,
    "bl_bend_reference_rod": bl_bend_reference_rod,
    "bl_bend_reference_rod_curve": bl_bend_reference_rod_curve,
    "bl_bend_reference_shape_key": bl_bend_reference_shape_key,
    "bl_bend_reference_shape_key_anim": bl_bend_reference_shape_key_anim,
    "bl_rest_shape_shape_key_anim": bl_rest_shape_shape_key_anim,
    "bl_solid_skin": bl_solid_skin,
    "bl_solid_skin_strain_limit": bl_solid_skin_strain_limit,
    "bl_shallow_copy": bl_shallow_copy,
    "bl_shared_object_data": bl_shared_object_data,
    "bl_transition_chains": bl_transition_chains,
    "bl_chain_lifecycle": bl_chain_lifecycle,
    "bl_chain_save_resume": bl_chain_save_resume,
    "bl_chain_param_repeat": bl_chain_param_repeat,
    "bl_chain_abort_recovery": bl_chain_abort_recovery,
    "bl_chain_reconnect": bl_chain_reconnect,
    "bl_chain_data_evolution": bl_chain_data_evolution,
    "bl_chain_server_restart_after_run": bl_chain_server_restart_after_run,
    "bl_pc2_migration": bl_pc2_migration,
    "bl_ngon_triangulation": bl_ngon_triangulation,
    "bl_duplicate_face_rejection": bl_duplicate_face_rejection,
    "bl_hanging_stitch_vertex_rejection": bl_hanging_stitch_vertex_rejection,
    "bl_isolated_vertex_rejection": bl_isolated_vertex_rejection,
    "bl_degenerate_tessellation_rejection":
        bl_degenerate_tessellation_rejection,
    "bl_degenerate_tessellation_repair":
        bl_degenerate_tessellation_repair,
    "bl_mesh_cleaning": bl_mesh_cleaning,
    "bl_bulk_edits_walk_once": bl_bulk_edits_walk_once,
    "bl_edit_lookups_once": bl_edit_lookups_once,
    "bl_stepped_ops_yield": bl_stepped_ops_yield,
    "bl_stepped_ops_yield_part4": bl_stepped_ops_yield_part4,
    "bl_stepped_ops_yield_part3": bl_stepped_ops_yield_part3,
    "bl_stepped_ops_yield_part2": bl_stepped_ops_yield_part2,
    "bl_bake_yields": bl_bake_yields,

    # Tier 1: bug-fix-driven coverage (commits ea4303cb, 92546e18, a8766a08,
    # ff0d20ca, ...).
    "bl_upload_id_desync_recovery": bl_upload_id_desync_recovery,
    "bl_mesh_cache_self_heal": bl_mesh_cache_self_heal,
    "bl_live_frame_end_tracking": bl_live_frame_end_tracking,
    "bl_live_run_responsive": bl_live_run_responsive,
    "bl_artist_session_buttons": bl_artist_session_buttons,
    "bl_fetch_failed_watchdog": bl_fetch_failed_watchdog,
    "bl_server_unknown_recovery": bl_server_unknown_recovery,
    "bl_launch_error_unsticks": bl_launch_error_unsticks,
    "bl_build_worker_faulthandler": bl_build_worker_faulthandler,
    "bl_profile_load_batch": bl_profile_load_batch,
    "bl_profile_row_follows_disk": bl_profile_row_follows_disk,
    "bl_operator_tooltips_translated": bl_operator_tooltips_translated,
    "bl_stitch_row_follows_topology_edit": bl_stitch_row_follows_topology_edit,

    # Tier 2: feature-coverage gaps. Each scenario authors a specific
    # primitive (rod curve, static op, multi-group, collider keyframe,
    # stitch, velocity keyframe, bake) and verifies the encoded /
    # simulated round-trip end-to-end.
    "bl_hair_curves_fur": bl_hair_curves_fur,
    "bl_hair_curves_pins": bl_hair_curves_pins,
    "bl_hair_curves_run": bl_hair_curves_run,
    "bl_hair_curves_scalp": bl_hair_curves_scalp,
    "bl_hair_curves_still_head": bl_hair_curves_still_head,
    "bl_hair_curves_weights": bl_hair_curves_weights,
    "bl_hair_pin_hints_draw": bl_hair_pin_hints_draw,
    "bl_mcp_hair_pin_weights": bl_mcp_hair_pin_weights,
    "bl_pin_rod_curve": bl_pin_rod_curve,
    "bl_static_deform_anim": bl_static_deform_anim,
    "bl_static_deform_first_frame": bl_static_deform_first_frame,
    "bl_static_capture_cache_boundary": bl_static_capture_cache_boundary,
    "bl_static_fcurve_anim": bl_static_fcurve_anim,
    "bl_static_op_anim": bl_static_op_anim,
    "bl_static_panel_draws": bl_static_panel_draws,
    "bl_fps_source": bl_fps_source,
    "bl_step_size_limit": bl_step_size_limit,
    "bl_time_scale_encoding": bl_time_scale_encoding,
    "bl_time_scale_kinematic_invariance": bl_time_scale_kinematic_invariance,
    "bl_frame_start": bl_frame_start,
    "bl_frame_start_leadin": bl_frame_start_leadin,
    "bl_group_slot_reuse": bl_group_slot_reuse,
    "bl_multi_group": bl_multi_group,
    "bl_collider_keyframes": bl_collider_keyframes,
    "bl_stale_solver_kill": bl_stale_solver_kill,
    "bl_stitch_merge": bl_stitch_merge,
    "bl_tailor_seam": bl_tailor_seam,
    "bl_tailor_trim_thread": bl_tailor_trim_thread,
    "bl_tailor_start_squeeze": bl_tailor_start_squeeze,
    "bl_tailor_start_blocked": bl_tailor_start_blocked,
    "bl_tailor_start_lengths": bl_tailor_start_lengths,
    "bl_tailor_start_weld_gap": bl_tailor_start_weld_gap,
    "bl_nodes_trim": bl_nodes_trim,
    "bl_stitch_line_run": bl_stitch_line_run,
    "bl_stitch_lines": bl_stitch_lines,
    "bl_rest_angle_maps": bl_rest_angle_maps,
    "bl_refine_keeps_start": bl_refine_keeps_start,
    "bl_refine_shells": bl_refine_shells,
    "bl_refine_tailored": bl_refine_tailored,
    "bl_seam_fold": bl_seam_fold,
    "bl_fold_lines": bl_fold_lines,
    "bl_dyn_list_is_complete": bl_dyn_list_is_complete,
    "bl_ease_in": bl_ease_in,
    "bl_grainline": bl_grainline,
    "bl_folds_with_reference": bl_folds_with_reference,
    "bl_keep_folds": bl_keep_folds,
    "bl_rest_shape_pattern": bl_rest_shape_pattern,
    "bl_tailor_dense_reads": bl_tailor_dense_reads,
    "bl_tailor_fasten": bl_tailor_fasten,
    "bl_tailor_trim_run": bl_tailor_trim_run,
    "bl_tailor_seam_layers": bl_tailor_seam_layers,
    "bl_tailor_seam_layers_cost": bl_tailor_seam_layers_cost,
    "bl_tailor_weld_closed": bl_tailor_weld_closed,
    "bl_tailor_weld_run": bl_tailor_weld_run,
    "bl_tailor_hold": bl_tailor_hold,
    "bl_start_bend_key": bl_start_bend_key,
    "bl_start_trims": bl_start_trims,
    "bl_start_keeps_folds": bl_start_keeps_folds,
    "bl_tailor_start_frame": bl_tailor_start_frame,
    "bl_real_air": bl_real_air,
    "bl_run_says_changed": bl_run_says_changed,
    "bl_tailor_open_seam": bl_tailor_open_seam,
    "bl_tailor_sew_first": bl_tailor_sew_first,
    "bl_tailor_kept_looks": bl_tailor_kept_looks,
    "bl_tailor_tack": bl_tailor_tack,
    "bl_tailor_tack_clicks": bl_tailor_tack_clicks,
    "bl_load_node_widgets": bl_load_node_widgets,
    "bl_undo_node_widgets": bl_undo_node_widgets,
    "bl_undo_over_node_field": bl_undo_over_node_field,
    "bl_undo_over_panel_timers": bl_undo_over_panel_timers,
    "bl_undo_modal_tools": bl_undo_modal_tools,
    "bl_undo_start_frame_modal": bl_undo_start_frame_modal,
    "bl_undo_over_panel_field": bl_undo_over_panel_field,
    "bl_load_over_panel_field": bl_load_over_panel_field,
    "bl_tailor_any_frame": bl_tailor_any_frame,
    "bl_tailor_any_frame_part2": bl_tailor_any_frame_part2,
    "bl_tailor_any_frame_part3": bl_tailor_any_frame_part3,
    "bl_tailor_any_frame_part4": bl_tailor_any_frame_part4,
    "bl_tailor_any_frame_part5": bl_tailor_any_frame_part5,
    "bl_tailor_any_frame_part6": bl_tailor_any_frame_part6,
    "bl_tailor_any_frame_part7": bl_tailor_any_frame_part7,
    "bl_tailor_any_frame_part8": bl_tailor_any_frame_part8,
    "bl_tailor_arrange": bl_tailor_arrange,
    "bl_tailor_arrange_cut": bl_tailor_arrange_cut,
    "bl_tailor_arrange_worn": bl_tailor_arrange_worn,
    "bl_tailor_arrange_steps": bl_tailor_arrange_steps,
    "bl_tailor_buttons_yield": bl_tailor_buttons_yield,
    "bl_tailor_buttons_yield_part2": bl_tailor_buttons_yield_part2,
    "bl_tailor_buttons_yield_part3": bl_tailor_buttons_yield_part3,
    "bl_tailor_buttons_yield_part4": bl_tailor_buttons_yield_part4,
    "bl_tailor_figure_steps": bl_tailor_figure_steps,
    "bl_tailor_finished_drag": bl_tailor_finished_drag,
    "bl_tailor_finished_look": bl_tailor_finished_look,
    "bl_tailor_finished_view": bl_tailor_finished_view,
    "bl_tailor_finished_view_run": bl_tailor_finished_view_run,
    "bl_tailor_flatten_yields": bl_tailor_flatten_yields,
    "bl_tailor_stitches_read_once": bl_tailor_stitches_read_once,
    "bl_tailor_finished_groups_kept": bl_tailor_finished_groups_kept,
    "bl_tailor_finished_view_remade": bl_tailor_finished_view_remade,
    "bl_tailor_fold_weld_undo": bl_tailor_fold_weld_undo,
    "bl_tailor_mode_state": bl_tailor_mode_state,
    "bl_tailor_mode_yields": bl_tailor_mode_yields,
    "bl_tailor_render_spikes": bl_tailor_render_spikes,
    "bl_tailor_smooth_triangles": bl_tailor_smooth_triangles,
    "bl_tailor_strip_border": bl_tailor_strip_border,
    "bl_tailor_two_garments": bl_tailor_two_garments,
    "bl_tailor_view_without_addon": bl_tailor_view_without_addon,
    "bl_tailor_panel": bl_tailor_panel,
    "bl_tailor_look_work": bl_tailor_look_work,
    "bl_tailor_many_pieces": bl_tailor_many_pieces,
    "bl_tailor_reads": bl_tailor_reads,
    "bl_tailor_tack_reads": bl_tailor_tack_reads,
    "bl_tailor_idle_edit": bl_tailor_idle_edit,
    "bl_tailor_large_pieces": bl_tailor_large_pieces,
    "bl_mcp_seam_refusals": bl_mcp_seam_refusals,
    "bl_mcp_trim_refusals": bl_mcp_trim_refusals,
    "bl_mcp_pin_and_line_names": bl_mcp_pin_and_line_names,
    "bl_mcp_seam_edits": bl_mcp_seam_edits,
    "bl_mcp_tailor_presses": bl_mcp_tailor_presses,
    "bl_mcp_refused_presses": bl_mcp_refused_presses,
    "bl_weld_stitch": bl_weld_stitch,
    "bl_blender_examples": bl_blender_examples,
    "bl_blender_examples_part8": bl_blender_examples_part8,
    "bl_blender_examples_part9": bl_blender_examples_part9,
    "bl_blender_examples_part10": bl_blender_examples_part10,
    "bl_blender_examples_part11": bl_blender_examples_part11,
    "bl_blender_examples_part7": bl_blender_examples_part7,
    "bl_blender_examples_part6": bl_blender_examples_part6,
    "bl_blender_examples_part5": bl_blender_examples_part5,
    "bl_blender_examples_part4": bl_blender_examples_part4,
    "bl_blender_examples_part3": bl_blender_examples_part3,
    "bl_blender_examples_part2": bl_blender_examples_part2,
    "bl_blender_examples_part23": bl_blender_examples_part23,
    "bl_blender_examples_part24": bl_blender_examples_part24,
    "bl_blender_examples_part25": bl_blender_examples_part25,
    "bl_blender_examples_part26": bl_blender_examples_part26,
    "bl_blender_examples_part27": bl_blender_examples_part27,
    "bl_blender_examples_part28": bl_blender_examples_part28,
    "bl_blender_examples_part29": bl_blender_examples_part29,
    "bl_blender_examples_part22": bl_blender_examples_part22,
    "bl_blender_examples_part21": bl_blender_examples_part21,
    "bl_blender_examples_part20": bl_blender_examples_part20,
    "bl_blender_examples_part19": bl_blender_examples_part19,
    "bl_blender_examples_part18": bl_blender_examples_part18,
    "bl_blender_examples_part17": bl_blender_examples_part17,
    "bl_blender_examples_part16": bl_blender_examples_part16,
    "bl_blender_examples_part15": bl_blender_examples_part15,
    "bl_blender_examples_part14": bl_blender_examples_part14,
    "bl_blender_examples_part13": bl_blender_examples_part13,
    "bl_blender_examples_part12": bl_blender_examples_part12,
    "bl_examples_panel_reads_in_slices": bl_examples_panel_reads_in_slices,
    "bl_examples_populate": bl_examples_populate,
    "bl_examples_populate_part2": bl_examples_populate_part2,
    "bl_examples_populate_part3": bl_examples_populate_part3,
    "bl_examples_populate_part4": bl_examples_populate_part4,
    "bl_static_transform_sampling": bl_static_transform_sampling,
    "bl_encode_refusals": bl_encode_refusals,
    "bl_encode_refusal_language": bl_encode_refusal_language,
    "bl_geometry_bulk_reads": bl_geometry_bulk_reads,
    "bl_object_lookups_grow_linearly": bl_object_lookups_grow_linearly,
    "bl_fluid_grid_reads_what_changed": bl_fluid_grid_reads_what_changed,
    "bl_whole_file_work_is_bounded": bl_whole_file_work_is_bounded,
    "bl_script_calls_grow_linearly": bl_script_calls_grow_linearly,
    "bl_large_edits_read_in_bulk": bl_large_edits_read_in_bulk,
    "bl_pin_dots_one_product_per_object": bl_pin_dots_one_product_per_object,
    "bl_rod_start_pose_no_toggle": bl_rod_start_pose_no_toggle,
    "bl_resolve_all_setup_yields": bl_resolve_all_setup_yields,
    "bl_vertex_group_reads": bl_vertex_group_reads,
    "bl_encode_pins_linear": bl_encode_pins_linear,
    "bl_encode_heavy_mesh_slices": bl_encode_heavy_mesh_slices,
    "bl_cbor_arrays": bl_cbor_arrays,
    "bl_mcp_staged_tools_headless": bl_mcp_staged_tools_headless,
    "bl_mcp_abort_overtakes_own_encode": bl_mcp_abort_overtakes_own_encode,
    "bl_mcp_encode_progress": bl_mcp_encode_progress,
    "bl_mcp_reload_during_sliced_tool": bl_mcp_reload_during_sliced_tool,
    "bl_mcp_reload_during_staged_call": bl_mcp_reload_during_staged_call,
    "bl_mcp_sliced_readbacks_yield": bl_mcp_sliced_readbacks_yield,
    "bl_mcp_sliced_tools_yield": bl_mcp_sliced_tools_yield,
    "bl_mcp_staged_tools_yield": bl_mcp_staged_tools_yield,
    "bl_mcp_staged_tools_interleave": bl_mcp_staged_tools_interleave,
    "bl_mcp_staged_tools_interleave_part2": bl_mcp_staged_tools_interleave_part2,
    "bl_mcp_staged_tools_interleave_part3": bl_mcp_staged_tools_interleave_part3,
    "bl_mcp_staged_tools_interleave_part4": bl_mcp_staged_tools_interleave_part4,
    "bl_mcp_staged_tools_interleave_part5": bl_mcp_staged_tools_interleave_part5,
    "bl_mcp_staged_tools_yield_part3": bl_mcp_staged_tools_yield_part3,
    "bl_mcp_staged_tools_yield_part2": bl_mcp_staged_tools_yield_part2,
    "bl_staged_encode_same_bytes": bl_staged_encode_same_bytes,
    "bl_staged_encode_yields": bl_staged_encode_yields,
    "bl_pc2_append_truncates": bl_pc2_append_truncates,
    "bl_manifest_hashes_side_by_side": bl_manifest_hashes_side_by_side,
    "bl_many_pinned_objects_work": bl_many_pinned_objects_work,
    "bl_many_caches_read_once": bl_many_caches_read_once,
    "bl_curve_playback_bulk": bl_curve_playback_bulk,
    "bl_curve_cache_appends_read_new_frames": bl_curve_cache_appends_read_new_frames,
    "bl_mcp_timer_follows_calls": bl_mcp_timer_follows_calls,
    "bl_mcp_burst_yields": bl_mcp_burst_yields,
    "bl_fetch_gap_frames_unevaluated": bl_fetch_gap_frames_unevaluated,
    "bl_fetch_all_stays_responsive": bl_fetch_all_stays_responsive,
    "bl_pin_hash_and_fetch_check_sliced": bl_pin_hash_and_fetch_check_sliced,
    "bl_pin_hash_refresh_matches": bl_pin_hash_refresh_matches,
    "bl_fetch_all_output": bl_fetch_all_output,
    "bl_api_force_field": bl_api_force_field,
    "bl_api_stale_pin_proxy": bl_api_stale_pin_proxy,
    "bl_solid_loose_edge_stitch": bl_solid_loose_edge_stitch,
    "bl_pin_track_lead_in_and_spin_axis": bl_pin_track_lead_in_and_spin_axis,
    "bl_pin_resolution_refusals": bl_pin_resolution_refusals,
    "bl_pin_follow_surface": bl_pin_follow_surface,
    "bl_pin_follow_track_yields": bl_pin_follow_track_yields,
    "bl_pin_rename_keeps_capture": bl_pin_rename_keeps_capture,
    "bl_object_bake_and_mcp_reads": bl_object_bake_and_mcp_reads,
    "bl_lost_server_is_asked_again": bl_lost_server_is_asked_again,
    "bl_aborted_job_stays_aborted": bl_aborted_job_stays_aborted,
    "bl_abort_end_lowers_interrupt": bl_abort_end_lowers_interrupt,
    "bl_stop_settled_by_its_report": bl_stop_settled_by_its_report,
    "bl_fetch_and_run_requests_meet_queued_answers": bl_fetch_and_run_requests_meet_queued_answers,
    "bl_errors_end_only_their_job": bl_errors_end_only_their_job,
    "bl_run_settled_at_once_keys_shape": bl_run_settled_at_once_keys_shape,
    "bl_undo_keeps_outside_records": bl_undo_keeps_outside_records,
    "bl_jobs_stop_on_scene_switch": bl_jobs_stop_on_scene_switch,
    "bl_mesh_edits_wait_for_scene_jobs": bl_mesh_edits_wait_for_scene_jobs,
    "bl_mcp_mesh_edit_buttons_wait_for_jobs": bl_mcp_mesh_edit_buttons_wait_for_jobs,
    "bl_mcp_pin_keyframe_waits_for_render": bl_mcp_pin_keyframe_waits_for_render,
    "bl_mcp_edits_under_pin_capture_and_render": bl_mcp_edits_under_pin_capture_and_render,
    "bl_mcp_populate_waits_for_jobs": bl_mcp_populate_waits_for_jobs,
    "bl_render_step_failure_ends_render": bl_render_step_failure_ends_render,
    "bl_dropdowns_keep_their_choice": bl_dropdowns_keep_their_choice,
    "bl_lost_requests_are_reported": bl_lost_requests_are_reported,
    "bl_late_answers_are_dropped": bl_late_answers_are_dropped,
    "bl_reload_closes_the_connection": bl_reload_closes_the_connection,
    "bl_reload_failure_leaves_no_restart_record": bl_reload_failure_leaves_no_restart_record,
    "bl_console_reports_again_after_a_file_load": bl_console_reports_again_after_a_file_load,
    "bl_dead_transport_goes_offline": bl_dead_transport_goes_offline,
    "bl_disk_read_lets_the_solver_replace": bl_disk_read_lets_the_solver_replace,
    "bl_curve_playback_writes_nothing": bl_curve_playback_writes_nothing,
    "bl_curve_work_grows_with_points": bl_curve_work_grows_with_points,
    "bl_server_reads_damaged_scene_info": bl_server_reads_damaged_scene_info,
    "bl_timing_refusals": bl_timing_refusals,
    "bl_fallback_refusals": bl_fallback_refusals,
    "bl_precond_multigrid": bl_precond_multigrid,
    "bl_animation_and_units": bl_animation_and_units,
    "bl_merge_pair_no_stitch_rejection": bl_merge_pair_no_stitch_rejection,
    "bl_merge_pairs_read_groups_once": bl_merge_pairs_read_groups_once,
    "bl_post_snap_toggle": bl_post_snap_toggle,
    "bl_solid_solid_stitch": bl_solid_solid_stitch,
    "bl_static_stitch": bl_static_stitch,
    "bl_shell_static_stitch": bl_shell_static_stitch,
    "bl_static_snap_guard": bl_static_snap_guard,
    "bl_static_soft_constraint": bl_static_soft_constraint,
    "bl_deformed_target_snap": bl_deformed_target_snap,
    "bl_snap_parented_move": bl_snap_parented_move,
    "bl_transform_translation_roundtrip": bl_transform_translation_roundtrip,
    "bl_velocity_keyframes": bl_velocity_keyframes,

    # world_scaling coordinate round-trip suite.
    "bl_world_scaling_move_by": bl_world_scaling_move_by,
    "bl_world_scaling_move_by_shrink": bl_world_scaling_move_by_shrink,
    "bl_world_scaling_spin": bl_world_scaling_spin,
    "bl_world_scaling_spin_absolute": bl_world_scaling_spin_absolute,
    "bl_world_scaling_scale_op": bl_world_scaling_scale_op,
    "bl_world_scaling_static_pin": bl_world_scaling_static_pin,
    "bl_world_scaling_shell_drape": bl_world_scaling_shell_drape,
    "bl_world_scaling_velocity": bl_world_scaling_velocity,
    "bl_world_scaling_velocity_schedule": bl_world_scaling_velocity_schedule,
    "bl_world_scaling_solid_tet": bl_world_scaling_solid_tet,
    "bl_world_scaling_rod": bl_world_scaling_rod,
    "bl_world_scaling_sand": bl_world_scaling_sand,
    "bl_world_scaling_multi_group": bl_world_scaling_multi_group,
    "bl_world_scaling_colliders": bl_world_scaling_colliders,
    "bl_world_scaling_encoder_scales": bl_world_scaling_encoder_scales,
    # A relative contact gap is a fraction of each object's own bounding-box
    # diagonal, never of the box around the group, and each object is solved
    # at its own.
    "bl_contact_gap_per_object": bl_contact_gap_per_object,
    "bl_world_scaling_resume": bl_world_scaling_resume,
    "bl_world_scaling_pdrd": bl_world_scaling_pdrd,

    "bl_pdrd_hinge": bl_pdrd_hinge,
    # What a PDRD body's surface has to be for Transfer to accept it: closed
    # and consistently wound, facing either way, at any size.
    "bl_pdrd_surface_winding": bl_pdrd_surface_winding,
    # A contact gap the step size cannot solve is refused at Transfer, with
    # the two things that fix it.
    "bl_contact_gap_unsolvable": bl_contact_gap_unsolvable,
    # A refused Transfer still reads as failed after more status queries
    # and after the ping, and its refusal is in the Console once.
    "bl_build_refusal_survives_polls": bl_build_refusal_survives_polls,
    # A refused Transfer or Run names the objects at fault.
    "bl_refusals_name_objects": bl_refusals_name_objects,
    # Resolve Intersections pushes overlapping SOLID and PDRD objects apart
    # as rigid bodies, so Transfer accepts a scene it refused.
    "bl_resolve_intersections": bl_resolve_intersections,
    # Resolve All Intersections does that, then deforms SHELL meshes until no
    # triangle is inside the contact offsets of another or of itself, writing
    # the cloth's vertex coordinates.
    "bl_resolve_all_intersections": bl_resolve_all_intersections,
    "bl_resolve_all_intersections_held": bl_resolve_all_intersections_held,
    "bl_resolve_all_intersections_writes": bl_resolve_all_intersections_writes,
    "bl_resolve_all_intersections_interface": bl_resolve_all_intersections_interface,
    "bl_resolve_all_refuses_moved_held_shell": bl_resolve_all_refuses_moved_held_shell,
    "bl_resolve_all_refuses_changed_lengths": bl_resolve_all_refuses_changed_lengths,
    # Its child process finishes while Blender reads the progress file in a
    # loop: on Windows a replace onto a file being read is refused (#159).
    "bl_untangle_progress_polled": bl_untangle_progress_polled,
    # A chain threaded tight through itself stays threaded: the rigid step
    # opens its overlaps without carrying a link through its neighbor's wire,
    # and lowers a clearance the holes cannot fit.
    "bl_resolve_intersections_threaded_chain": bl_resolve_intersections_threaded_chain,
    # The local gap limit caps a contact gap at a share of the room between
    # mesh neighbors, element by element, for the group types whose objects
    # can touch themselves.
    "bl_contact_gap_limit": bl_contact_gap_limit,
    "bl_lock_translation": bl_lock_translation,
    "bl_lock_rotation": bl_lock_rotation,
    "bl_lock_rotation_solve": bl_lock_rotation_solve,
    "bl_lock_rotation_prohibit": bl_lock_rotation_prohibit,
    "bl_lock_translation_free": bl_lock_translation_free,
    "bl_lock_translation_pinned": bl_lock_translation_pinned,
    "bl_pdrd_anchor_release": bl_pdrd_anchor_release,
    "bl_pdrd_driven_translate": bl_pdrd_driven_translate,
    "bl_pdrd_driven_rotate_vertex": bl_pdrd_driven_rotate_vertex,
    "bl_pdrd_panel_draws": bl_pdrd_panel_draws,
    "bl_bake_animation": bl_bake_animation,
    "bl_bake_rod_bulk_keys": bl_bake_rod_bulk_keys,
    "bl_bake_rod_finalize": bl_bake_rod_finalize,
    "bl_bake_rod_finalize_yields": bl_bake_rod_finalize_yields,
    "bl_bake_rod_keys_detached": bl_bake_rod_keys_detached,
    "bl_removed_rows_keep_selection": bl_removed_rows_keep_selection,
    "bl_export_cache": bl_export_cache,

    # Tier 3: nice-to-have coverage that needed extra rig plumbing
    # (MCP HTTP, addon reload handoff, fTetWild overrides, project
    # rename resync).
    "bl_mcp_mesh_cleaning": bl_mcp_mesh_cleaning,
    "bl_mcp_roundtrip": bl_mcp_roundtrip,
    "bl_mcp_transport_conformance": bl_mcp_transport_conformance,
    "bl_mcp_meta_shape": bl_mcp_meta_shape,
    "bl_mcp_deformation_and_bake": bl_mcp_deformation_and_bake,
    "bl_mcp_listener_and_paths_portable": bl_mcp_listener_and_paths_portable,
    "bl_mcp_listens_on_both_loopbacks": bl_mcp_listens_on_both_loopbacks,
    "bl_mcp_solve_outputs": bl_mcp_solve_outputs,
    "bl_mcp_solver_sized_values": bl_mcp_solver_sized_values,
    "bl_mcp_job_refusal_reasons": bl_mcp_job_refusal_reasons,
    "bl_mcp_poll_cause_order": bl_mcp_poll_cause_order,
    "bl_mcp_empty_text_is_not_omitted": bl_mcp_empty_text_is_not_omitted,
    "bl_mcp_profile_entry_refusals": bl_mcp_profile_entry_refusals,
    "bl_job_refusal_matrix": bl_job_refusal_matrix,
    "bl_job_matrix_real_jobs": bl_job_matrix_real_jobs,
    "bl_frame_range_past_timeline": bl_frame_range_past_timeline,
    "bl_mcp_real_solve_object_types": bl_mcp_real_solve_object_types,
    "bl_mcp_real_solve_runtime": bl_mcp_real_solve_runtime,
    "bl_mcp_status_of_an_unanswered_start": bl_mcp_status_of_an_unanswered_start,
    "bl_mcp_resume_drops_statistics": bl_mcp_resume_drops_statistics,
    "bl_mcp_resume_waits_for_frames": bl_mcp_resume_waits_for_frames,
    "bl_mcp_staged_jobs_with_frames_queued": bl_mcp_staged_jobs_with_frames_queued,
    "bl_mcp_queued_frames_guards_undo_reload": bl_mcp_queued_frames_guards_undo_reload,
    "bl_mcp_selected_rows": bl_mcp_selected_rows,
    "bl_mcp_capture_available_and_poll_reason": bl_mcp_capture_available_and_poll_reason,
    "bl_mcp_list_buttons_follow_the_panel": bl_mcp_list_buttons_follow_the_panel,
    "bl_resolve_report_follows_undo": bl_resolve_report_follows_undo,
    "bl_mcp_empty_setters_refuse": bl_mcp_empty_setters_refuse,
    "bl_mcp_greyed_fields": bl_mcp_greyed_fields,
    "bl_mcp_object_settings": bl_mcp_object_settings,
    "bl_mcp_authoring_writes": bl_mcp_authoring_writes,
    "bl_mcp_authoring_guards": bl_mcp_authoring_guards,
    "bl_mcp_authoring_pairs": bl_mcp_authoring_pairs,
    "bl_mcp_particle_cap": bl_mcp_particle_cap,
    "bl_mcp_unbounded_sizes": bl_mcp_unbounded_sizes,
    "bl_mcp_paged_vertex_reads": bl_mcp_paged_vertex_reads,
    "bl_mcp_migrate_undo": bl_mcp_migrate_undo,
    "bl_mcp_migrate_case_only": bl_mcp_migrate_case_only,
    "bl_mcp_cache_folder_moves": bl_mcp_cache_folder_moves,
    "bl_mcp_capture_record_refusals": bl_mcp_capture_record_refusals,
    "bl_mcp_collision_windows": bl_mcp_collision_windows,
    "bl_mcp_profile_file_kept": bl_mcp_profile_file_kept,
    "bl_mcp_user_paths_refused_cleanly": bl_mcp_user_paths_refused_cleanly,
    "bl_panel_profile_refused_whole": bl_panel_profile_refused_whole,
    "bl_profile_roundtrip_every_field": bl_profile_roundtrip_every_field,
    "bl_user_files_replaced_whole": bl_user_files_replaced_whole,
    "bl_mcp_pin_motion_kept": bl_mcp_pin_motion_kept,
    "bl_mcp_connect_and_paths": bl_mcp_connect_and_paths,
    "bl_mcp_connection_refusals": bl_mcp_connection_refusals,
    "bl_mcp_unread_arguments": bl_mcp_unread_arguments,
    "bl_mcp_console_and_diagnostics": bl_mcp_console_and_diagnostics,
    "bl_mcp_curve_authoring": bl_mcp_curve_authoring,
    "bl_mcp_dynamic_parameters": bl_mcp_dynamic_parameters,
    "bl_mcp_group_lifecycle": bl_mcp_group_lifecycle,
    "bl_mcp_shared_group_cache": bl_mcp_shared_group_cache,
    "bl_mcp_appended_duplicate_uuid": bl_mcp_appended_duplicate_uuid,
    "bl_mcp_reads_survive_save_and_reload": bl_mcp_reads_survive_save_and_reload,
    "bl_mcp_reads_survive_save_and_reload_part3": bl_mcp_reads_survive_save_and_reload_part3,
    "bl_mcp_reads_survive_save_and_reload_part2": bl_mcp_reads_survive_save_and_reload_part2,
    "bl_mcp_pin_rename_move_failure": bl_mcp_pin_rename_move_failure,
    "bl_mcp_repair_refuses_malformed_pin": bl_mcp_repair_refuses_malformed_pin,
    "bl_capture_refuses_unhidable_cache": bl_capture_refuses_unhidable_cache,
    "bl_tick_failures_are_reported": bl_tick_failures_are_reported,
    "bl_scan_cache_does_not_keep_deleted_objects": bl_scan_cache_does_not_keep_deleted_objects,
    "bl_mcp_clear_solver_resets_pickers": bl_mcp_clear_solver_resets_pickers,
    "bl_mcp_undo_cache_files": bl_mcp_undo_cache_files,
    "bl_mcp_pin_select_edit_session": bl_mcp_pin_select_edit_session,
    "bl_undo_hair_cache_files": bl_undo_hair_cache_files,
    "bl_mcp_undo_pin_rename_chain": bl_mcp_undo_pin_rename_chain,
    "bl_mcp_undo_restores_exactly": bl_mcp_undo_restores_exactly,
    "bl_pick_vertex_center_other_object": bl_pick_vertex_center_other_object,
    "bl_mcp_scene_copy_groups": bl_mcp_scene_copy_groups,
    "bl_mcp_full_copy_no_update": bl_mcp_full_copy_no_update,
    "bl_uuid_original_keeps_its_uuid": bl_uuid_original_keeps_its_uuid,
    "bl_duplicate_member_tint": bl_duplicate_member_tint,
    "bl_add_selected_says_what_it_skips": bl_add_selected_says_what_it_skips,
    "bl_removed_pins_are_named": bl_removed_pins_are_named,
    "bl_mcp_recover_rebinds_cache": bl_mcp_recover_rebinds_cache,
    "bl_deleted_scene_frames": bl_deleted_scene_frames,
    "bl_live_frame_failure_is_reported": bl_live_frame_failure_is_reported,
    "bl_mcp_shared_mesh_bake": bl_mcp_shared_mesh_bake,
    "bl_mcp_captures_across_scenes": bl_mcp_captures_across_scenes,
    "bl_mcp_pin_rename_across_scenes": bl_mcp_pin_rename_across_scenes,
    "bl_mcp_pin_hash_across_scenes": bl_mcp_pin_hash_across_scenes,
    "bl_mcp_pin_hash_after_object_rename": bl_mcp_pin_hash_after_object_rename,
    "bl_mcp_invisible_colliders": bl_mcp_invisible_colliders,
    "bl_mcp_merge_and_snap": bl_mcp_merge_and_snap,
    "bl_mcp_merge_pair_missing": bl_mcp_merge_pair_missing,
    "bl_mcp_remove_selection_like_panel": bl_mcp_remove_selection_like_panel,
    "bl_mcp_replies_match_their_claims": bl_mcp_replies_match_their_claims,
    "bl_mcp_window_and_pair_guards": bl_mcp_window_and_pair_guards,
    "bl_mcp_float_decimals": bl_mcp_float_decimals,
    "bl_mcp_paste_keeps_selected_rows": bl_mcp_paste_keeps_selected_rows,
    "bl_mcp_vertex_group_view_layer": bl_mcp_vertex_group_view_layer,
    "bl_mcp_presets_and_profiles": bl_mcp_presets_and_profiles,
    "bl_mcp_ordered_collections": bl_mcp_ordered_collections,
    "bl_mcp_geometry_repair": bl_mcp_geometry_repair,
    "bl_mcp_group_material_readback": bl_mcp_group_material_readback,
    "bl_mcp_edit_read_backs": bl_mcp_edit_read_backs,
    "bl_mcp_pin_keyframes": bl_mcp_pin_keyframes,
    "bl_mcp_pin_keys_refuse_linked_action": bl_mcp_pin_keys_refuse_linked_action,
    "bl_mcp_motion_keys_stay_per_owner": bl_mcp_motion_keys_stay_per_owner,
    "bl_mcp_bake_abort_restores": bl_mcp_bake_abort_restores,
    "bl_mcp_bake_prepare_refusal": bl_mcp_bake_prepare_refusal,
    "bl_mcp_bake_undo": bl_mcp_bake_undo,
    "bl_mcp_bake_curve_limits": bl_mcp_bake_curve_limits,
    "bl_mcp_bake_leaves_the_rest": bl_mcp_bake_leaves_the_rest,
    "bl_mcp_recapture_stop_reports_kept": bl_mcp_recapture_stop_reports_kept,
    "bl_mcp_shared_action_slots": bl_mcp_shared_action_slots,
    "bl_mcp_pin_keys_follow_vertex_order": bl_mcp_pin_keys_follow_vertex_order,
    "bl_mcp_pin_motion_and_selection": bl_mcp_pin_motion_and_selection,
    "bl_mcp_bend_reference": bl_mcp_bend_reference,
    "bl_mcp_scan_reports_readback": bl_mcp_scan_reports_readback,
    "bl_mcp_rest_shape": bl_mcp_rest_shape,
    "bl_mcp_modal_jobs": bl_mcp_modal_jobs,
    "bl_mcp_connection_surface": bl_mcp_connection_surface,
    "bl_mcp_error_semantics": bl_mcp_error_semantics,
    "bl_mcp_file_browser": bl_mcp_file_browser,
    "bl_mcp_legacy_era": bl_mcp_legacy_era,
    "bl_mcp_material_maps": bl_mcp_material_maps,
    "bl_mcp_hidden_fields": bl_mcp_hidden_fields,
    "bl_mcp_pose_writes_while_busy": bl_mcp_pose_writes_while_busy,
    "bl_mcp_object_locks": bl_mcp_object_locks,
    "bl_mcp_zero_direction_pairs": bl_mcp_zero_direction_pairs,
    "bl_nodes_action_menu": bl_nodes_action_menu,
    "bl_nodes_actions_after_render": bl_nodes_actions_after_render,
    "bl_nodes_actions_clear_fresh": bl_nodes_actions_clear_fresh,
    "bl_nodes_actions_show_warnings": bl_nodes_actions_show_warnings,
    "bl_nodes_actions_command_exit": bl_nodes_actions_command_exit,
    "bl_nodes_actions_new_scene": bl_nodes_actions_new_scene,
    "bl_nodes_actions_start_frame": bl_nodes_actions_start_frame,
    "bl_nodes_action_results": bl_nodes_action_results,
    "bl_nodes_actions_guard": bl_nodes_actions_guard,
    "bl_nodes_actions_solve": bl_nodes_actions_solve,
    "bl_nodes_agent": bl_nodes_agent,
    "bl_nodes_apply_fields": bl_nodes_apply_fields,
    "bl_nodes_coverage": bl_nodes_coverage,
    "bl_nodes_dynamic_wind": bl_nodes_dynamic_wind,
    "bl_nodes_hand_work": bl_nodes_hand_work,
    "bl_sand_faced_warning": bl_sand_faced_warning,
    "bl_wind_faceless_warning": bl_wind_faceless_warning,
    "bl_inflate_sewn_normals": bl_inflate_sewn_normals,
    "bl_nodes_editor": bl_nodes_editor,
    "bl_nodes_examples": bl_nodes_examples,
    "bl_nodes_examples_part2": bl_nodes_examples_part2,
    "bl_nodes_examples_part3": bl_nodes_examples_part3,
    "bl_nodes_examples_part4": bl_nodes_examples_part4,
    "bl_nodes_force": bl_nodes_force,
    "bl_nodes_force_solve": bl_nodes_force_solve,
    "bl_nodes_from_scene": bl_nodes_from_scene,
    "bl_nodes_from_scene_keeps": bl_nodes_from_scene_keeps,
    "bl_nodes_from_scene_unheld": bl_nodes_from_scene_unheld,
    "bl_nodes_built_selection": bl_nodes_built_selection,
    "bl_nodes_connection_port": bl_nodes_connection_port,
    "bl_nodes_fluid_cells": bl_nodes_fluid_cells,
    "bl_nodes_hidden": bl_nodes_hidden,
    "bl_nodes_i18n": bl_nodes_i18n,
    "bl_nodes_scene_revert": bl_nodes_scene_revert,
    "bl_nodes_workflow": bl_nodes_workflow,
    "bl_nodes_graph_tools": bl_nodes_graph_tools,
    "bl_nodes_mcp_edits": bl_nodes_mcp_edits,
    "bl_nodes_held_names": bl_nodes_held_names,
    "bl_nodes_input_values": bl_nodes_input_values,
    "bl_nodes_object_lists": bl_nodes_object_lists,
    "bl_nodes_names": bl_nodes_names,
    "bl_nodes_round_trip": bl_nodes_round_trip,
    "bl_nodes_maps": bl_nodes_maps,
    "bl_nodes_lookups": bl_nodes_lookups,
    "bl_nodes_large_graph": bl_nodes_large_graph,
    "bl_nodes_tooltip_writes": bl_nodes_tooltip_writes,
    "bl_nodes_pin_lookups": bl_nodes_pin_lookups,
    "bl_nodes_repeated_failure": bl_nodes_repeated_failure,
    "bl_nodes_sliced": bl_nodes_sliced,
    "bl_nodes_pin_follow": bl_nodes_pin_follow,
    "bl_nodes_pins": bl_nodes_pins,
    "bl_nodes_from_scene_status": bl_nodes_from_scene_status,
    "bl_nodes_material": bl_nodes_material,
    "bl_nodes_material_reroute": bl_nodes_material_reroute,
    "bl_nodes_muted_output": bl_nodes_muted_output,
    "bl_nodes_status_redraw": bl_nodes_status_redraw,
    "bl_nodes_stitch_line_redraw": bl_nodes_stitch_line_redraw,
    "bl_nodes_weight_map": bl_nodes_weight_map,
    "bl_nodes_tooltips": bl_nodes_tooltips,
    "bl_nodes_widgets": bl_nodes_widgets,
    "bl_nodes_scene_layout": bl_nodes_scene_layout,
    "bl_nodes_undo": bl_nodes_undo,
    "bl_nodes_scene_stale": bl_nodes_scene_stale,
    "bl_nodes_refusals": bl_nodes_refusals,
    "bl_nodes_run_state": bl_nodes_run_state,
    "bl_nodes_tailoring": bl_nodes_tailoring,
    "bl_nodes_tailor_edits": bl_nodes_tailor_edits,
    "bl_mcp_real_solve_bakes": bl_mcp_real_solve_bakes,
    "bl_mcp_real_solve_bakes_part3": bl_mcp_real_solve_bakes_part3,
    "bl_mcp_real_solve_bakes_part2": bl_mcp_real_solve_bakes_part2,
    "bl_mcp_real_solve_jobs": bl_mcp_real_solve_jobs,
    "bl_mcp_bake_across_first_save": bl_mcp_bake_across_first_save,
    "bl_shared_mesh_across_group_types": bl_shared_mesh_across_group_types,
    "bl_shared_mesh_own_shape": bl_shared_mesh_own_shape,
    "bl_mcp_prompts": bl_mcp_prompts,
    "bl_mcp_resources": bl_mcp_resources,
    "bl_mcp_scene_inspection": bl_mcp_scene_inspection,
    "bl_mcp_scene_parameters": bl_mcp_scene_parameters,
    "bl_mcp_statistics": bl_mcp_statistics,
    "bl_mcp_bake_refuses_misfit_cache": bl_mcp_bake_refuses_misfit_cache,
    "bl_mcp_bake_single_frame_pose": bl_mcp_bake_single_frame_pose,
    "bl_mcp_export_keeps_file": bl_mcp_export_keeps_file,
    "bl_capture_refuses_disabled_object": bl_capture_refuses_disabled_object,
    "bl_mcp_streaming_tool_call": bl_mcp_streaming_tool_call,
    "bl_mcp_tool_schema_invariants": bl_mcp_tool_schema_invariants,
    "bl_mcp_ui_element_status": bl_mcp_ui_element_status,
    "bl_mcp_vertex_groups": bl_mcp_vertex_groups,
    "bl_mcp_property_coverage": bl_mcp_property_coverage,
    "bl_addon_reload_handoff": bl_addon_reload_handoff,
    "bl_ftetwild_overrides": bl_ftetwild_overrides,
    "bl_project_rename_resync": bl_project_rename_resync,

    # Tier 1.5: solver intersection feedback, client side. This one runs by
    # injecting a synthetic ServerPolled, so it needs no solver-side fault
    # injection to reach the overlay classification it asserts.
    "bl_violation_overlay_classification": bl_violation_overlay_classification,

    # The ADDON half of the intersection allowances: that the two group
    # checkboxes and the per-pin one reach the built session at all. The
    # rig_intersection_allowances scenario covers what they mean once they
    # get there, and it does not load Blender.
    # It sits after the two entries above because it belongs with the
    # intersection cluster, and below their comment rather than inside it
    # because it drives an ordinary build and reads the session directory:
    # it sets neither of those knobs and injects no ServerPolled.
    "bl_intersection_allowances": bl_intersection_allowances,
    "bl_intersection_allowance_objects": bl_intersection_allowance_objects,
    "bl_intersection_allowance_objects_run": bl_intersection_allowance_objects_run,
    "bl_intersection_allowance_panel_draws": bl_intersection_allowance_panel_draws,

    # The allowances simulated end to end from Blender across every
    # combination of group types: a held object, a falling one, a floor, and
    # whether the falling one ends on the floor. Split by held type (and the
    # same-group, self and narrowed layouts) so the cells spread over shards.
    "bl_intersection_allowance_matrix_shell_held":
        bl_intersection_allowance_matrix_shell_held,
    "bl_intersection_allowance_matrix_shell_held_part7": bl_intersection_allowance_matrix_shell_held_part7,
    "bl_intersection_allowance_matrix_shell_held_part6": bl_intersection_allowance_matrix_shell_held_part6,
    "bl_intersection_allowance_matrix_shell_held_part5": bl_intersection_allowance_matrix_shell_held_part5,
    "bl_intersection_allowance_matrix_shell_held_part4": bl_intersection_allowance_matrix_shell_held_part4,
    "bl_intersection_allowance_matrix_shell_held_part3": bl_intersection_allowance_matrix_shell_held_part3,
    "bl_intersection_allowance_matrix_shell_held_part2": bl_intersection_allowance_matrix_shell_held_part2,
    "bl_intersection_allowance_matrix_solid_held":
        bl_intersection_allowance_matrix_solid_held,
    "bl_intersection_allowance_matrix_solid_held_part7": bl_intersection_allowance_matrix_solid_held_part7,
    "bl_intersection_allowance_matrix_solid_held_part6": bl_intersection_allowance_matrix_solid_held_part6,
    "bl_intersection_allowance_matrix_solid_held_part5": bl_intersection_allowance_matrix_solid_held_part5,
    "bl_intersection_allowance_matrix_solid_held_part4": bl_intersection_allowance_matrix_solid_held_part4,
    "bl_intersection_allowance_matrix_solid_held_part3": bl_intersection_allowance_matrix_solid_held_part3,
    "bl_intersection_allowance_matrix_solid_held_part2": bl_intersection_allowance_matrix_solid_held_part2,
    "bl_intersection_allowance_matrix_static_rest":
        bl_intersection_allowance_matrix_static_rest,
    "bl_intersection_allowance_matrix_static_rest_part6": bl_intersection_allowance_matrix_static_rest_part6,
    "bl_intersection_allowance_matrix_static_rest_part5": bl_intersection_allowance_matrix_static_rest_part5,
    "bl_intersection_allowance_matrix_static_rest_part4": bl_intersection_allowance_matrix_static_rest_part4,
    "bl_intersection_allowance_matrix_static_rest_part3": bl_intersection_allowance_matrix_static_rest_part3,
    "bl_intersection_allowance_matrix_static_rest_part2": bl_intersection_allowance_matrix_static_rest_part2,
    "bl_intersection_allowance_matrix_static_anim":
        bl_intersection_allowance_matrix_static_anim,
    "bl_intersection_allowance_matrix_static_anim_part6": bl_intersection_allowance_matrix_static_anim_part6,
    "bl_intersection_allowance_matrix_static_anim_part5": bl_intersection_allowance_matrix_static_anim_part5,
    "bl_intersection_allowance_matrix_static_anim_part4": bl_intersection_allowance_matrix_static_anim_part4,
    "bl_intersection_allowance_matrix_static_anim_part3": bl_intersection_allowance_matrix_static_anim_part3,
    "bl_intersection_allowance_matrix_static_anim_part2": bl_intersection_allowance_matrix_static_anim_part2,
    "bl_intersection_allowance_matrix_same_group":
        bl_intersection_allowance_matrix_same_group,
    "bl_intersection_allowance_matrix_same_group_part4": bl_intersection_allowance_matrix_same_group_part4,
    "bl_intersection_allowance_matrix_same_group_part3": bl_intersection_allowance_matrix_same_group_part3,
    "bl_intersection_allowance_matrix_same_group_part2": bl_intersection_allowance_matrix_same_group_part2,
    "bl_intersection_allowance_matrix_self":
        bl_intersection_allowance_matrix_self,
    "bl_intersection_allowance_matrix_self_part3": bl_intersection_allowance_matrix_self_part3,
    "bl_intersection_allowance_matrix_self_part2": bl_intersection_allowance_matrix_self_part2,

    "bl_self_intersection_build_reject": bl_self_intersection_build_reject,
    "bl_solid_zero_volume_reject": bl_solid_zero_volume_reject,
    "bl_solid_fix_weight_threshold": bl_solid_fix_weight_threshold,
    "bl_tetgen_solid_build": bl_tetgen_solid_build,
    "bl_real_solid_smoke": bl_real_solid_smoke,
    "bl_ssh_remote_solve": bl_ssh_remote_solve,
    "bl_ssh_remote_solid": bl_ssh_remote_solid,
    "bl_real_shell_drape": bl_real_shell_drape,
    "bl_real_frame_start_drape": bl_real_frame_start_drape,
    "bl_solid_overlap_pin_last_wins": bl_solid_overlap_pin_last_wins,
    "bl_solid_spin_flip_per_pin": bl_solid_spin_flip_per_pin,
    "bl_pin_reorder_and_gating": bl_pin_reorder_and_gating,

    # Copy/paste clipboards (Material Params, Pin Operations).
    "bl_copy_paste_material_params": bl_copy_paste_material_params,
    "bl_copy_paste_pin_ops": bl_copy_paste_pin_ops,
    "bl_copy_paste_cross_type_material": bl_copy_paste_cross_type_material,
    "bl_material_keyframe_animates": bl_material_keyframe_animates,
    "bl_material_lock_guards": bl_material_lock_guards,
    "bl_material_map_animates": bl_material_map_animates,
    "bl_material_map_every_key": bl_material_map_every_key,
    "bl_material_map_refusals": bl_material_map_refusals,
    "bl_material_map_panel_draws": bl_material_map_panel_draws,
    "bl_material_map_sample_ops": bl_material_map_sample_ops,
    "bl_solid_spatial_material_map": bl_solid_spatial_material_map,
    "bl_spatial_material_map": bl_spatial_material_map,
    "bl_material_preset_apply": bl_material_preset_apply,

    # Operator-poll regression for Transfer-during-Run.
    "bl_transfer_disabled_during_run": bl_transfer_disabled_during_run,
    "bl_transfer_skip_delete_when_no_data": bl_transfer_skip_delete_when_no_data,

    # UX progress bars.
    "bl_progress_simulating": bl_progress_simulating,
    "bl_progress_fetching": bl_progress_fetching,

    # Realtime Statistics box.
    "bl_realtime_stats_shown": bl_realtime_stats_shown,

    # Abort-state resolution.
    "bl_abort_resolves": bl_abort_resolves,

    # Clear-Local-Animation stateless enable signal.
    "bl_clear_anim_poll": bl_clear_anim_poll,
    "bl_rod_loose_vertices": bl_rod_loose_vertices,
    "bl_rod_edge_mesh_visible": bl_rod_edge_mesh_visible,
    "bl_repair_dialog_nothing_listed": bl_repair_dialog_nothing_listed,
    "bl_clear_keeps_mesh_animation": bl_clear_keeps_mesh_animation,
    "bl_orphan_curve_playback": bl_orphan_curve_playback,
    "bl_deform_clear_spares_other_sessions": bl_deform_clear_spares_other_sessions,

    # Every MCP message shape, validated on the host against its revision's schema.
    "bl_mcp_schema_conformance": bl_mcp_schema_conformance,
    # MCP routes for every operator and API function, and their round trips.
    "bl_mcp_operator_coverage": bl_mcp_operator_coverage,
    "bl_mcp_panel_actions": bl_mcp_panel_actions,
    "bl_mcp_connected_actions": bl_mcp_connected_actions,
    "bl_mcp_runtime_offline": bl_mcp_runtime_offline,
    "bl_mcp_runtime_connected": bl_mcp_runtime_connected,
    "bl_mcp_connection_outcome": bl_mcp_connection_outcome,
    "bl_mcp_notebook_follows_server": bl_mcp_notebook_follows_server,
    "bl_mcp_fetch_across_events": bl_mcp_fetch_across_events,
    "bl_mcp_fetch_across_server_events": bl_mcp_fetch_across_server_events,
    "bl_mcp_button_parity": bl_mcp_button_parity,
    "bl_mcp_run_control": bl_mcp_run_control,
    "bl_mcp_resolve_report_readback": bl_mcp_resolve_report_readback,
    "bl_mcp_server_killed_mid_job": bl_mcp_server_killed_mid_job,
    "bl_mcp_request_not_taken_up": bl_mcp_request_not_taken_up,
    "bl_mcp_jobs_and_installs": bl_mcp_jobs_and_installs,
    "bl_install_reads_child_output": bl_install_reads_child_output,
    "bl_mcp_runtime_actions": bl_mcp_runtime_actions,
    "bl_mcp_shell_and_connection_info": bl_mcp_shell_and_connection_info,
}


def _platform_supported(mod) -> bool:
    """True if *mod* declares no PLATFORMS attribute, or the current
    ``sys.platform`` matches one of its declared prefixes. Lets a
    scenario opt out of OSes where its connect path doesn't apply
    (e.g. bl_connect_linux_native on macOS/Windows, bl_connect_win_native on
    Linux/macOS)."""
    # A scenario that hands the main thread back to Blender's event loop
    # (``NEEDS_EVENT_LOOP = True``; its driver defines DEFERRED) has nothing
    # to run where there is no event loop. ``PPF_BLENDER_HEADLESS=1`` runs
    # Blender with ``--background``, which the Windows CI leg does, so the
    # scenario is left out of the selection there instead of failing by
    # design.
    if (getattr(mod, "NEEDS_EVENT_LOOP", False)
            and os.environ.get("PPF_BLENDER_HEADLESS") == "1"):
        return False
    plats = getattr(mod, "PLATFORMS", None)
    if plats is None:
        return True
    return any(sys.platform.startswith(p) for p in plats)


# THERE IS NO DEFAULT BACKEND, and an undeclared scenario is an ERROR.
#
# A default would let a scenario be selected for a backend nobody had
# established it against, and the inherited claim would be invisible in the
# scenario's own source. Every scenario names in its ``BACKENDS`` tuple the
# backend it was RUN against, and one that names none is refused at import
# rather than quietly acquiring a claim its author never made.
#
# Nor is there a stand-in backend to default to. Every backend this rig can
# select computes real physics; none of them is a no-op that reports a pass
# without simulating.


# Backends this rig can target. `real` is a backend that computes real physics,
# which is CUDA, Metal or the Rust CPU backend depending on what the tree was
# built for; `runtests` reports which one a run actually used.
SELECTABLE_BACKENDS = ("real",)


class BackendUnavailable(RuntimeError):
    """Raised when a run asks for a backend the rig cannot target.

    Carries the reason in its message so the caller can print it verbatim
    instead of restating it at each call site."""


def resolve_backend(backend: str) -> str:
    """Return *backend* if the rig can target it, else raise.

    This is the single gate on backend NAMES. It exists because argparse
    ``choices=`` answers an unknown backend with "invalid choice", which
    reads as a typo rather than as a name this rig cannot target."""
    if backend not in SELECTABLE_BACKENDS:
        raise BackendUnavailable(
            f"backend {backend!r} is not a backend this rig knows. "
            f"Selectable: {', '.join(SELECTABLE_BACKENDS)}"
        )
    return backend


def backend_unsupported_reason(mod, backend: str) -> str | None:
    """``None`` if *mod* can run against *backend*, else why it cannot.

    A reason, not a bool: a scenario dropped from a selection has to be
    reportable by name, or a suite that lost its backend prints a smaller
    green summary that nobody diffs.

    A scenario that declares NOTHING is refused rather than defaulted. There is
    no default to fall back on, and inventing one here would hand the scenario a
    claim its author never made; see the note above ``SELECTABLE_BACKENDS``."""
    declared = getattr(mod, "BACKENDS", None)
    if declared is None:
        return (
            "declares no BACKENDS. Every scenario must name the backend it was "
            "RUN against, because there is no default: add "
            "``BACKENDS = (\"real\",)`` once it has actually been run."
        )
    declared = tuple(declared)
    if backend in declared:
        return None
    return (
        f"declares BACKENDS={declared!r}, which does not include {backend!r}"
    )


def _backend_supported(mod, backend: str) -> bool:
    """True if *mod* supports the requested solver *backend*."""
    return backend_unsupported_reason(mod, backend) is None


def unrunnable_names(backend: str) -> dict[str, str]:
    """Registered scenarios this platform could host but *backend* cannot,
    mapped to the reason.

    Platform-gated scenarios are NOT in here: a macOS-only scenario on
    Linux is a routing fact that predates any backend, while an entry here
    is coverage the rig has lost."""
    out: dict[str, str] = {}
    for n, m in REGISTRY.items():
        if not _platform_supported(m):
            continue
        reason = backend_unsupported_reason(m, backend)
        if reason is not None:
            out[n] = reason
    return out


def server_only_names(backend: str) -> list[str]:
    """Names of scenarios that don't require Blender. Useful for CI
    runs on hosts without a Blender install.

    ``backend`` is required: there is no default backend to fall back on,
    and inventing one is how a caller ends up selecting a suite it did not
    ask for."""
    return [
        n for n, mod in REGISTRY.items()
        if not getattr(mod, "NEEDS_BLENDER", False)
        and _platform_supported(mod)
        and _backend_supported(mod, backend)
    ]


def get(name: str):
    """Return the scenario module, or None if unknown."""
    return REGISTRY.get(name)


def needs_cpu_build(names: list[str]) -> list[str]:
    """The scenarios among *names* that need a CPU build beside the GPU one.

    ``NEEDS_CPU_BUILD = True`` is for a scenario that compares the two
    builds on one host, and fails by name on a root holding only one. A CI
    leg that runs a share of the set asks this of its share and builds the
    CPU backend only when the answer is not empty, which is a few minutes of
    build saved on every other host. The declaration lives on the scenario
    so the leg never names scenarios itself."""
    return [n for n in names if getattr(REGISTRY.get(n), "NEEDS_CPU_BUILD", False)]


def _on_demand(mod) -> bool:
    """True for a scenario that runs only when it is named.

    ``ON_DEMAND = True`` is for a sweep too long to pay on every run whose
    coverage the default set already samples, such as the full intersection
    allowance matrix. It is left out of the default selection and runs like
    any other scenario when named on the command line or in CI's
    ``scenarios`` input; ``on_demand_names`` lists what was left out, so a
    reader of the log sees it rather than finding it missing."""
    return bool(getattr(mod, "ON_DEMAND", False))


def all_names(backend: str) -> list[str]:
    """Scenario names runnable on this platform against *backend*.

    ``backend`` is REQUIRED and has no default: a default would select
    whatever it happened to name and report that as if it were the suite.
    Callers say what they target, and ``unrunnable_names`` says what that
    costs. On-demand scenarios are not in it; see ``on_demand_names``."""
    return [
        n for n, m in REGISTRY.items()
        if _platform_supported(m) and _backend_supported(m, backend)
        and not _on_demand(m)
    ]


def on_demand_names(backend: str) -> list[str]:
    """Runnable scenarios the default selection leaves out (``ON_DEMAND``)."""
    return [
        n for n, m in REGISTRY.items()
        if _platform_supported(m) and _backend_supported(m, backend)
        and _on_demand(m)
    ]
