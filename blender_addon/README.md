# ZOZO's Contact Solver - Blender Addon

A Blender 5.0+ add-on for physics-based contact simulation. It drives the `ppf-cts-server` Rust binary, local or remote. It sends the scene as CBOR envelopes (`crates/ppf-cts-formats`) and fetches the animation back.

User guide: [`docs/blender_addon`](../docs/blender_addon/index.md). This file maps the source tree.

**Package ID:** `ppf_contact_solver`
**License:** GPL-3.0-or-later
**GitHub:** https://github.com/st-tech/ppf-contact-solver

---

## Architecture Overview

```
blender_addon/
├── __init__.py              # Entry point: register/unregister and file load/save handlers
├── blender_manifest.toml    # Extension metadata and the bundled cbor2 wheels
├── protocol_version.toml    # Protocol version the server must report
├── core/                    # Connection, state machine, encoding, fetch and playback
├── ui/                      # Panels, operators, property groups, viewport overlays
├── nodes/                   # Node interface: node editor, evaluator, Apply and actions
├── ops/                     # Python API and the generated bpy.ops.zozo_contact_solver.*
├── models/                  # Data access helpers and defaults
├── mesh_ops/                # Snap, merge, mesh repair and intersection correction
├── mcp/                     # MCP (Model Context Protocol) HTTP server and tool handlers
├── i18n/                    # Translation catalogs (see i18n/README.md)
├── presets/                 # Bundled material presets (materials.toml)
├── wheels/                  # fetch.py downloads the cbor2 wheels the manifest names
├── debug/                   # CLI tools and the headless test rig
├── tests/                   # Unit tests
├── capture.sh               # Private Blender on a virtual screen, for documentation screenshots
└── launch.sh                # Start Blender with the reload and MCP servers
```

### Registration Order

`i18n` -> `state` -> `main_panel` -> `solver` -> `dynamics` -> `examples` -> `mesh_ops` -> `console` -> `zozo_contact_solver`

Registering also installs file load/save handlers and one-shot timers. It opens no port. You start the reload server (8765) and MCP server (9633); hot reload restarts running ones on their old ports.

### Addon Namespace

All add-on data lives under `scene.zozo_contact_solver`, read with `get_addon_data()` from `models/groups.py`.

---

## Key Concepts

### Object Types and Material Models

| Type | Description | Default Model | Available Models |
|------|------------|---------------|-----------------|
| **SOLID** | Volumetric bodies (default type) | ARAP | ARAP, Stable NeoHookean |
| **SHELL** | Thin surfaces (cloth, fabric) | Baraff-Witkin | Baraff-Witkin, ARAP |
| **ROD** | 1D structures (ropes, wires, hair) | ARAP | ARAP only |
| **STATIC** | Collision objects the solver does not deform | N/A | N/A |
| **PDRD** | Exactly-rigid bodies (Painless Differentiable Rotation Dynamics) | N/A | N/A |
| **SAND** | Granular bodies (loose grain centers) | N/A | N/A |

### Dynamics Groups

Up to 32 groups (`N_MAX_GROUPS`). Each has a type, model, material and contact parameters, objects, pins with operations and an overlay color. Default colors: SOLID red, SHELL green, ROD yellow, STATIC blue, PDRD magenta, SAND tan.

Some group defaults and limits:

| Property | Default | Limits and unit |
|----------|---------|-----------------|
| `solid_density` / `shell_density` / `rod_density` | 100 / 1 / 1 | 0.01 to 10000 (kg/m^3, kg/m^2), 0.000001 to 10000 (kg/m) |
| `solid_young_modulus` / `shell_young_modulus` / `rod_young_modulus` | 500 / 1000 / 10000 | 0.01 to 1e9 |
| `friction` | 0.5 | 0 to 1 |
| `contact_gap_rat` / `contact_offset_rat` | 0.001 / 0 | ratio of each object's bounding box diagonal (the default mode) |
| `contact_gap` / `contact_offset` | 0.001 / 0 | absolute, when `use_group_bounding_box_diagonal` is off |
| `contact_gap_limit_percent` | 25 | 1 to 50, every type but Sand |
| `strain_limit_percent` | 5 | 0 to 100, percent of stretch |
| `bend` | 10 | 0 and up |

Full list: [Material Parameters](../docs/blender_addon/workflow/params/material.md).

### Scene Parameters

| Property | Default | Limits and unit |
|----------|---------|-----------------|
| `step_size` | 0.01 | 0.001 to 0.02 s |
| `min_newton_steps` | 1 | 1 to 64 |
| `frame_count` | 180 | 10 and up |
| `frame_rate` | 60 | 1 and up; `use_scene_fps` takes the scene's FPS instead |
| `gravity` | (0, 0, -9.8) | m/s^2 |
| `wind_strength` | 0 | 0 to 1000 m/s, along `wind_direction` |
| `air_density` | 0.001 | 0 to 0.01 kg/m^3 |
| `air_friction` | 0.2 | 0 to 1 |
| `cg_max_iter` / `cg_tol` | 10000 / 0.001 | 100 to 100000 / 0.00001 to 0.1 |

See [Scene Parameters](../docs/blender_addon/workflow/params/scene.md).

### Pin Operations

| Operation | Parameters | Description |
|-----------|-----------|-------------|
| **EMBEDDED_MOVE** | (none) | Follows the pin's keyframed vertices; added with the first pin keyframe |
| **MOVE_BY** | delta, frame_start, frame_end, transition | Translate the pinned vertices |
| **SPIN** | axis, angular_velocity (deg/s), center mode, frame_start, frame_end, transition | Rotate about an axis |
| **SCALE** | factor, center mode, frame_start, frame_end, transition | Scale about a center |
| **TORQUE** | magnitude (N*m), axis_component (PC1/PC2/PC3), flip, frame_start, frame_end | Rotational force about a principal axis |

SPIN and SCALE center modes:

- CENTROID
- ABSOLUTE: a coordinate
- MAX_TOWARDS: centroid of the vertices furthest in a direction
- VERTEX: one picked vertex

TORQUE cannot be combined with MOVE_BY, SPIN or SCALE.

### Invisible Colliders

A **WALL** is an infinite plane (position, normal). A **SPHERE** has position, radius, `invert` and `hemisphere`. Both take contact gap, friction and keyframes, and are saved in scene profiles.

### Simulation Workflow

1. **Connect** to the solver host (SSH, Docker, or a native connection on the machine Blender runs on)
2. **Start server** there (`ppf-cts-server --port <port>`)
3. **Transfer** the geometry and parameters (`encode_obj` and `encode_param`) and build the scene
4. **Run** (the mesh hash is checked first)
5. **Fetch** the animation back into Blender
6. Optionally **Resume** from a checkpoint, or **Update Params** and run again

### Coordinate System

Blender is Z-up, the solver Y-up: `(x, y, z)` -> `(x, z, -y)`. In `core/transform.py`:

- `_swap_axes`: directions
- `_to_solver`: positions
- `zup_to_yup()`, `world_matrix(obj)`, `inv_world_matrix(obj)`: matrices

Vertices are stored with rotation and scale applied and translation kept separately. Absolute positions are encoded in that space.

### Communication Protocol

- The version string is `PROTOCOL_VERSION`, read from `protocol_version.toml`. The server must report the same one.
- Transport is a TCP socket (tunneled over SSH for remote hosts) with 32 KB chunks.
- A message starts with `TCMD` (a text command of `--key value` pairs, answered in JSON) or `JSON` (a JSON header followed by binary data). Scene uploads use the `upload_atomic` request.
- Mesh and parameter data are CBOR envelopes. The files on disk keep the names `data.pickle` and `param.pickle`.

### Connection Types

| Type | Enum Value | Transport | Requirements |
|------|-----------|-----------|-------------|
| SSH | `CUSTOM` | paramiko | paramiko |
| SSH Command | `COMMAND` | paramiko (parsed from a command string) | paramiko |
| Docker | `DOCKER` | docker-py | docker |
| Docker over SSH | `DOCKER_SSH` | paramiko + docker exec | paramiko |
| Docker over SSH Command | `DOCKER_SSH_COMMAND` | paramiko (parsed) + docker exec | paramiko |
| Windows Native | `WIN_NATIVE` | subprocess | None |
| macOS Native | `MAC_NATIVE` | subprocess (Metal build) | None |
| Linux Native | `LINUX_NATIVE` | subprocess (CUDA, ROCm or CPU build) | None |

Native types run the server on Blender's machine. **Solver Path** is a checkout or unpacked distribution, with one build per backend (`target/cuda/release/`, `target/rocm/release/`, `target/cpu/release/`).

**Compute Device** (GPU / CPU) and **GPU Backend** (Automatic / CUDA / ROCm) pick the build. A remote host is asked once per connection which builds it has. An unservable choice is refused at Start Server.

The retired `Local` connection type in old scenes and profiles becomes this platform's native type.

---

## Module Details

### `core/` - Communication, State and Encoding

An event-driven state machine drives the connection:

- UI, MCP and Python API call `communicator` (`facade.py`), which dispatches events.
- `transitions.py`: pure function from state and event to new state and effects.
- `effect_runner.py`: performs effects on a worker thread and reports events.

| Files | Role |
|-------|------|
| `facade.py`, `client.py` | The `communicator` singleton, and applying fetched frames |
| `engine.py`, `events.py`, `effects.py`, `state.py`, `transitions.py`, `effect_runner.py` | The state machine |
| `backends.py`, `connection.py`, `protocol.py` | Connection backends and the wire protocol |
| `ssh_config.py`, `ssh_command.py`, `remote_shell.py`, `remote_builds.py`, `gpu_devices.py`, `server_kill.py` | Remote hosts, solver builds and GPUs |
| `status.py`, `derived.py` | `RemoteStatus` and classification of server replies |
| `encoder/` | Mesh, parameter, pin, material and scene-animation encoding |
| `pc2.py`, `curve_rod.py`, `hair_curves.py`, `cache_files.py`, `manifest.py`, `session.py` | PointCache2 playback, curve and hair rods, project records |
| `transform.py` | Z-up to Y-up conversion |
| `services.py`, `mutation.py`, `script_api.py` | Logic shared by the panel, MCP and the Python API |
| `profile.py`, `profile_gate.py`, `material_presets.py` | TOML profiles and presets |
| `force_field.py`, `field_eval.py`, `noise.py` | Force fields |
| `fluid_sim.py` | The fluid simulators as Transfer sends them |
| `intersection_correction.py`, `shell_untangle.py` | Intersection correction |
| `stepped.py`, `stepped_op.py`, `sliced_run.py`, `async_op.py`, `frame_pump.py` | Long work run in slices so Blender stays responsive |
| `migrate*.py` | Carrying older `.blend` files forward |
| `reload_server.py` | The debug reload server |

### `ui/` - Panels and Operators

The sidebar panels, in order:

| Panel | Class | File |
|-------|-------|------|
| Backend Communicator | `MAIN_PT_RemotePanel` | `ui/main_panel.py` |
| Solver (with JupyterLab and MCP Settings) | `SOLVER_PT_SolverPanel` (`bl_idname` `SSH_PT_SolverPanel`) | `ui/solver.py` |
| Scene Configuration | `MAIN_PT_SceneConfiguration` | `ui/dynamics/panels.py` |
| Dynamics Groups | `DYNAMICS_PT_Groups` | `ui/dynamics/panels.py` |
| Snap and Merge | `SNAPMERGE_PT_SnapAndMerge` | `ui/dynamics/panels.py` |
| Mesh Repair | `UTILITY_PT_UtilityTools` | `ui/dynamics/panels.py` |
| Examples | `EXAMPLES_PT_Examples` | `ui/examples.py` |
| Contact Solver Setup (node editor) | `NODES_PT_ppf_setup` | `nodes/editor.py` |
| Visualization | `VISUALIZATION_PT_Visualization` | `ui/dynamics/panels.py` |
| Object Statistics | `STATISTICS_PT_Statistics` | `ui/dynamics/statistics.py` |

- Property groups: `ui/state.py` (`SSHState`, `State`, `SceneRoot`), `ui/state_types.py` (collection items), `ui/object_group.py` (`ObjectGroup`).
- Operators sit beside their panel: `ui/connection_ops.py`, `ui/solver.py`, `ui/solver_control_ops.py`, `ui/jupyter_ops.py`, `ui/mcp_ops.py`.
- Also `ui/addon_ops.py` (reload server), `ui/debug_ops.py` (Debug Options), `ui/install_ops.py` (cbor2, Paramiko, Docker) and `ui/dynamics/*_ops.py`.
- Viewport overlays: `ui/dynamics/overlay.py`, `overlay_geometry/`, `overlay_labels.py`.

### `ops/` - Python API and Operators

- `ops/zozo_contact_solver.py` builds one `bpy.ops.zozo_contact_solver.<name>` operator from each MCP handler.
- `ops/api/` is the Python API: `solver`, and the group, pin, curve, collider and scene-parameter proxies.
- `ops/state_ops.py` is `zozo_contact_solver.set`.

See the [Python API](../docs/blender_addon/integrations/python_api.md).

### `models/` and `mesh_ops/`

`models/`:

- `groups.py`: data access
- `defaults.py`: port defaults
- `console.py`: console queue
- rules shared by panel and MCP: material locks and maps, intersection allowances, force field targets

`mesh_ops/`:

- Snap and Merge: `snap_ops.py`, `merge_ops.py`
- Mesh Repair: `cleaning_ops.py`, `utility_ops.py`, `geometry_ref_ops.py`
- Intersection correction: `intersection_ops.py`, `shell_intersection_ops.py`

---

### `mcp/` - Model Context Protocol Server

HTTP server exposing addon functionality as MCP tools for AI/automation integration.

#### `mcp/decorators.py` - Handler Registration System

**Decorators:** `@mcp_handler` (general), `@connection_handler`, `@group_handler`, `@simulation_handler`, `@debug_handler`, `@remote_handler`.

Each decorator:
1. Parses docstring for description and parameter info
2. Generates JSON Schema from type hints (`get_json_schema_type()`)
3. Creates wrapper that validates args (`validate_and_convert_args()`), calls function, formats response
4. Registers in global `_handler_registry` with `{func, schema}`

**Registry access:** `get_handler_registry()`.

**Custom exceptions:** `MCPError` and `ValidationError(MCPError)`.

#### `mcp/http_handler.py`

`MCPRequestHandler(BaseHTTPRequestHandler)` implements MCP Streamable HTTP on one `/mcp` endpoint (else 404). The request's shape selects its era (`protocol.era_of_request`):

- `2026-07-28`, stateless: each `POST /mcp` carries version and capabilities in `params._meta`, mirrored in `MCP-Protocol-Version`, `Mcp-Method`, `Mcp-Name` headers.
  - `GET` and `DELETE` answer 405; a non-`application/json` body answers 415.
  - `subscriptions/listen` opens a long-lived SSE stream (acknowledgment, keep-alives).
- `2025-11-25` / `2025-06-18`, session-bound: `initialize` negotiates one and mints an `Mcp-Session-Id`.
  - An ended session is answered 404.
  - `GET /mcp` opens a keep-alive SSE stream; `DELETE /mcp` ends the session.
  - `ping` answers `{}`; `notifications/cancelled` cancels a call.
- `server/discover` needs no session.
- `tools/call` posts via `post_mcp_task()` and polls `try_get_mcp_result()`. Calls over about a second stream SSE, with `notifications/progress` given a `progressToken`.
- Origin and Host must be localhost / 127.0.0.1 / `::1` (else 403). The bpy-free `mcp/protocol.py` holds versions, error codes and validation.
- CORS headers on all responses.

#### `mcp/task_system.py`

A thread-safe bridge:

1. The HTTP thread calls `post_mcp_task(task_type, args) -> task_id`.
2. A Blender timer calls `process_mcp_tasks()` to run the handlers.
3. The HTTP thread polls `try_get_mcp_result(task_id)`.

`cancel_mcp_task` removes an unstarted call or discards a running result. `orphan_mcp_task` lets an abandoned call run and keeps nothing.

`mcp/listener.py` is one server run. Stop or disabling the add-on closes it. Queued calls are refused with the same error as calls after Stop (-32603, HTTP 503), never `isError`.

#### `mcp/blender_handlers.py`

| Handler | Parameters | Description |
|---------|-----------|-------------|
| `run_python_script` | code: str | Execute arbitrary Python code in Blender with access to bpy, bmesh, and mathutils modules |
| `capture_viewport_image` | filepath: str, max_size: int=800 | Save a picture of the 3D viewport to a file, without what the add-on draws (`save_flow_pictures` has the flow) |
| `create_curve` | name: str, bevel_depth: float=0.0, bevel_resolution: int=2, resolution_u: int=4, dimensions: Literal['3D', '2D']='3D', clear_existing: bool=True | Create a pending curve builder for ROD-scene authoring |
| `add_curve_spline` | name: str, points: list[list[float]], closed: bool=False | Append a Bezier spline to a pending curve builder |
| `set_curve_material` | name: str, spline_index: int, material_name: str, create_if_missing: bool=False | Bind a Blender material to a spline on a pending curve builder |
| `finalize_curve` | name: str | Finalize a pending curve builder, link it to the scene, and return the object |
| `get_ui_element_status` | element_type: Literal['operator', 'property', 'all']='all', element_name: Optional[str]=None, category: Optional[Literal['solver', 'dynamics', 'client', 'debug']]=None | Get status of Blender addon UI elements - poll results for operators, values for properties |
| `get_average_edge_length` | object_name: str | Compute the average edge length of a mesh object |
| `get_object_bounding_box_diagonal` | object_name: str | Compute the bounding box of an object and return the largest diagonal distance |
| `refresh_ui` | - | Refresh all UI areas in Blender to reflect recent changes |

#### `mcp/handlers/` - Categorized Handlers

One file per panel area. Parameters, units and refusals are in `tools/list` or the [MCP Tool Reference](../docs/blender_addon/integrations/mcp_reference.rst). `addon_host_tests/_mcp_docs_agree_.py` checks this list.

**connection.py** (20 handlers): Connect: `connect`, `connect_ssh`, `connect_docker`, `connect_linux_native`, `connect_win_native`, `connect_mac_native`, `disconnect`. Server: `start_remote_server`, `stop_remote_server`, `is_remote_server_running`, `get_remote_status`, `update_remote_status`, `get_connection_info`, `force_terminate_server`. GPU, settings, builds: `list_solver_gpus`, `refresh_solver_gpus`, `set_solver_gpu`, `get_connection_settings`, `set_connection_settings`, `list_solver_builds`.

**console.py** (5 handlers): `get_console_lines`, `get_latest_error`, `show_console`, `set_console_log_path`, `set_console_max_lines`.

**debug.py** (16 handlers): Data, shell, git: `debug_data_send`, `debug_data_receive`, `execute_server_command`, `execute_shell_command`, `get_shell_command_result`, `git_pull_remote`, `git_pull_local`, `compile_project`. Builds, render, logs, results: `debug_transfer_without_build`, `build_remote_scene`, `run_uuid_migration`, `render_animation`, `stop_render_animation`, `get_render_animation_status`, `get_debug_operation_results`, `delete_log_file`.

**dyn_params.py** (9 handlers): `add_dynamic_param`, `remove_dynamic_param`, `list_dynamic_params`, `add_dynamic_param_keyframe`, `remove_dynamic_param_keyframe`, `set_collider_properties`, `add_collider_keyframe`, `remove_collider_keyframe`, `list_collider_keyframes`.

**examples.py** (2 handlers): `list_examples`, `populate_example`.

**flow_view.py** (4 handlers): `get_flow_view_settings`, `set_flow_view_settings`, `look_at_flow_slice`, `save_flow_pictures`.

**force_field.py** (4 handlers): `get_force_field_settings`, `set_force_field_settings`, `check_force_field_script`, `set_force_field_targets`.

**fluid_sim.py** (10 handlers): `list_fluid_sims`, `get_fluid_grid`, `add_fluid_sim`, `set_fluid_sim`, `remove_fluid_sim`, `set_fluid_emitter`, `add_air_nozzle`, `aim_air_nozzle`, `resize_air_nozzle`, `remove_fluid_emitter`.

**group.py** (34 handlers): Groups: `create_group`, `delete_group`, `delete_all_groups`, `duplicate_group`, `rename_group`, `get_group`, `get_active_groups`, `set_group_type`, `set_group_overlay_color`. Objects and bake: `add_objects_to_group`, `remove_object_from_group`, `remove_all_objects_from_group`, `get_group_objects`, `set_object_included`, `set_object_refine_in_passes`, `rename_group_object`, `bake_group_animation`, `bake_group_single_frame`, `set_intersection_allowance_objects`. Pins and vertices: `list_vertex_groups`, `get_object_vertices`, `select_pin_vertices`, `create_vertex_group`, `add_pin_vertex_group`, `remove_pin_vertex_group`, `list_pins`, `rename_pin_vertex_group`, `move_pin_vertex_group`. Material: `get_group_material_properties`, `set_group_material_properties`, `set_group_material_locks`, `make_cloth`, `make_body`, `dismiss_removed_pins_note`.

**jupyter.py** (2 handlers): `export_jupyter_notebook`, `delete_jupyter_notebook`.

**material_keyframes.py** (6 handlers): `list_group_material_keyframes`, `set_group_material_keyframe`, `remove_group_material_keyframe`, `list_scene_keyframes`, `set_scene_keyframe`, `remove_scene_keyframe`.

**material_maps.py** (6 handlers): `add_material_map`, `set_material_map`, `remove_material_map`, `list_material_maps`, `add_material_map_sample`, `remove_material_map_sample`.

**mesh_cleaning.py** (13 handlers): Scan and repair: `scan_meshes`, `get_mesh_scan_reports`, `merge_by_distance`, `remove_loose_vertices`, `dissolve_degenerate_faces`, `delete_duplicate_faces`. Triangles and normals: `triangulate_for_solver`, `recalculate_normals_outside`, `symmetric_triangulate`, `triangulate_degenerate_faces`. Intersections: `resolve_intersections`, `resolve_all_intersections`, `get_resolve_intersections_report`.

**nodes.py** (21 handlers): Read: `list_node_types`, `get_node_type`, `list_node_graphs`, `get_node_graph`. Edit: `create_node_graph`, `delete_node_graph`, `rename_node_graph`, `set_node_graph`, `edit_node_graph`, `set_node_graph_auto_apply`, `node_graph_from_scene`, `detach_node_graph`. Maps: `list_map_recipes`, `get_node_maps`, `show_node_map`. Apply and run: `check_node_graph`, `apply_node_graph`, `run_node_actions`, `stop_node_actions`, `get_node_actions_status`, `select_node_objects`.

**object_ops.py** (47 handlers): Pins: `set_pin_settings`, `refresh_full_pin_state`, `add_pin_operation`, `remove_pin_operation`, `set_pin_operation`, `move_pin_operation`, `list_pin_operations`, `clear_pin_operations`, `add_pin_keyframe`, `delete_pin_keyframes`. Static: `add_static_op`, `remove_static_op`, `set_static_op`, `move_static_op`, `list_static_ops`, `clear_static_ops`. Object settings: `set_pdrd_hinge`, `set_object_locks`, `set_bend_reference`, `set_bend_reference_shape_key`, `set_bend_reference_shape_key_mix`, `set_rest_shape_source`, `set_grain_angle`. Velocity: `add_velocity_keyframe`, `remove_velocity_keyframe`, `set_velocity_keyframe`, `list_velocity_keyframes`, `clear_velocity_keyframes`. Collision windows: `set_use_collision_windows`, `add_collision_window`, `remove_collision_window`, `set_collision_window`, `list_collision_windows`, `clear_collision_windows`. Capture: `capture_static_deformation`, `clear_static_deformation`, `get_static_deformation_status`, `capture_pin_deformation`, `clear_pin_deformation`, `get_pin_deformation_status`. Other: `set_object_tet_settings`, `detect_isolated_static_vertices`, `remove_isolated_static_vertices`, `convert_to_particle_mesh`, `recapture_all_deformations`, `clear_all_deformations`, `set_pin_animation`.

**presets.py** (12 handlers): Presets and profiles: `list_material_presets`, `apply_material_preset`, `list_profiles`, `save_profile`, `load_profile`, `clear_profile_path`. Copy and paste: `copy_material_parameters`, `paste_material_parameters`, `copy_pin_operations`, `paste_pin_operations`, `copy_velocity_keyframes`, `paste_velocity_keyframes`.

**previews.py** (2 handlers): `get_viewport_previews`, `set_viewport_preview`.

**remote.py** (10 handlers): `abort_operation`, `install_paramiko`, `install_docker`, `set_scene_parameters`, `get_scene_parameters`, `set_save_checkpoint_frames`, `clear_save_checkpoint_frames`, `list_save_checkpoint_frames`, `install_cbor2`, `get_install_status`.

**scene.py** (19 handlers): Scene and colliders: `clear_solver`, `get_scene_info`, `set_current_frame`, `add_invisible_wall`, `add_invisible_sphere`, `list_invisible_colliders`, `remove_invisible_collider`, `clear_invisible_colliders`. Merges: `add_merge_pair`, `remove_merge_pair`, `list_merge_pairs`, `clear_merge_pairs`, `snap_to_vertices`, `set_merge_pair_properties`, `resnap_merge_pair`. Bake and view: `bake_all_animation`, `bake_all_single_frame`, `get_visualization_settings`, `set_visualization_settings`.

**seam.py** (34 handlers): Tailoring seams: `get_edge_run`, `sew_seam`, `list_seams`, `update_seam`, `remove_seam`, `rebuild_seams`, `suggest_seams`, `bring_pieces_together`, `arrange_on`, `add_finished_view`, `remove_finished_view`, `fasten`, `sew_trimming`, `unfasten`, `list_fastened`, `topstitch`, `bar_tack`, `buttonhole`, `turn_edge`, `list_turned_edges`, `tack`, `remove_tack`, `list_tacks`, `hold_edge`, `release_edge`, `list_held_edges`, `start_from_frame`, `back_to_first_start`, `set_fold_lines`, `list_fold_lines`, `flatten_to_pattern`, `list_finished_views`, `select_seam`, `select_fold_lines`.

**angle_maps.py** (5 handlers): Rest angle maps of a shell: `add_rest_angle_map`, `set_rest_angle_map`, `key_rest_angle_map`, `remove_rest_angle_map`, `list_rest_angle_maps`.

**refine.py** (2 handlers): refined shell meshes: `refine_shells`, `restore_original_meshes`.

**stitch_lines.py** (5 handlers): Lines of thread on a shell: `add_stitch_line`, `set_stitch_line`, `remove_stitch_line`, `list_stitch_lines`, `select_stitch_line`.

**simulation.py** (24 handlers): Run: `check_start_pose`, `transfer_data`, `run_simulation`, `resume_simulation`, `resume_simulation_from`, `terminate_simulation`, `kill_other_solvers`, `save_and_quit_simulation`, `update_params`, `delete_remote_data`. Results: `fetch_animation`, `clear_local_animation`, `get_fetch_status`, `list_checkpoint_frames`, `export_usd`, `export_alembic`. Abort, jobs, cache: `abort_bake`, `abort_static_deformation_capture`, `abort_pin_deformation_capture`, `abort_resolve_intersections`, `get_modal_job_status`, `get_cache_status`, `remove_stale_caches`, `migrate_pc2_cache`.

**statistics.py** (4 handlers): `list_statistics_objects`, `get_object_statistics`, `get_object_statistics_series`, `export_statistics_csv`.

---

### Python Dependencies

- cbor2 is bundled: `wheels/fetch.py` downloads the manifest's wheels, and Blender installs them.
- Paramiko and Docker-Py install from the Backend Communicator panel, when needed, into Blender's user `scripts/addons/modules`.

---

## Python Scripting API

```python
from bl_ext.user_default.ppf_contact_solver.ops.api import solver

# Scene parameters
solver.param.frame_count = 180
solver.param.frame_rate = 60
solver.param.gravity = (0, 0, -9.8)
solver.param.step_size = 0.001

# Create and configure groups
cloth = solver.create_group("Cloth", "SHELL")
cloth.add("Shirt", "Pants")
cloth.param.shell_density = 0.5
cloth.param.shell_young_modulus = 50.0
cloth.param.friction = 0.3
cloth.param.bend = 0.5
cloth.set_overlay_color(0, 0.75, 0, 0.75)

body = solver.create_group("Body", "STATIC")
body.add("Mannequin")

# Pin operations. The vertex groups must exist on the object.
pin = cloth.create_pin("Shirt", "ShoulderPins")
pin.spin(axis=[0, 0, 1], angular_velocity=360, frame_start=1, frame_end=60)
pin.unpin(frame=90)

# Center mode options for spin/scale:
pin3 = cloth.create_pin("Shirt", "HemPins")
pin3.scale(factor=0.5, center_direction=(0, 0, -1), frame_start=1, frame_end=60)  # MAX_TOWARDS
pin3.spin(axis=[0, 1, 0], angular_velocity=180, center_vertex=42)  # VERTEX mode

pin2 = cloth.create_pin("Shirt", "CollarPins")
pin2.move_by(delta=[0, 0, 0.5], frame_start=30, frame_end=60, transition="SMOOTH")

# Dynamic scene parameters (keyframeable)
# Flip gravity at frame 60 (hold initial value, then change)
solver.param.dyn("gravity").time(60).hold().time(61).change((0, 0, 9.8))

# Start wind at frame 30
solver.param.dyn("wind").time(30).hold().time(31).change((0, 1, 0), strength=5.0)

# Dynamic air drag
solver.param.dyn("air_density").time(100).change(0.005)

# Remove a dynamic param
solver.param.dyn("gravity").clear()

# Invisible colliders
solver.add_wall([0, 0, 0], [0, 0, 1]).param.friction = 0.5
solver.add_sphere([0, 0, 0], 0.98).invert().hemisphere()
solver.add_sphere([0, 0, 0], 1.0).time(60).hold().time(61).radius(0.5)
solver.clear_invisible_colliders()

# Snap and merge
solver.snap("Shirt", "Mannequin")
solver.add_merge_pair("Shirt", "Mannequin")

# Reset everything
solver.clear()

# Any other attribute is an operator of the add-on: solver.<name>(...) calls
# bpy.ops.zozo_contact_solver.<name>(...)
```

---

## Development

### Hot Reload

Start the reload server (8765) under **Debug Options**, or use `blender_addon/launch.sh`. Then:

```bash
python blender_addon/debug/main.py status                    # Check the reload and MCP ports
python blender_addon/debug/main.py reload                    # Hot-reload the add-on
python blender_addon/debug/main.py full-reload               # Reload after PropertyGroup changes
python blender_addon/debug/main.py exec "print(bpy.app.version_string)"
python blender_addon/debug/main.py start-mcp --port 9633
python blender_addon/debug/main.py tools                     # List MCP tools (--json for JSON)
python blender_addon/debug/main.py call run_python_script '{"code": "print(1+1)"}'
python blender_addon/debug/main.py scene
python blender_addon/debug/main.py resources
```

`--host` and `--mcp-port` go before the subcommand. See [Hot Reload](../docs/blender_addon/debug/hot_reload.md), [Profiling](../docs/blender_addon/debug/profiling.md) (`debug/perf.py`) and [`debug/README.md`](debug/README.md).

### TOML Profiles

Connection, scene, material and pin profiles are TOML files of named entries. See [Connection](../docs/blender_addon/connections/profiles.md), [Scene](../docs/blender_addon/workflow/params/scene.md#scene-profiles) and [Material Profiles](../docs/blender_addon/workflow/params/material.md#material-profiles).
