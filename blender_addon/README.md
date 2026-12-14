# ZOZO's Contact Solver - Blender Addon

A Blender 5.0+ addon for physics-based contact simulation. Spawns the `ppf-cts-server` Rust binary (locally or on a remote host) and talks to it as a subprocess over TCP, transferring scene geometry and material parameters as CBOR envelopes (schema in `crates/ppf-cts-formats`), driving simulations, and fetching animation results back into Blender.

**Package ID:** `ppf_contact_solver`
**License:** GPL-3.0-or-later
**GitHub:** https://github.com/st-tech/ppf-contact-solver

---

## Architecture Overview

```
blender_addon/
├── __init__.py              # Entry point: register/unregister, reload server, group migration
├── blender_manifest.toml    # Blender extension metadata (schema 1.0.0)
├── debug/                   # CLI tools for MCP/debug interaction (not part of addon)
│   ├── __init__.py          # Package docstring
│   ├── client.py            # Transport + control primitives
│   ├── output.py            # Shared response-printing helpers
│   ├── main.py              # General CLI (status, tools, call, exec, reload, ...)
│   └── perf.py              # Profiler CLI (enable, disable, reset, report, sample)
├── example_profile.toml     # Connection profile presets (SSH, Docker, native)
├── example_material_profile.toml  # Material presets (Flag, Cotton, Silk, Denim, Rubber, Steel, Rope, Static)
├── example_scene_profile.toml     # Scene presets (Default, Windy, HighRes, SlowMotion, ZeroGravity)
├── core/                    # Communication, encoding, protocol, utilities
│   ├── transform.py         # Coordinate transforms (Z-up ↔ Y-up): _swap_axes, world_matrix, etc.
│   ├── encoder/             # Data serialization (mesh, params, pins, dynamics)
│   └── ...
├── ui/                      # Blender panels, operators, property groups
│   ├── state.py             # State/SSHState/SceneRoot PropertyGroups, registration
│   ├── state_types.py       # Collection-item PropertyGroups (keyframes, colliders, pins, etc.)
│   ├── object_group.py      # ObjectGroup PropertyGroup (material params, overlays)
│   └── dynamics/            # Scene config, group/pin management, overlay rendering
│       ├── overlay.py           # Draw callbacks, cache management, registration
│       ├── overlay_geometry.py  # Geometry generation, GPU batch building
│       └── overlay_labels.py    # Text/label rendering (blf)
├── ops/                     # High-level API, dynamic operator generation
├── models/                  # Data access helpers, defaults, console
│   ├── collection_utils.py  # Shared helpers: keyframe sorting, index safety, unique naming
│   └── ...
├── mesh_ops/                # Snap and merge operators
├── mcp/                     # MCP (Model Context Protocol) HTTP server + handlers
│   └── handlers/            # Categorized handler submodules
└── lib/                     # Vendored dependencies (paramiko, invoke, cryptography, etc.)
```

### Registration Order

`state` -> `main_panel` -> `solver` -> `dynamics` -> `mesh_ops` -> `console` -> `zozo_contact_solver`

On register, `__init__.py` also:
1. Starts a `ReloadServer` (TCP port 8765) for hot-reload during development
2. Schedules a 1-second timer to clean up group UUIDs and normalize group names

Unregistration is reversed. MCP server cleanup (`cleanup_mcp_server()`) happens before component unregistration.

### Addon Namespace

All addon data lives under `scene.zozo_contact_solver`, accessed via `get_addon_data()` from `models/groups.py`. The namespace constant is `_ADDON_NAMESPACE = "zozo_contact_solver"`.

---

## Key Concepts

### Object Types and Material Models

| Type | Description | Default Model | Available Models |
|------|------------|---------------|-----------------|
| **SHELL** | Thin surfaces (cloth, fabric) | Baraff-Witkin | Baraff-Witkin, Stable NeoHookean, ARAP |
| **SOLID** | Volumetric bodies | ARAP | Stable NeoHookean, ARAP |
| **ROD** | 1D structures (ropes, wires) | ARAP | ARAP only |
| **STATIC** | Non-deforming collision objects | N/A | N/A |
| **PDRD** | Exactly-rigid bodies (Painless Differentiable Rotation Dynamics) | N/A | N/A |
| **SAND** | Granular / sand bodies | N/A | N/A |

### Dynamics Groups

Up to 32 groups (`object_group_0` through `object_group_31`, constant `N_MAX_GROUPS = 32`). Each group has:
- Object type and material model selection
- Material parameters: density, Young's modulus, Poisson ratio, friction, bend stiffness, anisotropic shrink (X/Y) for shells, uniform shrink for solids, strain limit, inflate pressure, stitch stiffness, initial velocity
- Contact parameters: contact_gap, contact_offset (absolute, or a ratio of each assigned object's own bounding box diagonal), and for every type but Sand a local gap limit that caps the gap at a percentage of the room between mesh neighbors
- Assigned Blender mesh objects (with per-object inclusion toggle)
- Pin vertex groups, each with a list of operations (MOVE_BY, SPIN, SCALE, TORQUE, EMBEDDED_MOVE)
- Overlay visualization: color, wireframe, pin spheres, operation previews

Default overlay colors by type: SOLID = red (0.75,0,0), SHELL = green (0,0.75,0), ROD = yellow (0.75,0.75,0), STATIC = blue (0,0,0.75), PDRD = magenta (0.75,0,0.75), SAND = tan (0.75,0.375,0).

### Pin Operations

Each pin vertex group can have multiple operations:

| Operation | Parameters | Description |
|-----------|-----------|-------------|
| **EMBEDDED_MOVE** | (n/a) | Keyframe-based vertex movement; auto-added on first `MakePinKeyframe`. |
| **MOVE_BY** | delta (XYZ), frame_start, frame_end, transition | Translate vertices by delta over time range |
| **SPIN** | axis (XYZ), angular_velocity (deg/s), center mode (CENTROID/ABSOLUTE/MAX_TOWARDS/VERTEX), frame_start, frame_end, transition | Rotate around axis. Center mode determines the pivot point. |
| **SCALE** | factor, center mode (CENTROID/ABSOLUTE/MAX_TOWARDS/VERTEX), frame_start, frame_end, transition | Scale from center point. Center mode determines the pivot point. |
| **TORQUE** | magnitude (N*m), axis_component (PC1/PC2/PC3), torque_flip, frame_start, frame_end | Rotational force around PCA-computed axis |

**Center Modes** (for SPIN and SCALE):

| Mode | Description | Properties |
|------|-------------|------------|
| **CENTROID** | Compute center from vertex positions at runtime | (none) |
| **ABSOLUTE** | Use fixed coordinate | `spin_center`/`scale_center` (XYZ). "Pick from Selected" button sets from edit-mode selection. |
| **MAX_TOWARDS** | Centroid of vertices furthest in a direction | `spin_center_direction`/`scale_center_direction` (XYZ). `show_max_towards_spin`/`show_max_towards_scale` toggles overlay. |
| **VERTEX** | Single vertex picked in Edit Mode | `spin_center_vertex`/`scale_center_vertex` (int index). "Pick Vertex" button. `show_vertex_spin`/`show_vertex_scale` toggles overlay. |

Constraint: TORQUE cannot mix with MOVE_BY/SPIN/SCALE (can mix with EMBEDDED_MOVE).

### Invisible Colliders

Parametric collision boundaries that constrain simulation geometry without being rendered. Two types:

| Type | Parameters | Description |
|------|-----------|-------------|
| **WALL** | position (XYZ), normal (XYZ) | Infinite plane. Objects must stay on the normal-facing side. |
| **SPHERE** | position (XYZ), radius | Sphere boundary. Options: `invert` (collision on inside), `hemisphere` (bowl shape, top half open). |

Both support: `contact_gap`, `friction`, and animation keyframes (position changes, radius changes for spheres) with hold for step functions. Saved/loaded as part of scene profiles. Encoded into the param CBOR envelope (saved on disk as `param.pickle` for back-compat) under the `"invisible_colliders"` key. The decoder, the in-process Python `frontend` package running inside `ppf-cts-server`, creates `Wall`/`Sphere` objects via the frontend API before scene build.

### Simulation Workflow

1. **Connect** to the solver host (SSH, Docker, or a native connection on the machine Blender runs on)
2. **Start server** on remote (`ppf-cts-server --port <port>`)
3. **Transfer** mesh geometry and parameters (`encode_obj` + `encode_param`, CBOR envelopes per `crates/ppf-cts-formats`)
4. **Build** solver data structures
5. **Run** simulation (validates mesh hash first)
6. **Fetch** animation frames back to Blender (downloads `map.pickle`, `surface_map.pickle`, `vert_N.bin`)
7. Optionally **resume** or update parameters mid-simulation

### Coordinate System

Blender uses Z-up; the solver uses Y-up. Conversion: `(x, y, z)` -> `[x, z, -y]`.

Functions (all in `core/transform.py`, re-exported by `core/utils.py` and `core/encoder/__init__.py`): `_swap_axes(v)` for directions only, `_to_solver(v)` for positions (axis swap: `[x, z, -y]`), `_normalize_and_scale(direction, strength)`, `zup_to_yup()` returns 4x4 matrix `[[1,0,0,0],[0,0,1,0],[0,-1,0,0],[0,0,0,1]]`, `world_matrix(obj)` = `zup_to_yup @ obj.matrix_world`, `inv_world_matrix(obj)`.

**Solver space convention:** The solver stores vertices in untranslated space (rotation+scale only), with object translation stored separately as displacement. All encoded absolute positions (pin animation, operation centers, centroids) must be in this untranslated space. Use `world_matrix().to_3x3().to_4x4()` for vertex-derived positions, or subtract `world_matrix().to_translation()` from `_to_solver()` results for global coordinates.

### Communication Protocol

- Protocol version: defined by `PROTOCOL_VERSION` in `core/protocol.py`; the server must report the same string or the handshake fails. The current value is intentionally not duplicated here.
- Transport: TCP socket with chunked binary transfer (default chunk size 32KB)
- Headers: `TCMD` (text command query), `BDAT` (binary data, unused), `JSON` (JSON-prefixed binary)
- Data serialization: CBOR envelopes for mesh/param data, with the schema defined in `crates/ppf-cts-formats` (`envelope.rs` + `kinds/`); the addon emits them via `core/encoder/cbor_encode.py` and `ppf-cts-server` decodes them. On-disk filenames stay `data.pickle` / `param.pickle` for back-compat with existing project layouts.
- Status polling: `send_query(args)` sends flattened `--key value` text, receives JSON response
- Data send: JSON header + raw binary chunks, waits for `"OK\n"` confirmation
- Data receive: JSON header, then JSON metadata `{size: int}`, then binary chunks

### Connection Types

| Type | Enum Value | Transport | Requirements |
|------|-----------|-----------|-------------|
| SSH | `CUSTOM` | paramiko SSHClient | paramiko |
| SSH Command | `COMMAND` | paramiko (parsed from command string) | paramiko |
| Docker | `DOCKER` | docker-py | docker |
| Docker over SSH | `DOCKER_SSH` | paramiko + docker exec | paramiko |
| Docker over SSH Command | `DOCKER_SSH_COMMAND` | paramiko (parsed) + docker exec | paramiko |
| Windows Native | `WIN_NATIVE` | subprocess (auto-detects Python/CUDA) | None |
| macOS Native | `MAC_NATIVE` | subprocess (Metal build on this machine) | None |
| Linux Native | `LINUX_NATIVE` | subprocess (CUDA, ROCm, or CPU build on this machine) | None |

The three native types reach a server on the machine Blender runs on and start it themselves. Each takes a **Solver Path**, either a repo checkout (`target/release/`) or an unpacked distribution, which carries one directory per backend (`target/cuda/release/`, `target/rocm/release/`, `target/cpu/release/`), each holding a `.ppf-backend` marker naming what it was built with. The scene properties are `win_native_path`, `mac_native_path`, and `linux_native_path`.

Enum slot 0, the retired `LOCAL` type, is never reused: Blender stores the item number in the `.blend`. A scene saved with it is moved onto this platform's native type by `core/migrate_renames.py` `migrate_retired_connection()`, which carries the saved `local_path` onto the native path field, and `core/profile.py` does the same for a profile file that names `Local` or carries a `local_path` key.

**Compute Device** (GPU / CPU) and **GPU Backend** (Automatic / CUDA / ROCm) apply to every type, and both name which build directory under the root the server is started from. A native connection reads those directories off this machine's filesystem, so the panel draws the rows before connecting. A remote connection cannot: `core/remote_builds.py` asks the solver host once per connection which directories under the root hold a server and what each marker says, so the rows appear after connecting, and the Refresh button beside the GPU dropdown re-reads both the GPU list and the build listing. A selection the host cannot serve is refused by name at Start Server.

---

## Module Details

### `core/` - Communication & Encoding

#### `client.py` - Central Communicator

**Singleton:** `communicator = Communicator()` (module-level instance)

The `Communicator` class manages all remote operations in a background daemon thread. It uses 5 domain-specific `RLock`s (alphabetical acquire order to prevent deadlocks): `animation`, `connection`, `data`, `status`, `task`.

**Connection methods** (each dispatches a `ConnectRequested` event; `core/effect_runner.py` opens the connection on its worker thread):
- `connect_ssh(host, port, username, key_path, path, container=None, server_port=9090, keepalive_interval=30, proxy_jump=None, device="GPU", gpu_backend="AUTO")`
- `connect_docker(container, path, server_port=9090, device="GPU", gpu_backend="AUTO")`
- `connect_win_native(path, port=9090, device="GPU", gpu_backend="AUTO")` - auto-detects dev vs bundle layout for Python/CUDA paths
- `connect_mac_native(path, port=9090, device="GPU")`
- `connect_linux_native(path, port=9090, device="GPU", gpu_backend="AUTO")`
- `disconnect()` - dispatches to type-specific disconnect

`device` and `gpu_backend` are accepted on every type, remote ones included. They select the build directory the server is launched from, and they are applied at Start Server rather than at connect.

**Solver control:**
- `build()` - queries `{"request": "build"}`
- `run(context)` - clears fetched frames, queries `{"request": "start"}`
- `resume(context)` - queries `{"request": "resume"}`
- `fetch(context)` - downloads `map.pickle`, `surface_map.pickle`, then `vert_N.bin` per frame
- `terminate()` - queries `{"request": "terminate"}`, polls until not running
- `save_and_quit()` - queries `{"request": "save_and_quit"}`
- `abort()` - sets interrupt flag, clears animation frames

**Server lifecycle:**
- `start_server()` - on a remote type, writes a shell script that exports `CARGO_TARGET_DIR` for the resolved build directory and runs `nohup <resolved>/ppf-cts-server --port <port>`, then polls `progress.log` for the `SERVER_READY` marker and for a socket the client can reach (16s timeout). The three natives spawn the server as a child process instead, since there is no shell on the other side of them, and wait on the same 16s bound
- `stop_server()` - runs `pkill -f ppf-cts-server`, polls until stopped

**Data transfer** (both use `open_server_channel()` from protocol.py for SSH/socket abstraction):
- `data_send(remote_path, data, message)` - native: direct file write; remote: socket with `socket_data_send()`
- `data_receive(remote_path, message)` - native: direct file read; remote: socket with `socket_data_receive()`

**Effect processing:** `core/transitions.py` decides what to do and `core/effect_runner.py` does it, with I/O effects handed to a daemon worker thread that dispatches result events back into the engine queue. A connection request carries a `backend_type` of `ssh`, `docker`, `win_native`, `mac_native`, or `linux_native`, which `core/backends.py` `create_backend()` turns into the matching backend object.

**Status update (`_update_status`):** Maps server response status strings to `RemoteStatus` enum. Auto-fetches latest animation frame during simulation. Detects simulation completion, failure, and protocol version mismatch.

**Animation application:** `apply_animation()` (module-level) pops one frame at a time, writes vertex/CV data to PC2 files. Frame numbering is anchored on the solve's starting frame `S` (`resolve_start_frame()`, the Starting Frame param; 1 by default): Blender frames `S..S+N-1` map to remote frames 0..N-1 (PC2 index = blender_frame - S). MESH_CACHE modifier uses `frame_start=float(S)` and is moved to first modifier position. Curves use `frame_change_post` handler with `frame_idx = current - S`. Encoder sends `frames = N-1` so remote produces `vert_0.bin..vert_(N-1).bin`; the count carries no offset, since the solver runs from t=0 and knows nothing about a starting frame. `frame_end` is set to the latest fetched Blender frame as frames arrive. Snap overlay reads PC2 files directly (no depsgraph access).

**File change monitoring:** Disconnects automatically if the Blender file path changes.

#### `protocol.py` - Wire Protocol

**Constants:** `PROTOCOL_VERSION` (string, see source of truth in this file), `HEADER_TEXT_CMD = b"TCMD"`, `HEADER_BINARY_DATA = b"BDAT"`, `HEADER_JSON_DATA = b"JSON"`, `DEFAULT_CHUNK_SIZE = 32 * 1024`

**Functions:**
- `open_server_channel(connection)` - factory that returns a connected socket (native/docker) or SSH channel depending on connection type; used by `send_query`, `_data_send`, `_data_receive`
- `format_traffic(bytes_per_second) -> str` - formats as "B/s", "KB/s", or "MB/s"
- `exec_command(command, connection, shell=False, cwd=None) -> {exit_code, stdout[], stderr[]}` - dispatches to SSH channel / Docker exec_run / subprocess based on connection type
- `send_query(args, connection, project_name, chunk_size) -> (response_dict, server_running)` - sends `TCMD` + flattened args, reads JSON response via `open_server_channel`
- `socket_data_send(sock, request_data, data, chunk_size, progress_callback, interrupt_callback, bps_calculator)` - sends `JSON` header + binary chunks, waits for "OK"
- `socket_data_receive(sock, request_data, chunk_size, progress_callback, interrupt_callback, bps_calculator) -> bytes` - sends `JSON` header, reads metadata `{size}`, then binary chunks

#### `status.py` - State Enums & Dataclasses

**RemoteStatus enum values:** DISCONNECTED, CONNECTING, WAITING_FOR_DATA, WAITING_FOR_BUILD, SERVER_NOT_RUNNING, SERVER_LAUNCHING, STOPPING_SERVER, PROTOCOL_VERSION_MISMATCH, BUILDING, SIMULATION_IN_PROGRESS, FETCHING, APPLYING_DOWNLOADED_ANIM, DATA_SENDING, DATA_RECEIVING, EXECUTING_COMMAND, SAVING_IN_PROGRESS, READY, RESUMABLE, STARTING_SOLVER, SIMULATION_FAILED, ERROR, ABORTING, UNKNOWN.

Methods: `in_progress()` (7 states), `abortable()` (4 states), `ready()` (not in 4 error states), `icon` property (maps to Blender icon names).

**Dataclasses:**
- `ConnectionInfo` - type, current_directory, remote_root, instance, server_running, container, thread, server_thread, server_port
- `CommunicatorInfo` - status, message, error, server_error, response, progress (0-1), traffic
- `CommunicatorLocks` - task, status, connection, animation, data (all RLock)
- `AnimationData` - map (object->vertex mapping), frame (list of (frame_num, vertices)), surface_map, total_frames, applied_frames
- `BytesPerSecondCalculator` - sliding window (3s) throughput calculator

#### `transform.py` - Coordinate Transforms

All Blender (Z-up) to solver (Y-up) coordinate conversion functions, consolidated in one module:
- `_swap_axes(v) -> [x, z, -y]` - direction-only conversion (no scaling). Use for gravity, wind, spin axis, normals.
- `_to_solver(v) -> [x, z, -y]` - position conversion (axis swap only). Use for absolute coordinates, deltas.
- `_normalize_and_scale(direction, strength) -> list[float]` - normalize and scale a direction vector
- `zup_to_yup() -> Matrix` - 4x4 coordinate system transform matrix
- `world_matrix(obj) -> Matrix` - combined `zup_to_yup @ obj.matrix_world`
- `inv_world_matrix(obj) -> Matrix` - inverse of world_matrix

Re-exported by `core/utils.py` (matrix functions) and `core/encoder/__init__.py` (vector functions) for backward compatibility.

#### `encoder/` - Data Serialization

**`encode_obj(context) -> bytes`** (CBOR envelope, schema `crates/ppf-cts-formats`): Per active group, per included object:
- ROD: edges array only
- Others: extract to NumPy, apply world transform, triangulate (faces + UV)
- Detects stitch edges (loose edges not in any face) -> `(Ind[#,4], W[#,4])` format: a source vertex and a target point weighted over three vertices
- STATIC objects: samples the world transform at every solve frame (`transform_animation`), or ships a captured deformation cache
- Other objects: collects pin vertex indices

**`encode_param(context) -> bytes`** (CBOR envelope, schema `crates/ppf-cts-formats`): Dict with keys:
- `scene`: dt, min-newton-steps, air-density, air-friction, gravity[3], wind[3], frames, fps, csrmat-max-nnz, isotropic-air-friction, auto-save, line-search-max-t, constraint-ghat, cg-max-iter, cg-tol, include-face-mass, disable-contact, inactive-momentum, stitch-stiffness
- `group`: list of (params_dict, object_names) per group. Params: model, density, young-mod, poiss-rat, friction, contact-gap, contact-offset, contact-gap-limit (solid, shell, rod), bend, shrink (solid), shrink-x, shrink-y, strain-limit, pressure, length-factor, velocity
- `pin_config`: {obj_name: {vertex_idx: {unpin_time, pull_strength, operations[], embedded_move_index, pin_anim, pin_group_id}}}
- `merge_pairs`: [(object_a, object_b, stitch_stiffness), ...]
- `dyn_param` (optional): dict mapping solver key to list of `(time_seconds, value_list, is_hold)` tuples. Keys: `"gravity"`, `"wind"`, `"air-density"`, `"air-friction"`, `"isotropic-air-friction"`. Only present when dynamic parameters with >1 keyframe exist. Encoded by `_encode_dyn_params()`. Vectors are coordinate-converted (Z-up to Y-up), wind is direction*strength combined. The decoder (`frontend/_decoder_.py`) reads this key and applies via `session.param.dyn(key).time(t).hold()` or `.change(v)`.
- `invisible_colliders` (optional): dict with `"walls"` and `"spheres"` lists. Each wall: `{position, normal, contact_gap, friction, keyframes: [{time, position}]}`. Each sphere: `{position, radius, hemisphere, invert, contact_gap, friction, keyframes: [{time, position, radius}]}`. Encoded by `_encode_invisible_colliders()`. The decoder creates `Wall`/`Sphere` objects via `scene.add.invisible.wall()` / `.sphere()` before `scene.build()`.

**Other functions:**
- `compute_mesh_hash(context) -> dict` - topology hash per group for validation
- `compute_average_edge_length(group) -> float`
- `compute_object_bounding_box_diagonal(obj) -> float`
- `detect_stitch_edges(mesh) -> (Ind, W) | None`

#### `connection.py` - Connection Backends

- `connect_ssh(host, port, username, key_path, path, container, keepalive_interval, server_port, exec_fn) -> ConnectionInfo` - uses paramiko SSHClient with compress=True, validates Docker container if specified
- `connect_docker(container, path, server_port) -> ConnectionInfo` - uses docker.from_env(), starts container if not running
- `connect_win_native(root, port, device="GPU", project_name="", gpu_backend="AUTO") -> (ConnectionInfo, None)` - auto-detects dev layout (`build-win-native/python/`) vs bundle layout (`root/python/`), sets PATH/PYTHONPATH/CUDA_PATH. Connecting does not start the server; Start Server does, which is what lets a device and a GPU be picked in between
- `connect_mac_native(root, port, device="GPU", project_name="") -> (ConnectionInfo, None)`
- `connect_linux_native(root, port, device="GPU", project_name="", gpu_backend="AUTO") -> (ConnectionInfo, None)`
- `win_native_server_binary(root, device, gpu_backend, probe)` / `mac_native_server_binary(...)` / `linux_native_server_binary(...)` - the `ppf-cts-server` under a native root for that selection, or `None`. A directory is a valid root exactly when this returns a path, so the spawn path and the panel's validity label share one answer. `resolve_win_native_root(selected)`, `resolve_mac_native_root(selected)` and `resolve_linux_native_root(selected)` walk up from a subdirectory the artist picked; `native_path_check(backend_type, root, device, gpu_backend)` returns the refusal text, naming the folder, the device it holds instead, or the GPU backends it does hold
- `remote_server_binary(root, listing, device, gpu_backend)`, `remote_target_dir(server_binary)`, `remote_not_found_message(root, listing, device, gpu_backend)` - the same resolution rule applied to the listing `core/remote_builds.py` took from the solver host, used by the remote launch

#### `async_op.py` - Modal Operator Base

**`AsyncOperator(Operator)`**: Base for timer-based modal operators.
- Abstract: `is_complete() -> bool`
- Optional: `on_complete(context)`, `on_timeout(context)`, `timeout: float = 60.0`
- `auto_redraw: bool = False` - when True, calls `redraw_all_areas()` on each timer tick (eliminates manual modal overrides for progress display)
- Timer interval: `get_timer_wait_time()` (0.25s)

**`Pipeline`**: Multi-stage pipeline with list of `(name, start_fn, is_complete_fn)` tuples. Auto-advances between stages.

#### `utils.py` - Utility Functions

- `get_category_name() -> "ZOZO's Contact Solver"`
- `get_timer_wait_time() -> 0.25`
- `redraw_all_areas(context)` - tags all screen areas for redraw
- `parse_vertex_index(data_path) -> int | None` - extracts vertex index from fcurve data path like `"vertices[42].co"`
- `get_id_fcurves(id_block) -> list` - the F-curves animating one ID, read from the action slot it is assigned (one action can hold a slot per ID; never the first or every channel bag). `id_fcurve_bags`, `slot_fcurve_bags` and `remove_id_fcurves(id_block, doomed)` are the other slot-scoped helpers
- `get_vertices_in_group(obj, vg) -> list[int]`
- `set_linear_interpolation(id_block)` - sets the keyframe points animating *id_block* (its own slot) to LINEAR
- `get_moving_vertex_indices(obj, exclude=None) -> list[int]` - vertices with animation keyframes
- `get_pin_vertex_indices(obj, context, frame=None) -> list[int]` - pinned vertices excluding pull pins and pins with movement operations; respects pin_duration
- `get_animation(obj, context) -> (frames, verts)` - per-frame world-space vertex positions for STATIC objects
- Re-exports from `transform.py`: `zup_to_yup`, `world_matrix`, `inv_world_matrix`

#### `animation.py` - Keyframe Management

- `save_pin_keyframes(context)` - saves all fcurves for pinned vertices to `state.saved_pin_keyframes` collection for restoration
- `clear_animation_data(context, move_to_frame=True)` - removes simulation keyframes while preserving pinned vertex animation; restores from saved keyframes

#### `profile.py` - TOML Profile System

Mapping dicts: `PROFILE_TYPE_MAP` (8 connection types), `_RETIRED_PROFILE_TYPES` / `_RETIRED_PROFILE_KEYS` (a `Local` type and a `local_path` key land on this platform's native), `_SSH_STATE_FIELDS` (11 fields), `_SCENE_PARAM_FIELDS` (21 fields), `_MATERIAL_PARAM_FIELDS` (24 fields), `_OP_FIELDS` (20 fields).

Functions: `load_profiles(path) -> dict`, `get_profile_names(path) -> list[str]`, `apply_profile(profile, ssh_state) -> bool`, `read_connection_profile(ssh_state) -> dict`, `apply_scene_profile(profile, state) -> bool`, `read_scene_profile(state) -> dict`, `apply_material_profile(profile, object_group) -> bool`, `read_material_profile(object_group, include_pins=False) -> dict`, `read_pin_operations(pin_item) -> dict`, `apply_pin_operations(profile, pin_item)`, `save_profile_entry(path, entry_name, data)`.

#### Other Core Files

- **`reload_server.py`**: `ReloadServer` class - TCP server on port 8765. Commands: `"reload"` (disables addon, invalidates modules from sys.modules, re-enables), `"execute"` (exec arbitrary Python), `"start_mcp"` (starts MCP server). Module functions: `start_reload_server(port)`, `stop_reload_server()`, `trigger_reload_now()`.
- **`module.py`**: `get_install_target()` returns Blender's user `scripts/addons/modules/` dir. `import_module(name)` resolves via `importlib.import_module`. `install_module(packages)` does an async pip install (`--target` = the install target) on a background thread.
- **`ssh_config.py`**: `resolve_ssh_config(host, default_port=22) -> SSHConfigEntry` - parses `~/.ssh/config` with Include/glob support, first-match semantics. `resolve_jump_chain(spec) -> list[SSHConfigEntry]` turns a `ProxyJump` spec into the hops to tunnel through, ordered outward from this machine, each hop resolved through the config in turn (`none` gives an empty chain; a malformed spec or a jump loop raises). `split_host_spec(spec, allow_port=True)` splits `[user@]host[:port]`.
- **`ssh_command.py`**: `parse_ssh_command(command) -> SSHCommand` reads an `ssh ...` command line: destination (plus the `ssh://` URI form), `-p`, `-i`, `-l`, `-J`, and `-o Port=/IdentityFile=/User=/ProxyJump=`. Options are matched against ssh's own option list so each one consumes its argument; an unknown option, a missing argument, or an unbalanced quote raises ValueError, and a command with no destination returns `host=None`.
- **`numpy_mesh_utils.py`**: `mesh_vertex_positions(mesh)`, `loop_triangle_indices(mesh)`, `loop_triangulate_mesh(mesh)`. NumPy helpers used by `encoder/mesh.py` to triangulate tri/quad/N-gon meshes via Blender's `loop_triangles` (the exact viewport tessellation) and match per-triangle UVs.
- **`curve_rod.py`**: `sample_curve(obj, world_matrix) -> (verts, edges, params_data)` samples Bezier/NURBS/Poly curves into rod vertices. Bezier uses one sample per CP (edge length = CP spacing); NURBS samples each arc at four `t` values because NURBS CPs are off-curve. `build_fit_cache(obj) -> (cache_list, params_data)` precomputes per-spline data once per fetch; `apply_fit_cached(sim_pos, cache_entry)` writes simulated positions back into Blender's CV layout per frame (identity write for Bezier, weighted-pseudoinverse matmul for NURBS, slice for POLY). `map_cp_pins_to_sampled(obj, cp_indices)` maps global CP pin indices to sampled-vertex indices for the encoder.

---

### `ui/` - User Interface

#### `ui/state.py`, `ui/state_types.py`, `ui/object_group.py` - PropertyGroup Definitions

State is split across three files for maintainability:
- **`state_types.py`**: Collection-item PropertyGroups (`FetchedFrameItem`, `SavedPinKeyframePoint`, `SavedPinFCurve`, `SavedPinGroup`, `MergePairItem`, `DynParamKeyframe`, `DynParamItem`, `InvisibleColliderKeyframe`, `InvisibleColliderItem`, `AssignedObject`, `PinOperation`, `PinVertexGroupItem`)
- **`object_group.py`**: `ObjectGroup` PropertyGroup with all material/overlay/pin properties and profile callbacks
- **`state.py`**: `SSHState`, `State`, `SceneRoot` PropertyGroups, registration, and re-exports from the other two files for backward compatibility (all `from ..state import X` imports continue to work)

**SSHState PropertyGroup:**

| Property | Type | Default | Description |
|----------|------|---------|-------------|
| `profile_path` | StringProperty (FILE_PATH) | "" | TOML connection profile file |
| `profile_selection` | EnumProperty (dynamic) | - | Selected profile from file |
| `host` | StringProperty | "" | SSH host |
| `port` | IntProperty | 22 | SSH port |
| `username` | StringProperty | "" | SSH username |
| `key_path` | StringProperty (FILE_PATH) | "~/.ssh/id_ed25519" or "~/.ssh/id_rsa" | SSH key |
| `docker_path` | StringProperty | "/root/ppf-contact-solver" | Container working path, where the published image puts the solver |
| `server_type` | EnumProperty | "CUSTOM" | CUSTOM/COMMAND/DOCKER/DOCKER_SSH/DOCKER_SSH_COMMAND/WIN_NATIVE/MAC_NATIVE/LINUX_NATIVE |
| `command` | StringProperty | "ssh -p xxx root@zzz" | SSH command string |
| `container` | StringProperty | "ppf-contact-solver" | Docker container name, as the README `docker run --name` creates it |
| `ssh_remote_path` | StringProperty | "" | Remote solver path |
| `win_native_path` | StringProperty (DIR_PATH) | "" | Windows solver root |
| `mac_native_path` | StringProperty (DIR_PATH) | "" | macOS solver root |
| `linux_native_path` | StringProperty (DIR_PATH) | "" | Linux solver root: a repo checkout or an unpacked distribution |
| `native_device` | EnumProperty | "GPU" | GPU/CPU, which build the server runs. Read for every connection type, native and remote |
| `native_gpu_backend` | EnumProperty | "AUTO" | AUTO/CUDA/ROCM, which accelerator to run where the root holds more than one GPU build |
| `docker_port` | IntProperty | 9090 | Server port (min 1024, max 65535) |

**State PropertyGroup (scene-level simulation parameters):**

| Property | Type | Default | Description |
|----------|------|---------|-------------|
| `step_size` | FloatProperty | 0.001 | Simulation step size (0.001-0.01) |
| `min_newton_steps` | IntProperty | 1 | Minimum Newton iterations (1-64) |
| `air_density` | FloatProperty | 0.001 | Air density kg/m^3 (0-0.01) |
| `air_friction` | FloatProperty | 0.2 | Air friction ratio (0-1) |
| `gravity_3d` | FloatVectorProperty (XYZ) | (0, 0, -9.8) | Gravity m/s^2 |
| `wind_direction` | FloatVectorProperty (XYZ) | (0, 0, 0) | Wind direction |
| `wind_strength` | FloatProperty | 0.0 | Wind strength m/s (0-1000) |
| `frame_count` | IntProperty | 180 | Simulation frames (min 10) |
| `frame_rate` | IntProperty | 60 | FPS (min 24) |
| `inactive_momentum_frames` | IntProperty | 0 | Frames with inactive momentum (0-600) |
| `line_search_max_t` | FloatProperty | 1.25 | CCD line search factor (0.1-10) |
| `constraint_ghat` | FloatProperty | 0.001 | Barrier gap distance (0.0001-0.1) |
| `cg_max_iter` | IntProperty | 10000 | PCG max iterations (100-100000) |
| `cg_tol` | FloatProperty | 0.001 | PCG tolerance (0.0001-0.1) |
| `include_face_mass` | BoolProperty | False | Include shell mass for solids |
| `disable_contact` | BoolProperty | False | Disable contact detection |
| `vertex_air_damp` | FloatProperty | 0.0 | Vertex air damping (0-1) |
| `auto_save` | BoolProperty | False | Auto-save simulation state |
| `auto_save_interval` | IntProperty | 10 | Auto-save interval (min 1) |
| `project_name` | StringProperty | "unnamed" | Project name |
| `mcp_port` | IntProperty | 9633 | MCP server port |
| `reload_port` | IntProperty | 8765 | Reload server port |
| `mesh_hash_json` | StringProperty | "{}" | Mesh topology hash JSON |
| `mesh_hash_validated` | BoolProperty | False | Hash validated this session |
| `use_scene_fps` | BoolProperty | False | Run the sim at the Blender scene's FPS instead of the `frame_rate` field |

Collections: `fetched_frame` (FetchedFrameItem), `saved_pin_keyframes` (SavedPinGroup), `merge_pairs` (MergePairItem), `dyn_params` (DynParamItem), `invisible_colliders` (InvisibleColliderItem).

**ObjectGroup PropertyGroup (per-group material and config):**

| Property | Type | Default | Description |
|----------|------|---------|-------------|
| `active` | BoolProperty | False | Group is active |
| `name` | StringProperty | "" | Group name (empty shows "Group N") |
| `uuid` | StringProperty | "" | Unique identifier |
| `object_type` | EnumProperty | "SOLID" | SOLID/SHELL/ROD/STATIC/PDRD/SAND |
| `solid_model` | EnumProperty | "ARAP" | STABLE_NEOHOOKEAN/ARAP |
| `shell_model` | EnumProperty | "BARAFF_WITKIN" | STABLE_NEOHOOKEAN/ARAP/BARAFF_WITKIN |
| `rod_model` | EnumProperty | "ARAP" | ARAP only |
| `solid_density` | FloatProperty | 100.0 | kg/m^3 |
| `shell_density` | FloatProperty | 1.0 | kg/m^2 |
| `rod_density` | FloatProperty | 1.0 | kg/m |
| `solid_young_modulus` | FloatProperty | 500.0 | Pa (0-10M) |
| `shell_young_modulus` | FloatProperty | 1000.0 | Pa (0-10M) |
| `rod_young_modulus` | FloatProperty | 10000.0 | Pa (0-10M) |
| `solid_poisson_ratio` | FloatProperty | 0.35 | 0-0.4999 |
| `shell_poisson_ratio` | FloatProperty | 0.35 | 0-0.4999 |
| `friction` | FloatProperty | 0.5 | 0-1 |
| `contact_gap` | FloatProperty | 0.001 | Absolute gap |
| `contact_offset` | FloatProperty | 0.0 | Absolute offset |
| `use_group_bounding_box_diagonal` | BoolProperty | True | Use ratio-based contact, sized per object |
| `contact_gap_rat` | FloatProperty | 0.001 | Ratio of each object's own bbox diagonal |
| `contact_offset_rat` | FloatProperty | 0.0 | Ratio of each object's own bbox diagonal |
| `contact_gap_limit_percent` | FloatProperty | 25.0 | Cap on the gap, percent (1-50) of the room between mesh neighbors (all types but Sand) |
| `enable_strain_limit` | BoolProperty | False | Shell strain limit |
| `strain_limit_percent` | FloatProperty | 5.0 | Shell strain limit, percent of stretch (5.0 = 5%) |
| `enable_inflate` | BoolProperty | False | Shell inflation pressure |
| `inflate_pressure` | FloatProperty | 0.0 | Pressure along face normals (Pa) |
| `enable_soft_constraint` | BoolProperty | False | Static: hold the collider with springs instead of pinning it exactly |
| `soft_constraint_stiffness` | FloatProperty | 10.0 | Static: spring stiffness holding each collider vertex to its animated position (must be > 0) |
| `bend` | FloatProperty | 100.0 | Bend stiffness (0-100) |
| `shrink_x` | FloatProperty | 1.0 | Anisotropic scale factor X (min 0.1; <1 shrinks, >1 extends) |
| `shrink_y` | FloatProperty | 1.0 | Anisotropic scale factor Y (min 0.1; <1 shrinks, >1 extends) |
| `shrink` | FloatProperty | 1.0 | Uniform scale factor for solids (min 0.1; <1 shrinks, >1 extends) |
| `stitch_stiffness` | FloatProperty | 1.0 | Direct stiffness factor for the stitch force (scales the stitch gradient/Hessian; no normalization) |
| `color` | FloatVectorProperty (COLOR, 4) | per-type default | RGBA overlay color |

Collections: `assigned_objects` (AssignedObject with name + included toggle), `pin_vertex_groups` (PinVertexGroupItem with operations CollectionProperty).

**PinVertexGroupItem:** `name` (format `[ObjectName][VertexGroupName]`), `included`, `use_pin_duration`, `pin_duration` (frames), `use_pull`, `pull_strength`, `operations` (CollectionProperty of PinOperation), `operations_index`.

**PinOperation:** `op_type` (EMBEDDED_MOVE/MOVE_BY/SPIN/SCALE/TORQUE), `delta` (XYZ), `spin_axis` (XYZ), `spin_angular_velocity` (deg/s, default 360), `spin_center` (XYZ), `spin_center_mode` (CENTROID/ABSOLUTE/MAX_TOWARDS/VERTEX), `spin_center_vertex` (int, default -1), `spin_center_direction` (XYZ), `show_max_towards_spin` (bool), `show_vertex_spin` (bool), `scale_factor`, `scale_center` (XYZ), `scale_center_mode` (CENTROID/ABSOLUTE/MAX_TOWARDS/VERTEX), `scale_center_vertex` (int, default -1), `scale_center_direction` (XYZ), `show_max_towards_scale` (bool), `show_vertex_scale` (bool), `torque_axis_component` (PC1/PC2/PC3), `torque_magnitude` (N*m), `torque_flip`, `frame_start`, `frame_end`, `transition` (LINEAR/SMOOTH), `show_overlay`.

**MergePairItem:** `object_a`, `object_b`, `cross_stitch_json` (HIDDEN, stores explicit stitch anchor data), `stitch_stiffness` (default 1.0), `show_stitch` (bool, default True).

**DynParamKeyframe:** `frame` (int, min 1), `gravity_value` (XYZ, default (0,0,-9.8)), `wind_direction_value` (XYZ), `wind_strength_value` (float), `scalar_value` (float), `use_hold` (bool; when true, holds previous keyframe value, creating a step function).

**DynParamItem:** `param_type` (enum: GRAVITY/WIND/AIR_DENSITY/AIR_FRICTION/VERTEX_AIR_DAMP), `keyframes` (CollectionProperty of DynParamKeyframe), `keyframes_index`. First keyframe (frame 1) always exists and reads from global State params at encode time.

**InvisibleColliderKeyframe:** `frame` (int, min 1), `position` (XYZ), `radius` (float, sphere only), `use_hold` (bool; holds previous value).

**InvisibleColliderItem:** `collider_type` (WALL/SPHERE), `name` (auto-generated), `position` (XYZ), `normal` (XYZ, wall only), `radius` (float, sphere only), `hemisphere` (bool), `invert` (bool), `contact_gap` (float), `friction` (float), `keyframes` (CollectionProperty of InvisibleColliderKeyframe). First keyframe reads from base properties at encode time.

**AddonData (root):** `state` (State), `ssh_state` (SSHState), `object_group_0` through `object_group_31` (ObjectGroup).

#### `ui/main_panel.py` - Main Panel

Panel `MAIN_PT_RemotePanel` in VIEW_3D sidebar. Displays:
- Module installation prompts (Paramiko for SSH, Docker-Py for Docker)
- Profile management row (Open/Clear/Reload/Save)
- Server type selection with conditional property display per type
- Project name, docker_port (if applicable)
- Connect/Disconnect and StartServer/StopServer buttons
- Status display with progress bar, traffic, error messages
- UpdateStatus, ShowConsole, debug_mode toggle
- Hardware info and statistics collapsibles (when connected/running)
- MCP Settings (start/stop, port), JupyterLab (export/open/delete)
- Debug section: shell commands, data transfer tests, git operations, reload server

#### `ui/solver.py` - Solver Panel & Operators

Defines `TransferRequestMixin` (used by `DEBUG_OT_TransferWithoutBuild`) with a `request_delete` method that issues the wire `{"request": "delete"}`. `SOLVER_OT_Transfer` does NOT use it: Transfer is upload-only and leaves cached artifacts (tetrahedralization, BVH, mesh caches) intact; a separate `SOLVER_OT_DeleteRemoteData` operator is the dedicated wipe button.

Panel `SSH_PT_SolverPanel`. Key operators:

| Operator | bl_idname | Timeout | Description |
|----------|-----------|---------|-------------|
| Transfer | `solver.transfer` | 300s | Upload data.pickle + param.pickle atomically; preserves remote caches |
| Run | `solver.run` | 86400s (24h) | Validates mesh hash, clears animation, starts simulation |
| Resume | `solver.resume` | 86400s | Resumes from a saved checkpoint |
| UpdateParams | `solver.update_params` | 120s | Re-sends parameters and rebuilds |
| ClearAnimation | `solver.clear_animation` | - | Clears simulation keyframes, preserves pin keyframes |
| FetchData | `solver.fetch_remote_data` | 600s | Downloads animation, validates mesh hash |
| DeleteRemoteData | `solver.delete_remote_data` | 60s | Queries `{"request": "delete"}` |
| KillOtherSolvers | `solver.kill_other_solvers` | - | Queries `{"request": "kill_other_solvers"}`; offered while the server reports `other_solvers` > 0 |

**Mesh hash validation:** Before Run and Fetch, `compute_mesh_hash()` is compared against stored hash to detect topology changes since last transfer.

#### `ui/connection_ops.py` - Connection Operators

| Operator | bl_idname | Description |
|----------|-----------|-------------|
| Connect | `ssh.run_command` | Modal operator, stays alive for connection lifetime. Parses COMMAND type for host/port/username/key_path from SSH command string. Timeout 60s before connection. |
| Disconnect | `ssh.disconnect` | Calls `com.disconnect()` |
| Abort | `ssh.abort` | Calls `com.abort()` |
| StartServer | `ssh.start_server` | AsyncOperator, timeout 60s |
| StopServer | `ssh.stop_server` | AsyncOperator, timeout 60s |
| OpenProfile | `ssh.open_profile` | File browser for TOML |
| ClearProfile | `ssh.clear_profile` | Clears loaded profile |
| ReloadProfile | `ssh.reload_profile` | Re-applies current profile |
| SaveProfile | `ssh.save_profile` | Saves current settings to TOML |

#### `ui/solver_control_ops.py`

- `solver.show_console` - opens console window
- `solver.terminate` - terminates simulation
- `solver.save_quit` - save and quit gracefully
- `solver.update_status` - refreshes server status

#### `ui/debug_ops.py`

- `debug.execute_server` (AsyncOperator, 60s) - runs server script
- `debug.execute_shell` - shell command on remote
- `debug.data_send` / `debug.data_receive` (AsyncOperator, 300s) - data transfer tests
- `debug.git_pull` / `debug.git_pull_local` - git operations
- `debug.compile` - `cargo build --release` on remote
- `debug.delete_log` - delete log file
- `wm.open_github_link` - opens GitHub in browser

#### `ui/install_ops.py`

- `ssh.install_paramiko` (AsyncOperator, 120s) - installs paramiko to lib/
- `ssh.install_docker` (AsyncOperator, 120s) - installs docker-py to lib/

#### `ui/jupyter_ops.py`

- `solver.jupyter_export` - creates notebook via Jupyter REST API (GET /lab for XSRF token, PUT /api/contents/)
- `solver.jupyter_open` - opens notebook URL in browser
- `solver.jupyter_delete` - deletes notebook via DELETE /api/contents/

#### `ui/mcp_ops.py`

- `mcp.start_server` - starts MCP server with automatic port fallback (tries port to port+9)
- `mcp.stop_server` - stops MCP server

#### `ui/addon_ops.py`

- `addon.start_reload_server` / `addon.stop_reload_server` / `addon.trigger_reload`

#### `ui/console.py`

Registers persistent Blender timer that calls `console.process_messages()` and `process_mcp_tasks()` at `get_timer_wait_time()` interval.

---

### `ui/dynamics/` - Scene & Group Configuration

#### `ui/dynamics/panels.py` - Main Configuration Panels

**Panel `MAIN_PT_SceneConfiguration`** (bl_idname `SSH_PT_ObjectGroupsManager`):

All parameters shown directly (no outer collapsible box):
1. **Profile row**: Open/Clear/Reload/Save scene profile buttons
2. **Basic params**: frame_rate, frame_count, step_size, min_newton_steps, air_density, air_friction, gravity_3d (with preview toggle), inactive_momentum_frames (enabled only when SHELL groups exist)
3. **Wind** (collapsible, FORCE_WIND icon): wind_direction (with preview toggle), wind_strength
4. **Advanced Params** (collapsible, PREFERENCES icon): vertex_air_damp, auto_save/interval, line_search_max_t, constraint_ghat, cg_max_iter, cg_tol, include_face_mass, disable_contact
5. **Dynamic Parameters** (collapsible, TIME icon): UIList of enabled dynamic params with Add dropdown/Remove. Keyframe UIList with type-specific editor. Hold checkbox for step functions. First keyframe reads from global values.
6. **Invisible Colliders** (collapsible, GHOST_ENABLED icon): UIList of walls/spheres with Add dropdown/Remove. Properties box (position, normal/radius, invert, hemisphere, contact_gap, friction). Keyframe UIList for animated colliders with Hold support. Saved/loaded as part of scene profile.

**Panel `DYNAMICS_PT_Groups`**: Standalone panel for dynamics group management. Create/DeleteAll buttons, then per-group boxes:
- Header: name, type icon (MESH_CUBE=SOLID, SURFACE_DATA=SHELL, CURVE_DATA=ROD, FREEZE=STATIC), duplicate button
- Group settings: name, object_type, overlay color, assigned objects list, add/remove buttons
- Bake buttons: Bake Animation, Bake Single Frame
- Pins section: vertex group dropdown, add/remove/create, pin list, overlay controls, pin item properties (duration, pull), copy/paste operations, operation list with type-specific parameter panels
- Stats: per-object vertex/face counts
- Material Params: copy/paste, profile management, type-specific parameter display

**Panel `SNAPMERGE_PT_SnapAndMerge`** (default closed): Object A/B dropdowns with snap button, merge pairs list with remove button. Stitch stiffness shown for every supported soft-stitch pair (shell-shell, shell-solid, rod-shell, rod-solid, rod-rod, solid-solid). Missing frames warning shown below Clear Animation when remote has unfetched frames (hidden during simulation).

#### `ui/dynamics/utils.py` - Shared Dynamics Helpers

- `get_group_from_index(scene, group_index) -> ObjectGroup | None` - returns active group at slot index, or None
- `reset_object_display(obj)` - resets object color to white (the wireframe overlays are left alone)
- `cleanup_pin_vertex_groups_for_object(group, object_uuid)` - removes pin references for a specific object (by UUID)

#### `ui/dynamics/group_ops.py` - Group Operators

| Operator | bl_idname | Description |
|----------|-----------|-------------|
| CreateGroup | `object.create_group` | Finds available slot, resets to defaults, generates UUID |
| DeleteGroup | `object.delete_group` | Resets object colors to white, calls reset_to_defaults() |
| DuplicateGroup | `object.duplicate_group` | Copies material params only (not objects/pins), increments name |
| DeleteAllGroups | `object.delete_all_groups` | Iterates all 32 slots, resets each |
| AddObjectsToGroup | `object.add_objects_to_group` | Validates MESH type, prevents duplicate assignment, sets wireframe |
| RemoveObjectFromGroup | `object.remove_object_from_group` | Resets color, cleans up pin references |

**Persistent handler:** `_cleanup_deleted_objects` runs on `depsgraph_update_post` to remove stale references from assigned_objects, pin_vertex_groups, and merge_pairs when objects are deleted.

#### `ui/dynamics/dyn_param_ops.py` - Dynamic Parameter Operators

| Operator | bl_idname | Description |
|----------|-----------|-------------|
| AddDynParam | `scene.add_dyn_param` | Adds dynamic parameter via enum dropdown (GRAVITY/WIND/AIR_DENSITY/AIR_FRICTION/VERTEX_AIR_DAMP). Rejects duplicates. Creates initial frame-1 keyframe. |
| RemoveDynParam | `scene.remove_dyn_param` | Removes selected dynamic parameter |
| AddDynParamKeyframe | `scene.add_dyn_param_keyframe` | Adds keyframe at current scene frame. Rejects duplicate frames. Initializes values from global params. Sorts by frame. |
| RemoveDynParamKeyframe | `scene.remove_dyn_param_keyframe` | Removes selected keyframe. Cannot remove initial (index 0) keyframe. |

#### `ui/dynamics/invisible_collider_ops.py` - Invisible Collider Operators

| Operator | bl_idname | Description |
|----------|-----------|-------------|
| AddInvisibleCollider | `scene.add_invisible_collider` | Adds wall or sphere via enum dropdown. Auto-names ("Wall 1", "Sphere 2"). Creates initial frame-1 keyframe. |
| RemoveInvisibleCollider | `scene.remove_invisible_collider` | Removes selected collider |
| AddColliderKeyframe | `scene.add_collider_keyframe` | Adds keyframe at current scene frame. Copies base position/radius. Sorts by frame. |
| RemoveColliderKeyframe | `scene.remove_collider_keyframe` | Removes selected keyframe. Cannot remove initial (index 0). |

#### `ui/dynamics/pin_ops.py` - Pin Operators

| Operator | bl_idname | Description |
|----------|-----------|-------------|
| CreatePinVertexGroup | `object.create_pin_vertex_group` | Creates vertex group from EDIT mode selection, prompts for name |
| AddPinVertexGroup | `object.add_pin_vertex_group` | Adds existing vertex group from dropdown |
| RemovePinVertexGroup | `object.remove_pin_vertex_group` | Removes pin from list |
| SelectPinVertices | `object.select_pin_vertices` | Selects pin vertices in EDIT mode |
| DeselectPinVertices | `object.deselect_pin_vertices` | Deselects pin vertices |
| MakePinKeyframe | `object.make_pin_keyframe` | Keyframes vertex positions, auto-adds EMBEDDED_MOVE operation, saves pin keyframes |
| DeletePinKeyframes | `object.delete_pin_keyframes` | Removes matching fcurves, removes EMBEDDED_MOVE operation |
| AddPinOperation | `object.add_pin_operation` | Validates TORQUE exclusivity, inserts at head of list |
| RemovePinOperation | `object.remove_pin_operation` | Prevents removal of EMBEDDED_MOVE (use DeletePinKeyframes) |
| MovePinOperation | `object.move_pin_operation` | Reorders operations (direction: -1=up, 1=down) |
| PickCenterFromSelected | `object.pick_center_from_selected` | Sets ABSOLUTE center from centroid of selected vertices in Edit Mode (for SPIN or SCALE) |
| PickVertexCenter | `object.pick_vertex_center` | Sets VERTEX center from a single selected vertex in Edit Mode (for SPIN or SCALE) |

#### `ui/dynamics/overlay.py`, `overlay_geometry.py`, `overlay_labels.py` - 3D Viewport Overlays

Split across three files:
- **`overlay.py`**: Cache management (`_overlay_cache`), draw callback dispatch, `apply_object_overlays()`, registration
- **`overlay_geometry.py`**: All geometry generation (`_generate_*` primitives) and GPU batch building (`_build_*_batches`), `DirectionPreviewManager`
- **`overlay_labels.py`**: Text/label rendering via `blf`

Registered as POST_VIEW and POST_PIXEL draw handlers.

**Visualizations:**
- **Rod edges**: Cross-shaped thick lines via `_line_to_tris()` for consistent thickness
- **Pin vertices**: Point rendering with per-vertex color (blue if animated/has operations, white otherwise) and configurable size
- **Direction previews**: Gravity and wind arrows with filled+wireframe sphere, scaled to 0.08 of view distance
- **Operation overlays** (per operation with `show_overlay=True`):
  - SPIN: Circle around axis + rotation arc (270 deg) with angular velocity label. Center resolved from mode (CENTROID/ABSOLUTE/MAX_TOWARDS/VERTEX).
  - MOVE_BY: Per-vertex arrows from current to displaced position
  - SCALE: Per-vertex arrows from current to scaled position. Center resolved from mode.
  - TORQUE: PCA axis circle + full rotation arc with magnitude label. Computes PCA in solver space (Y-up), uses hint vertex for axis orientation.
- **Max Towards overlay** (toggled via `show_max_towards_spin`/`show_max_towards_scale`): Highlights vertices furthest in a direction (yellow points) with direction arrow from centroid, view-distance scaled.
- **Vertex center overlay** (toggled via `show_vertex_spin`/`show_vertex_scale`): Highlights the single picked center vertex (green point) with "Center (vN)" label.

**Cache system**: Module-level `_overlay_cache` with version tracking. Rod batches rebuild on version/frame change. Pin data always rebuilds (tracks transforms). Operation batches always rebuild.

**`apply_object_overlays()`**: Resets all mesh colors to white, then applies group colors for groups with `show_overlay_color`. Ensures solid shading `color_type = "OBJECT"`.

#### `ui/dynamics/profile_ops.py` - Profile Operators

16 operators for scene, material, and pin profile management (Open/Clear/Reload/Save for each). Plus copy/paste for material params and pin operations using module-level clipboard dicts (`_material_clipboard`, `_pin_ops_clipboard`).

#### `ui/dynamics/ui_lists.py` - Custom UIList Renderers

- `OBJECT_UL_AssignedObjectsList` - type-aware icons (MESH_CUBE, OUTLINER_OB_SURFACE, VIEW_ORTHO, OBJECT_ORIGIN), inclusion toggle, missing object detection
- `OBJECT_UL_PinVertexGroupsList` - displays `[ObjectName][VGName]`, GROUP_VERTEX icon, missing detection
- `OBJECT_UL_PinOperationsList` - type-specific labels and icons (KEYFRAME, ORIENTATION_LOCAL, DRIVER_ROTATIONAL_DIFFERENCE, FULLSCREEN_ENTER, FORCE_MAGNETIC), overlay visibility toggle
- `OBJECT_UL_MergePairsList` - bidirectional display `A <-> B`, AUTOMERGE_ON icon
- `SCENE_UL_DynParamsList` - param name + keyframe count, type-specific icons (FORCE_FORCE, FORCE_WIND, MOD_FLUID, FORCE_DRAG, MOD_SMOOTH)
- `SCENE_UL_DynParamKeyframesList` - frame number, "(Initial)" label + DECORATE_KEYFRAME icon for first entry, KEYFRAME icon for others
- `SCENE_UL_InvisibleCollidersList` - type icon (MESH_PLANE for wall, MESH_UVSPHERE for sphere) + name + flags ("Inv", "Hemi")
- `SCENE_UL_ColliderKeyframesList` - frame number, "(Initial)" for first entry

---

### `ops/` - Operator System

Three-layer architecture:

#### `ops/zozo_contact_solver.py` - Dynamic Operator Generation

At registration time:
1. Imports `blender_handlers` and `solver_handlers` to trigger handler registration
2. Gets handler registry from `get_handler_registry()`
3. For each handler, calls `_build_operator_class(name, handler_info)`:
   - Extracts parameter info via `inspect.signature()` and `get_type_hints()`
   - Creates `bl_idname = "zozo_contact_solver.{name}"`, `bl_label`, `bl_description` from schema
   - Generates Blender properties: int->IntProperty, float->FloatProperty, bool->BoolProperty, others->StringProperty (JSON-encoded)
   - `execute()` method extracts properties, JSON-decodes complex types, calls handler wrapper
4. Registers `state_ops` operators
5. The addon's Python API is exposed as `bl_ext.user_default.ppf_contact_solver.ops.api`; user scripts use `from bl_ext.user_default.ppf_contact_solver.ops.api import solver`. (Earlier versions injected `api` into `sys.modules["zozo_contact_solver"]` to support `from zozo_contact_solver import solver`, but Blender 5's extension policy disallows extensions from claiming top-level module names, so that injection has been removed.)

#### `ops/api.py` - High-Level Python API

**`_Solver` class** (top-level, exposed as `solver`):
- `param` (class var) -> `_SceneProxy` for `solver.param.frame_count = 180`
- `create_group(name="", type="SOLID") -> _Group`
- `get_group(uuid) -> _Group`, `get_groups() -> list[_Group]`
- `delete_all_groups()`, `clear()` (comprehensive reset including scene defaults)
- `create_curve(name, bevel_depth=0.0, bevel_resolution=2, resolution_u=4, dimensions="3D", clear_existing=True) -> _CurveBuilder` - boilerplate-free Bezier curve construction for ROD scenes
- `snap(object_a, object_b)`, `add_merge_pair(a, b)`, `remove_merge_pair(a, b)`, `get_merge_pairs()`, `clear_merge_pairs()`
- `add_wall(position, normal) -> _InvisibleWallBuilder`, `add_sphere(position, radius) -> _InvisibleSphereBuilder`
- `get_invisible_colliders()`, `clear_invisible_colliders()`
- `__getattr__(name)` -> delegates to `bpy.ops.zozo_contact_solver.<name>()`

**`_Group` class:**
- `uuid`, `name`, `param` -> `_ParamProxy` (properties)
- `set_overlay_color(r, g, b, a=1.0)`, `add(*object_names)`, `remove(object_name)`
- `set_velocity(object_name, direction, speed, frame=1) -> _Group` - keyframe a velocity on an assigned object; frame=1 is the initial-velocity slot, higher frames build a schedule
- `create_pin(object_name, vertex_group_name, indices=None) -> _Pin` - for curves, pass control-point `indices` to define+bind in one call; meshes use existing vertex groups
- `get_pins() -> list[_Pin]`
- `delete()`

**`_CurveBuilder` class:** (created via `solver.create_curve(...)`)
- `name` property
- `add_spline(points, closed=False) -> int` - returns the spline's zero-based index
- `set_material(spline_index, material) -> self` - bind a `bpy.types.Material` to a spline; appends to slots if new
- `finalize() -> bpy.types.Object` - links the object to the scene and returns it (single-use)

**`_Pin` class:**
- `pull(strength)`, `unpin(frame)`, `move_by(delta, start, end, transition)`
- `spin(axis, angular_velocity, center, center_mode, center_direction, center_vertex, start, end, transition)` - center_mode auto-inferred from args: CENTROID (no center), ABSOLUTE (center given), MAX_TOWARDS (center_direction given), VERTEX (center_vertex given)
- `scale(factor, center, center_mode, center_direction, center_vertex, start, end, transition)` - same center_mode inference as spin
- `torque(magnitude, axis_component, flip=False, frame_start=1, frame_end=60)` - PC1/PC2/PC3, with flip and time range
- `delete()`
- All methods are chainable (return self)
- Per-vertex animated pins (the EMBEDDED_MOVE path) are written via the UI "Add Keyframe" button on a pin, not via this API.

**`_ParamProxy`**: Attribute proxy with whitelist of 23 properties (solid/shell density, young_modulus, poisson_ratio, friction, contact_gap/offset/rat, strain_limit_percent, enable_inflate, inflate_pressure, bend, shrink, stitch_stiffness, etc.)

**`_SceneProxy`**: Attribute proxy for `addon_data.state` and `addon_data.ssh_state`. Alias: `gravity` -> `gravity_3d`. Method: `dyn(key) -> _DynParamBuilder` for dynamic parameter keyframing.

**`_DynParamBuilder`**: Fluent chainable builder for dynamic parameter keyframes. Mirrors the frontend `session.param.dyn()` API but uses **frames** instead of seconds. Key mapping: `"gravity"` -> GRAVITY, `"wind"` -> WIND, `"air_density"` -> AIR_DENSITY, `"air_friction"` -> AIR_FRICTION, `"vertex_air_damp"` -> VERTEX_AIR_DAMP.
- `time(frame)` - advance frame cursor (must be strictly increasing)
- `hold()` - add keyframe with `use_hold=True` (step function)
- `change(value, strength=None)` - add keyframe with value. For WIND, `strength` kwarg sets wind strength.
- `clear()` - remove the dynamic parameter entirely
- All methods return self for chaining.

**`_InvisibleWallBuilder`**: Chainable builder for invisible wall colliders. Created via `solver.add_wall(position, normal)`.
- `time(frame)`, `hold()`, `move_to(position)`, `move_by(delta)` - keyframe animation
- `param` -> `_ColliderParamProxy` for `contact_gap`, `friction`
- `delete()` - remove the collider

**`_InvisibleSphereBuilder`**: Chainable builder for invisible sphere colliders. Created via `solver.add_sphere(position, radius)`.
- `invert()`, `hemisphere()` - toggle collision modes
- `time(frame)`, `hold()`, `move_to(position)`, `move_by(delta)`, `radius(r)`, `transform_to(position, radius)` - keyframe animation
- `param` -> `_ColliderParamProxy` for `contact_gap`, `friction`
- `delete()` - remove the collider

#### `ops/state_ops.py`

- `zozo_contact_solver.set` operator: Sets any property by name with auto type coercion via `bl_rna.properties` introspection. Props: `key`, `value` (string), `group_uuid` (optional). Aliases: `{"gravity": "gravity_3d"}`.

---

### `models/` - Data Access & Defaults

#### `models/groups.py`

- `N_MAX_GROUPS = 32`
- `_ADDON_NAMESPACE = "zozo_contact_solver"`
- `get_addon_data(scene=None)` - returns `scene.zozo_contact_solver`
- `invalidate_overlays()` - bumps `overlay_version`, redraws all VIEW_3D areas
- `OBJECT_GROUP_DEFAULTS` dict (43 keys): all default values for ObjectGroup properties
- `get_object_type(type) -> RGBA tuple` (SOLID=red, SHELL=green, ROD=yellow, STATIC=blue)
- `get_vertex_group_items(self, _)` - callback for vertex group enum, format `[ObjectName][VGName]`
- `decode_vertex_group_identifier(identifier) -> (object_name, vg_name)` - regex `\[(.*)]\[(.*)]`
- `iterate_object_groups(scene)` / `iterate_active_object_groups(scene)`
- `get_group_by_uuid(scene, uuid)` / `get_active_group_by_uuid(scene, uuid)`
- `find_available_group_slot(scene) -> int | None`
- `assign_display_indices(scene)` - sequential numbering of active groups
- `pair_supports_cross_stitch(type_a, type_b) -> bool` - checks if two group types support cross-object stitching

#### `models/collection_utils.py`

Shared utilities for Blender PropertyGroup collections:
- `sort_keyframes_by_frame(keyframes) -> int` - insertion sort on collection by `.frame`, returns final index
- `validate_no_duplicate_frame(keyframes, frame)` - raises ValueError on duplicate
- `safe_update_index(current_index, new_length) -> int` - clamps index after collection resize: `min(current_index, max(0, new_length - 1))`
- `generate_unique_name(prefix, existing_names) -> str` - generates "Prefix N" avoiding collisions

#### `models/defaults.py`

```python
DEFAULT_SERVER_PORT = 9090
DEFAULT_MCP_PORT = 9633
DEFAULT_RELOAD_PORT = 8765
```

#### `models/console.py`

`Console` singleton with thread-safe message queue. Methods: `get_or_create()` (Blender text object), `show(last_lines=10)` (opens TEXT_EDITOR window), `write(message, timestamp=True)`, `process_messages()` (flushes to text object and optional log file, trims to `max_console_lines`).

---

### `mesh_ops/` - Mesh Operations

#### `mesh_ops/snap_ops.py`

**Operator `object.snap_to_vertices`**: feature-based snapping on the geometry the encoder ships (the deform-only part of each modifier stack, on the base mesh's vertices).
1. Reads both objects' shipped vertex positions in world space
2. For each vertex of object A, finds the closest point on B's nearest feature: an edge for a ROD target (its mesh edges, or its curve segments), a triangle for a MESH or SOLID target (through a BVH over its loop triangles)
3. Computes translation = closest point on B - that vertex of A, for the closest pair
4. Applies a small gap along the approach direction so the closest pair starts a short distance apart (sum of both objects' contact gap + offset, with a safety margin). The same gap applies to every supported pair: the snap produces a soft stitch, not an exact vertex weld, so no pair is left coincident.
5. Translates object A in world space (handles parenting)
6. Builds cross-stitch pairs within a search threshold and records per-vertex barycentric anchors on the target feature.
7. Registers merge pair in state with cross_stitch_json

Duplicate object names across active groups are detected at encode time and raise `ValueError`.

#### `mesh_ops/merge_ops.py`

**`cleanup_stale_merge_pairs(scene)`**: Removes pairs where either object is not in any active group.

**`object.remove_merge_pair`**: Removes selected merge pair from state.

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

**Custom exceptions:** `MCPError`, `ValidationError(MCPError)`, `ConnectionError(MCPError)`.

#### `mcp/http_handler.py`

`MCPRequestHandler(BaseHTTPRequestHandler)` implements the MCP Streamable HTTP transport; every request flows through a single `/mcp` endpoint (other paths return 404). It serves two protocol eras, and a request selects its era by its own shape (`protocol.era_of_request`):
- `2026-07-28`, stateless: each `POST /mcp` carries its version and client capabilities in `params._meta`, mirrored into the `MCP-Protocol-Version`, `Mcp-Method` and `Mcp-Name` headers. `GET` and `DELETE` answer 405, and a body not declared `application/json` answers 415. `subscriptions/listen` opens a long-lived SSE stream (acknowledgment, then keep-alives).
- `2025-11-25` / `2025-06-18`, session-bound: `initialize` negotiates one of the two and mints an `Mcp-Session-Id`; an ended session is answered 404. `GET /mcp` opens a keep-alive SSE stream for the session and `DELETE /mcp` ends it. `ping` answers `{}`; `notifications/cancelled` cancels an in-flight call.
- `server/discover` answers in both eras without a session.
- `tools/call`: posts the task via `post_mcp_task()` and polls `try_get_mcp_result()`; a call slower than about a second is answered on an SSE stream, with `notifications/progress` when the request carried a `progressToken`.
- Origin and Host are restricted to localhost / 127.0.0.1 / `::1` (403 otherwise). Wire vocabulary (versions, error codes, header and `_meta` validation) lives in the bpy-free `mcp/protocol.py`.
- CORS headers on all responses.

#### `mcp/task_system.py`

Thread-safe bridge: HTTP thread posts tasks via `post_mcp_task(task_type, args) -> task_id`, Blender timer calls `process_mcp_tasks()` which executes via integrated handlers, HTTP thread polls `try_get_mcp_result(task_id)`. `cancel_mcp_task` removes a call that has not started and discards a running one's result; `orphan_mcp_task` lets a call whose reader left run and keeps nothing for it. `mcp/listener.py` is one run of the server: Stop (and disabling the add-on) closes it, so its threads open nothing more, and every call still queued is refused instead of run, with the same JSON-RPC error (-32603, HTTP 503) a call arriving after Stop gets, never a tool result with `isError`.

#### `mcp/blender_handlers.py`

| Handler | Parameters | Description |
|---------|-----------|-------------|
| `run_python_script` | code: str | Execute arbitrary Python code in Blender with access to bpy, bmesh, and mathutils modules |
| `capture_viewport_image` | filepath: str, max_size: int=800 | Capture a screenshot of the current 3D viewport and save it to specified file path |
| `create_curve` | name: str, bevel_depth: float=0.0, bevel_resolution: int=2, resolution_u: int=4, dimensions: Literal['3D', '2D']='3D', clear_existing: bool=True | Create a pending curve builder for ROD-scene authoring |
| `add_curve_spline` | name: str, points: list[list[float]], closed: bool=False | Append a Bezier spline to a pending curve builder |
| `set_curve_material` | name: str, spline_index: int, material_name: str, create_if_missing: bool=False | Bind a Blender material to a spline on a pending curve builder |
| `finalize_curve` | name: str | Finalize a pending curve builder, link it to the scene, and return the object |
| `get_ui_element_status` | element_type: Literal['operator', 'property', 'all']='all', element_name: Optional[str]=None, category: Optional[Literal['solver', 'dynamics', 'client', 'debug']]=None | Get status of Blender addon UI elements - poll results for operators, values for properties |
| `get_average_edge_length` | object_name: str | Compute the average edge length of a mesh object |
| `get_object_bounding_box_diagonal` | object_name: str | Compute the bounding box of an object and return the largest diagonal distance |
| `refresh_ui` | - | Refresh all UI areas in Blender to reflect recent changes |

#### `mcp/handlers/` - Categorized Handlers

Every file holds the tools of one area of the panel. Parameters, units and refusals are in each tool's description (`tools/list`, or the [MCP Tool Reference](../docs/blender_addon/integrations/mcp_reference.rst)); `addon_host_tests/_mcp_docs_agree_.py` holds this list to the handler sources.

**connection.py** (20 handlers): `connect_ssh`, `connect_docker`, `connect_linux_native`, `connect_win_native`, `connect_mac_native`, `disconnect`, `connect`, `start_remote_server`, `stop_remote_server`, `is_remote_server_running`, `get_remote_status`, `update_remote_status`, `get_connection_info`, `list_solver_gpus`, `refresh_solver_gpus`, `set_solver_gpu`, `get_connection_settings`, `set_connection_settings`, `list_solver_builds`, `force_terminate_server`.

**console.py** (5 handlers): `get_console_lines`, `get_latest_error`, `show_console`, `set_console_log_path`, `set_console_max_lines`.

**debug.py** (16 handlers): `debug_data_send`, `debug_data_receive`, `execute_server_command`, `execute_shell_command`, `git_pull_remote`, `compile_project`, `delete_log_file`, `git_pull_local`, `debug_transfer_without_build`, `build_remote_scene`, `run_uuid_migration`, `render_animation`, `stop_render_animation`, `get_render_animation_status`, `get_debug_operation_results`, `get_shell_command_result`.

**dyn_params.py** (9 handlers): `add_dynamic_param`, `remove_dynamic_param`, `list_dynamic_params`, `add_dynamic_param_keyframe`, `remove_dynamic_param_keyframe`, `set_collider_properties`, `add_collider_keyframe`, `remove_collider_keyframe`, `list_collider_keyframes`.

**examples.py** (2 handlers): `list_examples`, `populate_example`.

**force_field.py** (4 handlers): `get_force_field_settings`, `set_force_field_settings`, `check_force_field_script`, `set_force_field_targets`.

**group.py** (30 handlers): `create_group`, `delete_group`, `delete_all_groups`, `duplicate_group`, `rename_group_object`, `rename_group`, `bake_group_animation`, `bake_group_single_frame`, `set_object_included`, `get_group`, `get_active_groups`, `add_objects_to_group`, `remove_object_from_group`, `remove_all_objects_from_group`, `get_group_objects`, `set_intersection_allowance_objects`, `set_group_type`, `list_vertex_groups`, `get_object_vertices`, `select_pin_vertices`, `create_vertex_group`, `add_pin_vertex_group`, `remove_pin_vertex_group`, `list_pins`, `rename_pin_vertex_group`, `move_pin_vertex_group`, `set_group_overlay_color`, `get_group_material_properties`, `set_group_material_properties`, `set_group_material_locks`.

**jupyter.py** (2 handlers): `export_jupyter_notebook`, `delete_jupyter_notebook`.

**material_keyframes.py** (6 handlers): `list_group_material_keyframes`, `set_group_material_keyframe`, `remove_group_material_keyframe`, `list_scene_keyframes`, `set_scene_keyframe`, `remove_scene_keyframe`.

**material_maps.py** (6 handlers): `add_material_map`, `set_material_map`, `remove_material_map`, `list_material_maps`, `add_material_map_sample`, `remove_material_map_sample`.

**mesh_cleaning.py** (13 handlers): `scan_meshes`, `get_mesh_scan_reports`, `merge_by_distance`, `remove_loose_vertices`, `dissolve_degenerate_faces`, `delete_duplicate_faces`, `triangulate_for_solver`, `recalculate_normals_outside`, `symmetric_triangulate`, `resolve_intersections`, `resolve_all_intersections`, `triangulate_degenerate_faces`, `get_resolve_intersections_report`.

**object_ops.py** (46 handlers): `set_pin_settings`, `refresh_full_pin_state`, `add_pin_operation`, `remove_pin_operation`, `set_pin_operation`, `move_pin_operation`, `list_pin_operations`, `clear_pin_operations`, `add_pin_keyframe`, `delete_pin_keyframes`, `add_static_op`, `remove_static_op`, `set_static_op`, `move_static_op`, `list_static_ops`, `clear_static_ops`, `set_pdrd_hinge`, `set_object_locks`, `set_bend_reference`, `set_bend_reference_shape_key`, `set_bend_reference_shape_key_mix`, `set_rest_shape_source`, `add_velocity_keyframe`, `remove_velocity_keyframe`, `set_velocity_keyframe`, `list_velocity_keyframes`, `clear_velocity_keyframes`, `set_use_collision_windows`, `add_collision_window`, `remove_collision_window`, `set_collision_window`, `list_collision_windows`, `clear_collision_windows`, `capture_static_deformation`, `clear_static_deformation`, `get_static_deformation_status`, `capture_pin_deformation`, `clear_pin_deformation`, `get_pin_deformation_status`, `set_object_tet_settings`, `detect_isolated_static_vertices`, `remove_isolated_static_vertices`, `convert_to_particle_mesh`, `recapture_all_deformations`, `clear_all_deformations`, `set_pin_animation`.

**presets.py** (12 handlers): `list_material_presets`, `apply_material_preset`, `list_profiles`, `save_profile`, `load_profile`, `clear_profile_path`, `copy_material_parameters`, `paste_material_parameters`, `copy_pin_operations`, `paste_pin_operations`, `copy_velocity_keyframes`, `paste_velocity_keyframes`.

**previews.py** (2 handlers): `get_viewport_previews`, `set_viewport_preview`.

**remote.py** (10 handlers): `abort_operation`, `install_paramiko`, `install_docker`, `set_scene_parameters`, `get_scene_parameters`, `set_save_checkpoint_frames`, `clear_save_checkpoint_frames`, `list_save_checkpoint_frames`, `install_cbor2`, `get_install_status`.

**scene.py** (18 handlers): `clear_solver`, `add_invisible_wall`, `add_invisible_sphere`, `list_invisible_colliders`, `remove_invisible_collider`, `clear_invisible_colliders`, `add_merge_pair`, `remove_merge_pair`, `list_merge_pairs`, `clear_merge_pairs`, `snap_to_vertices`, `bake_all_animation`, `bake_all_single_frame`, `get_scene_info`, `set_merge_pair_properties`, `resnap_merge_pair`, `get_visualization_settings`, `set_visualization_settings`.

**simulation.py** (23 handlers): `transfer_data`, `run_simulation`, `resume_simulation`, `terminate_simulation`, `kill_other_solvers`, `save_and_quit_simulation`, `update_params`, `delete_remote_data`, `fetch_animation`, `clear_local_animation`, `list_checkpoint_frames`, `resume_simulation_from`, `export_usd`, `export_alembic`, `get_fetch_status`, `abort_bake`, `abort_static_deformation_capture`, `abort_pin_deformation_capture`, `abort_resolve_intersections`, `get_modal_job_status`, `get_cache_status`, `remove_stale_caches`, `migrate_pc2_cache`.

**statistics.py** (4 handlers): `list_statistics_objects`, `get_object_statistics`, `get_object_statistics_series`, `export_statistics_csv`.

---

### `lib/` - Vendored Dependencies

Pre-bundled Python packages (not addon source code):

| Package | Version | Purpose |
|---------|---------|---------|
| paramiko | 4.0.0 | SSH protocol (SSHClient, Transport, SFTP, key management) |
| invoke | 2.2.1 | Task execution framework |
| cryptography | 46.0.5 | Cryptographic primitives (used by paramiko) |
| bcrypt | 5.0.0 | Password hashing (used by paramiko) |
| cffi | 2.0.0 | C foreign function interface (used by cryptography, bcrypt, pynacl) |
| pynacl | 1.6.2 | libsodium bindings / Ed25519 (used by paramiko) |
| pycparser | 3.0 | C language parser (cffi dependency) |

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

# Pin operations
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

# Dynamic air density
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

The addon starts a TCP reload server (port 8765) on registration. Use `blender_addon/debug/main.py`:

```bash
python blender_addon/debug/main.py status                    # Check debug and MCP server status
python blender_addon/debug/main.py reload                    # Hot-reload addon
python blender_addon/debug/main.py exec "print(bpy.app.version_string)"  # Execute Python in Blender
python blender_addon/debug/main.py start-mcp --port 9633     # Start MCP server
python blender_addon/debug/main.py tools                     # List MCP tools
python blender_addon/debug/main.py tools --json              # List MCP tools as JSON
python blender_addon/debug/main.py call run_python_script '{"code": "print(1+1)"}'  # Call MCP tool
python blender_addon/debug/main.py scene                     # Get current scene JSON
python blender_addon/debug/main.py resources                 # List MCP resources
```

Options: `--host HOST`, `--mcp-port PORT`, `--timeout SECONDS`.

Profiler CLI (`blender_addon/debug/perf.py`) exposes `enable`, `disable`, `reset`, `report`, and `sample` subcommands for controlling and inspecting the in-addon performance profiler.

### TOML Profiles

**Connection profiles** (`example_profile.toml`): Presets for SSH, Docker, and native connections with all credentials and paths. A profile's `type` is mapped to `server_type` by `PROFILE_TYPE_MAP` in `core/profile.py`, which also accepts the retired `Local` type and `local_path` key and lands them on this platform's native type.

**Material profiles** (`example_material_profile.toml`): Presets including Flag (shell, young=100, density=0.1), Cotton (shell, young=50), Silk (shell, young=30), Denim (shell+solid+rod hybrid), Rubber (solid, neohookean, density=1100), Steel (solid, young=200000), Rope (rod, young=10000), Static.

**Scene profiles** (`example_scene_profile.toml`): Default (step=0.001, frames=180, fps=60, gravity=-9.8), Windy (wind_direction=[0,1,0], strength=5), HighRes (step=0.001, frames=360, cg_max_iter=20000), SlowMotion (frames=600, fps=120), ZeroGravity (gravity=[0,0,0]). Scene profiles also save/load dynamic parameters in grouped TOML format:
```toml
[[ProfileName.dyn_params]]
param_type = "WIND"

[[ProfileName.dyn_params.keyframes]]
frame = 1

[[ProfileName.dyn_params.keyframes]]
frame = 40
use_hold = true

[[ProfileName.dyn_params.keyframes]]
frame = 60
wind_direction_value = [0.0, 1.0, 0.0]
wind_strength_value = 5.0

[[ProfileName.colliders]]
collider_type = "SPHERE"
name = "Sphere 1"
position = [0.0, 0.0, 0.0]
radius = 0.98
hemisphere = true
invert = true
contact_gap = 0.001
friction = 0.0

[[ProfileName.colliders.keyframes]]
frame = 1
```

### Thread Safety

The Communicator uses 5 domain-specific `RLock`s with alphabetical acquire order to prevent deadlocks:
1. `animation` - protects `_animation`, `_fetched`
2. `connection` - protects `_connection`
3. `data` - protects `_data`, `_exec_output`
4. `status` - protects `_com` (progress, status, errors, response)
5. `task` - protects `_task`, `_interrupt`

MCP task system uses a separate `threading.Lock` for the task queue, with tasks posted from the HTTP server thread and processed in the Blender main thread via timer callback.
