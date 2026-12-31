# 🤖 MCP Server

The add-on bundles a [Model Context Protocol](https://modelcontextprotocol.io/)
(MCP) server. An external agent or script connects over HTTP and calls tools.
The tools connect to hosts, create groups, run simulations, capture the
viewport and run Python in Blender.

The server is off until you [start it](#starting-the-server) from the
**Solver** panel. For the build order of a scene, see
[Scene Setup via MCP](mcp_scene_setup.md).

```{figure} ../images/integrations/entry_points.svg
:alt: Diagram of three ways to drive the add-on. AI agents and automation use the MCP Streamable HTTP server on localhost:9633, which carries the label "localhost only (do not expose)". A person in the Blender sidebar uses Blender operators. A Python user calls the add-on's Python API. All three end in one box labeled Add-on core, then one box labeled Transport that lists the SSH, Docker, Docker over SSH and native connection types and leads to ppf-cts-server.
:width: 820px

The MCP server, the sidebar and the [Python API](python_api.md) drive the
same actions over one transport to `ppf-cts-server`. A `tools/call` that
starts a transfer, solve or fetch runs the panel button's operator. It is
refused when that operator's availability check fails. See
[Security](#security).
```

## What MCP Gives You

- A JSON interface that does not change when the panel layout changes.
- Input checks on the tools that add pins, merge pairs and invisible colliders.
  The [Python API](python_api.md) applies the same checks. A refusal names
  the problem, for example:
  - a missing object or vertex group
  - a merge of an object with itself
  - a sphere radius that is not positive
- `run_python_script` for raw `bpy`, `bmesh` and `mathutils` access when no
  tool covers an operation.
- `execute_shell_command` to run a shell command on the connected solver host.

## Starting the Server

1. In the **Solver** panel, expand the collapsed **MCP Server** box with its
   triangle.
2. Optional: set **Port**. The range is 1024 to 65535 and the default is
   `9633`.
3. Click **Start MCP Server on Local**. The header changes from <!-- [feature] op:mcp.start_server -->
   **MCP Server (Stopped)** to **MCP Server (Running :9633)**, showing the live
   port.

```{figure} ../images/integrations/mcp_row.png
:alt: The Solver panel with the MCP Server box expanded and the server stopped. The header reads MCP Server (Stopped). Below it, the Start MCP Server on Local button is outlined in red, next to a Port field that reads 9633.
:width: 500px

The stopped **MCP Server** box, with **Start MCP Server on Local** outlined in
red. While the server runs, the button reads **Stop MCP Server** and **Port**
is grayed out.
```
<!-- [feature] op:mcp.stop_server -->

The server binds to the loopback on **Port**: `127.0.0.1` and, on a host with
IPv6, `::1` on the same port. So `http://localhost:PORT/mcp` works whichever
address a client resolves `localhost` to.

Without IPv6, it listens on `127.0.0.1` only. The Start message and
`get_connection_info` (`mcp_server`, with `listening` and `ipv6_note`) say so.
Use `http://127.0.0.1:PORT/mcp` there.

If either address of the port is in use, the server waits for its release (five
attempts with a growing delay). It then refuses to start with an error that
names the port. It never picks another port. Set another **Port** or end the
program that holds it; see [Troubleshooting](../troubleshooting.md#mcp-server).

The same refusal applies to Start on a held **Port** while the server runs. The
running server keeps listening where it was.

**Stop MCP Server** shuts the listener down and closes every MCP session.
Disabling the add-on or quitting Blender also stops the server.

:::{warning}
The server binds to the loopback only (`127.0.0.1` and `::1`). Do **not**
port-forward it. Anyone who can reach the port can run code; see
[Security](#security).
:::

## Adding the Server to an MCP Client

Start the server, then point your MCP client at this URL with the
**Streamable HTTP** transport:

```
http://localhost:9633/mcp
```

Use your **Port** if it is not `9633`; the **MCP Server (Running :port)** header
names it. Clients of any supported [protocol](#protocol) revision connect
without further setup.

For Claude Code, run:

```bash
claude mcp add --transport http zozo-contact-solver http://localhost:9633/mcp
```

Clients with an `mcpServers` JSON file take an entry like this. Key names such
as `type` vary, so check your client's documentation.

```json
{
  "mcpServers": {
    "zozo-contact-solver": {
      "type": "http",
      "url": "http://localhost:9633/mcp"
    }
  }
}
```

A stdio-only client needs a Streamable HTTP bridge, for example
[`mcp-remote`](https://www.npmjs.com/package/mcp-remote).

## Security

There is no sandbox, allowlist or authentication. Anyone who can reach the port
can run code, in Blender and on the solver host:

- `run_python_script` runs any Python inside Blender, as your account.
- `execute_shell_command` runs any shell command on the connected solver host.
  It needs a live connection that is not busy.

| Connection      | Shell commands run                              |
| --------------- | ----------------------------------------------- |
| SSH             | on the remote machine                           |
| Docker          | in the container on your machine                |
| Docker over SSH | in the container on the remote machine          |
| Native          | on your machine                                 |

These tools also act outside the scene. All work with **Debug Options** off.

| Tool | Effect |
| --- | --- |
| `git_pull_local` | runs `git pull` in the add-on folder | <!-- [feature] tool:git_pull_local -->
| `git_pull_remote`, `compile_project` | run `git pull` and a release build on the connected host | <!-- [feature] tool:git_pull_remote --> <!-- [feature] tool:compile_project -->
| `install_paramiko`, `install_docker`, `install_cbor2` | run `pip` with Blender's Python | <!-- [feature] tool:install_paramiko --> <!-- [feature] tool:install_docker --> <!-- [feature] tool:install_cbor2 -->
| `delete_log_file` | deletes only the file in the Console Log Export field, like the Debug panel's Delete Log | <!-- [feature] tool:delete_log_file -->
| `set_console_log_path` | can point that field at any file | <!-- [feature] tool:set_console_log_path -->
| `force_terminate_server` | Native type with no connection: ends any process listening on the configured port of this machine | <!-- [feature] tool:force_terminate_server --> <!-- [feature] msg:SOLVER_OT_ForceTerminatePort.force_terminate_process_needs_a_connection -->
| `render_animation` with `overwrite` | renders over the frame files at the output paths; deletes the rest after the first frame renders | <!-- [feature] tool:render_animation -->
| `migrate_pc2_cache` | copies or moves the `.blend` file's `data/` folder | <!-- [feature] tool:migrate_pc2_cache -->
| `populate_example` | runs an add-on example script as Python | <!-- [feature] tool:populate_example -->
| `save_profile` with `path`, `export_usd`, `export_alembic`, `export_statistics_csv`, `export_jupyter_notebook`, `capture_viewport_image`, `save_flow_pictures` | write to the path you name, rewriting an existing file | <!-- [feature] tool:export_jupyter_notebook --> <!-- [feature] tool:save_profile --> <!-- [feature] tool:export_usd --> <!-- [feature] tool:export_alembic --> <!-- [feature] tool:export_statistics_csv --> <!-- [feature] tool:capture_viewport_image -->

None of these is marked open-world, and only `delete_log_file` is marked
destructive. Keep your client's approval prompts on for them and for the
destructive tools ([Exposed Tools](#exposed-tools)).

The server binds to the loopback only, and no setting changes that. It refuses
(HTTP 403) a request whose `Origin` or `Host` names another host (see
[Protocol](#protocol)). This stops web pages, including DNS-rebinding ones,
from driving it through your browser. It does not authenticate callers.

See [Security](../security.md#code-execution-risk-mcp) for what to do about the
risk, including ports not to forward. It also covers the debug server, a second
port that runs Python.

## Exposed Tools

The [MCP Tool Reference](mcp_reference.rst) lists every tool with parameters
and description. A running server lists them through `tools/list`, with input
schemas; the CLI's `tools` subcommand prints that list.

- Each tool's description and schema state its needs, units and refusals.
- An argument carrying a setting states that setting's limits: `minimum`,
  `maximum`, `enum` identifiers or vector length. An out-of-range number is
  refused by name, not clamped.
- An `enum` argument also accepts another case and surrounding spaces
  (`" gpu "` for `GPU`). Any other text is refused.
- Do not match on description text; the wording can change.

For a raw HTTP `tools/call`, see **Under the hood** in [Protocol](#protocol).

### Behavior Annotations

`tools/list` also carries behavior annotations, which clients can use to decide
when to ask you:

| Tools | Annotation |
| --- | --- |
| `get_*` and `list_*` | read-only and idempotent |
| `remove_*`, `delete_*` and `clear_*` | destructive (`clear_*` also idempotent) |
| `resolve_all_intersections` | destructive, because it rewrites vertex coordinates <!-- [feature] tool:resolve_all_intersections --> |
| `run_python_script` and `execute_shell_command` | destructive and open-world |
| `scan_meshes` and `detect_isolated_static_vertices` | read-only <!-- [feature] tool:scan_meshes --> <!-- [feature] tool:detect_isolated_static_vertices --> |
| Some tools that only add (`create_group`, `add_invisible_wall` and the like) | not destructive <!-- [feature] tool:create_group --> <!-- [feature] tool:add_invisible_wall --> |
| Most `set_*` tools | idempotent |
| `get_node_type`, `check_node_graph` and the like | see [Node Graphs over MCP](../workflow/node_editor.md#node-graphs-over-mcp) |
| Every other tool | no annotation, so it may write and may destroy |

### Reading Errors and Panel State

| Tool | Returns |
| --- | --- |
| `get_latest_error` | `local_error`, `remote_error`, `prepare_refusal`, `has_errors` | <!-- [feature] tool:get_latest_error -->
| `get_remote_status` | also `crash_kind` (solver crash cause) and `violations` (what a refused Transfer found, as the overlay draws them) | <!-- [feature] tool:get_remote_status -->
| `get_cache_status` | the Solver panel's warnings under the bake buttons | <!-- [feature] tool:get_cache_status -->
| `get_console_lines` | the add-on console: `console_lines`, `line_count` | <!-- [feature] tool:get_console_lines -->

`prepare_refusal` is why the latest Transfer, Update Params, Run or Resume sent
nothing while preparing the scene. It stays until the next one.
`get_remote_status` reports it too.

`get_cache_status` covers:

- missing cache files
- the folder move a renamed `.blend` needs (`migrate_pc2_cache`)
- cache modifiers on objects in no group, and curves that still play a solve
  after **Delete Group** (`remove_stale_caches`) <!-- [feature] tool:remove_stale_caches --> <!-- [feature] msg:SOLVER_OT_RemoveStaleCaches.no_stale_caches_to_remove -->

<!-- [feature] prop:State.max_console_lines --> <!-- [feature] tool:show_console -->
`show_console` opens the console window. The console keeps the last
**Max Console Lines** lines, set by `set_console_max_lines`
([Console](../troubleshooting.md#console-max-console-lines-and-console-log-export)).

<!-- [feature] tool:get_ui_element_status -->
`get_ui_element_status(element_type, element_name, category)` reports whether a
panel operator can run now, and add-on property values.

- `element_type`: `operator`, `property` or `all`.
- `element_name`: narrows to one name. For an operator, use its class name (for
  example `SOLVER_OT_Transfer`) or `bl_idname`. Omit it to list names; an
  unknown name is an error.
- `category`: `solver`, `dynamics`, `client` or `debug`.
- `clickable`: `true` or `false`.
- `unavailable_reason`: the greyed button's tooltip, when it has one.
- `poll_error`: the availability check itself raised.

<!-- [feature] tool:refresh_ui -->
`refresh_ui` redraws the current screen after a script changes state.

Some replies carry what the panel draws beside a control:

- `warnings`: the panel's warning lines. Empty means none, and a warning never
  stops the call. Returned by:
  - `get_connection_settings`, `set_connection_settings` (connection fields)
  - `set_scene_parameters` (project name)
  - `run_simulation`, `resume_simulation`, `resume_simulation_from`,
    `fetch_animation` (mesh topology changed since the last transfer)
  - `add_static_op`, `set_static_op`, `list_static_ops`,
    `capture_static_deformation` (static ops that a cache or keyframes replace) <!-- [feature] tool:add_static_op --> <!-- [feature] tool:set_static_op --> <!-- [feature] tool:list_static_ops -->
- `capture_available` (`get_pin_deformation_status`): whether
  **Capture Deformation** is enabled. It can be `true` for a pin that
  `is_deforming` does not name, such as a parent-moved hair pin. <!-- [feature] tool:get_pin_deformation_status -->
- `missing`: the object was deleted, drawn as **(Missing)**. It flags objects
  in `get_group`, `get_active_groups` and `get_group_objects`, and pairs in
  `list_merge_pairs`. The add-on soon drops such rows and pairs itself. Until
  then, `remove_object_from_group` removes a row by the reported name. <!-- [feature] tool:get_group --> <!-- [feature] tool:get_active_groups --> <!-- [feature] tool:remove_object_from_group --> <!-- [feature] tool:get_group_objects --> <!-- [feature] tool:list_merge_pairs -->
- Pins that left a group with their object (deleted, or joined into another)
  are listed in the `notes` of `get_group_material_properties` until
  `dismiss_removed_pins_note`. <!-- [feature] tool:dismiss_removed_pins_note -->

A timer or modal operator that raises writes its traceback to Blender's
console. It also adds `[<site>] failed: <error>` to the add-on console. It then
carries on or ends through its normal cleanup. If an
operation stops without its own error, check the last `get_console_lines`
entries.

## Instructions and Prompts

The server's instructions tell an agent to read each tool's description and
schema before calling it. They give the build order: connect, create a group,
assign objects, constrain, set parameters, build, solve, fetch. They also point
to [node graphs](../workflow/node_editor.md#node-graphs-over-mcp). Clients get
them from `server/discover`; session-bound clients also from `initialize`.

`prompts/list` and `prompts/get` offer four prompts, each naming one workflow's
ordered steps:

| Prompt              | Arguments                                                   | Workflow                                                        |
| ------------------- | ----------------------------------------------------------- | --------------------------------------------------------------- |
| `run_simulation`    | `backend`, `frames` (both optional)                         | Take a scene from unconfigured to fetched results.              | <!-- [feature] tool:run_simulation -->
| `pin_and_constrain` | `object_name` (required), `intent` (optional)               | Hold or drive part of a mesh with pins, colliders, or merges.   | <!-- [feature] prompt:pin_and_constrain -->
| `tune_parameters`   | `goal` (required)                                           | Choose parameters for a goal and read back what the solver got. | <!-- [feature] prompt:tune_parameters -->
| `diagnose_failure`  | `symptom` (required)                                        | Work from a failed or stalled solve's symptom to its cause.     | <!-- [feature] prompt:diagnose_failure -->

- `prompts/get` refuses a request that omits a required argument. An empty
  argument counts as omitted.
- The `run_simulation` prompt is an outline; the `run_simulation` tool starts a
  solve.
- `backend`: `ssh`, `docker`, `linux_native`, `win_native` or `mac_native`.
- `intent`: `hold`, `drive`, `stitch` or `collide`.
- Case and surrounding spaces are ignored in `backend` and `intent`; other text
  is refused.
- `frames`: a whole number from 10 to 1048574; outside is refused.

The tools that open a connection are `connect_ssh`, `connect_docker`,
`connect_linux_native`, `connect_win_native` and `connect_mac_native`.
`connect` uses the panel's current settings.

## Undo and Redo

- A call that edits the file leaves one undo step named `MCP: <tool>`. Ctrl+Z
  takes back that call only.
- Calls that only read, or are refused, leave no step.
- Calls whose panel button leaves none also leave none: connecting,
  transferring, running, fetching, exporting and debug tools. Tools that first
  write panel fields, such as `connect_ssh`, leave one when a field changes.
- A bake or capture leaves its step when the job finishes.
- `run_python_script` leaves a step whenever its code ran, unless the code
  itself undid, redid or opened a file.

Undo does not restore files on disk:

- `clear_pin_deformation`, `clear_static_deformation` and
  `clear_all_deformations` delete capture files. <!-- [feature] tool:clear_static_deformation --> <!-- [feature] tool:clear_pin_deformation --> <!-- [feature] tool:clear_all_deformations -->
- `clear_local_animation`, `clear_solver`, the bake tools and the object
  removal tools delete playback cache files. <!-- [feature] tool:clear_solver --> <!-- [feature] tool:clear_local_animation -->
- `merge_by_distance`, `remove_loose_vertices` and `dissolve_degenerate_faces`
  delete the caches they invalidate, unless `clear_stale_caches` is false. <!-- [feature] tool:merge_by_distance --> <!-- [feature] tool:remove_loose_vertices --> <!-- [feature] tool:dissolve_degenerate_faces -->
- After undo, the records return without the capture or cache, as with the
  panel button.
- A capture file that an undone call wrote stays, unreferenced, until
  `clear_all_deformations`.

### During a User Interaction

While the user is in the middle of an interaction (a transform drag, stroke or
knife cut), no panel button can be pressed. Call again once the interaction is
confirmed or canceled.

| During an interaction | Tools |
| --- | --- |
| Refused: editing | every editing tool, bake and capture; `save_flow_pictures`, `clear_local_animation`, `set_current_frame`, `select_pin_vertices` <!-- [feature] tool:select_pin_vertices --> |
| Refused: connecting and solving | the `connect_*` tools, `fetch_animation`, `transfer_data`, `update_params`, `run_simulation`, `resume_simulation`, `resume_simulation_from`, `debug_transfer_without_build` |
| Refused: export, render and scan | `export_usd`, `export_alembic`, `render_animation`, `scan_meshes` |
| Waits | `start_remote_server` |
| Still answer | reads, the abort and stop tools, `connect` and `disconnect` |

An open File Browser is not such an interaction; calls run.

Calling `bpy.ops.zozo_contact_solver.*` from a script pushes no undo step. As
in Blender, scene settings changed in Edit Mode are not in Edit Mode undo.

## Tool Calls and Long-Running Tools

A tool that starts long work returns once the work has started, with a message such as
`Data transfer initiated` or `Simulation started`.

### Polling for the Outcome

| Tools that start work | Poll with |
| --- | --- |
| `connect` and the `connect_*` tools | `get_connection_info`: `connection_status.connected`, or `connection_status.error` for a failed or lost connection. After a port-in-use failure, once our solver server answers on that port, `error` is empty and the message is in `superseded_error` | <!-- [feature] tool:connect -->
| Server and status: `start_remote_server`, `stop_remote_server`, `update_remote_status`, `kill_other_solvers`, `delete_remote_data` | `get_remote_status`: `current_status`, `progress`, `message`, `error` | <!-- [feature] tool:start_remote_server --> <!-- [feature] tool:stop_remote_server --> <!-- [feature] tool:update_remote_status --> <!-- [feature] tool:kill_other_solvers --> <!-- [feature] tool:delete_remote_data -->
| Transfer and build: `transfer_data`, `update_params`, `debug_transfer_without_build`, `build_remote_scene` | `get_remote_status`: `current_status`, `progress`, `message`, `error` | <!-- [feature] tool:debug_transfer_without_build --> <!-- [feature] tool:build_remote_scene --> <!-- [feature] tool:transfer_data --> <!-- [feature] tool:update_params -->
| Solve: `run_simulation`, `resume_simulation`, `resume_simulation_from`, `terminate_simulation`, `save_and_quit_simulation` | `get_remote_status`: `current_status`, `progress`, `message`, `error` | <!-- [feature] tool:resume_simulation --> <!-- [feature] tool:terminate_simulation --> <!-- [feature] tool:save_and_quit_simulation --> <!-- [feature] tool:resume_simulation_from -->
| `force_terminate_server` while connected | `get_remote_status`: `server_running`, `kill_report` |
| `refresh_solver_gpus` | `list_solver_gpus`: `probed`, `devices`; `list_solver_builds` for builds | <!-- [feature] tool:refresh_solver_gpus -->
| `install_cbor2`, `install_paramiko`, `install_docker` | `get_install_status`: `installing`, then `last_result`, `last_error` |
| `render_animation` | `get_render_animation_status`: `running`, `frames_done` of `frames_total`, then `last_run` |
| `debug_data_send` | `get_remote_status`: `current_status`, `error`; `debug_data_receive` then `get_debug_operation_results` | <!-- [feature] tool:debug_data_send --> <!-- [feature] tool:get_debug_operation_results -->
| `execute_shell_command`, `git_pull_remote`, `compile_project` | `get_shell_command_result`: `exit_code`, `stdout`, `stderr` | <!-- [feature] tool:execute_shell_command --> <!-- [feature] tool:get_shell_command_result -->
| `start_from_frame` | `get_modal_job_status`: `start_from_frame` in `last_outcomes` |
| `fetch_animation` | `get_fetch_status`: frames fetched into Blender | <!-- [feature] tool:fetch_animation --> <!-- [feature] tool:get_fetch_status -->
| `bake_group_animation`, `bake_all_animation`, `capture_static_deformation`, `capture_pin_deformation`, `recapture_all_deformations` | `get_modal_job_status`: the running bake, capture or panel-started Resolve All Intersections; `get_resolve_intersections_report`: how a Resolve (All) Intersections run ended | <!-- [feature] tool:bake_group_animation --> <!-- [feature] tool:get_resolve_intersections_report --> <!-- [feature] tool:capture_static_deformation --> <!-- [feature] tool:capture_pin_deformation --> <!-- [feature] tool:recapture_all_deformations --> <!-- [feature] tool:bake_all_animation --> <!-- [feature] tool:get_modal_job_status -->

### Stopping Work

To stop work, call the matching tool and poll the same status until it stops:

| Work | Stop with |
| --- | --- |
| Transfer, fetch, build, upload preparation (**Cancel**) | `abort_operation` |
| Keyframe bake | `abort_bake` | <!-- [feature] tool:abort_bake -->
| Capture | `abort_static_deformation_capture`, `abort_pin_deformation_capture` | <!-- [feature] tool:abort_static_deformation_capture --> <!-- [feature] tool:abort_pin_deformation_capture -->
| Panel's Resolve Intersections or Resolve All Intersections | `abort_resolve_intersections` | <!-- [feature] tool:abort_resolve_intersections -->
| Debug Render | `stop_render_animation` |
| Server start still launching | `stop_remote_server` |
| Solve, at once | `terminate_simulation` |
| Solve, saving state first | `save_and_quit_simulation` |
| Other projects' solvers, such as an earlier session's | `kill_other_solvers` |

Rules for stopping and for other runs:

- While `transfer_data`, `run_simulation`, `update_params` or a resume tool is
  encoding, later calls wait for it. `abort_operation` does not, and cancels it.
- `terminate_simulation`, `save_and_quit_simulation` and `abort_operation` are
  refused when the panel offers no button.
- `get_remote_status` counts other solvers as `other_solvers` and, where it
  can, names their projects in `other_solver_projects`.
- While the server builds or runs another project, it reports `busy_project` and
  `busy_with` (`build` or `run`).
- If the server takes up no run or resume, `start_refusal` gives the reason.
  It lasts until another start, a build or the connection ends.
- `disconnect` ends or cancels a connection. It is refused during a transfer or
  fetch.

### Results

A result's `content` holds the return value as JSON text. `structuredContent`
holds it parsed when it is a JSON object. A failed tool sets `isError`. A call
over about a second can stream its answer; see [Protocol](#protocol).

## Calling a Tool from the CLI

The CLI is `blender_addon/debug/main.py`. It needs a repository checkout and
Python 3 (standard library only). Paths are relative to the repository root.
`--host` and `--mcp-port` go before the subcommand.

```bash
# List every tool with the first sentence of its description, or with full JSON Schema
python blender_addon/debug/main.py tools
python blender_addon/debug/main.py tools --json

# Call a tool; arguments are a single JSON blob
python blender_addon/debug/main.py call run_python_script '{"code": "print(1+1)"}'
python blender_addon/debug/main.py call capture_viewport_image '{"filepath": "/path/to/shot.png"}'
python blender_addon/debug/main.py call create_group '{}'

# Server on another port
python blender_addon/debug/main.py --mcp-port 9635 tools

# Check that the server is reachable, then read the scene resource
python blender_addon/debug/main.py status
python blender_addon/debug/main.py read blender://scene/current

# Dump current scene state
python blender_addon/debug/main.py scene

# List MCP resources
python blender_addon/debug/main.py resources
```

`--timeout` goes after `call` and sets the request timeout (default 30 s). Run
`python blender_addon/debug/main.py --help` for all subcommands.

## Resources

`resources/list` and `resources/read` offer one resource:

| URI                       | Content                                                                                           |
| ------------------------- | ------------------------------------------------------------------------------------------------- |
| `blender://scene/current` | Objects, frame range and solver-relevant properties of the scene open in Blender, read on demand. | <!-- [feature] resource:scene -->

An unknown URI returns JSON-RPC error `-32602`, naming it in `data.uri`
(`-32002` on a `2025-11-25` or `2025-06-18` session). The CLI's
`read blender://scene/current` prints the body. For raw HTTP, see
**Under the hood** in [Protocol](#protocol).

## Protocol

The server speaks MCP over Streamable HTTP and answers three revisions.

### Basics

| Property  | Value                                                                                                   |
| --------- | ------------------------------------------------------------------------------------------------------- |
| Revisions | `2026-07-28` (stateless, no handshake), and `2025-11-25` and `2025-06-18` (session-bound, open with `initialize`) |
| Transport | Streamable HTTP on the single endpoint `/mcp`                                                           |
| Requests  | `POST /mcp`, one JSON-RPC request or notification per POST; batches are refused                         |
| Methods   | See the table below |
| Lists     | Never paged; a request carrying a `cursor` is refused                                                   |
| Origin    | An `Origin` or `Host` other than `localhost`, `127.0.0.1` or `::1` is refused with HTTP 403; an HTTP/1.1 request with no `Host`, or an empty one, with HTTP 400 |
| CORS      | Enabled on every response                                                                               |

| Revisions | Methods |
| --- | --- |
| All | `server/discover`, `tools/list`, `tools/call`, `resources/list`, `resources/templates/list` (always empty), `resources/read`, `prompts/list`, `prompts/get` |
| `2026-07-28` only | `subscriptions/listen` |
| `2025-11-25` and `2025-06-18` only | `initialize`, `ping` |

### Which Revision a Request Uses

A request is `2026-07-28` in either of these cases:

- `params._meta` carries `io.modelcontextprotocol/protocolVersion`.
- The `MCP-Protocol-Version` header names `2026-07-28` or later.

Every other request belongs to a session of the revision its `initialize`
negotiated.

`server/discover` needs no session in any revision. It returns
`supportedVersions`, `capabilities` and `instructions`.

:::{admonition} Under the hood
:class: toggle

**A `2026-07-28` request**

Every `POST /mcp` is self-contained:

| Where          | What                                                                                                    |
| -------------- | ------------------------------------------------------------------------------------------------------- |
| `params._meta` | `io.modelcontextprotocol/protocolVersion`: `"2026-07-28"` (required)                                    |
| `params._meta` | `io.modelcontextprotocol/clientCapabilities`: an object, `{}` at least (required)                       |
| Header         | `MCP-Protocol-Version`: the same version as the body                                                    |
| Header         | `Mcp-Method`: the request's `method`                                                                    |
| Header         | `Mcp-Name`: the tool name for `tools/call`, the URI for `resources/read`, the prompt name for `prompts/get` |
| Header         | `Accept`: when sent, it must allow `application/json`; add `text/event-stream` to let a slow tool call answer on a stream |

Error `-32602` refuses:

- a missing `_meta` field, or a `_meta` that is not an object
- a `progressToken` that is neither a string nor an integer
- a `clientInfo` that is not an object with a string `name` and `version`
  (`title`, `description`, `websiteUrl` are strings when sent)
- a non-object `elicitation`, `experimental`, `extensions`, `roots`,
  `sampling` or `tasks` in `clientCapabilities`
- a `logLevel` other than `debug`, `info`, `notice`, `warning`, `error`,
  `critical`, `alert`, `emergency`

A session request is held to the shapes that apply to it: `_meta`,
`progressToken`, and `initialize`'s `capabilities` and `clientInfo`.

A missing or mismatched header gets `-32020`. An unserved version gets
`-32022`, with retry versions in `data.supported`. Send a non-ASCII `Mcp-Name`
as `=?base64?<Base64 of its UTF-8>?=`.

A result carries `resultType: "complete"` and names the server under `_meta`.
These results also carry `ttlMs` and `cacheScope`: `server/discover`,
`tools/list`, `prompts/list`, `resources/list`, `resources/templates/list` and
`resources/read`.

**A `2025-11-25` or `2025-06-18` session**

- Send `initialize` first, with `protocolVersion`, `capabilities` and
  `clientInfo`; a missing one gets `-32602`.
- The response names your version if it is `2025-11-25` or `2025-06-18`, else
  `2025-11-25`. It carries the instructions and an `Mcp-Session-Id` header.
- Send that id on every later request.
- `MCP-Protocol-Version` is optional; a value other than those two versions
  gets HTTP 400.
- Without `Mcp-Session-Id`, only `initialize` and `server/discover` are served; others get HTTP 400.
- An ended session gets HTTP 404; send a new `initialize`.
- `ping` returns an empty result.
- `GET /mcp` with `Accept: text/event-stream` and the id opens a stream of
  keep-alive comments only. An `Accept` excluding it gets HTTP 406; no `Accept`
  opens the stream.
- `DELETE /mcp` with the id ends the session.
- Without a session, `GET` and `DELETE` get HTTP 405.
- Results omit the `2026-07-28` fields above, except `server/discover`.

**Change notifications**

A `2026-07-28` client may open `subscriptions/listen`, with `Accept` allowing
`text/event-stream` and a `notifications` filter in `params`. The first event is
`notifications/subscriptions/acknowledged`.

The lists never change and no resource is watched (`listChanged: false`,
`subscribe: false`). So no requested type is honored, and only keep-alives
follow. Closing the stream ends the subscription. A stopping server ends each
stream with the `subscriptions/listen` result.

**Slow tool calls**

A `tools/call` that finishes within about a second returns one JSON response. A
slower one streams when `Accept` allows `text/event-stream`; otherwise the
client waits. The result is the last event. Every two seconds before it comes
`notifications/progress` (with a `progressToken` in `params._meta`) or a
keep-alive comment. While the call is preparing the scene, the notification's
`message` names the step and how full the panel's progress bar is.

- `2026-07-28`: closing the connection cancels the call, streamed or not.
- `2025-11-25` and `2025-06-18`: a dropped connection does not cancel.
  `notifications/cancelled` with the request id does, and the call gets no
  response.

A cancelled call that has not started never runs. One still preparing the
scene (`transfer_data`, `run_simulation`, `update_params` or a resume) stops
with nothing sent, as at **Cancel**. Any other finishes, and its result is
discarded.

A call still running after 900 seconds is cancelled the same way, with an error
result.

**Errors**

A protocol failure is a JSON-RPC error. In `2026-07-28` it has this HTTP status:

| Status | Failure |
| --- | --- |
| `400` | malformed request, invalid parameters (including unknown tool), header mismatch, unsupported version |
| `404` | unknown method |
| `500` | internal error |

Session revisions send a method's error with HTTP `200`. The session and
version-header refusals above keep `400` and `404`.

A body that is not JSON, a batch and a body over 10 MB get `400`. A failure
inside a tool is not a protocol error: the call succeeds with `isError` set.

A call the server never ran because it stopped is the exception. It may have
arrived after **Stop MCP Server** or still been queued. In every revision it
gets JSON-RPC error `-32603` with HTTP `503`, never `isError`. The message is
("The MCP server was stopped, so this request was not carried out"). If the
call was already streaming (status `200`), the error is the last event.

These refusals happen before JSON-RPC handling:

| Status | Cause |
| --- | --- |
| `403` | disallowed `Origin` or `Host` |
| `404` | a path other than `/mcp` |
| `405` | `GET` or `DELETE` without a session |
| `406` | `Accept` does not allow `application/json` |
| `415` | body not declared `Content-Type: application/json` (non-UTF-8 `charset` included) |
| `400` | malformed request line or headers: a folded header, HTTP/1.1 without `Host`, or a repeated `Content-Type`, `Content-Length`, `Host` or `Mcp-*` |

Size, time and framing limits:

| Condition | Answer |
| --- | --- |
| A header section over 64 KiB, or a chunked trailer over 8 KiB | `431` |
| A chunk-size line over 4 KiB, or chunk framing over 1 MiB | `400` |
| A request whose line and header section do not arrive within 5 seconds | dropped without an answer, so idle clients cannot hold the 256 connection slots |
| A body not received within 60 seconds of the connection | `408` |
| An `Expect` other than `100-continue` | `417` |
| A `Transfer-Encoding` other than `chunked` | `501` |
| A request line with no HTTP version | `505` |
| A non-Unicode string in the JSON (unpaired `\ud800`) | `-32600`, no `id` |

Every refusal carries a JSON-RPC error with no `id`; `HEAD` gets headers only.

**Thread model**

Only Blender's main thread may change `bpy` data. So each request's worker
thread queues its tool call for Blender's timer callback:

```
  HTTP request comes in
      -> ThreadingHTTPServer hands it to a per-request worker thread
      -> worker thread enqueues the tool call on the main-thread task queue
      -> Blender's timer callback drains the queue and runs the tool
      -> worker thread resumes when the result is ready, serializes it and
         returns the HTTP response
```

- Open streams (`subscriptions/listen`, `GET /mcp`) do not stall other requests.
- Handlers run one at a time, so two calls never change the scene together.
- A handler can call `bpy.ops.*`.
- Long work (transfer, run, fetch, bake) runs asynchronously; the call only
  starts it.

**Example: calling a tool**

```bash
curl -s -X POST http://localhost:9633/mcp \
  -H 'Content-Type: application/json' \
  -H 'Accept: application/json, text/event-stream' \
  -H 'MCP-Protocol-Version: 2026-07-28' \
  -H 'Mcp-Method: tools/call' \
  -H 'Mcp-Name: run_python_script' \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/call",
       "params":{"name":"run_python_script",
                 "arguments":{"code":"import bpy; print(bpy.app.version_string)"},
                 "_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28",
                          "io.modelcontextprotocol/clientCapabilities":{}}}}'
```

**Example: reading the scene resource**

Use the same `_meta` and headers, with `Mcp-Method: resources/read`,
`Mcp-Name: blender://scene/current` and `params`
`{"uri": "blender://scene/current", "_meta": {...}}`.
`result.contents[0].text` holds the scene as JSON. Its `ttlMs` is `0`, since
the scene changes:

```json
{
  "jsonrpc": "2.0",
  "id": 3,
  "result": {
    "contents": [
      {
        "uri": "blender://scene/current",
        "mimeType": "application/json",
        "text": "{...}"
      }
    ],
    "resultType": "complete",
    "_meta": {"io.modelcontextprotocol/serverInfo": {"name": "zozo_contact_solver", "version": "..."}},
    "ttlMs": 0,
    "cacheScope": "private"
  }
}
```
:::

## See Also

- [Scene Setup via MCP](mcp_scene_setup.md): building a scene.
- [MCP Tool Reference](mcp_reference.rst): every tool.
- [Blender Python API](python_api.md): the same actions from Blender.
- [Security](../security.md#code-execution-risk-mcp): code-execution risk.
- [Troubleshooting](../troubleshooting.md#mcp-server): port conflicts, start
  failures.
