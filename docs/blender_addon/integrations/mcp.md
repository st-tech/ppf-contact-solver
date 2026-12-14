# 🤖 MCP Server

The add-on bundles a [Model Context Protocol](https://modelcontextprotocol.io/)
(MCP) server. An external agent (Claude Desktop, an IDE plugin, an
automation script, a CI runner) connects over HTTP and calls tools that
connect to hosts, create groups, run a simulation, capture the viewport, or
run Python inside Blender. The server is off until you start it from the
**Solver** panel (see [Starting the Server](#starting-the-server)). For the
order in which an agent should build a scene, see
[Scene Setup via MCP](mcp_scene_setup.md).

```{figure} ../images/integrations/entry_points.svg
:alt: Diagram of three ways to drive the add-on. AI agents and automation use the MCP Streamable HTTP server on localhost:9633, which carries the label "localhost only (do not expose)". A person in the Blender sidebar uses Blender operators. A Python user calls the add-on's Python API. All three end in one box labeled Add-on core, then one box labeled Transport that lists the SSH, Docker, Docker over SSH and native connection types and leads to ppf-cts-server.
:width: 820px

The MCP server, the Blender sidebar and the add-on's
[Python API](./python_api.md) are three entry points to the same actions.
For the tools that start a transfer, a solve or a fetch, a `tools/call` runs
the same operator as the panel button and is refused when that operator's
availability check fails. All three entry points use the same transport to
`ppf-cts-server`. The label on the MCP box reads "localhost only (do not
expose)"; see [Security](#security).
```

## What MCP Gives You

- A JSON interface that does not change when the panel layout changes.
- Input checks on the tools that add pins, merge pairs and invisible
  colliders. A missing object, a missing vertex group, a merge of an object
  with itself or a sphere radius that is not positive is refused with an error
  that names the problem, and the add-on's [Python API](./python_api.md)
  applies the same checks.
- `run_python_script` for raw `bpy`, `bmesh` and `mathutils` access when no
  dedicated tool covers an operation, and `execute_shell_command` to run a
  shell command on the connected solver host.

## Starting the Server

1. In the **Solver** panel, expand the **MCP Server** box with its triangle.
   The box starts collapsed.
2. Optional: set **Port**. The range is 1024 to 65535 and the default is
   `9633`.
3. Click **Start MCP Server on Local**. The header changes from
   **MCP Server (Stopped)** to **MCP Server (Running :9633)**, with the live
   port in place of `9633`.

```{figure} ../images/integrations/mcp_row.png
:alt: The Solver panel with the MCP Server box expanded and the server stopped. The header reads MCP Server (Stopped). Below it, the Start MCP Server on Local button is outlined in red, next to a Port field that reads 9633.
:width: 500px

The expanded **MCP Server** box, at the bottom of the **Solver** panel, with
the server stopped. The red outline marks **Start MCP Server on Local**, and
the **Port** field shows the default, `9633`. While the server runs, the
button reads **Stop MCP Server** and the **Port** field is grayed out.
```

The server binds to the loopback on the **Port** value: `127.0.0.1` and, on a
host with IPv6, `::1` on the same port, so `http://localhost:PORT/mcp` works
whichever address a client resolves `localhost` to (some clients try `::1`
first and do not fall back). On a host without IPv6 it listens on `127.0.0.1`
only and says so: the Start message and `get_connection_info` (`mcp_server`,
with `listening` and `ipv6_note`) name it, and a client there uses
`http://127.0.0.1:PORT/mcp`. If either address of that port is in
use, the server waits for it to be released (five attempts with a growing
delay) and then refuses to start with an error that names the port; it never
listens on a different port. Set another **Port**, or end the program that
holds it; see [Troubleshooting](../troubleshooting.md#mcp-server).
Pressing Start with the server running and another **Port** that a program holds
is refused the same way and leaves the running server listening where it was.

Click **Stop MCP Server** to shut the HTTP listener down and close every live
MCP session. The server also stops when you disable the add-on or quit
Blender.

:::{warning}
The server binds to the loopback only (`127.0.0.1` and `::1`). Do **not**
port-forward it.
`run_python_script` and `execute_shell_command` run code for anyone who can
reach the port; see [Security](#security).
:::

## Adding the Server to an MCP Client

Start the server, then point your MCP client at

```
http://localhost:9633/mcp
```

using the **Streamable HTTP** transport. The server answers protocol
revisions `2026-07-28`, `2025-11-25` and `2025-06-18` on that one URL, so a
client of any of them connects without further setup (see
[Protocol](#protocol)). With a **Port** other than `9633`, use that port; the
**MCP Server (Running :port)** header names the one the server listens on.

For Claude Code, run:

```bash
claude mcp add --transport http zozo-contact-solver http://localhost:9633/mcp
```

Clients that declare servers in an `mcpServers` JSON file take an entry like
this one. Key names such as `type` vary by client, so follow the client's own
documentation for remote HTTP servers.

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

A client that supports only stdio servers needs a Streamable HTTP bridge,
for example [`mcp-remote`](https://www.npmjs.com/package/mcp-remote), to wrap
the endpoint.

## Security

`run_python_script` evaluates arbitrary Python inside Blender, as your
account. `execute_shell_command` runs an arbitrary shell command on the solver
host the add-on is connected to: on the remote machine for an SSH connection,
inside the container for a Docker or Docker over SSH connection (the container
is on your own machine for Docker and on the remote machine for Docker over
SSH), and on your own machine for a native connection. It needs a live
connection that is not busy with another operation. There is no sandbox, no
allowlist and no authentication, so anyone who can reach the port can run code
through both tools, on the solver host as well as in Blender.

These tools also act outside the scene. `git_pull_local` runs `git pull` in the
add-on folder. `git_pull_remote` and `compile_project` run `git pull` and a
release build on the connected host. `install_paramiko`, `install_docker` and
`install_cbor2` run `pip` with Blender's Python. `delete_log_file` deletes
the file the Console Log Export field holds, as the Debug panel's Delete Log
does, and refuses any other path; `set_console_log_path` can point the field at
any file. `force_terminate_server`,
with no connection, ends whatever process listens on the configured port of
this machine. `render_animation` with `overwrite` renders over the frame files
at the scene's output paths and deletes the rest of them once its first frame
has rendered. `migrate_pc2_cache` copies or
moves the `.blend` file's `data/` folder. `populate_example` runs one of the
add-on's example scripts as Python. `save_profile` with a `path`,
`export_usd`, `export_alembic`, `export_jupyter_notebook` and
`capture_viewport_image` write to a path the caller names, and a file already
at that path is rewritten. None is marked open-world, and of them only
`delete_log_file` is marked destructive, by its name. All of them work with
**Debug Options** off, so keep your client's approval prompts on for them as
well as for the tools marked destructive; see the annotations under
[Exposed Tools](#exposed-tools).

The server binds to the loopback only (`127.0.0.1` and `::1`), and the add-on
has no setting to change that. It refuses with HTTP 403 a request whose `Origin` or `Host` header names
anything but `localhost`, `127.0.0.1` or `::1` (see [Protocol](#protocol)),
which stops a web page you visit from driving the server through your browser,
including a page that points its own domain name at your machine. None of
these protections authenticates a caller.
[Security](../security.md#code-execution-risk-mcp) covers what to do about
this risk, including the ports not to forward and reviewing an agent's tool
calls, together with the debug server, a second port that runs Python.

## Exposed Tools

The [MCP Tool Reference](./mcp_reference.rst) lists every tool with its
parameters and description. It is generated from the handler sources at every
docs build. A running server lists the same tools through `tools/list`, which
also carries each input schema; the CLI's `tools` subcommand prints that list.

Each tool's description and input schema state what it needs, its units and
what it refuses. An argument that carries an add-on setting's value states
that setting's own limits in its schema, as `minimum` and `maximum`, the
`enum` identifiers its dropdown offers, or the length of a vector, and a
number past them is refused by name instead of being stored as the nearest
limit. An argument with an `enum` takes a member, or the same letters in
another case or with spaces around them (`" gpu "` for `GPU`); any other text
is refused. Do not match on a tool's description text; the wording can
change. A raw HTTP example of a `tools/call` is in the **Under the hood** box
under [Protocol](#protocol).

`tools/list` also carries behavior annotations. Tools named `get_*` and
`list_*` are marked read-only and idempotent, tools named `remove_*`,
`delete_*` and `clear_*` are marked destructive (`clear_*` also idempotent),
`resolve_all_intersections` is marked destructive because it rewrites vertex
coordinates, and `run_python_script` and `execute_shell_command` are marked
destructive and open-world. A few tools outside those names carry a hint the
test rig proved by reading the scene back before and after a call:
`scan_meshes` and `detect_isolated_static_vertices` are read-only, the tools
that only add (`create_group`, `add_invisible_wall` and the like) are marked
not destructive, and most `set_*` tools are marked idempotent. Every other tool
carries no annotation, so a client keeps the protocol default for it (it may
write and may destroy). A client can use the hints to decide when to ask before
running a tool.

### Reading Errors and Panel State

`get_latest_error` returns `local_error`, `remote_error` and `has_errors`.
`get_remote_status` also carries `crash_kind`, the cause of a solver crash,
and `violations`, what a refused Transfer found, as the viewport overlay draws
them. `get_cache_status` reports what the Solver panel warns about under its
bake buttons: missing cache files, the folder move a renamed `.blend` needs
(`migrate_pc2_cache`), and cache modifiers left on objects that belong to no
group (`remove_stale_caches`).
`get_console_lines` returns the add-on console as `console_lines` and
`line_count`, and `show_console` opens the console window. The console keeps
the last **Max Console Lines** lines, which `set_console_max_lines` sets (see
[Console](../troubleshooting.md#console-max-console-lines-and-console-log-export)).

`get_ui_element_status(element_type, element_name, category)` reports whether
a panel operator can run at that moment (`clickable`, the result of its
availability check) and the value of add-on properties. `element_type` is
`operator`, `property` or `all`, `element_name` narrows the answer to one
name, and `category` is `solver`, `dynamics`, `client` or `debug`. Use it to
check whether a button is available. It reports `clickable` as `true` or
`false`. When the button is unavailable and the operator says why, the reason
the panel shows as the greyed button's tooltip is `unavailable_reason`; a
button greyed without a tooltip carries none. A `poll_error` string appears
when the availability check itself raised. `element_name` for an operator is
its class name as the result lists it, for example `SOLVER_OT_Transfer`, or
its `bl_idname`; call without `element_name` to list the names, and a name
that matches nothing is an error. `refresh_ui` redraws the areas of the
current screen after a script changes state.

Some replies carry a field that reads what the panel draws beside a control.
`warnings` is the list of warning lines the panel shows (`get_connection_settings`
and `set_connection_settings` for the connection fields, `set_scene_parameters`
for the project name, and `run_simulation`, `resume_simulation`,
`resume_simulation_from` and `fetch_animation` for a mesh topology that changed
since the last transfer); an empty list means the panel shows none, and a
warning never stops the call. `capture_available` of
`get_pin_deformation_status` is the enable of the **Capture Deformation**
button, so it can be `true` for a pin that `is_deforming` does not name (a hair
pin moved by its parent). An assigned object flagged `missing` in `get_group`,
`get_active_groups` and `get_group_objects`, or a merge pair flagged `missing`
in `list_merge_pairs`, is one whose Blender object has been deleted, which the
panel draws as **(Missing)**; `remove_object_from_group` takes the row out by
the name reported.

Blender never calls a repeating timer again once it has raised, and it ends a
modal operator that raised. The add-on therefore reports such a failure instead
of leaving it silent: the traceback goes to Blender's console, a line
`[<site>] failed: <error>` is written to the add-on console that
`get_console_lines` returns, and the timer or operator carries on or ends
through its normal cleanup. An operation that stopped without an error of its
own is worth a look at the last lines there.

## Instructions and Prompts

The server's instructions tell an agent to read each tool's description and
input schema before calling it, and give the order a scene is built in:
connect, create a group, assign objects, constrain, set parameters, build,
solve, fetch. A client gets them from `server/discover`, and a session-bound
client also from its `initialize` result.

`prompts/list` and `prompts/get` offer four prompts. Each is a short starting
point that names the ordered steps of one workflow and leaves the detail to the
tools' own descriptions:

| Prompt              | Arguments                                                   | Workflow                                                        |
| ------------------- | ----------------------------------------------------------- | --------------------------------------------------------------- |
| `run_simulation`    | `backend`, `frames` (both optional)                         | Take a scene from unconfigured to fetched results.              |
| `pin_and_constrain` | `object_name` (required), `intent` (optional)               | Hold or drive part of a mesh with pins, colliders, or merges.   |
| `tune_parameters`   | `goal` (required)                                           | Choose parameters for a goal and read back what the solver got. |
| `diagnose_failure`  | `symptom` (required)                                        | Work from a failed or stalled solve's symptom to its cause.     |

`prompts/get` refuses a request that omits a required argument. The
`run_simulation` prompt is a workflow outline; it is not the `run_simulation`
tool, which starts a solve.

The `backend` argument of the `run_simulation` prompt is one of `ssh`,
`docker`, `linux_native`, `win_native` or `mac_native`, and `intent` of
`pin_and_constrain` is one of `hold`, `drive`, `stitch` or `collide`; case and
spaces around the text are ignored, as for a tool's enum argument, and any other
text is refused. `frames` is a whole number from 10 (the Frame Count field's
least) to 1048574 (the last frame of Blender's timeline), and a value outside it
is refused. An empty argument counts as left out. The tools that open a
connection are `connect_ssh`, `connect_docker`,
`connect_linux_native`, `connect_win_native` and `connect_mac_native`, and
`connect` uses the panel's current settings.

## Undo and Redo

A tool call that edits the file leaves one undo step, named `MCP: <tool>`, as
the panel control doing the same job does, so Ctrl+Z takes back that call and
nothing before it. A call that only reads, or is refused, leaves no step. Calls
whose panel button leaves none (connecting, transferring, running, fetching,
exporting, the debug tools) leave none either. A bake or a capture leaves its
step when the job finishes. `run_python_script` leaves a step whenever its code
ran, as the Text editor's Run Script does, unless the code itself undid, redid
or opened a file.

An undo takes back what the file holds, and a file on disk is not part of it.
A call that deletes a cache file (`clear_pin_deformation`,
`clear_static_deformation`, `clear_all_deformations` and
`remove_object_from_group`, which takes the object's playback cache with it)
leaves the file deleted when it is undone, and the records that named it come
back without the capture or the cache, as after the panel's own button. A
cache file a call wrote stays when the call is undone, unreferenced, until
`remove_stale_caches` or the next Clear removes it.

While the user is in the middle of an interaction, such as a transform being
dragged, a stroke or a knife cut, no panel button can be pressed, and a call
that would edit or read the scene is refused: every editing tool, bakes and
captures, and `clear_local_animation`, `fetch_animation`, `transfer_data`,
`update_params`, `run_simulation`, `resume_simulation`,
`resume_simulation_from`, `debug_transfer_without_build`, `export_usd`,
`export_alembic`, `render_animation`, `scan_meshes` and
`select_pin_vertices`. Reads, the abort and stop tools and the connection tools
still answer. Call again once the interaction is confirmed or canceled.
An open File Browser (an import or a path field's folder button) is no such
interaction: the panel stays usable beside it, and calls run.

Calling `bpy.ops.zozo_contact_solver.*` from a Python script pushes nothing, as
for any operator a script calls. As in Blender itself, a change to scene
settings made while a mesh is in Edit Mode is not part of the Edit Mode undo
steps.

## Tool Calls and Long-Running Tools

A tool that starts long work returns as soon as the work has started, with a
message such as `Data transfer initiated` or `Simulation started`, and the work
continues in Blender. Poll for the outcome:

| Tools that start work | Poll with |
| --- | --- |
| `connect` and the `connect_*` tools | `get_connection_info`: `connection_status.connected`, or `connection_status.error` for why an attempt failed or a connection was lost (empty, with the message in `superseded_error`, once a solver server of ours answers on the port a port-in-use failure named) |
| `start_remote_server`, `stop_remote_server`, `update_remote_status`, `transfer_data`, `run_simulation`, `resume_simulation`, `resume_simulation_from`, `update_params`, `terminate_simulation`, `save_and_quit_simulation`, `kill_other_solvers`, `delete_remote_data`, `debug_transfer_without_build`, `build_remote_scene` | `get_remote_status`: `current_status`, `progress`, `message`, `error` |
| `force_terminate_server` while connected | `get_remote_status`: `server_running` and `kill_report` |
| `refresh_solver_gpus` | `list_solver_gpus`: `probed` and the refreshed `devices`; `list_solver_builds` for the builds |
| `install_cbor2`, `install_paramiko`, `install_docker` | `get_install_status`: `installing`, then `last_result` and `last_error` |
| `render_animation` | `get_render_animation_status`: `running`, `frames_done` of `frames_total`, then `last_run` for how it ended |
| `debug_data_send` | `get_remote_status`: `current_status`, `error`; `debug_data_receive` then `get_debug_operation_results` |
| `execute_shell_command`, `git_pull_remote`, `compile_project` | `get_shell_command_result`: `exit_code`, `stdout`, `stderr` |
| `fetch_animation` | `get_fetch_status`: which frames are fetched into Blender |
| `bake_group_animation`, `bake_all_animation`, `capture_static_deformation`, `capture_pin_deformation`, `recapture_all_deformations` | `get_modal_job_status`: the running bake or capture job, and a Resolve All Intersections run started from the panel; `get_resolve_intersections_report` for how a Resolve Intersections or Resolve All Intersections run ended |

To stop work that has started, call `abort_operation` for a transfer, a
fetch, a build, or the scene's preparation for an upload that the panel
started (its Cancel beside the progress bar), `abort_bake` for a keyframe bake, `abort_static_deformation_capture`
or `abort_pin_deformation_capture` for a capture, `abort_resolve_intersections`
for the panel's Resolve All Intersections run, and `stop_render_animation`
for a Debug Render, then poll the same status tool until the job stops.
`stop_remote_server` also cancels a server start that is still launching. `terminate_simulation` ends a solve at once, and
`save_and_quit_simulation` saves the current state, then quits the solver.
Both, like `abort_operation`, are refused where the panel offers no button:
when no run is simulating, or nothing is in flight.
`kill_other_solvers` ends the solvers that are not this project's (a run an
earlier session left going), which `get_remote_status` counts as
`other_solvers` and names, where it can, in `other_solver_projects`. While the
server is building or running a different project, `get_remote_status`
reports it as `busy_project` with `busy_with` (`build` or `run`). When the
server takes up no run for a `run_simulation` or a resume, `get_remote_status`
gives the reason as `start_refusal` until another start, a build or the end of
the connection.
`disconnect` ends a connection, or cancels one that is still connecting, and
is refused while a transfer or a fetch is running.

The result's `content` holds the tool's return value as JSON text, and
`structuredContent` holds the same value parsed when it is a JSON object. A
tool that reports a failure sets `isError`, so a failure never arrives as a
successful result. A call that
takes longer than about a second can stream its answer; see the slow-call
details under [Protocol](#protocol).

## Calling a Tool from the CLI

The debug CLI is the script `blender_addon/debug/main.py` in the source tree.
It needs a checkout of the repository and Python 3 (standard library only), and
the paths below are relative to the repository root. The global options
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

`--timeout` belongs to the subcommand: on `call` it is the request timeout
(default 30 s). The full subcommand list is printed by
`python blender_addon/debug/main.py --help`.

## Resources

The server offers one resource through `resources/list` and `resources/read`:

| URI                       | Content                                                                                           |
| ------------------------- | ------------------------------------------------------------------------------------------------- |
| `blender://scene/current` | Objects, frame range and solver-relevant properties of the scene open in Blender, read on demand. |

Each read returns the scene as it is at that moment. An unknown URI returns a
JSON-RPC error with code `-32602` whose `data.uri` names it (`-32002`, the code
those revisions define, on a `2025-11-25` or `2025-06-18` session). The CLI's
`read blender://scene/current` prints the resource body. A raw HTTP example of
`resources/read` is in the **Under the hood** box under [Protocol](#protocol).

## Protocol

The server speaks MCP over Streamable HTTP on one endpoint and answers three
protocol revisions, so a client of any of them connects without configuration.

| Property  | Value                                                                                                   |
| --------- | ------------------------------------------------------------------------------------------------------- |
| Revisions | `2026-07-28` (stateless, no handshake), and `2025-11-25` and `2025-06-18` (session-bound, open with `initialize`) |
| Transport | Streamable HTTP on the single endpoint `/mcp`                                                           |
| Requests  | `POST /mcp`, one JSON-RPC request or notification per POST; batches are refused                         |
| Methods   | `server/discover`, `tools/list`, `tools/call`, `resources/list`, `resources/templates/list` (always empty), `resources/read`, `prompts/list`, `prompts/get`; `subscriptions/listen` for `2026-07-28`; `initialize` and `ping` for `2025-11-25` and `2025-06-18` |
| Lists     | Never paged; a request carrying a `cursor` is refused                                                   |
| Origin    | An `Origin` or `Host` other than `localhost`, `127.0.0.1` or `::1` is refused with HTTP 403; an HTTP/1.1 request with no `Host`, or an empty one, with HTTP 400 |
| CORS      | Enabled on every response                                                                               |

The server reads the revision from the request itself. A request is
`2026-07-28` when its `params._meta` carries
`io.modelcontextprotocol/protocolVersion`, or when its `MCP-Protocol-Version`
header names `2026-07-28` or later. Every other request belongs to a
`2025-11-25` or `2025-06-18` session, whichever its `initialize` negotiated.

To learn what the server speaks before sending anything else, call
`server/discover`. It needs no session in either revision and answers with
`supportedVersions`, the server's `capabilities` and its `instructions`.

:::{admonition} Under the hood
:class: toggle

**A `2026-07-28` request**

There is no handshake and no session: every request is self-contained. It is a
`POST /mcp` whose body carries the protocol version and the client's
capabilities in `params._meta`, and whose headers repeat what the body says:

| Where          | What                                                                                                    |
| -------------- | ------------------------------------------------------------------------------------------------------- |
| `params._meta` | `io.modelcontextprotocol/protocolVersion`: `"2026-07-28"` (required)                                    |
| `params._meta` | `io.modelcontextprotocol/clientCapabilities`: an object, `{}` at least (required)                       |
| Header         | `MCP-Protocol-Version`: the same version as the body                                                    |
| Header         | `Mcp-Method`: the request's `method`                                                                    |
| Header         | `Mcp-Name`: the tool name for `tools/call`, the URI for `resources/read`, the prompt name for `prompts/get` |
| Header         | `Accept`: when sent, it must allow `application/json`; add `text/event-stream` to let a slow tool call answer on a stream |

A request missing either `_meta` field is refused with error `-32602`. So is a request whose
`_meta` is not an object, whose `progressToken` is neither a string nor an
integer, whose `clientInfo` is not an object with a string `name` and
`version` (`title`, `description` and `websiteUrl` are strings when sent),
whose `clientCapabilities` holds an `elicitation`, `experimental`,
`extensions`, `roots`, `sampling` or `tasks` that is not an object, or whose
`logLevel` is not one of `debug`, `info`, `notice`, `warning`, `error`,
`critical`, `alert`, `emergency`. A `2025-11-25` or `2025-06-18` request is
held to the shapes that apply to it: `_meta`, `progressToken`, and the
`capabilities` and `clientInfo` of `initialize`. A
header that is missing or disagrees with the body is refused with `-32020`. A
version this revision does not serve is refused with `-32022`, and the error's
`data.supported` lists the versions to retry with. An `Mcp-Name` that is not
plain ASCII is sent as `=?base64?<Base64 of its UTF-8>?=`.

A result carries `resultType: "complete"` and names the server under `_meta`.
The results of `server/discover`, the four list methods (`tools/list`,
`prompts/list`, `resources/list` and `resources/templates/list`) and
`resources/read` also carry the caching hints `ttlMs` and `cacheScope`.

**A `2025-11-25` or `2025-06-18` session**

The client sends `initialize` first, with `protocolVersion`, `capabilities`
and `clientInfo`; one missing any of them is refused with `-32602`. The response
names the version the client asked for when it is `2025-11-25` or `2025-06-18`,
and `2025-11-25` otherwise, carries the server's instructions, and comes with
an `Mcp-Session-Id` header. Every later request sends that id back, and may
send an `MCP-Protocol-Version` header naming either version; one naming any
other is refused with HTTP 400. A request with no id is refused with HTTP 400,
except `server/discover`, which needs no session. A request naming a session
that has ended is answered HTTP 404, which tells the client to send a new
`initialize`. `ping` answers an empty result. A `GET /mcp` with
`Accept: text/event-stream` and the session id opens a stream that carries only
keep-alive comments, since the server never pushes events, and a `DELETE /mcp`
with the id ends the session. A session `GET` whose `Accept` excludes
`text/event-stream` is answered HTTP 406; with no `Accept` at all it opens the
stream. Without a session, `GET` and `DELETE` are answered with HTTP 405. Results in these revisions carry none of the fields
listed above for `2026-07-28`, except the result of `server/discover`, which
carries them in every revision.

**Change notifications**

A `2026-07-28` client may open `subscriptions/listen`, with an `Accept` that
allows `text/event-stream` and a `notifications` filter in `params`. The answer
is an event stream whose first event is
`notifications/subscriptions/acknowledged`. The tool, prompt and resource lists
never change while the server runs and no resource is watched, which is what
`listChanged: false` and `subscribe: false` in the capabilities say, so the
acknowledgment honors none of the requested types and the stream then carries
only keep-alive comments. Closing it ends the subscription. When the server
stops, it ends each stream with the `subscriptions/listen` result.

**Slow tool calls**

A `tools/call` that finishes within about a second is answered with a single
JSON response. A slower one, when the request's `Accept` allows
`text/event-stream`, is answered on an event stream. The result is the last
event, preceded every two seconds by a `notifications/progress` event when
the request's `params._meta` carried a `progressToken`, or by a keep-alive
comment otherwise. A client that does not accept a stream waits on the
connection.

In `2026-07-28`, closing the connection cancels the call, whether or not the
client accepts a stream: the server watches the connection while the call
waits, so a call still queued behind one that holds the main thread never
runs, and one already running finishes with its result discarded. On a
`2025-11-25` or `2025-06-18` session a dropped connection does not cancel the
call, as those revisions ask; a `notifications/cancelled` naming the request's
id does, and the cancelled call gets no response. A call still running
after 900 seconds is abandoned and answered with an error result, though the
handler may still be running on Blender's main thread; a call that never
started, behind one that holds the main thread, is dropped from the queue.

**Errors**

A protocol failure is a JSON-RPC error. In `2026-07-28` it carries the HTTP
status that belongs to it: `400` for a malformed request, invalid parameters
(including an unknown tool name), a header mismatch or an unsupported version,
`404` for an unknown method, and `500` for an internal error. The
`2025-11-25` and `2025-06-18` revisions define no status for a method's own
error, and their clients read any status but 2xx as a broken connection, so on
such a session the error travels with HTTP `200`; only the session and
version-header refusals described above keep their `400` and `404`. A body that is
not JSON, a JSON-RPC batch and a body over 10 MB are refused with `400`. A
failure inside a tool is not a protocol error: the call succeeds with
`isError` set. The one exception is a call the server never carried out because
it was stopped, whether it arrived after **Stop MCP Server** or was still queued
when the server stopped: it gets the JSON-RPC error `-32603` ("The MCP server
was stopped, so this request was not carried out") with HTTP `503`, in every
revision, and never an `isError` result, so a client cannot mistake it for a
tool that ran and failed. A call that had waited so long that its answer was
already on an event stream (see "Slow tool calls") has sent its `200` status
by then, so the same error arrives as the stream's last event.

Some refusals happen before any JSON-RPC handling: `403` for a disallowed
`Origin` or `Host`, `404` for any path other than `/mcp`, `405` for a `GET`
or `DELETE` without a session, `406` for an `Accept` header that does not
allow `application/json`, `415` for a body not declared
`Content-Type: application/json` (a `charset` other than UTF-8 included), and
`400` for a malformed request line or header section, such as a header folded
onto a second line, an HTTP/1.1 request with no `Host`, or a single-valued
header (`Content-Type`, `Content-Length`, `Host` and the `Mcp-*` headers) sent
twice. A header section over 64 KiB, or a chunked trailer over
8 KiB, is answered `431`; a chunk-size line over 4 KiB, or chunk framing over
1 MiB in all, `400`. A request whose line and header section do not arrive within
5 seconds is dropped without an answer (so a client that connects and
sends nothing cannot hold one of the 256 connection slots), and a body that does
not arrive within 60 seconds of the connection is
answered `408`, an `Expect` other than `100-continue` `417`, a
`Transfer-Encoding` other than `chunked` `501`, and a request line with no HTTP
version `505`. Every refusal, these included, carries a JSON-RPC error
with no `id`; a `HEAD` request gets the headers alone. A request whose JSON
holds a string that is not Unicode text (an unpaired `\ud800` escape) is
refused with `-32600` and no `id`, so nothing of it is echoed back.

**Thread model**

The server is a `ThreadingHTTPServer`. Its accept loop runs on one daemon
thread and passes each accepted request to a worker thread. A worker cannot
change `bpy` data itself: only Blender's main thread may, because a change from
another thread would race the UI. A worker therefore queues the tool call, and
Blender's persistent timer callback takes the queue and runs each handler on
the main thread.

```
  HTTP request comes in
      -> ThreadingHTTPServer hands it to a per-request worker thread
      -> worker thread enqueues the tool call on the main-thread task queue
      -> Blender's timer callback drains the queue and runs the tool
      -> worker thread resumes when the result is ready, serializes it and
         returns the HTTP response
```

Practical consequences:

- A thread per HTTP request means a `subscriptions/listen` stream, or the
  blocking `GET /mcp` keep-alive stream of a `2025-11-25` or `2025-06-18`
  session, does not stall other requests.
- Handlers run one at a time on the main thread, so two `tools/call` requests
  never change the scene together.
- A handler runs from Blender's timer callback and can call `bpy.ops.*`.
- A handler should not block for long. Long-running work (transfer, run,
  fetch, bake) runs asynchronously in the add-on, and the tool call starts it
  and returns.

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

`resources/read` takes the same `_meta` and headers as above, with the header
`Mcp-Method: resources/read`, the header `Mcp-Name: blender://scene/current`
and `params` of `{"uri": "blender://scene/current", "_meta": {...}}`. The
response is a JSON-RPC envelope whose `result.contents[0].text` holds the scene
as JSON. The scene changes between reads, so its caching hint is `ttlMs: 0`:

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

- [Scene Setup via MCP](mcp_scene_setup.md): the order and the checks an
  agent follows when it builds a scene.
- [MCP Tool Reference](./mcp_reference.rst): every tool, its parameters and
  its description.
- [Blender Python API](./python_api.md): the same actions, called from
  Blender's text editor instead of over HTTP.
- [Security](../security.md#code-execution-risk-mcp): the code-execution risk
  of the MCP and debug ports.
- [Troubleshooting](../troubleshooting.md#mcp-server): port conflicts and
  start failures.
