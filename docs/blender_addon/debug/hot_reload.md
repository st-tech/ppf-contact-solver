# Hot Reload

Hot reload applies add-on source edits without restarting Blender. You start a
small TCP reload server, and `blender_addon/debug/main.py` sends it commands.

## Before You Start

1. Run `./install-blender-addon.sh`. It links `blender_addon/` into Blender's
   extensions folder, so reloads load your edits.
2. Start Blender one of two ways:
   - Run `blender_addon/launch.sh`. It enables the add-on, then starts the
     reload (8765) and MCP (9633) servers two seconds later.
   - Start Blender yourself and start the server from the sidebar (below).

`launch.sh` notes:

- Without `PPF_BLENDER_BIN`, it finds Blender on macOS and Linux only.
- Linux also needs `DISPLAY`, else it exits.
- Unless the add-on is installed as `bl_ext.user_default.ppf_contact_solver`, it
  prints `addon not loaded, servers not started`.

| Variable              | Effect                                                              |
| --------------------- | ------------------------------------------------------------------- |
| `PPF_BLENDER_BIN`     | Path of the Blender executable to start.                            |
| `PPF_BLENDER_WINDOW`  | Window geometry, `WxH` or `X,Y,W,H`.                                |
| `DEBUG_PORT`          | Reload server port (default 8765).                                  |
| `MCP_PORT`            | MCP server port (default 9633).                                     |

## The Reload Server

Registering the add-on does not open the port. To start it:

1. In the **Backend Communicator** panel, tick **Debug Options**.
2. Under **Add-on Local Debug Server**, set **Port** if needed (default 8765,
   range 1024 to 65535; grayed out while running).
3. Press **Start** (**Start Reload Server**). Press **Stop** <!-- [feature] op:addon.start_reload_server --> <!-- [feature] op:debug.stop_render_animation -->
   (**Stop Reload Server**) to end it. <!-- [feature] op:addon.stop_reload_server -->

It listens on `localhost` only.

:::{warning}
The server runs any Python it receives, without authentication, from any local
process. Run it only while debugging. See
[Security](../security.md#debug-server).
:::

<!-- [feature] op:addon.trigger_reload --> <!-- [feature] op:addon.trigger_full_reload -->
The panel also has **Reload Add-on Now** (**Trigger Reload**) and
**Full Reload** (**Trigger Full Reload**). They match `reload` and
`full_reload` and error until the server is started. Python operators:
`bpy.ops.addon.start_reload_server`, `stop_reload_server`, `trigger_reload`,
`trigger_full_reload`. See
[Add-on Local Debug Server](../troubleshooting.md#add-on-local-debug-server).

A client sends one JSON object with a `command` key per connection. It reads
the reply until the server closes.

| Command       | Effect                                                                                  |
| ------------- | --------------------------------------------------------------------------------------- |
| `ping`        | Liveness check. Used by `debug/main.py status`.                                         |
| `reload`      | Disable, purge modules, re-enable, in one timer callback. `Reload timed out` after 30 s. |
| `full_reload` | Same, but disable and enable in separate event-loop ticks. `Full reload timed out` after 60 s. |
| `execute`     | Run `code` (required) on the main thread and return `print()` output. Only `bpy` is predefined. `timeout` in seconds (default 30). |
| `start_mcp`   | Start the MCP server on `port` (default `9633`). A running server keeps its port. |

Commands touching Blender run on the main thread before the reply. A reply is
one JSON object. Success has `status` `ok`. Failure has `error`, usually with
`status` `error`. Invalid JSON, or a missing or unknown `command`, gets `error`.

### `reload` vs `full_reload`

The JSON command is `full_reload`; the CLI subcommand is `full-reload`.

`reload` can miss RNA changes in nested `CollectionProperty` schemas. An example
is a new field on a `PropertyGroup` inside another's collection. `full_reload`
waits 0.3 s between disable and enable so Blender cleans up RNA. Use
`python blender_addon/debug/main.py full-reload` for property definition edits.

:::{warning}
**New PropertyGroup fields need `full-reload`, and sometimes a restart.**

If an added, removed or retyped property is still missing after `full-reload`,
restart Blender. The symptom: the UI looks right, but new fields are missing
from operators or profile exports.
:::

## The `debug/main.py` CLI

Run `blender_addon/debug/main.py` from a host shell. It talks to the reload
server (TCP 8765) and the MCP server (default 9633).

| Subcommand            | Description                                                                                |
| --------------------- | ------------------------------------------------------------------------------------------ |
| `status`              | Check both ports. For a running MCP server, print name, version and protocol versions. |
| `reload`              | Single-tick hot reload. The CLI waits up to 45 s.                                          |
| `full-reload`         | Two-phase reload for schema changes. The CLI waits up to 70 s.                             |
| `exec <code>`         | Execute Python inside Blender. Pass `-` to read from stdin.                                |
| `start-mcp`           | Ask the reload server to start the MCP server. `--port` selects the port.                  |
| `tools`               | List MCP tools. `--json` for raw JSON.                                                     |
| `call <tool> [json]`  | Invoke an MCP tool with JSON arguments. `--timeout SEC` (default 30). |
| `scene`               | Fetch the current scene via the MCP `blender://scene/current` resource.            |
| `resources`           | List MCP resources. `--json` for raw JSON.                                                 |
| `read <uri>`          | Print a resource's text; `--json` prints the raw envelope. |
| `runtests --backend real [names]` | Run the headless test rig. See [Running the test rig](#running-the-test-rig). |

Server used:

- `reload`, `full-reload`, `start-mcp`: reload server.
- `tools`, `call`, `scene`, `resources`, `read`: MCP server.
- `exec`: MCP's `run_python_script` if the server answers, else the reload
  server. <!-- [feature] tool:run_python_script -->

Global options go before the subcommand (`main.py --mcp-port 9635 tools`).

| Option             | Default     | Applies to |
| ------------------ | ----------- | ------------------------------------------------------ |
| `--host HOST`      | `localhost` | every subcommand except `runtests` |
| `--mcp-port PORT`  | `9633`      | `status`, `tools`, `call`, `exec`, `scene`, `resources`, `read` |

The CLI always uses reload port 8765, so run that server on its default. After
`start-mcp --port` with another port, pass it as `--mcp-port`.

### Running the Test Rig

`runtests` starts its own solver server per scenario, and Blender where needed.
It ignores your live Blender and the global options. `--backend` is required;
its only value is `real`.

| Option           | Effect                                                          |
| ---------------- | --------------------------------------------------------------- |
| `--list`         | Print the selected scenario names, and exit.        |
| `--shard I/N`    | Run share I (0-based) of N, balanced by duration (`shard_weights.json`). |
| `--parallel N`   | Worker pool size (default 1, sequential).                       |
| `--repeat N`     | Run the scenario list N times (default 1).                      |
| `--report PATH`  | Write the aggregated report to this path.                       |
| `--timeout SEC`  | Time limit per scenario (default 60).                           |

See `blender_addon/debug/TEST_RIG.md` for the rest.

### Examples

```bash
python blender_addon/debug/main.py status
python blender_addon/debug/main.py reload
python blender_addon/debug/main.py full-reload
python blender_addon/debug/main.py exec "print(bpy.app.version_string)"
python blender_addon/debug/main.py start-mcp --port 9633
python blender_addon/debug/main.py tools
python blender_addon/debug/main.py call run_python_script '{"code": "print(1+1)"}'
python blender_addon/debug/main.py scene
python blender_addon/debug/main.py resources
python blender_addon/debug/main.py read blender://scene/current
python blender_addon/debug/main.py runtests --backend real --list
```

:::{tip}
Pipe into `exec -` for exploration:

```bash
echo "import bpy; print(len(bpy.data.objects))" | \
    python blender_addon/debug/main.py exec -
```

Over MCP, `bpy`, `bmesh`, `mathutils` and `Vector` are predefined. Over the
reload port only `bpy` is.
:::

## Related Pages

- [Profiling](profiling.md): draw-time statistics over the same transport.
- [Troubleshooting](../troubleshooting.md#add-on-local-debug-server): sidebar
  controls and recovery.
- [MCP Server](../integrations/mcp.md#calling-a-tool-from-the-cli): tool calls
  from the CLI.

:::{admonition} Under the hood
:class: toggle

**What "reload" does**

Reload purges the add-on's modules from `sys.modules` (children first) and
re-imports. About one second later, previously running reload and MCP servers
restart on their old ports. CLI commands in that gap are refused, so wait.

<!-- [feature] msg:ADDON_OT_StopReloadServer.reload_server_stopped -->
If another program took the MCP port, the MCP server stays stopped. The system
console prints *MCP restart after reload failed* and the reason. It never moves
to another port. The running state is kept in `bpy.app.driver_namespace`, which
survives disable and enable.

**Timers and modal operators**

To avoid running freed code, teardown:

- sets the add-on's "ready" flag false first, so the persistent engine tick
  stops reading PropertyGroups;
- cancels every pending one-shot timer;
- asks the frame-pump modal to exit *before* unregistering its class, which
  would otherwise crash Blender.
:::
