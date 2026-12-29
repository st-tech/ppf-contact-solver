# 🔌 Connections

Pick the connection **Type** that matches where the solver runs.

| Type | Use when | See |
| ---- | -------- | --- |
| **Windows Native** | Subprocess on this Windows machine: CUDA, ROCm, or CPU | [Windows](windows.md) |
| **macOS Native** | Subprocess on this Apple-silicon Mac: Metal or CPU | [macOS](macos.md) |
| **Linux Native** | Subprocess on this Linux machine: CUDA, ROCm, or CPU | [Linux](linux.md) |
| **Docker** | Container on this machine's Docker daemon | [Docker (Local)](docker.md) |
| **Docker over SSH** / **Docker over SSH Command** | Container on a remote Docker host | [Docker over SSH](docker_over_ssh.md) |
| **SSH** / **SSH Command** | **Directly** on a remote Linux host | [SSH (Direct)](ssh.md) |

- The first three are the **native** types. The add-on starts the solver as a
  child process. Only your own platform's type works.
- The last three rows are the **remote** types. The add-on reaches the solver
  through the Docker daemon or over SSH.
- The **solver host** is what runs `ppf-cts-server`: this machine (native),
  the remote host (**SSH**, **SSH Command**), or the container (Docker types).
- A new scene starts on your platform's native type.

<!-- [feature] prop:FetchedFrameItem.run -->
<!-- [feature] op:solver.fetch_remote_data -->
<!-- [feature] op:solver.transfer --> <!-- [feature] op:solver.run -->
Every type uses the same panel flow: **Connect** ->
**Start Server on Remote** -> **Transfer** -> **Run** ->
**Fetch All Animation**.

See also [choosing the build](#choosing-the-build-compute-device-and-gpu-backend),
[picking a GPU](#picking-a-gpu) and [Remote Hardware](#remote-hardware).

```{toctree}
:maxdepth: 1
:hidden:

windows
macos
linux
docker
docker_over_ssh
ssh
profiles
```

```{figure} ../images/connections/transport_topologies.svg
:alt: Five rows of block diagrams, one per connection layout, from top to bottom: Linux Native and macOS Native; SSH and SSH Command; Docker; Docker over SSH and Docker over SSH Command; Windows Native. Blue solid arrows carry lifecycle commands and purple dashed arrows carry TCP traffic to ppf-cts-server.
:width: 820px

Where each piece runs, for all eight types. Blue solid arrows carry lifecycle
commands (start, stop, exec, port check). Purple dashed arrows carry TCP to
`ppf-cts-server`. See also [Docker (Local)](docker.md) and
[Docker over SSH](docker_over_ssh.md).
```

## What Happens When You Connect

A solver session starts with two button presses. The panel stays usable
meanwhile.

1. **Connect** opens the connection (local process, SSH session, or container)
   and checks the solver folder:
   - Native types: **Solver Path** must hold the **Compute Device** build.
     Otherwise the connection is refused with an error. Correct the path and
     press **Connect** again. <!-- [feature] prop:SSHState.win_native_path --> <!-- [feature] prop:SSHState.mac_native_path --> <!-- [feature] prop:SSHState.linux_native_path -->
   - Remote types: the path must hold a solver in any layout. If not, an error
     shows but the connection stays open. The fields from **Type** through the
     path are grayed out while connected. Press **Disconnect**, correct the path, and
     **Connect** again. The **Compute Device** build is checked at
     **Start Server on Remote**.
   - If the host, container, or Docker daemon is unreachable, **Connect** fails
     and shows why. See [Troubleshooting](../troubleshooting.md).
   - While disconnected, changing **Type** clears the failed connection's error.
2. **Start Server on Remote** starts `ppf-cts-server` and waits up to
   **16 seconds** for it to be ready.
   - A server error shows at once.
   - On timeout, remote types show the last 20 lines of `server.log`. Native
     types point to `server.log` in the solver folder.
   - A native type attaches to a server already listening on the port.

### Project Name

**Project Name** names the solver host's folder for this scene. It holds the
uploaded scene, simulated frames, saved states and cached results.

- Give each scene its own name. Files sharing a name share one project.
- A **Transfer** from either removes the frames and saved states the other
  produced.
- The same name reaches the same project later, from the reopened `.blend` or
  a notebook (see [JupyterLab](../workflow/sim/jupyterlab.md)).

Renaming while connected switches projects on the same server, with no
reconnect:

- The next **Transfer** builds under the new name. The old project stays on the
  solver host, and renaming back reaches it.
- The scene forgets which frames it fetched, so **Fetch All Animation**
  fetches every frame. Animation on the objects stays until overwritten or
  cleared.
- The field is grayed out while the server starts or stops, or a request is in
  flight. It is also grayed out during a build, run, transfer or fetch. MCP
  refuses a change then.
- A script can still set a name then, and it waits. The panel reads *Still on
  project '...': the next Transfer or Run switches*. See
  {ref}`Troubleshooting <project-still-busy>`.

<!-- [feature] op:main.project_name_from_file --> <!-- [feature] frontend:ForceField.empty -->
With a saved `.blend` and an empty or `unnamed` **Project Name**, a copy icon
(**Use Filename**) fills in the file name.

(connect-unavailable)=

### When Connect Is Unavailable

**Connect** is grayed out until all of these hold:

| Requirement | What the panel shows when it is not met | Fix |
| ----------- | --------------------------------------- | --- |
| **Project Name** is not empty, holds only letters, digits, `.`, `-` and `_`, does not start with `--` or end with `.`, and is not a Windows device name such as `CON` | *Project name should not contain spaces or special characters* for a bad character; nothing for an empty name | Edit the name |
| The required field is filled: **Host** (**SSH**, **Docker over SSH**), **SSH Command** (the two Command types), **Container** (Docker types), **Solver Path** (native types) | The empty field | Fill it in |
| **SSH Key** (**SSH**, **Docker over SSH**), **Remote Path** (**SSH**, **SSH Command**), **Container Path** (Docker types) and **Solver Path** (native types) hold no control character, and on Windows none of `< > " \| ? *`. A Windows **Solver Path** also cannot hold `;`, the `PATH` separator | *Path cannot contain* and the character | Remove the character, or rename the folder | <!-- [feature] prop:SSHState.ssh_remote_path -->
| The needed Python module is installed: `paramiko` (SSH-based types), `docker` (**Docker**) | A banner above the profile row and an install button | Click **Install Paramiko to Add-on Directory** or **Install Docker-Py to Add-on Directory** and wait | <!-- [feature] op:ssh.install_docker -->
| No connection attempt is running and you are not connected | While connecting, the button reads **Connecting...**; once connected, it is grayed out | Wait, press **Cancel**, or press **Disconnect** | <!-- [feature] op:ssh.cancel_connect --> <!-- [feature] op:ssh.cancel_start_server --> <!-- [feature] op:solver.encode_cancel -->

- Spaces, parentheses, quotes and other punctuation are allowed.
- A leading `~` is expanded in **Remote Path** (the SSH host expands it).
- It is not expanded in **SSH Key**, **Container Path**, or **Solver Path**.
  Write full paths there.

### Canceling

During **Connect** or **Start Server on Remote**, the button reads
**Connecting...** or **Server Starting...** and a **Cancel** button appears.

- **Cancel** during **Connecting...** returns to disconnected. Use it for a
  host that is not answering.
- An uncanceled connect is abandoned after **60 seconds** with *Connection
  timed out*. You can **Connect** again.
- **Cancel** during **Server Starting...** stops the launch and the server,
  like **Stop Server on Remote**. You stay connected. <!-- [feature] op:ssh.stop_server -->

### Disconnecting and Stopping the Server

<!-- [feature] op:object.resolve_all_intersections_abort --> <!-- [feature] op:ssh.abort --> <!-- [feature] op:solver.bake_abort --> <!-- [feature] op:solver.pin_capture_abort --> <!-- [feature] op:solver.capture_abort --> <!-- [feature] op:solver.terminate -->
- **Disconnect** closes the connection and leaves the server running, on every
  type. The next **Connect** reaches it again, unless it has since idle-stopped.
- **Stop Server on Remote** ends the server. An unused server also stops itself
  (see [Idle Server Stop](#idle-server-stop)).
- On Linux or macOS hosts, stopping the server does not end a running
  simulation. Press **Terminate** first. If the server is gone, start it again
  to get **Terminate**.
- Both buttons are grayed out during *Data Sending...*, *Data Receiving...*,
  *Fetching Animation...* or *Applying Downloaded Animation...*. Press
  **Abort** under the progress bar, or wait.
- A running solve does not gray them out. See
  [Disconnecting While a Simulation Runs](../workflow/sim/simulating.md#disconnecting-while-a-simulation-runs).

<!-- [feature] op:ssh.open_profile --> <!-- [feature] op:ssh.save_profile -->
:::{tip}
**Save the connection once it works.** After a successful **Connect**, press
**Disconnect**, then the **Save Profile** icon. **Open Profile** later fills in
every field. The profile row is disabled while connected. See
[Connection Profiles](profiles.md).
:::

### Idle Server Stop

<!-- [feature] prop:SSHState.server_idle_timeout -->
A server is idle when no Blender is connected and no simulation or build is
running. After **Stop Idle Server After (s)** idle seconds, it stops. Press
**Start Server on Remote** to use the host again.

<!-- [feature] prop:State.show_connection_advanced -->
Both settings are in the Connection box's collapsed **Advanced** box:

| Setting | Default | What it does |
| ------- | ------- | ------------ |
| **Stop Idle Server After (s)** | `60` | Idle seconds before the server stops itself. `0` keeps it until **Stop Server on Remote**. Applied at server start, so set it first. |
| **Ping Interval (s)** | `10` | Seconds between Blender's pings, which keep the server alive. Range 1 to 3600. Takes effect at once. | <!-- [feature] prop:SSHState.ping_interval -->

**Ping Interval** must be shorter than **Stop Idle Server After (s)**, unless
that is `0`. Otherwise:

- The box shows *Ping Interval must be shorter than the idle time*. <!-- [feature] hint:_draw_connection_advanced.ping_interval_must_be_shorter_than -->
- **Start Server on Remote** refuses with *Ping Interval (N s) must be shorter
  than Stop Idle Server After (M s), or the server stops while connected*. <!-- [feature] msg:REMOTE_OT_StartServer.ping_interval_s_must_be_shorter -->

(connections-from-mcp)=

## Connecting from MCP

<!-- [feature] panel:MAIN_PT_RemotePanel -->
Every **Backend Communicator** control that sets up or drives a connection has
an [MCP](../integrations/mcp.md) tool. See the
[MCP Tool Reference](../integrations/mcp_reference.rst) for arguments. A tool
is refused wherever the panel refuses the button.

| Panel | MCP tool |
| ----- | -------- |
| **Type** and the fields, then **Connect** | `connect_ssh` (**SSH**, or **Docker over SSH** with a `container`), `connect_docker`, `connect_linux_native`, `connect_win_native`, `connect_mac_native` | <!-- [feature] tool:connect_ssh --> <!-- [feature] tool:connect_docker --> <!-- [feature] tool:connect_linux_native --> <!-- [feature] tool:connect_win_native --> <!-- [feature] tool:connect_mac_native -->
| Any field without connecting, the **Advanced** settings, and **SSH Command** | `set_connection_settings` (read with `get_connection_settings`, which also returns warning lines), then `connect` | <!-- [feature] tool:get_connection_settings --> <!-- [feature] tool:set_connection_settings -->
| **Project Name** | `set_scene_parameters(project_name=...)` | <!-- [feature] tool:set_scene_parameters -->
| **Disconnect**, and **Cancel** while connecting | `disconnect` | <!-- [feature] tool:disconnect -->
| **Start Server on Remote** | `start_remote_server` |
| **Stop Server on Remote**, and **Cancel** while the server starts | `stop_remote_server` |
| **Force Terminate Process** | `force_terminate_server` |
| **Cancel** and **Abort** of a transfer | `abort_operation` | <!-- [feature] tool:abort_operation -->
| **Compute Device**, **GPU Backend** | `set_connection_settings` or the `device` and `gpu_backend` arguments; `list_solver_builds` reports what the host holds. A CUDA or ROCm `gpu_backend` is refused while the device is CPU. | <!-- [feature] tool:list_solver_builds -->
| **GPU** dropdown and refresh button | `list_solver_gpus`, `set_solver_gpu`, `refresh_solver_gpus` | <!-- [feature] tool:list_solver_gpus --> <!-- [feature] tool:set_solver_gpu -->
| **Open Profile**, **Save Profile** and **Clear Profile** | `list_profiles`, `load_profile`, `save_profile` and `clear_profile_path` with `kind="CONNECTION"` | <!-- [feature] op:ssh.clear_profile -->
| Status and error lines | `get_connection_info`, `get_remote_status`, `get_latest_error` | <!-- [feature] tool:get_connection_info -->
| **Update Stat** | `update_remote_status` | <!-- [feature] op:solver.update_status -->
| **Show Console** | `show_console`, `get_console_lines` | <!-- [feature] op:solver.show_console -->

`connect`, the `connect_*` tools and `start_remote_server` return at once. Poll
`get_connection_info` until `connection_status.connected` is true. After a
start, also wait for `connection_status.server_running`. A failure reason is in
`connection_status.error`.

## Port Usage at a Glance

| Port | Role | Default |
| ---- | ---- | ------- |
| Server | Solver TCP listener (`ppf-cts-server`) | `9090` |
| MCP | MCP Streamable HTTP server (for AI integration) | `9633` |
| Debug server | **Add-on Local Debug Server** under **Debug Options**, off until you press **Start** | `8765` | <!-- [feature] prop:State.debug_mode --> <!-- [feature] prop:StaticOpItem.frame_start --> <!-- [feature] prop:PinOperation.frame_start -->
| JupyterLab | The **Port** field of the JupyterLab box | `8080` |

<!-- [feature] op:solver.jupyter_open -->
Only the server port reaches the solver host. MCP and debug servers stay on the
Blender machine. The JupyterLab **Port** only sets what **Open URL** opens. See
[JupyterLab](../workflow/sim/jupyterlab.md) and
[Security](../security.md#where-the-trust-boundaries-are).

The server port:

- Is the **Docker Port** field (1024-65535), drawn only on the Docker types.
- Other types use the value **Docker Port** holds, `9090` by default.
- A [connection profile](profiles.md) sets it with the `docker_port` key.
- Is read at **Connect**. To change it, **Disconnect**, edit, and **Connect**.

The **Port** field of **SSH** and **Docker over SSH** is the SSH login port
(default `22`).

(docker-port-publishing)=

### Publishing the Port for Docker

All three Docker types need the server port published with the same number on
both sides (`-p 9090:9090`). The add-on connects to that number on the Docker
host.

The add-on checks only that the container port is published:

- Not published: it refuses, as below.
- Published under another host number (`-p 9190:9090`): the check passes.
  **Start Server on Remote** then fails with *Server reached SERVER_READY but
  the client cannot reach it*.

| Type | When it checks | Message | <!-- [feature] prop:SOLVER_OT_DegenerateTessellationDialog.message -->
| ---- | -------------- | ------- |
| **Docker** | At **Connect** | *Container 'NAME' does not publish port N to this machine, so the add-on cannot reach the solver inside it. Recreate it with '-p N:N'.* |
| **Docker over SSH**, **Docker over SSH Command** | At **Start Server on Remote** | *Docker port N is not exposed on container 'NAME'. Please expose the port with '-p N:N' when starting the container.* |

- The add-on cannot publish a port on an existing container. Recreate it with
  `docker run -p N:N`, or add the mapping to your compose file.
- **Docker** accepts a `--network host` container as is. The Docker over SSH
  check does not.

:::{note}
`-p 9090:9090` exposes the port on every network interface of the Docker host.
See [Network exposure of the solver port](../security.md#network-exposure-of-the-solver-port).
:::

## Port Already in Use

A taken server port shows an error with a **Force Terminate Process** button.
Native types read *Port N is in use*. Remote types read *Server port N is
already in use on the remote host ...*.

On a native type, a `ppf-cts-server` left from an earlier Blender session is
not an error: the add-on attaches to it. A server running a different build is
refused (see {ref}`Attaching to a running server <attach-mismatch>`). Any other
listener gives the in-use error.

### What Force Terminate Process Ends

- **Native type**, not connected or attached to a server this add-on did not
  start: every process listening on the port.
  - On Windows, their child processes too.
  - This can include a non-solver program. Read the line under the button first.
- **Native type**, connected to a server this add-on started: only that server.
- **Remote type**: only a `ppf-cts-server` started with `--port N`, on the host
  or in the container.

### When the Force Terminate Process row is drawn

The row appears under the error text, outside the collapsible Connection box.
It shows only while one of these failures stands:

- A **protocol version mismatch**, typically an old server left after an add-on
  update.
- **Any error while not connected** (native types only).
- **Any error naming a held port**, connected or not:
  - *Port N is in use*
  - *A solver server is already running on port N*
  - *Server port N is already in use on the remote host*

Build and transfer refusals (a stray isolated vertex, an unusable rest shape)
have their own repair buttons instead.

One line under the button says what it would act on:

| Line | Types | Meaning |
| ---- | ----- | ------- |
| *A solver server is listening on port N* | Native | A `ppf-cts-server` answers on that port of this machine. |
| *Port N is held by another program* | Native | Something else has the port. |
| *The program on port N has not answered* | Native | A busy server, or something else. The line updates when it answers. |
| *Nothing is listening on port N* | Native | The port is free; the error is about something else. |
| *A solver server is listening on port N of the solver host* | Remote | The add-on has a running server on this connection. |
| *Cannot check port N from here: ...* | Remote | No server is running on this connection, so the port cannot be inspected. The button ends a matching `ppf-cts-server`. |

- On a remote type the row is drawn only **while connected**.
- On a native type, the *Port N is in use* error and button hide once a
  `ppf-cts-server` answers on that port.

### What the Button Reports

Blender's status bar reports the result. *(where)* is *this machine* (native),
*container NAME* (Docker types), or *the solver host* (**SSH**, **SSH
Command**).

| Report | Meaning |
| ------ | ------- |
| *Killed pid N on port P (where).* followed by *Press Connect to start a new one.* (a native type that is not connected) or *Press Start Server to launch a new one.* (connected) | The listed processes were ended. |
| *... Still running after the kill: pid N.* (warning) | A listed process survived the forced end. |
| *No ppf-cts-server was listening on port P (where).* (warning), followed by the same next-step sentence | Nothing matched, so nothing was ended. |
| *Could not inspect port P (where): reason* (error) | The port could not be checked, for example because `lsof` (macOS, Linux), `netstat` (Windows) or remote `pgrep` is missing. | <!-- [feature] msg:SOLVER_OT_ForceTerminatePort.could_not_inspect_port -->
| *Force Terminate Process: the connection is busy, try again* (warning) | Something else started between the click and the kill. | <!-- [feature] msg:SOLVER_OT_ForceTerminatePort.force_terminate_process_the_connection_is -->

(choosing-the-build)=

## Choosing the Build: Compute Device and GPU Backend

Each solver build targets one backend: CUDA, ROCm, Metal, or CPU. Choosing one
chooses the **build directory** the server starts from:

| Directory | Holds |
| --------- | ----- |
| `target/release/` | A plain `cargo build --release` on a GPU tree, the macOS distribution's Metal build, or a CPU build (`--features cpu`) when no GPU build occupies it. | <!-- [feature] hint:_draw_native_device.cargo_target_dir_target_cpu_cargo -->
| `target/cuda/release/`, `target/rocm/release/` | One per accelerator in the Windows and Linux distributions. `target/metal/release/` is also accepted. |
| `target/cpu/release/` | The portable CPU build, built beside a GPU one with `CARGO_TARGET_DIR=target/cpu cargo build --release --features cpu`. |

Two Connection box controls pick the build:

- **GPU** / **CPU** toggle (**Compute Device** in tooltips and refusals).
  - **GPU** (default): CUDA or ROCm on Windows and Linux, Metal on macOS.
  - **CPU**: the portable build. It needs no GPU and is substantially slower.
  - One setting, shared by every connection type.
- **GPU Backend**: **Automatic** (default), **CUDA**, or **ROCm**.
  - Drawn only on **GPU**, when the folder or host holds **more than one** GPU
    build, or a saved choice names a missing one.
  - x64 Windows and x86_64 Linux distributions carry CUDA and ROCm together.
  - **Automatic** takes the only GPU build present.
  - With several, native types take the first with a usable device. Remote
    types take the first in order, CUDA before ROCm.

A [connection profile](profiles.md) saves neither. They keep your last value.

Scripts set `native_device` and `native_gpu_backend` (see
[Connection Settings](../integrations/python_api.md#connection-settings)). Over
MCP, use `set_connection_settings`. `connect_linux_native` and
`connect_win_native` also take `gpu_backend` (`"AUTO"`, `"CUDA"` or
`"ROCM"`).

### When the rows are drawn, and what they are based on

| Aspect | Native types | Remote types |
| ------ | ------------ | ------------ |
| Drawn | Before Connect: **Compute Device** beside **Solver Path**; **GPU Backend** where there is a choice | Only **while connected** |
| Based on | This machine's folders, as you edit **Solver Path** | One listing of the host or container, taken at **Connect** |
| Editable | Before **Connect** | While connected, until a server is running or starting |
| To change it | **Disconnect**, pick, **Connect** | **Stop Server on Remote**, pick, **Start Server on Remote** |

- Native types: **Connect** refuses a selection the folder cannot serve.
- Remote types: the choice is read at **Start Server on Remote**. Use the
  [refresh button](#refresh-gpu-list) to list builds again.

On a native type, **Compute Device** is drawn unless **Solver Path** has a
forbidden character. A line names any missing build. Without a CPU build, the panel shows the command that adds one:

```sh
CARGO_TARGET_DIR=target/cpu cargo build --release --features cpu
```

When the host's build listing fails or finds nothing, the **Compute Device**
toggle still shows, with one of these lines:

| Line | Meaning and fix |
| ---- | --------------- |
| *The connection names no directory on the solver host, so its solver builds could not be listed.* | **Remote Path** or **Container Path** is empty. Disconnect, fill it in, and connect again. |
| *Could not list the solver builds on the solver host: ...* | The listing command could not run. Check the connection, then press refresh. |
| *Listing the solver builds on the solver host failed: ...* | The host returned the error shown. Fix it, then press refresh. |
| *No solver build found under `<path>`* | The path holds no solver. Disconnect, correct it, and connect again. |
| *The solver host has no `<device>` build here; it has `<other>`* | Only the other device's build exists. Switch **Compute Device**, or build the missing one and press refresh. |

### What determines which device a directory counts as

The add-on reads the device from the build itself, not the directory name. A
CPU build in `target/release/` counts as **CPU**.

### Refusals, never substitutions

The add-on never runs a different build from the one you selected. It refuses
and names what is missing.

| Situation | What you see |
| --------- | ------------ |
| Folder holds the other device's build | *`<root>` holds the CPU build of the solver and no GPU build. Set Compute Device to CPU to run it, or point Solver Path at a folder that has a GPU build.* |
| Folder holds GPU builds, but not the named one | *`<root>` holds these GPU builds: cuda, and no rocm build. Set GPU Backend to one of those or to Automatic ...* |
| Folder holds no solver at all | *ppf-cts-server not found under `<root>` ...*, which names where the add-on looks for the solver |
| **Automatic**, several GPU builds, none with a usable device | *No GPU build in this folder has a usable device (cuda: ...; rocm: ...). Set Compute Device to CPU to run without a GPU.* |

Remote types:

- Messages name the solver host and say **Remote Path** (Docker types call that
  field **Container Path**).
- They appear at **Start Server on Remote**. The no-solver one appears after
  **Connect**.
- The last row does not apply. **Automatic** takes CUDA, then ROCm, and device
  problems surface from the solver.

On native types, the last row appears at **Start Server on Remote**.

(attach-mismatch)=

### Attaching to a running server

A server keeps running after disconnect until its
[idle stop](#idle-server-stop), so the next **Connect** attaches to it. A server
running a different build from your selection is refused. Native example:

> A solver server is already running on port 9090, and its runs use the
> build in `/home/alice/ppf/target/release` (its solver reports cuda).
> Compute Device is set to CPU, whose build is in
> `/home/alice/ppf/target/cpu`. To switch, press Force Terminate Process
> and Connect again, or set Compute Device to GPU, Connect, click Stop
> Server, then set it back to CPU and Connect again.

The check compares build directories, so another folder is refused even with
the same device.

Remote types refuse it too: *A solver server is already running on port N of the
solver host, and its runs use ...*. Press **Force Terminate Process**, then
**Start Server on Remote**.

(gpu-picker)=

## Picking a GPU

<!-- [feature] prop:State.show_hardware -->
The **GPU** row chooses the NVIDIA GPU the solver runs on. The add-on passes it
as `CUDA_VISIBLE_DEVICES` when starting the server.
[**Remote Hardware**](#remote-hardware) names the device in use.

The row appears **only while connected**. It is not drawn for:

- **macOS Native**: Metal uses the system default device.
- **Compute Device** set to **CPU**, on any type.

The list comes from `nvidia-smi` on the solver host (this machine, the
container, or the remote host).

ROCm, Metal, and CPU solvers ignore the picker. Without an NVIDIA driver, it
holds only **Automatic** and a message. That does not block **Start Server on
Remote** (see [Hosts with one GPU, or none](#hosts-with-one-gpu-or-none)).

The dropdown and refresh button gray out **while the server is running or
starting**. To switch GPUs, **Stop Server on Remote**, pick, then **Start
Server on Remote**.

### What the entries mean

| Entry | Meaning |
| ----- | ------- |
| **Automatic** | Default. The add-on sets no `CUDA_VISIBLE_DEVICES`, so the host's own value stands. |
| **`<index>: <name>`** | One per device, numbered as in `nvidia-smi`, for example `0: NVIDIA RTX 6000 Ada Generation`. |
| **`<index>: not detected`**, with an error icon | A saved selection this host cannot satisfy, not a device. It shows the saved UUID instead of a number if picked from a populated list. Pick any real entry to replace it. |

A pick saves the index (shown in the panel) and the UUID (used at launch). The
UUID identifies the same GPU even if CUDA orders devices differently. A
[connection profile](profiles.md) stores both.

**Start Server on Remote refuses a device the host does not have:**

> GPU 3 is not present on the solver host. Detected: 0 (NVIDIA RTX 6000
> Ada Generation), 1 (NVIDIA RTX 6000 Ada Generation).

A saved UUID follows the index in parentheses. Without a device list, nothing
is refused.

If **Start Server on Remote** attached to a running server, your selection had
no effect. Lines under the picker report mismatches:

| Line | When it appears |
| ---- | --------------- |
| *Solver is on GPU 1, not the selected GPU 0*, then *Press Stop Server, then Start Server, to move it* | The attached server runs on another GPU. |
| *Server does not report which GPU it is on* | The pick cannot be compared. |
| A red line with the server's reason (*Server resolved no CUDA device* when it gives none) | A CUDA server resolved no device. See [Hosts with one GPU, or none](#hosts-with-one-gpu-or-none). |

No line means they agree. These lines appear only for CUDA servers.

Every start logs to the add-on console: the GPU and `CUDA_VISIBLE_DEVICES`
used, or that it attached to a running server.

### Refresh GPU List
<!-- [feature] op:ssh.refresh_gpu_devices -->

The refresh icon reruns `nvidia-smi` and lists the host's **solver builds**
again. Otherwise the list is read once at **Connect**, failures included. Press
it after fixing a failed probe, or after the host's GPUs or builds changed.

The button hides while **Compute Device** is **CPU**. After building a CPU
backend, set **GPU**, press refresh, then switch back.

**Disconnect** drops both lists.

### From a Script

Three MCP tools mirror the picker (see the
[MCP Tool Reference](../integrations/mcp_reference.rst)):

- `list_solver_gpus` returns devices (`index`, `uuid`, `name`), `probed`,
  `probe_error` and the selection. `probed` is `false` until the list is read.
- `refresh_solver_gpus` works like the refresh button. It needs a connection.
- `set_solver_gpu` picks by `uuid` (preferred, and what is stored) or `index`.
  - `index` is reliable only while the host's devices do not change.
  - A `uuid` or `index` not in the list is refused.
  - `index=-1` with no `uuid`, or neither argument, selects **Automatic**.
  - Refused while a server runs or starts.

In Python, use `solver.param.solver_gpu_uuid` and
`solver.param.solver_gpu_index`. For **Automatic**, set the index to `-1` and
the UUID to an empty string.

### Hosts with one GPU, or none

A single-GPU host offers **Automatic** and that device. **Automatic** keeps any
inherited `CUDA_VISIBLE_DEVICES`; naming the device replaces it.

If `nvidia-smi` reports no device, cannot run, or gives unreadable output, only
**Automatic** shows, with one of these:

> nvidia-smi listed no CUDA device. An NVIDIA GPU is required to run
> the solver.

> nvidia-smi failed on the solver host: *(its stderr)*

> Could not run nvidia-smi on the solver host: *(the backend error)*

- Hosts without an NVIDIA driver, normal for ROCm, Metal, or CPU, still run.
- The last message means an unreachable host or command error. The probe is
  given five seconds.
- None of these blocks **Start Server on Remote**. A missing GPU surfaces from
  the solver.
- A CUDA server that resolves no device shows a red line under the picker.

## Remote Hardware

When connected with the server running, a collapsed **Remote Hardware** box
appears below the **Update Stat** row. It describes the solver's machine or
container. Rows that do not apply are omitted.

| Row | Shown for | Meaning |
| --- | --------- | ------- |
| **Backend** | Every build | `cuda`, `rocm`, `metal` or `cpu`. |
| **GPU** | CUDA, ROCm, Metal | CUDA: `<index>: <name>`; with no device resolved, the reason, and **VRAM** and **SM** are omitted. ROCm: architecture name. Metal: device name. |
| **GPU Family** | Metal | The Apple GPU family, for example `Apple8`. |
| **VRAM** | CUDA, Metal | CUDA: such as `48.0 GB`. Metal: `<n> GB (unified)`, shared with the CPU. |
| **CUDA** | CUDA | The CUDA version `nvidia-smi` reports. |
| **SM** | CUDA | Compute capability, such as `sm_89`. |
| **CPU** | Every build | The processor name. |
| **RAM** | Every build | Total memory. |

- **CPU** and **RAM** read *Unknown* when unreadable.
- On a CUDA build, if `nvidia-smi` cannot run, **GPU**, **VRAM** and **SM**
  are omitted. An unreadable CUDA version omits **CUDA**.

(connections-under-the-hood)=

:::{admonition} Under the hood
:class: toggle

**Protocol**

Every type uses the same TCP protocol. Payloads are CBOR envelopes. Text
commands start with `TCMD` and a 4-byte big-endian length.

**Backend marker**

A build writes a `.ppf-backend` file beside its server binary naming its
backend. Without one, the directory's location decides: `target/cpu/release/`
counts as CPU.

**Start Server step**

On remote types, the add-on runs a short `bash -c` script on the host; no file
is written. It starts the server in the background, detached from the session.
It first activates `$HOME/.local/share/ppf-cts/venv` if present, for the build
worker:

```sh
cd "<root>" || exit 1
export CARGO_TARGET_DIR="<root>/target/cuda"
( trap "" HUP; exec bash -c '...; CUDA_VISIBLE_DEVICES=<gpu> <root>/target/cuda/release/ppf-cts-server --host 0.0.0.0 --port <port> --idle-timeout <seconds>' ) \
  > "<root>/server.log" 2>&1 < /dev/null &
```

- `CUDA_VISIBLE_DEVICES` is set only when a GPU is picked on **GPU**.
- `--host 0.0.0.0` is used only in Docker modes (see
  [Security](../security.md#network-exposure-of-the-solver-port)).
- The binary is the one the selection resolves to on that host.
- `CARGO_TARGET_DIR` keeps the server, build worker, and solver in one build
  directory.

A line containing `ERROR` or `FAILED` in `progress.log` aborts the 16-second
wait with that message.

Native types instead start a direct child process and wait for a `TCMD` ping.
They set the same `CARGO_TARGET_DIR`. Linux and macOS also name the build
worker's interpreter in `PPF_CTS_BUILD_PYTHON`. See
{ref}`Windows - Under the hood <windows-under-the-hood>`,
[macOS](macos.md), and [Linux](linux.md).
:::
