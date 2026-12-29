# 🐧 Linux Native

For Blender and the solver on the same Linux machine. The add-on starts
`ppf-cts-server` as a child process and uses a loopback TCP socket.

The solver folder is the extracted **Linux Native** distribution from
[GitHub Releases](https://github.com/st-tech/ppf-contact-solver/releases), or
your own build.

- x86_64 carries CUDA, ROCm, and CPU; aarch64 carries CUDA and CPU. You
  {ref}`choose the build <choosing-the-build>` in the panel.
- It needs glibc 2.28 or newer, and no Python, CUDA Toolkit, or ROCm install.
- GPU builds need the NVIDIA or AMD driver.
- The ROCm build has not been run on AMD hardware; please report bugs.

```{figure} ../images/connections/transport_topologies.svg
:alt: Five stacked block diagrams, one per connection type. The first row, Linux Native / macOS Native, places the Blender add-on and the ppf-cts-server binary on a single workstation with a loopback TCP socket between them, the add-on spawning the server as a child process. The remaining rows cover SSH, Docker, Docker over SSH, and Windows Native.
:width: 820px

Linux Native is the first row: the add-on spawns `ppf-cts-server` and talks to
it over loopback. {ref}`macOS Native <macos-native>` has the same shape.
```

## When to Use It

- A Linux workstation with the GPU.
- A machine with no usable GPU: click **CPU** (substantially slower).

:::{tip}
To build the solver, use `build-linux-native/`. `warmup.sh` needs no root and
writes only into that folder and the developer environment. `build.sh` compiles
each backend.

Avoid
[`warmup.py`](https://github.com/st-tech/ppf-contact-solver/blob/main/warmup.py)
on a machine you care about. It changes the whole machine and does not undo it:

- system packages (`apt`), the CUDA toolkit, shell startup files
- a user-level Python environment, Node.js (nvm), Rust (rustup), NTP

To only run the solver, use the distribution or [Docker](docker.md).
:::

## Setup

```{figure} ../images/connections/linux.png
:alt: Backend Communicator panel with Type set to Linux Native, a Solver Path marked Solver path valid, the GPU and CPU toggle with GPU selected, the GPU Backend dropdown set to Automatic, and a Project Name
:width: 500px

**Linux Native** with CUDA, ROCm and CPU builds, so **GPU Backend** is drawn.
```

1. Set **Type** to **Linux Native**.
2. Set **Solver Path** to the distribution or checkout root (see
   [Fields](#fields)). The panel shows **Solver path valid** or
   **ppf-cts-server not found**. For a subfolder it adds **Using solver root**.
3. Click **GPU** or **CPU**. With several GPU builds, a **GPU Backend** dropdown
   appears on **GPU** (see {ref}`Choosing the build <choosing-the-build>`).
4. Set **Project Name**: letters, digits, `.`, `-`, and `_`.
5. Click **Connect**. It checks for the chosen build and does not start the
   server.
6. With several NVIDIA cards, pick one in the **GPU** dropdown.
7. Click **Start Server on Remote**. It waits up to 16 seconds for the server.
   A `ppf-cts-server` already on the port is attached instead, and keeps its
   GPU.

The server port is the **Docker Port** setting, drawn only for Docker types. To
change it, pick a Docker type, edit it, and switch back. Or set `docker_port` in
a [connection profile](profiles.md). See
[Port Usage at a Glance](index.md#port-usage-at-a-glance).

### When Connect Is Unavailable

**Connect** is unavailable while **Project Name** or **Solver Path** is empty or
invalid. Spaces and punctuation are fine in paths, such as
`ppf-contact-solver (1)`. See
{ref}`When Connect is unavailable <connect-unavailable>`.

## Fields

| Field | Description |
| ----- | ----------- |
| **Solver Path** | Folder holding `ppf-cts-server` under `target/release/`, `target/cuda/release/`, `target/rocm/release/`, or `target/cpu/release/`. A subfolder resolves upward to the root, including `bin/` (backend libraries only). |
| **GPU** / **CPU** toggle | **Compute Device** in tooltips and below. **GPU** (default): CUDA or ROCm. **CPU**: portable, no GPU, substantially slower. Drawn unless **Solver Path** has a forbidden character. Disabled while connecting or connected, or when the sole build is already selected. |
| **GPU Backend** | **Automatic**, **CUDA**, or **ROCm**. On **GPU**, when the folder holds several GPU builds or lacks the saved one. **Automatic** takes the only build, or the first with a usable device, CUDA first. |
| **GPU** dropdown | On **GPU**, after **Connect**. Lists `nvidia-smi` devices; applied at **Start Server on Remote**. See {ref}`Picking a GPU <gpu-picker>`. |

**Connect** refuses a missing build rather than running another (see
{ref}`Choosing the build <choosing-the-build>`).

## Troubleshooting

<!-- [feature] msg:MCP_OT_StartServer.failed_to_start_mcp_server -->
**Start Server on Remote** errors begin with **Failed to start server:**.
Build errors are also refused at **Connect**, without that prefix.

### Build Errors

- **`ppf-cts-server not found under <root>`**: not a solver root, often the
  folder you extracted the archive *into*. From source, run
  `cargo build --release` (or `build-linux-native/build.sh`), which builds the
  solver and Python extension next to the server.
- **`<root> holds the CPU build of the solver and no GPU build`** (or the
  reverse): switch the toggle, or pick another **Solver Path**.
- **`<root> holds these GPU builds: cuda, and no rocm build`**: set **GPU
  Backend** to a listed build or **Automatic**.
- **`No GPU build in this folder has a usable device`**: at **Start Server on
  Remote** with **Automatic** and several GPU builds. Check the driver, or click
  **CPU**. The message quotes each backend. There is no automatic CPU
  fallback.
### Server and Port Errors

- **`A solver server is already running on port N, and its runs use the
  build in ...`**: see
  {ref}`Attaching to a running server <attach-mismatch>`.
- **`Linux Native server did not become ready within 16 seconds. Check
  server.log.`**: open `server.log` in the solver root.
- **`Linux Native server exited with code N before becoming ready. Check
  server.log.`**: read `server.log` in the solver root.
- **`Port N is in use`**: another program holds the port. Click **Force
  Terminate Process**, or end it yourself. A leftover `ppf-cts-server` is
  attached instead.

(linux-under-the-hood)=

:::{admonition} Under the hood
:class: toggle

The server log, stop sequence, and build worker interpreter also describe
{ref}`macOS Native <macos-native>`, except where its page differs. File
transfer is the same on every native type.

**Layout**

A distribution is laid out like a checkout. Each
`target/<backend>/release` has a `.ppf-backend` marker.

```text
<root>/
  bin/                     # backend libraries, with a GPU backend only (no server here)
  python/bin/python3       # the distribution's own interpreter
  target/cuda/release/     # ppf-cts-server, one directory per backend shipped
  target/rocm/release/
  target/cpu/release/
```

**Which Python the build worker runs under**

- A distribution uses `<root>/python/bin/python3`, with dependencies installed.
- A checkout uses `~/.local/share/ppf-cts/venv/bin/python`.
- It is passed as `PPF_CTS_BUILD_PYTHON`, its folder first on `PATH`. An
  inherited value of that variable wins.
- `VIRTUAL_ENV` is set for a real venv (has `pyvenv.cfg`), else cleared.

**No library search path is set**

Each binary finds its backend library through its own `RPATH`. The add-on
adds no search path.

**Subprocess environment**

- `PYTHONPATH` begins with `<root>`.
- `CARGO_TARGET_DIR` names the server's target directory, so the build worker
  and `SOLVER_PATH` use the same build.
- `CUDA_VISIBLE_DEVICES` carries the {ref}`GPU dropdown <gpu-picker>` choice.
  **Automatic** sets none, so an inherited value passes through.

**Server log file**

The child's stdout and stderr are appended to `server.log` in the solver root.

**Stop and disconnect**

**Disconnect** leaves the server running for the next **Connect**, until its
[idle stop](index.md#idle-server-stop). **Stop
Server on Remote** ends it, affecting only this connection's port:

- A process the add-on started is terminated, then killed after 5 seconds.
- An adopted one gets `SIGTERM`, then `SIGKILL` if it survives.

**File transfer fast path**

Native transfers copy directly on disk, with no bandwidth figure. Set
`PPF_FORCE_TCP_TRANSFER=1` to force the socket.
:::
