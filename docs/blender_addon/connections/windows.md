# 🪟 Windows Native

For Blender and the solver on the same Windows machine. The add-on starts
`ppf-cts-server.exe` and uses a local TCP socket.

The solver folder is the extracted Windows distribution from
[GitHub Releases](https://github.com/st-tech/ppf-contact-solver/releases), or
your own build.

- x64 carries CUDA, ROCm, and CPU; Windows on ARM carries CPU only.
- GPU builds need the NVIDIA or AMD driver.
- The ROCm build has not been run on AMD hardware; please report bugs.

```{figure} ../images/connections/windows_topology.svg
:alt: Block diagram with a single Blender workstation (Windows) box that contains the add-on on the left and ppf-cts-server.exe on the right. A blue solid arrow for starting the subprocess with no console window points from the add-on to ppf-cts-server.exe; a purple dashed arrow for a socket to localhost carries server traffic between them.
:width: 760px

The add-on starts `ppf-cts-server.exe` with no console window (blue) and talks
to it over loopback (purple).
```

:::{note}
The distribution is self-contained and installs nothing into the system. Delete
the folder to remove it.
:::

## When to Use It

- A local NVIDIA or AMD GPU: click **GPU**.
- No usable GPU, or Windows on ARM: click **CPU** (substantially slower).

## Setup

1. Set **Type** to **Windows Native**.
2. Set **Solver Path** to the solver folder (see [Fields](#fields)). The panel
   shows **Solver path valid** or **ppf-cts-server.exe not found**. For a
   subfolder it adds **Using solver root**.
3. Click **GPU** or **CPU**. With several GPU builds, a **GPU Backend** dropdown
   appears on **GPU** (see {ref}`Choosing the build <choosing-the-build>`).
4. Set **Project Name**: letters, digits, `.`, `-`, and `_`.
5. Click **Connect**. It refuses a folder without `ppf-cts-server.exe` or the
   chosen build. It does not start the server.
6. With several NVIDIA cards, pick one in the **GPU** dropdown.
7. Click **Start Server**. It waits up to 16 seconds for the server.
   A `ppf-cts-server` already on the port is attached instead, and keeps its
   GPU.

The server port is the **Docker Port** setting, drawn only for Docker types. To
change it, pick a Docker type, edit it, and switch back. Or set `docker_port` in
a [connection profile](profiles.md). See
[Port Usage at a Glance](index.md#port-usage-at-a-glance).

```{figure} ../images/connections/windows.png
:alt: Backend Communicator panel with Type set to Windows Native, Solver Path C:\ppf marked Solver path valid, the GPU and CPU toggle with GPU selected, GPU Backend set to Automatic, a Project Name field, and an enabled Connect button
:width: 500px

**Windows Native** with a valid **Solver Path** that holds both GPU builds and
the CPU build.
```

### When Connect Is Unavailable

**Connect** is unavailable while **Project Name** or **Solver Path** is empty or
invalid. Paths such as `C:\Program Files (x86)\ppf` work. A `;` is refused,
because it separates `PATH` entries. See
{ref}`When Connect is unavailable <connect-unavailable>`.

## Fields

| Field | Description |
| ----- | ----------- |
| **Solver Path** | Folder holding `ppf-cts-server.exe` under `target\release\`, `target\cuda\release\`, `target\rocm\release\`, or `target\cpu\release\` (`bin\`, `bin-cpu\` also accepted). Starting also needs `python\` (distribution) or `build-win-native\python\` (developer build). A subfolder such as `bin` resolves upward. |
| **GPU** / **CPU** toggle | **Compute Device** in tooltips and below. **GPU** (default): CUDA or ROCm. **CPU**: portable, no GPU, substantially slower. Drawn unless **Solver Path** has a forbidden character. Disabled while connecting or connected, or when the sole build is already selected. |
| **GPU Backend** | **Automatic**, **CUDA**, or **ROCm**. On **GPU**, when the folder holds several GPU builds or lacks the saved one. **Automatic** takes the only build, or the first with a usable device, CUDA first. |
| **GPU** dropdown | On **GPU**, after **Connect**. Lists `nvidia-smi` devices; applied at **Start Server**. See {ref}`Picking a GPU <gpu-picker>`. |

**Connect** refuses a missing build rather than running another (see
{ref}`Choosing the build <choosing-the-build>`).

## Troubleshooting

**Start Server** errors begin with **Failed to start server:**.
Build errors are also refused at **Connect**, without that prefix.

### Folder and install errors

- **`ppf-cts-server.exe not found under <root>`**: pick the folder holding
  `target\`, `python\`, and `bin\`, not the `.zip` or the folder you
  extracted it into. From source,
  run `cargo build --release` (or `build-win-native\build.bat`), which builds
  the solver and Python extension next to the server.
- **`Embedded Python not found in <build dir> or <root>`**: extract the whole
  distribution, or run `build-win-native\warmup.bat` for a developer tree.

### GPU and CPU build errors

- **CUDA DLL load errors**: the CUDA runtime is in `bin\`, so no Toolkit is
  needed. Update the NVIDIA driver, or click **CPU**.
- **`<root> holds the CPU build of the solver and no GPU build`** (or the
  reverse): switch the toggle, or pick another **Solver Path**. On Windows on
  ARM, click **CPU**, since the toggle starts on **GPU**.
- **`<root> holds these GPU builds: cuda, and no rocm build`**: set **GPU
  Backend** to a listed build or **Automatic**.
- **`No GPU build in this folder has a usable device`**: at **Start Server
  ** with **Automatic** and both GPU builds. Check the driver, or click
  **CPU**. The message quotes each backend. There is no automatic CPU
  fallback.

### Server start and port errors

- **`A solver server is already running on port N, and its runs use the
  build in ...`**: see
  {ref}`Attaching to a running server <attach-mismatch>`.
- **`Port N is in use`**: another program holds the port. Click **Force
  Terminate Process**, or end it yourself. A leftover `ppf-cts-server` is
  attached instead.
- **`Windows Native server did not become ready within 16 seconds. Check
  server.log.`**: open `server.log` in the solver root.
- **`Windows Native server exited with code N before becoming ready.
  Check server.log.`**: read `server.log` in the solver root.

### Warnings under the toggle

One warning, not an error, can show under the toggle:
**`Path too long: cache files reach N chars (Windows limit 260)`**.

- It appears when Windows long paths are off and a cache path would reach 260
  characters.
- In practice, it shows once **Solver Path** and **Project Name** total 50
  characters.
- It does not block **Connect**. A **Shell** scene can still transfer. A
  **Solid**, which is tetrahedralized, can fail with `FileNotFoundError` naming
  a file under `.cash`.
- Move the solver to a shorter folder, such as `C:\ppf`, shorten the project
  name, or enable Windows long paths. The add-on reads that setting once, so
  restart Blender after changing it. <!-- [feature] hint:_draw_long_path_warning.use_a_shorter_solver_path_or -->
  <!-- [feature] hint:_draw_long_path_warning.enable_windows_long_paths -->

**`CPU build not found. To add one:`** under the toggle (source builds only).
The command shown is for a POSIX shell. On Windows, run
`build-win-native\build.bat`, which builds CUDA, ROCm, and CPU on x64.

(windows-under-the-hood)=

:::{admonition} Under the hood
:class: toggle

**Layout auto-detection**

`build-win-native\python\python.exe` is checked first, then
`python\python.exe`. The one found selects the layout.

**Dev layout**

```text
<root>/
  build-win-native/
    python/python.exe
    cuda/bin/*.dll
  target/release/          # ppf-cts-server.exe and other Rust binaries
  target/cuda/release/     # one directory per backend build.bat builds
  crates/ppf-cts-compute/cuda/build/lib/
```

For source builds. `CUDA_PATH` is `build-win-native\cuda`. `PATH` is prepended
with, in order:

1. the resolved `ppf-cts-server.exe` directory
2. `build-win-native\python`
3. `target\release`
4. `crates\ppf-cts-compute\cuda\build\lib`
5. `build-win-native\cuda\bin`

**Bundle layout**

```text
<root>/
  bin/                     # each GPU backend's library and the runtime it loads
  python/python.exe
  target/cuda/release/     # ppf-cts-server.exe, one directory per backend shipped
  target/rocm/release/
  target/cpu/release/
```

For distributions. No `CUDA_PATH` is added. `PATH` is prepended with the server
directory, `root\python`, `root\bin`, and `root\target\release`.

If neither interpreter exists, Start Server fails with:

> Embedded Python not found in \<build\_dir\> or \<root\>

**Subprocess environment**

The subprocess inherits your environment, plus:

- the `PATH` entries above, before the existing `PATH`
- `PYTHONPATH` beginning with `<root>`
- `CUDA_PATH` (dev layout only)
- `CUDA_VISIBLE_DEVICES` from the **GPU** dropdown, when set
- `CARGO_TARGET_DIR`, described below

**Project data**

Transferred scenes and results are inside the solver folder, under
`local\share\ppf-cts\git-<branch>\<Project Name>`. `<branch>` is `unknown`
without a git checkout.

**Launch flags and log file**

The command is `ppf-cts-server.exe --port <port> --idle-timeout <seconds>`,
from the solver root, with no console window. Output is appended to `server.log` there.

**Attach to an already-running server**

**Connect** and **Start Server** probe the port with TCMD. A JSON
reply with `protocol_version` is reused. **Start Server** rejects
other listeners. A server running a different build from the toggle is refused.

**Stop and disconnect**

**Disconnect** leaves the server running. This is deliberate: its solver
subprocess inherits the listening socket and could keep the port held.

**Stop Server** ends the process listening on the port and its child
processes, whether launched or attached.
Other ports are left alone. Use **Force Terminate Process** for non-solver
listeners.

**What Start Server does**

It spawns or attaches, then waits up to 16 seconds. The GPU selection and
**Automatic**'s `--probe` of each solver happen here.

**File transfer fast path**

Transfers copy on disk, as described under
{ref}`Linux Native, Under the hood <linux-under-the-hood>`.

**`CARGO_TARGET_DIR`**

It points the build worker's library and `SOLVER_PATH` at the server's build.
For a server in `bin\`, an inherited `CARGO_TARGET_DIR` is removed.
:::
