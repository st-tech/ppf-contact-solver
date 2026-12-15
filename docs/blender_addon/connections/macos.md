(macos-native)=

# 🍎 macOS Native

For Blender and the solver on the same Apple-silicon Mac. The add-on starts
`ppf-cts-server` as a child process and uses a loopback TCP socket.

The solver folder is the extracted **macOS Native** distribution from
[GitHub Releases](https://github.com/st-tech/ppf-contact-solver/releases), or
your own build. The distribution carries Metal and CPU, and needs no Python,
Homebrew, or Xcode.

```{figure} ../images/connections/transport_topologies.svg
:alt: Five stacked block diagrams, one per connection type. The first row, Linux Native / macOS Native, places the Blender add-on and the ppf-cts-server binary on a single workstation with a loopback TCP socket between them, the add-on spawning the server as a child process. The remaining rows cover SSH, Docker, Docker over SSH, and Windows Native.
:width: 820px

macOS Native is the first row: the add-on spawns `ppf-cts-server` and talks to
it over loopback. [Linux Native](linux.md) has the same shape.
```

## When to Use It

- Evaluation, learning, and small examples. Metal and CPU are slow.
- A Mac with no Metal-capable device: click **CPU**.

For larger scenes, use a remote GPU via [SSH](ssh.md) or
[Docker over SSH](docker_over_ssh.md).

## Setup

1. Set **Type** to **macOS Native**.
2. Set **Solver Path** to the distribution or checkout root (see
   [Fields](#fields)). The panel shows **Solver path valid** or
   **ppf-cts-server not found**. For a subfolder it adds **Using solver root**.
3. Click **GPU** (Metal) or **CPU** (portable). See
   {ref}`Choosing the build <choosing-the-build>`.
4. Set **Project Name**: letters, digits, `.`, `-`, and `_`.
5. Click **Connect**. It refuses a root without the chosen build, naming the
   folder. It does not start the server.
6. Click **Start Server on Remote**. The add-on clears any Gatekeeper
   quarantine, starts the server, and waits up to 16 seconds. A
   `ppf-cts-server` already on the port is attached instead.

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
| **Solver Path** | Folder holding `target/release/ppf-cts-server`; the CPU build is under `target/cpu/release/`. A subfolder such as `target` resolves upward. A `bin/`-only folder is **not** a root here. |
| **GPU** / **CPU** toggle | **Compute Device** in tooltips and refusals. **GPU** (default): Metal. **CPU**: portable, no GPU, substantially slower. Drawn unless **Solver Path** has a forbidden character. Disabled while connecting or connected, or when the sole build is already selected. **Connect** refuses a missing build rather than running the other. |

There is no **GPU** dropdown: Metal uses the system default device (see
{ref}`Picking a GPU <gpu-picker>`).

**GPU Backend** is normally hidden. A saved CUDA or ROCm choice on **GPU** shows
it, with a note such as *This folder has no CUDA build*. The choice has no
effect.

## Troubleshooting

**Start Server on Remote** errors begin with **Failed to start server:**.
Build errors are also refused at **Connect**, without that prefix.

- **`ppf-cts-server not found under <root>`**: not a solver root, often the
  folder you extracted the archive *into*. From source, run
  `cargo build --release` (or `build-mac-native/build.sh`), which builds the
  solver and Python extension next to the server.
- **`<root> holds the CPU build of the solver and no GPU build`** (or the
  reverse): switch the toggle, or pick another **Solver Path**.
- **`N entries under <root> are still marked com.apple.quarantine`**: in
  Blender's system console (start Blender from Terminal). The mark could not be
  cleared, for example on a read-only volume. Move the folder somewhere you
  own, or run `xattr -s -d -r com.apple.quarantine "<root>"`.
- **`A solver server is already running on port N, and its runs use the
  build in ...`**: see
  {ref}`Attaching to a running server <attach-mismatch>`.
- **`macOS Native server did not become ready within 16 seconds. Check
  server.log.`**: open `server.log` in the solver root.
- **`macOS Native server exited with code N before becoming ready. Check
  server.log.`**: read `server.log` in the solver root.
- **`Port N is in use`**: another program holds the port. Click **Force
  Terminate Process**, or end it yourself. A leftover `ppf-cts-server` is
  attached instead.

:::{admonition} Under the hood
:class: toggle

**Gatekeeper quarantine**

macOS marks downloaded files and blocks marked binaries when loaded. Before
starting, the add-on clears `com.apple.quarantine` from the whole folder. It
does this only for packaged distributions (marked by `.ppf-selfcontained`).

A failed clear never blocks the connection; the remaining marks are reported.

**Which Python the build worker runs under**

Chosen as for {ref}`Linux Native <linux-under-the-hood>` and named in
`PPF_CTS_BUILD_PYTHON`. It must not come from `PATH` alone: macOS's system Python 3.9 cannot parse the frontend.

**No library search path is set**

The solver binary's `LC_RPATH` and the Metal dylib's `@rpath` resolve each
other.

**Subprocess environment**

`PYTHONPATH` and `CARGO_TARGET_DIR` are set as on
{ref}`Linux Native <linux-under-the-hood>`. No `CUDA_VISIBLE_DEVICES` is set.

**Server log, stop, and file transfer**

Same as {ref}`Linux Native <linux-under-the-hood>`.
:::
