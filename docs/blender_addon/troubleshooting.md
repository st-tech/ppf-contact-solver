# 🩹 Troubleshooting

Find your message or symptom; entries are grouped by where it shows up. A
quoted heading is the add-on's text, and `...` stands for a part that varies.

For more detail:

- Press **Show Console** for the add-on console.
- Open `server.log` in the solver folder.
- Read Blender's system console for output outside the add-on console. On
  Windows, open **Window > Toggle System Console**. On macOS and Linux, start
  Blender from a terminal.

## Installation

### "Paramiko needs to be installed" or "Docker-Py needs to be installed"

**Connect** stays grayed out until the install finishes. In the Backend
Communicator panel, click the button for your **Type**:

| Connection type | Button |
| --------------- | ------ |
| **SSH**, **SSH Command**, **Docker over SSH**, **Docker over SSH Command** | **Install Paramiko to Add-on Directory** |
| **Docker** | **Install Docker-Py to Add-on Directory** |

It installs with `pip`, using Blender's Python, into `scripts/addons/modules`
of Blender's user folder. Blender needs internet access. The panel shows
*Installing...* meanwhile.

### "The cbor2 module is required to encode the scene but is not installed"

Every **Transfer** needs `cbor2`. Without it, the Solver panel shows *cbor2 is
missing; Transfer and Run cannot encode*. Blender's installer normally adds it
with the extension. If it is missing, do one of these:

1. Reinstall the extension through Blender (**Get Extensions** or **Install
   from Disk**).
2. Click **Install cbor2 to Add-on Directory** in the Backend Communicator
   panel. It installs `cbor2==6.0.1` into `scripts/addons/modules`.

### "Failed to install ..." from an install button

The first two messages appear under the button and, with `pip`'s full output,
in the add-on console (**Show Console**).

- *Failed to install `<package>`: `<pip's error>`*: `pip` failed, and its
  message names the cause.
- *Error during installation: Could not bootstrap pip (ensurepip exited N):
  ...*: Blender's Python could not set up `pip`.
- *Operation timed out* (status bar): the button stopped waiting after 2
  minutes. The install may still be running, so wait until *Installing...*
  clears.

The folder `scripts/addons/modules` in Blender's user folder must be writable.

To install by hand, use Blender's own Python (`sys.executable` in its Python
console), not the system Python:

```bash
<blender python> -m pip install --target <blender user scripts>/addons/modules paramiko docker
```

## Connection: before you connect

### Connect is grayed out

The connection type's fields are not all valid. Check these, or see the
{ref}`When Connect is unavailable <connect-unavailable>`
table:

- *Project name should not contain spaces or special characters*: **Project
  Name** may hold only letters, digits, `.`, `-` and `_`. It may not start
  with `--`, end with `.` or be a Windows device name such as `CON`. An empty
  **Project Name** also disables **Connect**, without a message.
- An empty required field (**Host**, **SSH Command**, **Container** or
  **Solver Path**, depending on the type): fill it in.
- *Path cannot contain* followed by a character, under **SSH Key**,
  **Remote Path**, **Container Path** or **Solver Path**: remove that
  character. No file name can hold it (a control character, or on Windows
  `< > " | ? *`).
- An install button for Paramiko or Docker-Py: see
  [Installation](#installation).
- **Connecting...** on the button, or an open connection: wait, press
  **Cancel**, or press **Disconnect**.

### "Connection timed out" and Cancel

A connect is canceled after 60 seconds and reported as *Connection timed out*.
**Cancel** under the status line ends it sooner. Either way, the next
**Connect** starts clean.

If it keeps timing out, run `ssh <user>@<host>` (or `ssh -J <jump> <host>`) in
a terminal. If that stalls too, the host, a firewall or a jump host is not
answering.

## Connection: SSH

These apply to **SSH**, **SSH Command**, **Docker over SSH** and **Docker
over SSH Command**. See [SSH (Direct)](connections/ssh.md) and
[Docker over SSH](connections/docker_over_ssh.md).

### "Authentication failed."

This is the SSH library's own text. Check that:

1. **SSH Key** points at the private key, not the `.pub` file.
2. The key has no passphrase, or your `ssh-agent` has it loaded.
3. The matching public key is in `~/.ssh/authorized_keys` on the remote host.

See [SSH Keys](connections/ssh.md#ssh-keys).

### "Failed to parse command. Ensure it includes host."

The **SSH Command** (or **Docker over SSH Command**) text names no
destination. The add-on reads:

- `[user@]host` or `ssh://[user@]host[:port]`
- `-p`, `-i`, `-l`, `-J`
- `-o Port=`, `-o IdentityFile=`, `-o User=`, `-o ProxyJump=`

It accepts and ignores other known ssh options. It does not read a
`ProxyCommand` (see the next entry). Other messages report other faults:

- *Cannot split the command into arguments: ...*: an unbalanced quote.
- *Unrecognized ssh option '-`<letter>`'*: ssh has no such option.
- *Option '-p' is missing its argument*: an option that needs a value ends the
  command.
- *'`<value>`' is not a port number* or *Port N is outside 1-65535*: fix the
  `-p` port.

### `~/.ssh/config` host works in a terminal but not in the add-on

From `~/.ssh/config`, the add-on reads only `Host`, `HostName`, `Port`,
`User`, `IdentityFile`, `ProxyJump` and `Include`. It ignores `ProxyCommand`,
`Match` and certificates.

A bastion needs no manual step: `ProxyJump`, the **Proxy Jump** field and
`ssh -J` all work. For an ignored directive, open a tunnel from a terminal
(`ssh -L 2222:gpu01.example.com:22 bastion.example.com`). Then point the
add-on at `localhost:2222`. See
{ref}`Supported ssh_config options <supported-ssh-config-options>`.

### "Jump host ... failed"

The message reads *Jump host `<host>:<port>` failed: `<reason>`* and names the
failing hop. The reason can be a refused connection, an unreachable host, a
handshake over 20 seconds, or a rejected key. Hops opened before it are
closed. Test the same chain from a terminal (`ssh -J <jump> <host>`).

*jump hosts loop back on themselves: a -> b -> a* means the `ProxyJump`
entries lead back to a host already in the chain. The message prints the
trail. See [Jump Hosts](connections/ssh.md#jump-hosts).

## Connection: Docker

These apply to **Docker**, **Docker over SSH** and **Docker over SSH
Command**. See [Docker (Local)](connections/docker.md) and
[Docker over SSH](connections/docker_over_ssh.md).

### "Container '...' does not exist"

Run `docker ps -a` on the Docker host. Then correct **Container**, or create
the container.

### "Error starting container '...'"

`docker start` failed, and the text after the colon is the daemon's reason. Run
`docker start <container>` on the Docker host to see the same error.

### "Cannot reach the Docker daemon (...)"

Only the **Docker** type shows this. Start Docker (for example Docker
Desktop), and check that `docker version` works as the same user. On Linux, run
`sudo usermod -aG docker $USER`, then log out and back in.

### "Error: ..." after Connect (Docker over SSH)

The line carries the stderr of a `docker` command on the remote host. Run the
same command in a terminal there.

### "Container '...' does not publish port N to this machine"

**Connect** on the **Docker** type raises this: the server port is not
published. Recreate the container with `docker run -p N:N`, the same number on
both sides. The add-on cannot publish a port on an existing container. A
container on host networking is accepted as is. See
{ref}`Publishing the port for Docker <docker-port-publishing>`.

### "Docker port N is not exposed on container '...'"

**Start Server** raises this on **Docker over SSH** and **Docker over
SSH Command**, from `docker port <container> N` on the remote host. Recreate
the container with `docker run -p N:N`, or add the matching `ports` entry to
your compose file. See
{ref}`Publishing the port for Docker <docker-port-publishing>`.

## Connection: the solver path

### "ppf-cts-server not found under ... on the solver host, in any layout"

SSH and Docker types only. Point **Remote Path** (SSH) or **Container Path**
(Docker) at the solver root, for example `/root/ppf-contact-solver`. The root
has one of these under it:

- `target/release/`
- `target/cuda/release/`
- `target/rocm/release/`
- `target/cpu/release/`

Do not point at `target/release` itself. The message says **Remote Path** for
Docker types too. If the host has no solver, run `cargo build --release` there.
It builds the server, solver and Python extension. See
[SSH (Direct)](connections/ssh.md).

Two related messages:

- *The connection names no directory on the solver host, so its solver builds
  could not be listed.*: the path field is empty.
- *Could not list the solver builds on the solver host: ...*: the listing
  command failed, and the text after the colon says why.

A folder with a solver but the wrong build is refused with another message,
which names what is there. The **GPU** / **CPU** buttons (**Compute Device**)
and **GPU Backend** choose the build. See
{ref}`Choosing the build <choosing-the-build>`.

## Connection: the native types

These apply to **Windows Native**, **macOS Native** and **Linux Native**, where
the solver runs on the same machine as Blender. See
[Windows](connections/windows.md), [macOS](connections/macos.md) and
[Linux](connections/linux.md).

### "ppf-cts-server not found under ..." and "Solver path is not set"

**Solver Path** must be the solver root, not `target/release` and not the
folder you extracted the archive into. The add-on searches upward from a
subfolder. This message means no folder within six levels above your choice has
an accepted layout:

| Type | Message starts | Accepted layouts under the root |
| ---- | -------------- | ------------------------------- |
| **Windows Native** | *ppf-cts-server.exe not found under ...* | `target\release\`, `target\cuda\release\`, `target\rocm\release\`, `target\cpu\release\`, `bin\` or `bin-cpu\` |
| **macOS Native** | *ppf-cts-server not found under ...* | `target/release/` or `target/cpu/release/` |
| **Linux Native** | *ppf-cts-server not found under ...* | `target/release/`, `target/cuda/release/`, `target/rocm/release/` or `target/cpu/release/` |

Every native type also accepts `target/metal/release/`. macOS and Linux do not
accept `bin/`.

To build from source, run `cargo build --release` in the checkout. You can also
run `build-win-native\build.bat`, `build-mac-native/build.sh` or
`build-linux-native/build.sh`. A run takes the server, solver and Python
extension from the same build folder.

*Solver path is not set* means **Solver Path** is empty. **Connect** is grayed
out until you fill it in.

### "... holds the CPU build of the solver and no GPU build"

Set **Compute Device** to the build that is there, or point **Solver Path** at a
folder with the one you want. A GPU-only folder with **CPU** selected gives the
reverse message. The add-on never runs the other build instead. See
{ref}`Choosing the build <choosing-the-build>`.

### "... holds these GPU builds: cuda, and no rocm build"

This folder lacks the build **GPU Backend** names. Set it to one of the listed
builds, or to **Automatic**.

### "No GPU build in this folder has a usable device"

**Start Server** raises this when **GPU Backend** is **Automatic**,
the folder has several GPU builds, and none finds a usable device. The message
quotes each backend. Fix the GPU driver, or set **Compute Device** to **CPU**.

### "A solver server is already running on port N, and its runs use ..."

A `ppf-cts-server` already on the port runs a different build from **Compute
Device**. It was left from an earlier session or started from another folder.
**Connect** refuses, and the message names both build folders. Press **Force
Terminate Process**, or set **Compute Device** to the server's build.
See {ref}`Attaching to a running server <attach-mismatch>`.

### "Embedded Python not found in ... or ..." (Windows)

**Solver Path** needs a `python\` folder (with `python\python.exe`) next to
`bin\`. Extract the whole Windows distribution again. For a source build, run
`build-win-native\warmup.bat`, which creates `build-win-native\python\`.

macOS and Linux have no such message. There, a missing shipped module (for
example *No module named 'pytetwild'*) means the wrong Python is running.

:::{admonition} Under the hood
:class: toggle

On macOS and Linux the add-on picks the build worker's interpreter:

- A distribution: `<root>/python/bin/python3`.
- A checkout: `~/.local/share/ppf-cts/venv/bin/python`.

If neither exists, the build worker reports the missing module. A
`PPF_CTS_BUILD_PYTHON` inherited by Blender overrides both. Unset it to use the
distribution's own Python.
:::

### CUDA DLL load errors (Windows)

`server.log` names a missing CUDA runtime DLL. The runtime ships in `bin\`, so
the folder is incomplete, or the NVIDIA driver is missing or too old. Update
the driver, extract the distribution again, or set **Compute Device** to
**CPU**.

### "... entries are still marked com.apple.quarantine" (macOS)

This prints to Blender's system console, not the panel. If macOS then refuses a
file, the panel shows that the server failed to start.

The add-on could not write to the folder to clear the download mark. The folder
belongs to another user or is on a read-only volume. Move it somewhere you own,
or clear the mark:

```bash
xattr -s -d -r com.apple.quarantine "<root>"
```

## Connection profiles

### "cannot read the profile file ...", "(No Profile)" or "(Unreadable profile file)"

- *cannot read the profile file ...*: **Open Profile** could not parse the file
  as TOML, and did not load it.
- **(No Profile)**: the loaded file holds no entries.
- **(Unreadable profile file)**: the loaded file no longer parses. The tooltip
  names the error.

Check the file with a TOML validator. Common mistakes are unclosed quotes and
unescaped backslashes in Windows paths (write `\\` or `/`).

### "... was not applied" or "The entry names no server type this addon knows"

The whole entry was refused, so every field keeps its value. The reason is
under the profile row. Spell `type` exactly, with the same case: `SSH`,
`SSH Command`, `Docker`, `Docker over SSH`, `Docker over SSH Command`,
`Windows Native`, `macOS Native` or `Linux Native`. For other reasons, see
[Loading a Profile](connections/profiles.md#loading-a-profile). Fix the file and
press **Reload Profile**.

:::{note}
**Save Profile** rewrites the whole TOML file, losing comments and formatting.
Keep a backup if they matter. See
[Connection Profiles](connections/profiles.md).
:::

## Server startup

### Status stuck on "Waiting for Server Start..."

Press **Start Server**: you have not yet, or `ppf-cts-server` exited
before it was ready. If it then times out, see the next entries. For a hanging
connect, see [Connection timed out](#connection-timed-out-and-cancel).

**Cancel** under the status line also ends *Server Starting...*. It stops the
launch and the server, and leaves you connected.

### "Server startup timed out." (SSH and Docker types)

The server was not ready within 16 seconds. The panel shows the last 20 lines
of `server.log`.

1. Read those lines.
2. For more, open `server.log` in the solver folder on the solver host. Or run
   `tail -50 server.log` with **Execute Shell Command on Remote** (see
   [Shell Calls](#shell-calls)). <!-- [feature] op:debug.execute_shell -->
3. To check the GPU driver, run `nvidia-smi` the same way.

### "Failed to start server: ..." (native types)

Native types prefix every start-up failure with *Failed to start server:* and
do not show the log. The rest of the line is the cause, such as a missing
embedded Python or no usable GPU. Two causes come from waiting for the server:

- *Failed to start server: Windows Native server did not become ready within
  16 seconds. Check server.log.* (same for *macOS Native* and *Linux Native*):
  it started but did not answer in time.
- *Failed to start server: ... server exited with code N before becoming
  ready. Check server.log.*: it exited during startup.

Open `server.log` in the **Solver Path** folder.

### "Server startup failed: ..." (SSH and Docker types)

`progress.log` got a line with `ERROR` or `FAILED` during startup, and the panel
quotes it. See `server.log` in the solver folder on the solver host.

### "Failed to launch server" (SSH and Docker types)

The add-on's `bash` start-up script failed on the solver host. Check that the
**Remote Path** or **Container Path** folder exists. Check that `bash` is
available there (in the container for Docker types).

:::{admonition} Under the hood
:class: toggle

The script goes to `bash -c`, so no file is written on the host. It starts the
server in the background. So a missing virtual environment or `python3` shows
only later, as a `ModuleNotFoundError` from the build worker. That is the
process the server starts to build the scene. The script activates
`$HOME/.local/share/ppf-cts/venv` if it exists, and starts the server without
it otherwise.
:::

### "Server port N is already in use on the remote host ..." (SSH and Docker types)

The holder can be a leftover `ppf-cts-server` or a Docker container publishing
the port. On the **Docker** type, **remote host** means the container.

1. While connected, press **Force Terminate Process**. It ends a
   `ppf-cts-server` started with `--port N` on the host or in the container.
2. Press **Start Server** again.
3. If another program holds the port, stop it, or choose another port. Docker
   types have the **Docker Port** field. For an SSH type, set `docker_port` in a
   [connection profile](connections/profiles.md).

### "Server reached SERVER_READY but the client cannot reach it" (SSH and Docker types)

This machine cannot reach the running server on its port. Check that the port
is forwarded here. A container needs `-p N:N`, with the same number on both
sides. See
{ref}`Publishing the port for Docker <docker-port-publishing>`.

### "Port N is in use"

Native types only: another program on this machine holds the port. A running
`ppf-cts-server` there is attached to instead, so you can restart Blender
without losing it.

1. Read the line under **Force Terminate Process**. *Port N is held by another
   program* means the listener is not a solver server. *The program on port N
   has not answered* can be a busy server, so wait. *Nothing is listening on
   port N* means the port is free, so try again.
2. Press **Force Terminate Process** to end the listener. It does not check what
   the program is. On Windows it also ends the child processes.
3. If the program is not yours to end, stop it another way, or change the port.
   Select a Docker type, change **Docker Port**, and switch back. Or set
   `docker_port` in a [connection profile](connections/profiles.md).

### **Force Terminate Process** does not appear

The button sits under the error line, outside the collapsible Connection box.
It shows only during:

- a protocol version mismatch,
- an error that names a held port, or
- on native types, any other error while disconnected.

On SSH and Docker types it shows only while connected. See
[the exact conditions](connections/index.md#when-the-force-terminate-process-row-is-drawn)
and [what the button ends](connections/index.md#port-already-in-use).

### Status: "Protocol Version Mismatch"

The status reads *Protocol Version Mismatch*. The error line and add-on console
read *Protocol version mismatch: server
reports X, add-on expects Y.* The add-on stops the server, so press **Start
Server** to restart from the binary on disk.

If it comes back, the releases differ. Update the add-on, or take the matching
solver image or Windows, macOS or Linux distribution. **Force Terminate
Process** appears for an older server that is still running.

:::{admonition} Under the hood
:class: toggle

Both versions come from `blender_addon/protocol_version.toml`. The add-on reads
it at start, and the server binary has it compiled in. The two numbers must be
equal. The file also lists what each version changed. That tells you whether a
stale server would behave differently or reject the data.
:::

## Object groups and pins

### "Maximum number of groups reached"

A scene holds up to 32 object groups. Delete unused groups, or add objects to
an existing group of the same type.

### "Object '...' is already in another group"

<!-- [feature] msg:OBJECT_OT_AddStaticOp.no_assigned_object_selected -->
<!-- [feature] hint:_draw_bend_reference.no_objects_in_this_group --> <!-- [feature] hint:_draw_rest_shape.no_objects_in_this_group -->
An object can belong to one active group. **Add Selected Objects** skips it
with this warning. **Transfer** reads *Object '...' is assigned to both '...'
and '...' groups*. Select the object in the wrong group and click **Remove
Object**, until it is in exactly one.

### "Object '...' is library-linked and cannot be assigned"

A library-linked object is read-only, and the add-on stores an ID on each
object. Use **Object > Relations > Make Local > Selected Objects and Data**,
then add it again.

### **Add Selected Objects** refuses an object

Besides the two messages above, the button skips an object with one of these:

- *Object '...' is a Linked Duplicate (shares mesh data with '...')*: use
  **Object > Relations > Make Single User > Object & Data**.
- *Object '...' has N duplicate face(s) ...*: press **Delete Duplicate Faces**
  in [Mesh Cleaning](workflow/scene/mesh_cleaning.md), or use **Mesh > Merge >
  By Distance** in Edit Mode.
- *Object '...' is not a particle mesh. Convert to particle mesh first.*: a
  **Sand** group accepts only a particle mesh. Use **Convert To Solid Particle
  Mesh** (see
  [Creating a Sand Body](workflow/params/material.md#creating-a-sand-body)).

### Pin button errors

<!-- [feature] op:object.select_pin_vertices --> <!-- [feature] op:object.deselect_pin_vertices --> <!-- [feature] op:object.delete_pin_keyframes -->
These come from creating a pin and from **Select**, **Deselect**, **Make
Keyframe** and **Delete All Keyframes** in Edit Mode. Others come from **Add
Operation** and **Capture Deformation**, which work in any mode.

- **"No active edit object"**: enter Edit Mode on a mesh, a curve or a Hair
  Curves object in the active group. <!-- [feature] msg:OBJECT_OT_CreatePinVertexGroup.no_active_edit_object -->
- **"Name cannot be empty"**: type a pin name.
- **"No vertices selected"**: select at least one vertex (or curve control
  point).
- **"'...' is not in this group"**: add the object with **Add Selected
  Objects** first.
- **"'...' is not writable (library-linked)"**: make the object local, as
  above. <!-- [feature] msg:OBJECT_OT_PickBendReference.is_not_writable_library_linked --> <!-- [feature] msg:OBJECT_OT_PickSnapObject.is_not_writable_library_linked --> <!-- [feature] msg:OBJECT_OT_CreatePinVertexGroup.is_not_writable_library_linked --> <!-- [feature] msg:OBJECT_OT_AddPinVertexGroup.is_not_writable_library_linked -->
- **"No pin vertex group selected"**: click a row in the pin list first. <!-- [feature] msg:OBJECT_OT_RenamePinVertexGroup.no_pin_vertex_group_selected --> <!-- [feature] msg:_pin_select.no_pin_vertex_group_selected --> <!-- [feature] msg:OBJECT_OT_MakePinKeyframe.no_pin_vertex_group_selected --> <!-- [feature] msg:OBJECT_OT_DeletePinKeyframes.no_pin_vertex_group_selected --> <!-- [feature] msg:OBJECT_OT_SavePinProfile.no_pin_vertex_group_selected --> <!-- [feature] msg:OBJECT_OT_CopyPinOps.no_pin_vertex_group_selected --> <!-- [feature] msg:OBJECT_OT_PastePinOps.no_pin_vertex_group_selected -->
- **"Edit object must be '...'"**: put the pin's own object in Edit Mode for
  **Select** and **Deselect**. <!-- [feature] msg:_pin_select.edit_object_must_be -->
- **"Vertex group '...' not found"** and **"No pin vertices found"**: the
  pin's vertex group is deleted or empty (on a curve, no control points).
  Restore it and assign vertices, or remove the pin. <!-- [feature] msg:_pin_select.vertex_group_not_found --> <!-- [feature] msg:OBJECT_OT_MakePinKeyframe.vertex_group_not_found -->
- **"Keyframing not supported for curve pins"** and **"Keyframe deletion not
  applicable for curve pins"**: information only. **Make Keyframe** and
  **Delete All Keyframes** do nothing on a curve rod pin. <!-- [feature] op:object.make_pin_keyframe --> <!-- [feature] msg:OBJECT_OT_MakePinKeyframe.keyframing_not_supported_for_curve_pins --> <!-- [feature] msg:OBJECT_OT_DeletePinKeyframes.keyframe_deletion_not_applicable_for_curve -->
- **"Pin has Move/Spin/Scale/Torque operations; keyframed animation cannot be
  combined with them"**: a pin follows keyframes or operations, not both.
  Remove the operations before **Make Keyframe**. <!-- [feature] msg:OBJECT_OT_MakePinKeyframe.pin_has_move_spin_scale_torque --> <!-- [feature] msg:OBJECT_OT_AddPinOperation.pin_is_keyframed_remove_its_keyframed -->
- **"Pin is keyframed; remove its keyframed animation before adding ..."**:
  press **Delete All Keyframes** first. On a captured pin, press **Clear
  Deformation Cache** instead.
- **"Pin is captured ..."**: press **Clear Deformation Cache** before **Make <!-- [feature] op:object.clear_pin_deformation --> <!-- [feature] op:object.clear_static_deformation -->
  Keyframe**.
- **"Pin has manual keyframes ..."**: press **Delete All Keyframes** before
  **Capture Deformation**.
- **"Torque cannot be mixed with Move/Spin/Scale operations"** and **"Cannot
  add Move/Spin/Scale to a pin that has Torque"**: give the torque its own
  pin. <!-- [feature] msg:OBJECT_OT_AddPinOperation.torque_cannot_be_mixed_with_move --> <!-- [feature] msg:OBJECT_OT_AddPinOperation.cannot_add_move_spin_scale_to -->
- **"Pin object has no deforming modifier ..."**: **Capture Deformation** needs
  an enabled deforming modifier on the pin's mesh. The button is grayed out
  without one, so you see this from Python. MCP reads *Object '...' has no
  deforming modifier ...*. Shape keys or drivers alone do not count. Send
  their motion with MCP `set_pin_animation` or Python `Pin.set_animation`. See
  [Capture Deformation](workflow/constraints/pins.md#capture-deformation). <!-- [feature] tool:set_pin_animation -->

### Pin rename refusals

<!-- [feature] tool:rename_pin_vertex_group -->
<!-- [feature] op:object.rename_pin_vertex_group -->
**Rename Pin** (MCP `rename_pin_vertex_group`) changes nothing when the new
name cannot be kept:

- *... already has a vertex group named '...'* (or *already carries a
  '_pin_...' property*, or *an attribute named '...'*): pick an unused name.
- *'...' is N bytes of UTF-8 and a vertex group name holds at most M bytes*:
  pick a shorter name.
- *... would keep their captured deformation in the same file*: file names
  write a space and `/` as `_`, so differ by more than those.
- *Cannot rename to '...': ...*: says why a captured pin's file cannot carry
  the name.

### Pin capture stops or is refused

**Capture Deformation** on a pin writes nothing and reports one of these:

| Message | What to do |
| ------- | ---------- |
| *Pin '...' on '...' would keep its capture in the same file as pin '...'* | Rename one pin. **Transfer** refuses the pair with *Pins ... keep their captured deformation in the same file*: rename one and capture both again. |
| *Pin '...' on '...': no pinned vertices to capture* | Assign vertices to the pin's vertex group. |
| *... torque cannot be combined with captured embedded animation* | Give the torque its own pin. |
| *The active scene changed while the pin capture ran* | Run it again on the original scene. |
| *Pin '...' on '...' holds other vertices than when its capture started* or *vertex count dropped below pin's max index at frame N* | The pin or mesh changed during the capture. Capture again. |
| *... a modifier changes the vertex count at frame N in front of the cache* | Remove or disable it (a Fluid domain, an Ocean in Generate mode, or a Mesh Sequence Cache of other topology). Capture again. |

### "The object data of ... is linked from another .blend" or "The mesh of ... is shared"

Actions that write into mesh or curve data change nothing unless the data is
the object's own:

- *The object data of ... is linked from another .blend*: use **Object >
  Relations > Make Local > Selected Objects and Data**. It comes from pin
  rename, pin keyframes, writing a Hair Curves pin, **Mesh Cleaning** repairs
  and baking.
- *The mesh of ... is shared with the object named in brackets* (baking): use
  **Object > Relations > Make Single User > Object & Data**.

## Hair Curves

These concern a Hair Curves object in a **Rod** group. See
[Hair Curves](workflow/scene/hair_curves.md).

### Hair does not move at all

<!-- [feature] prop:OBJECT_OT_TailorSetEase.power -->
<!-- [feature] prop:PinVertexGroupItem.use_pull --> <!-- [feature] prop:PinVertexGroupItem.pull_strength -->
A pin with **Pull** on holds every point it covers: a pulled point does not
fall or swing. A weighted pin with weight above zero along a whole strand holds
it still at any **Strength**. Let the weight reach `0` where hair should move.
See
[Let the Weight Reach Zero Where Hair Should Move](workflow/scene/hair_curves.md#let-the-weight-reach-zero-where-hair-should-move).

### The roots of hair slide on the scalp

A pulling pin listed below **Roots** wins the shared root points and holds them
softly. Move **Roots** below it with the **▼** button. Meanwhile its **Pull**
row shows *Pins above lose shared points to this one: move Roots below*. See
[Put Roots Below the Weighted Pin](workflow/scene/hair_curves.md#put-roots-below-the-weighted-pin).

### Hair hangs from its roots whatever the Bend Stiffness

<!-- [feature] prop:ObjectGroup.bend -->
A strand turns freely about the last point an exact pin holds. So **Roots**
alone does not keep the combed direction, and higher **Bend Stiffness** only
keeps strands straight. Hold the points after the roots with a weighted pin
that pulls. See
[What an Exact Pin Holds on a Strand](workflow/scene/hair_curves.md#what-an-exact-pin-holds-on-a-strand).

### Transfer refuses the hair

**Transfer** names the hair object and one of these:

- *holds no curves*, *has 1 point(s)* or *is a Bezier curve* (or *NURBS*): see
  [What a Strand Has to Be](workflow/scene/hair_curves.md#what-a-strand-has-to-be).
- *is in group '...', a SHELL group, and is simulated as rods only*: move the
  hair to a **Rod** group.
- *its captured deformation cache is missing*: press **Capture Deformation**
  on that pin again, or **Clear Deformation Cache**.
- *its modifier 'Hair Dynamics' is pinned to the end of the stack*: the body
  under the hair changes shape. Disable that modifier, or turn off **Pin to
  Last** and move it above the first curve-generating modifier.
- *STATIC object '...' ... has a deforming modifier stack (or shape-key
  animation) but no deformation cache*, naming the head: capture the head.
  **Quick Fur** adds a Geometry Nodes modifier to it. See
  [Hair on a Moving Body](workflow/scene/hair_curves.md#hair-on-a-moving-body).
- *has no vertex groups, so its material map cannot read vertex group '...'*:
  set the map's **Source** to **Attribute**. <!-- [feature] prop:SCENE_OT_ForceFieldChooseGroups.source --> <!-- [feature] prop:SCENE_OT_ForceFieldAddGroup.source --> <!-- [feature] prop:SCENE_OT_ForceFieldRemoveGroup.source --> <!-- [feature] prop:MaterialMapSample.source_type --> <!-- [feature] prop:MaterialMapItem.source_type -->
- *has no attribute '...'*, *is on the ... domain* or *has type ...* for a
  weight: use a float, integer or boolean **point** attribute. It comes from
  the groom, or a modifier before the first curve generator.
- *its modifier stack no longer returns the points of the groom*: disable the
  modifier before the curve generator that drops or adds points.

## Transfer, run, fetch

### "Mesh topology changed since last transfer"

The full text is *Mesh topology changed since last transfer (groups differing:
`SHELL_<group ID>`). Re-transfer to sync.* **Run**, **Resume** and **Fetch All
Animation** show it as a warning and still proceed. The names are group IDs
(type and ID), not the **Dynamics Groups** names.

A group differs when, after **Transfer**:

- its vertex, polygon, edge or object count changed,
- a pin vertex group changed size, or
- a Static object's captured deformation was recorded again.

UV-only edits never raise it. Click **Transfer** again, since a changed vertex
count would put frames on the wrong vertices. See
[Mesh Topology Changed Warning](workflow/sim/simulating.md#mesh-topology-changed-warning).

### "UUID migration needed" and "Objects missing UUID"

<!-- [feature] op:debug.run_uuid_migration -->
*UUID migration needed (...). Run UUID Migration first.* counts the groups,
objects, pins or merge pairs without an ID. *Objects missing UUID: Cloth. Run
UUID Migration first.* asks the same for objects. This happens to references
with no stored ID, for example records a script added. Tick **Debug Options**
in the Backend Communicator panel, click **Run UUID Migration**, then
**Transfer**. See [UUID Migration](#uuid-migration).

*Group members with no UUID and no object in this file: ...* names records
whose object was deleted or renamed. Migration cannot find it. Select the
entry in its group, click **Remove Object**, then add the object again.

### "... while preparing; run it again"

**Transfer**, **Run** and **Update Params** prepare the scene over
several redraws. A change meanwhile stops them, and nothing is sent. The
message is one of these:

- *The scene was switched* (or *edited*)
- *An undo or redo was made*
- *The groups changed*
- *The file was saved while preparing; run it again*

Leave the scene alone and press the button again. *Encoding failed: ...* means
preparation failed, for the reason after the colon.

### "... wait for it to finish"

Only one operation runs on the scene and connection at a time. A colliding
button is grayed out or says what to wait for:

- *A simulation is running* (or *starting*), *A Run is starting*
- *The server is building the scene*
- *The solver is fetching or applying frames*
- *The connection is busy with another request*
- *The scene is being encoded*
- a capture, bake, **Resolve Intersections** or **Render Animation**

<!-- [feature] msg:refuse_when_unavailable.is_not_available_in_the_current -->
Wait, or stop it with its **Abort**, **Cancel**, **Terminate** or (for **Render
Animation**) **Stop**. A dialog or file browser confirmed after such a change
reports *... is not available in the current state*.

### "The scene is linked from another .blend and cannot be edited"

Saving the file discards every write to a scene linked from another file. The
add-on's buttons, tools and Python API therefore refuse such a scene.

Show a scene of this file, or make the scene local (**Outliner > Blender File >
Scenes**, right-click, **Make Local**).

### "The simulation would end on frame N, past the last frame Blender's timeline holds"

Lower **Frame Count**, or move **Starting Frame** earlier. The message names
the largest count that fits.

(project-still-busy)=
### "Project '...' is still busy (...). Wait for it to finish, or Abort it, before switching to '...'"

You changed **Project Name** while the old project was still building, running,
transferring or fetching. The connection does not switch yet, so that work is
not orphaned. The panel reads *Still on project '...': the next Transfer or Run
switches*. Wait, or click **Abort**, then click the action again: it switches
first.

### "Switched to project '...', but the server has not answered for it yet"

The server did not report the new project's status within ten seconds, so the
action did not run. Click it again in a moment.

### "The server no longer holds the build it was running" or "Server state lost during build"

The build from **Transfer** (or **Update Params**) did not finish.
The server restarted, the build was cancelled, or its data was replaced, for
example by another client using the same **Project Name**. Click **Transfer**
again.

### "Object '...' has N isolated vertex(es)" (the message says "isolated vert")

<!-- [feature] msg:MESH_OT_RemoveIsolatedVertices.no_isolated_vertices_found_on_static --> <!-- [feature] msg:MESH_OT_RemoveIsolatedVertices.removed_isolated_vertex_es_from_transfer -->
<!-- [feature] tool:remove_isolated_static_vertices -->
The error line reads *Object '...' in group '...' has N isolated vertex(es)
(present in the mesh but in no triangle/face) ...*. A Static collider mesh has
points in no face, for example from an imported model. Click **Remove Isolated
Vertices** under the error, then **Transfer** again. That button, and MCP
`remove_isolated_static_vertices` and `detect_isolated_static_vertices`, work
only on active Static colliders.

<!-- [feature] op:object.scan_mesh_defects -->
For other meshes, select them and run **Scan Selected Meshes** in **Mesh Repair
> Mesh Cleaning**, then **Remove Loose Vertices**. This covers the whole
selection, keeps pinned vertices, and skips a Sand particle mesh. Do not use it
on a Rod mesh: a Rod has no faces, so the repair deletes its unpinned vertices.
See [Mesh Cleaning](workflow/scene/mesh_cleaning.md).

### Static collider refused: deformation cache and motion

**Transfer** names the Static collider and its group. **Capture Deformation**
and **Clear Deformation Cache**, below the group's object list, act on the
selected row. So select the object's row first.

- *has a deforming modifier stack (or shape-key animation) but no deformation
  cache*. Click **Capture Deformation**, or remove the deformer if the solver
  should not see its motion.
- *has an empty deformation cache*: click **Capture Deformation** again.
- *deformation cache has N vertices but the mesh now has M*: the vertex count
  changed. Click **Clear Deformation Cache**, then **Capture Deformation**.
- *has Static ops and is also moved by its parent, a constraint, a driver or
  an NLA strip*. A collider takes one source of motion. Remove its Static ops,
  or the other motion.

See [Armature-Driven Static
Objects](workflow/scene/static_objects.md#armature-driven-static-objects) and
[Moving a Static Object](workflow/scene/static_objects.md#moving-a-static-object).

### Captured deformation that no longer fits the scene

**Transfer** and **Update Params** refuse a capture that would play
wrongly, naming the object or pin. Capture it again (**Capture Deformation**,
or **Re-capture All Deformations**). For scripted motion, write it again with
`set_pin_animation` or `Pin.set_animation`.

| Message | Cause |
| ------- | ----- |
| *... is older than its shape: '...' was changed after it* | The body was edited, sculpted or posed anew at the starting frame. **Capture Body** in the Tailor panel records it again. |
| *... is older than its motion: '...' was changed after it, at frame N* | The body moves otherwise than captured, first at frame N. Capture it again. A body with cloth, soft body, fluid or simulation nodes in it is compared at the starting frame only. |
| *... was made by an earlier version of the add-on* | It records no starting frame. |
| *... starts at frame N, and the solve now starts at frame M* | **Starting Frame** moved. Setting it back also works. |
| *... holds frames a-b, and a capture now records frames c-d* | The frame range changed. |
| *... was placed with the transform ... had at frame N* | The object was moved, rotated or scaled since. |
| *... cannot be read: ...* | The capture file is damaged or unreadable. |

### Transfer or build rejects the mesh

#### Geometry faults

For a geometry rejection, scan first. **Scan Selected Meshes** in **Mesh Repair
> Mesh Cleaning** reports the geometry faults **Transfer** refuses, and several
more. Most have a fix button.

| Transfer message, or scan row | Fix |
| ----------------------------- | --- |
| *... is a Linked Duplicate (shares mesh data with ...)* | **Object > Relations > Make Single User > Object & Data**. No scan button: a repair would edit every object using the data. |
| *... has N duplicate face(s) ...* | **Delete Duplicate Faces** |
| *... has N vertex(es) sitting midway along a sewing (loose) edge ...* (scan row: Hanging seam vertices) | **Mesh > Delete > Dissolve Vertices** in Edit Mode keeps the seam. **Remove Loose Vertices** cuts it. |
| *... has N isolated vertex(es) ...* (Static collider only) | **Remove Isolated Vertices**, or **Remove Loose Vertices** | <!-- [feature] op:ssh.remove_isolated_vertices -->
| *... tessellates into N triangle(s) with no usable rest shape ...* (the **Cannot Transfer This Mesh** dialog) | **Triangulate Faces**, offered in the dialog and under the panel error when a different split fixes every flagged face. Move or weld a vertex of a bad triangle. A face with no area or a zero-length edge needs **Merge by Distance** or **Dissolve Degenerate**. | <!-- [feature] op:ssh.triangulate_degenerate_faces --> <!-- [feature] op:ssh.degenerate_tessellation_dialog -->
| Near-coincident vertex pairs (scan only) | **Merge by Distance** |
| Degenerate (zero-area) faces (the *no usable rest shape* message, and the scan) | **Dissolve Degenerate** |
| Inconsistently wound edges (scan only) | **Recalculate Outside** |

**Merge by Distance**, **Remove Loose Vertices** and **Dissolve Degenerate**
change the vertex count and ask first. See
[The Repairs](workflow/scene/mesh_cleaning.md#the-repairs) and
[Which Errors Transfer Also Refuses](workflow/scene/mesh_cleaning.md#which-errors-transfer-also-refuses)
(by group type).

#### Group membership

Two refusals concern group membership:

- *Object '...' in group '...' cannot be found: it was deleted, or its UUID
  property was removed*: remove it from the group. <!-- [feature] msg:_resolve_target_assigned.object_group_not_found -->
- *Object '...' is a ... and group '...' is ..., which does not take it*: the
  group's **Type** changed. Remove the object, or change the type back.

#### Bad frames and settings

**Transfer** and **Update Params** also refuse bad frames and
settings, naming the pin operation, collider or setting:

- *... has to end after it starts* or *... starts before the starting frame*:
  fix **Start** or **End** of the pin operation, Static operation or collision
  window. For the second, an earlier **Starting Frame** also works. <!-- [feature] prop:StaticOpItem.frame_end --> <!-- [feature] prop:PinOperation.frame_end -->
- *... has a keyframe at frame N, at or before the starting frame*, or *listed
  after the keyframe at frame M*. Keyframes must follow the **Starting Frame**,
  in increasing order.
- *Invisible collider '...' is Active Until frame N*: set **Active Until** after
  the **Starting Frame**, or turn **Active Duration** off. <!-- [feature] prop:ObjectGroup.active -->
- *Spin center vertex not set* (or *Scale*), or *names no vertex of the
  object*: pick the center vertex again in Edit Mode.
- *Lock Translation* (or *Lock Rotation*) *is enabled with a zero-length axis*:
  set a direction, or turn the lock off. <!-- [feature] prop:ObjectGroup.lock_* -->

#### Faults the scan does not report

A clean scan does not guarantee **Transfer** passes, since it also refuses
non-geometry faults. The panel's error line names each, for example:

- an object in two active groups
- a missing **Reference Rest Angle** object <!-- [feature] msg:OBJECT_OT_PickBendReference.reference_rest_angle_for_set_to -->
- a capture whose vertex count differs from its mesh
- a pin whose vertex group is gone or empty
- a merge pair that cannot stitch (see
  [Snap and Merge](workflow/constraints/snap_merge.md#merge-pairs-without-snapping))

The solver also runs its own intersection test at build, which the scan does
not.

### "N self-intersections (... tri-tri, ... rod-tri)"

Geometry already overlaps, so the scene is refused before the first frame. A
mesh may cross itself, another mesh or a collider. The count is of element
pairs: two triangles, or a rod segment and a triangle. An overlap found while
stepping ends the run, and the log reads `### intersection detected`.
[Check Start Pose](workflow/sim/simulating.md#check-start-pose) finds overlaps
of meshes before a **Transfer**.

- **Separate the geometry.** Pose the collider or character so the garment
  sits outside it, or remove the fold.
- **Hard-to-fix pose** (such as a rig folding an armpit): turn on
  [Allow Existing Intersections](workflow/params/material.md#allow-existing-intersections)
  on the garment's group. Only places overlapping at the start pass through;
  the rest still collides. The viewport tints them on the starting frame. It
  also covers *N element pairs too close*.
- **Pieces that should pass through each other**: use
  [Allow Intersections](workflow/params/material.md#allow-intersections). An
  allowed pair has no contact, so the solver never pushes it apart. Set it on
  the moving object's group, because a **Static** collider in rest pose ignores
  its own group's boxes.
- **Overlap within a pinned region**: per-pin
  [Allow Intersections Here](workflow/constraints/pins.md#allow-intersections-here)
  covers the elements that pin holds completely.

### The viewport marks the geometry at fault

<!-- [feature] panel:VISUALIZATION_PT_Visualization -->
A refused build marks the faulty geometry in the 3D viewport, with a count
label. The **Visualization** checkboxes do not hide the marks. They stay until:

- the next **Transfer**, which re-marks whatever it refuses, or
- **Resolve Intersections** or **Resolve All Intersections** moves an object
  (see
  [Intersection Correction](workflow/scene/mesh_cleaning.md#intersection-correction)).
- A new build, **Delete Remote Data**, **Disconnect** or a **Project Name**
  change removes them.

| Label in the viewport | Mark | What it points at |
| --------------------- | ---- | ----------------- |
| *N Self-Intersections* | Red tint on triangles | Triangles overlapping at the start. For a rod segment, the triangle it crosses. |
| *N Contact-Offset Violations* | Orange tint on triangles and edges | Pairs starting closer than their contact offsets allow. |
| *N Wall Violations* | Red dots | Vertices starting on the wrong side of a wall in **Invisible Colliders**. | <!-- [feature] prop:State.show_invisible_colliders -->
| *N Sphere Violations* | Purple dots | Vertices starting on the wrong side of a sphere in **Invisible Colliders**. |

<!-- [feature] panel:UTILITY_PT_UtilityTools -->
Edit or move the marked geometry, then press **Transfer**. In **Mesh Repair**:

- **Resolve Intersections** moves overlapping **Solid** or **PDRD** objects
  apart.
- **Resolve All Intersections** also reshapes **Shell** cloth that crosses
  itself or another surface.

At most 100 items of each kind are marked; the label shows the total. The next
ones appear after that build. The light blue *Existing Intersections Allowed*
tint is not an error (see
[Allow Existing Intersections](workflow/params/material.md#allow-existing-intersections)).

### "This scene uses Allow Existing Intersections, which exempts only the pairs the scene-build check found"

The solver's check before the first frame found an overlap the build did not.
Their precision differs slightly, so a barely touching pair can split them. The
message names the first few pairs. Move those pieces slightly apart, or further
into each other, and build again. The solver never allows such a pair on its
own.

### **Run** is grayed out

**Run** needs all of these:

1. You are connected and the server is started (**Connect**, then **Start
   Server**).
2. The status reads *Ready to Run*, *Resumable* or *Simulation Failed*.
   Another status, such as *Waiting for Data*, means you must **Transfer**.
3. No simulation output is attached to the objects. Otherwise the panel shows
   *Clear local animation before running*: click **Clear Local Animation**.
4. No bake, capture, **Render Animation** or **Resolve Intersections** is running.
   Let it finish, or stop it.
5. No solve, transfer or encode is in progress.

With the button enabled, two refusals name the fix:

- *Geometry has changed since the last transfer. Click "Transfer" to
  re-upload before running.*: press **Transfer**.
- *Parameters have changed since the last transfer. Click "Update Params"
  before running.*: press **Update Params**.

### "Connection lost" during a run

The error line reads *Connection lost: `<cause>`* (or *Connection lost.*).
Animation already on the objects stays. Downloaded frames not yet applied are
dropped. Reconnect, then **Fetch All Animation** pulls the missing frames. See
the remote `server.log` for the server's side.

### "The server is building project '...'" or "... is running project '...'"

The server works on one project at a time. The panel adds *It takes this
project when that is done.*, and **Transfer** is grayed out. Wait. End a run
left by an earlier session with **Stop Other Solvers** (MCP
`kill_other_solvers`); see
[Running the Simulation](workflow/sim/simulating.md).

### "Start refused: ..."

The server did not take up your **Run** or **Resume**, for the reason after the
colon. The line stays until another start, build, upload or disconnect.

Each reason follows *This run was not started*. For the last two rows, *Start
refused* reads only *This run was not started.* and the reason is in the
*Remote:* line.

| Reason | What to do |
| ------ | ---------- |
| *a run of this project is already at work* | Wait, or press **Terminate**. |
| *the project is being built* or *is not built* | Wait for the build, or **Transfer** first. |
| *frame N has no saved state* or *there is no saved state to resume from* | Resume from a listed frame, or press **Run**. |
| *a run of this project started outside the add-on is already at work* | The panel now follows it. Wait, or **Terminate** it. |
| *Another solver is running on this host* | Press **Stop Other Solvers** if it was left behind, then start again. |
| *... could not be removed*, *... could not be made* or *... could not be taken* | Fix the named file or folder (permissions, free space, another process holding it). |

A build, cancel or delete can be refused too:

- *no data of this project has been transferred*: **Transfer** first.
- *a build of this project is already running* or *a run of this project is
  live*: wait, or stop it.
- *The delete was refused: ... cancel it first*
- *The project ... is still being deleted; send it again*: repeat **Transfer**
  in a moment.

### "Remote: ..." under the status line

The server returned an error, and the panel shows its first line. The rest,
such as a build traceback, is in the add-on console (**Show Console**) and
`server.log`.

Some messages have their own fix:

| Message | What to do |
| ------- | ---------- |
| *Remote: The previous run of this project has ended, but its solver is still exiting; build again in a moment, or Terminate it if it does not exit.* | A **Terminate** button appears under it. Retry shortly; press **Terminate** only if the line returns. |
| *... is missing a required frontend dependency* (concerns the solver host's Python) | Run the message's `pip install` command, or run `warmup.py` again (`build-mac-native/warmup.sh` on macOS). If it says the interpreter came off `PATH`, set `PPF_CTS_BUILD_PYTHON` to the solver's venv Python. |
| *The build stopped without a verdict ... build again* or *The solver's launch stopped without an outcome ... start again* | Try again. If it repeats, check `server.log`. |

### "Server error: ..."

<!-- [feature] op:debug.data_receive -->
A fetch, or **Data Receive** in the data transfer test, got an error instead of
data. The text after the colon is the server's reason. See `server.log` in the
solver folder on the solver host.

### Status: "Simulation Failed"

The solver stopped before finishing. The panel shows *Solver failed:* with a
one-line cause, and an untranslated detail line (CUDA error, signal, or file
and line). If saved states exist, the status reads *Simulation Failed
(Resumable)* and **Resume** can continue (see
[Resuming a Run](workflow/sim/simulating.md#resuming-a-run)).

| Cause line | What it means and what to do |
| ---------- | ---------------------------- |
| Intersection detected | Overlap found while stepping. See [N self-intersections](#n-self-intersections--tri-tri--rod-tri). |
| Intersection in the initial configuration | The scene starts overlapping. See [N self-intersections](#n-self-intersections--tri-tri--rod-tri). |
| Two surfaces start the step already touching or overlapping | They begin a step inside their contact offset. Start with a small clearance. |
| A pinned vertex is driven into a collider it cannot yield to | A fixed pin's path crosses a floor, wall or sphere. Change the path, or turn on **Pull** for that pin. |
| Newton solve made no progress (over-constrained configuration) | Often a pin driven into unyielding geometry. Check pins and colliders near that frame. |
| Continuous collision detection failed | Log line `### ccd failed`. See the console report. |
| Linear solver failed to converge | Log line `### cg failed`. If the detail line says that an object is too stiff for its size at this time step, lower its Young's modulus, lower the time step, or make it a rigid body. Otherwise see the console report. |
| Out of GPU memory | Use a smaller scene or a GPU with more memory. |
| Unrecoverable CUDA runtime or driver error | The detail line names the CUDA error. |
| A GPU kernel ran past the operating system's watchdog timeout | The OS reset a GPU that also drives a display. Use a GPU without a display, or raise the OS timeout. Reinstalling the driver does not help. |
| This GPU's architecture is not in the solver's device image | Use a solver build that includes it. The detail line names the GPU's compute capability and the build's architectures. |
| Solver host panicked | The console report carries the panic message. |
| Solver stopped on a failed internal check | The detail line carries the report. The run cannot resume past it without changing the scene. |
| A solver invariant failed on the GPU | Only the console report's stdout tail shows where. |
| The solver process was killed before it could report | A fatal signal ended it. The detail line names it when known. |
| A required library could not be loaded | Check the library search path, not the scene. |
| The solver exited before it started | It wrote no status. See the stderr tail in the console report. |
| Solver exited abnormally without reporting a cause | The console report lists the raw facts. |

To read more:

1. Press **Show Console**, on the **Update Stat** row. The add-on console holds
   the full report, with tails of the solver's stdout and stderr.
2. Press **Open Session Folder**, under that row, for the run's `session` folder, with
   the solver's logs and status record. It is grayed out, with *The session folder is not known for
   this run*, when the solver root cannot be resolved. The path is on the
   server's machine, so it works only when that is this one.

### Stop, Terminate, Save and Quit, and fetch errors

| Message | What to do |
| ------- | ---------- |
| *Stop Server: the solver is still answering on port N* | Check you can reach the server process in its container or host, and end it there. |
| *Terminate was not answered* or *Terminate was refused: ...* | Try again. The text after *refused* is the server's reason. |
| *Save and Quit was not delivered to the server* or *was refused: ...* | Check the connection and retry while the run is going. |
| *The saved checkpoints changed since they were listed* | Open **Resume** again. |
| *The server did not delete the data.* or a reason in its place | Stop any build or run of the project, then delete again. |
| *Fetch did not finish: ...* | The text says why (else *aborted or disconnected*). Reconnect if needed and press **Fetch All Animation**. |
| *surface_map.pickle has unsupported format ... needs to be re-baked* or *display_pin_map.pickle could not be read ... must be transferred again* | Another version made the session. **Transfer** and run again. |
| *The saved frames and checkpoints of this session cannot be kept: its map.pickle ... cannot be read* | The session is damaged. **Transfer** and run again; the saved frames are discarded. |
| *The saved frames and checkpoints of this session are in another vertex order than the updated scene ...* | The edit changed which objects are solved, or another version built the session. **Transfer** and run again; the saved frames are discarded. |

The console line *statistics manifest unavailable* means the session has no
timeline statistics until you run it again.

## Fetch and playback

### "N frames unfetched" in the Solver panel

The solver host has frames this Blender does not. The panel reads *N frames
unfetched. Press "Fetch All Animation".* Click **Fetch All Animation**.

### "Fetch stopped: ..."

The frames being downloaded are being replaced on the solver host:

- *The server now holds a scene another client uploaded*: a second client
  transferred under the same **Project Name**.
- *A run started outside this add-on is rewriting the frames*: the project was
  run elsewhere, for example from a notebook.

Press **Fetch All Animation** again for the new output. Give scenes that should
not share a project their own **Project Name**.

### Render with unfetched frames

A popup titled **Unfetched Frames** warns that the render may be incomplete.
Fetch first, then render. It appears once per render and does not block it.

### "Unfetched animation frames exist. Fetch all animation frames first."

**Bake Animation**, **Export USD** and **Export Alembic (ABC)** refuse while
frames are unfetched. Click **Fetch All Animation**, then try again.

### "Data path: ... does not exist"

This `.blend`'s animation files are missing from `data/<blend-file-name>/` next
to it. The panel lists them.

- After renaming or copying the `.blend`, a **Migrate data/`<old>`/ →
  data/`<new>`/** button appears. It copies the folder, or moves it if you turn
  off **Keep Copy** in the dialog. <!-- [feature] prop:SOLVER_OT_MigratePC2Folder.keep_copy -->
- Otherwise, restore the folder from a backup, or click **Clear Local
  Animation** and run again.

The migration can be refused:

- *data/old/ and data/new/ are one folder on this file system* (names differing
  only in case, on Windows or macOS): turn off **Keep Copy**.
- *Could not remove empty target ...*: delete that folder by hand. <!-- [feature] msg:SOLVER_OT_MigratePC2Folder.could_not_remove_empty_target -->

### A rendered animation shows rods or curves in their rest pose

Use **Render Animation** under **Debug Options > Render**. See
[Render](#render).

## Bake

### "Remove all shape keys except Basis before baking"

Baking adds a keyframed shape key per frame, which would double-blend with
existing keys. In **Object Data Properties**, delete every shape key except
`Basis` on the listed objects.

### "'...' is a Hair Curves object and cannot be baked"

Blender keeps no keyframes for hair points. The hair keeps playing from the
add-on's cache. Baking everything bakes the other objects and lists the hair it
left. See
[What Hair Does Not Do](workflow/scene/hair_curves.md#what-hair-does-not-do).

## MCP server

The **MCP Server** box in the Solver panel holds **Start MCP Server on Local**
and the **Port** field.

### "Port conflict: MCP Server: port N is held by another program ..."

The add-on retries a few times, since a just-stopped server can briefly hold
the port. Then nothing starts, and **Port** keeps its value. It never switches
ports, which would strand your client or reach another Blender's server.

Find the holder (`lsof -i :9633` on macOS and Linux,
`netstat -ano | findstr :9633` on Windows) and end it. On Windows, the
`LISTENING` line ends with its process ID. Or set a free **Port**,
press Start, and point the client at it.

### "Port conflict: ..." and "Failed to start MCP server: ..."

- *Port conflict: `<error>`. Try reloading the addon or using a different
  port.*: any start error that mentions a port. Examples are *MCP Server:
  Failed to bind to port N: ...* and *MCP Server: Timed out waiting for bind on
  port N*. A bind failure also prints `MCP Server error: ...` to the system
  console. <!-- [feature] msg:MCP_OT_StartServer.port_conflict_try_reloading_the_addon -->
- *Failed to start MCP server: `<error>`*: other errors, such as an import
  error.
- *Failed to start MCP server - unknown error*: the server was not running
  after the start. <!-- [feature] msg:MCP_OT_StartServer.failed_to_start_mcp_server_unknown -->

### `run_python_script` returns `"status": "error"`

Your snippet raised. `error` holds the exception text, and `output` what it
printed first. For a traceback, wrap it in `try`/`except`, add
`import traceback`, and call `print(traceback.format_exc())`. Output past
1,000,000 characters is dropped. Then `output_truncated` is true, and `output`
ends by saying how much was dropped.

### `capture_viewport_image`: "No 3D viewport found"

The current screen layout has no 3D Viewport. Switch to a workspace with one,
such as **Layout**, **Modeling** or **Sculpting**.

## Debug Options

```{figure} images/tour/debug_options.png
:alt: Backend Communicator panel with the Debug Options checkbox highlighted and nine debug blocks expanded below it: Shell Calls, Data Transfer Tests, Options, Console Log Export, GitHub Repo on Remote, GitHub Repo on Local, UUID Migration, Render, and Add-on Local Debug Server
:width: 500px

The **Debug Options** checkbox (highlighted) and the nine blocks it shows.
```

**Debug Options**, on the **Update Stat** and **Show Console** row of the
Backend Communicator panel, is off by default. It shows nine diagnosis blocks,
not part of the simulation workflow. Shell commands and server queries report
to the add-on console (**Show Console**). Controls needing a connection are
grayed out until you connect.

| Block | What it does | Needs |
| ----- | ------------ | ----- |
| [Shell Calls](#shell-calls) | Queries the server, or runs a shell command on the solver host. | A connection; a started server for the query |
| [Data Transfer Tests](#data-transfer-tests) | Uploads random data to the solver host and checks it. | A started server |
| [Options](#console-max-console-lines-and-console-log-export) | **Max Console Lines**. | Nothing |
| [Console Log Export](#console-max-console-lines-and-console-log-export) | Writes the add-on console to a file. | Nothing |
| [GitHub Repo on Remote](#github-repo-on-remote-and-local) | Runs `git pull` and a build on the solver host; **Open GitHub Link** opens the project page. A development tool. | A connection (not for **Open GitHub Link**) | <!-- [feature] op:wm.open_github_link -->
| [GitHub Repo on Local](#github-repo-on-remote-and-local) | Runs `git pull` in the add-on's own folder. A development tool. | Nothing |
| [UUID Migration](#uuid-migration) | **Run UUID Migration**. | Nothing |
| [Render](#render) | **Render Animation** and **Stop**. | Nothing |
| [Add-on Local Debug Server](#add-on-local-debug-server) | Starts the add-on's reload and debug port. A development tool. | Nothing |

The buttons of every block except **Add-on Local Debug Server** have MCP tools,
bar **Open GitHub Link**. The tools work with **Debug Options** off. They ask
for no confirmation; see
[Code Execution Risk: MCP](security.md#code-execution-risk-mcp).

| MCP tool | Button or field |
| -------- | --------------- |
| `execute_server_command` | **Exec Command via Server**; `server_script` holds the `--key value` text | <!-- [feature] op:debug.execute_server --> <!-- [feature] tool:execute_server_command -->
| `execute_shell_command` | **Execute Shell Command on Remote**; `shell_command`, and `use_shell` for **Run as Shell** | <!-- [feature] prop:State.use_shell -->
| `debug_data_send` | **Data Send**; `data_size_mb` for **Data Size (MB)** | <!-- [feature] op:debug.data_send -->
| `debug_data_receive` | **Data Receive** | <!-- [feature] tool:debug_data_receive -->
| `git_pull_remote`, `compile_project` | **Git Pull**, **Compile** | <!-- [feature] op:debug.git_pull --> <!-- [feature] op:debug.compile -->
| `git_pull_local` | **Git Pull (Local)** | <!-- [feature] op:debug.git_pull_local -->
| `set_console_max_lines`, `set_console_log_path` | **Max Console Lines**, **Console Log Export** | <!-- [feature] tool:set_console_max_lines -->
| `run_uuid_migration` | **UUID Migration** | <!-- [feature] tool:run_uuid_migration -->
| `render_animation`, `stop_render_animation`, `get_render_animation_status` | **Render** | <!-- [feature] tool:stop_render_animation --> <!-- [feature] tool:get_render_animation_status -->
| `delete_log_file` | **Delete Log** |

To read results:

- `get_shell_command_result`: exit code and output of the last shell command,
  **Git Pull** or **Compile**.
- `get_debug_operation_results`: outcomes of **Data Receive** and **Git Pull
  (Local)**.
- `get_console_lines`: other output.

`delete_log_file` needs `log_file_path` to equal the **Console Log Export**
path. An empty field or another path is refused. The field is not cleared, so
the next message recreates an active log. `set_console_log_path` with `""`
stops that.

### Shell Calls

<!-- [feature] prop:State.server_script -->
**Exec Command via Server** sends the **Args** field, as `--key value` pairs,
to the running server as one query. The console shows the reply between two
`------` lines, one `key: value` per line. It needs a connection and a started
server. Use it for things the panel does not show.

<!-- [feature] prop:State.shell_command -->
**Execute Shell Command on Remote** runs **Command** in the solver folder and
prints stdout and stderr to the console. It needs a connection but no running
server. Use it when the server will not start: list the virtual environment,
run `nvidia-smi`, or `tail` `server.log`. On Docker types it runs inside the
container. **Run as Shell** (on by default) enables pipes, redirection and
`&&`. It wraps the command in `/bin/sh -c` on SSH and Docker types, or uses the
system shell on native types.

### Data Transfer Tests

Use these when a **Transfer** stalls, a fetch never finishes, or data arrives
damaged. The test uses random bytes, no scene or solver. A failure points at
the connection; success near your scene's size points elsewhere.

1. Set **Data Size (MB)** (1 to 256, default 1). <!-- [feature] prop:State.data_size -->
2. Click **Data Send** to upload random bytes to a test file in the project's
   folder on the solver host.
3. Click **Data Receive** to download it and compare byte for byte. The result
   is *Data received matches test data.* or *Data received does not match test
   data.* <!-- [feature] msg:DEBUG_OT_DataReceive.data_received_matches_test_data --> <!-- [feature] msg:DEBUG_OT_DataReceive.data_received_does_not_match_test -->

The progress bar and throughput readout show the link's speed. **Data Receive**
needs an earlier **Data Send** in the same Blender session. Both need the
server running. The test file stays until you delete it.

:::{admonition} Under the hood
:class: toggle

The test file is `transfer/dummy_data.pickle` in the project folder.

On native types, **Data Send** goes through the server's socket on this
machine. **Data Receive** reads the file from disk, unless Blender inherited
`PPF_FORCE_TCP_TRANSFER=1`. Neither measures a network.
:::

### Console: Max Console Lines and Console Log Export

The add-on console keeps the last **Max Console Lines** lines (default 60, from
8 to 10000). Raise it if a
**Simulation Failed** report or other long message scrolls away. A log file still receives
every line.

While **Console Log Export** holds a path, every console line is appended to
that file. Missing parent folders are created.

- **Browse Log Path** (folder button) opens a file browser, pre-filled with <!-- [feature] op:debug.browse_log_path -->
  `log.txt` in your home folder when empty.
- **Clear Log Path** (**X**, gray when empty) turns file logging off. <!-- [feature] op:debug.clear_log_path -->
- **Delete Log** deletes the file.

The file is never truncated, so it grows across sessions until you delete it.

An unwritable path is refused, and the field says why:

- *does not expand Blender's "//" prefix* or *is not absolute*: give a full
  path.
- *is a folder*: name a file.
- *cannot be written*, *lies under a file* or *permission denied*: pick a
  writable folder.

*Console log export failed: ...* means a later write failed, for example on a
full disk.

### UUID Migration

**Run UUID Migration** fills in missing IDs, so references survive renames and
`.001` suffixes. IDs cover:

- each group and assigned object,
- the object and vertex group of every pin,
- the objects of every snap or stitch pair.

You rarely need it:

- It runs automatically after a file loads if anything is missing. It logs to
  the add-on console with `[auto-migrate]`.
- **Transfer** refuses incomplete IDs, ending *Run UUID Migration first.*
- Press it when the automatic pass missed a record, for example one a script
  added.

The result stays under the button until the next run. After a migration it ends
*Save to persist*: closing without saving loses the IDs. Only empty IDs are
written, so a second run reads *No migration needed*. A failure reads
*Migration error: ...*.

:::{admonition} Under the hood
:class: toggle

An object stores its ID as a custom property. A pin refers to its vertex group
by a hash of its vertex indices, so renaming the group is safe. Pair IDs include
those in the pair's stitch data.
:::

### Render

**Render Animation** renders the frame range one frame at a time, with a
progress bar. It sets each frame before rendering, so the simulated pose is
applied. **Stop** halts it after the current frame; Blender cannot cancel
mid-frame.

**Output files**

- Files go where Blender's own animation render would put them, one per frame.
- If such files exist, a dialog states how many. Click **OK** to proceed or **Cancel** to abort. <!-- [feature] hint:DEBUG_OT_RenderAnimation.click_ok_to_proceed_or_cancel -->
- The existing files are deleted once the first frame has rendered, so cancel if they matter. <!-- [feature] hint:DEBUG_OT_RenderAnimation.they_will_be_deleted_once_the -->
- A run that renders no frame (such as with no camera) keeps the files.
- MCP `render_animation` refuses while they exist, unless `overwrite=true`.
- Video output formats are refused, since each frame is its own image.

**During and after a run**

- Ending or stopping restores the current frame and output path.
- Making another scene active ends the run.

### GitHub Repo on Remote and Local

These development tools update and rebuild a solver or the add-on from git.
Simulation does not need them.

:::{admonition} Under the hood
:class: toggle

**GitHub Repo on Remote.** **Git Pull** runs `git pull`, and **Compile** runs
`/root/.cargo/bin/cargo build --release`, in the solver folder. They run like
**Execute Shell Command on Remote**, and need a connection and no other job.
Afterwards, stop and start the server to run the new binary. The `cargo` path is
fixed to the container image's location. If `cargo` is elsewhere, **Compile**
fails, so build with **Execute Shell Command on Remote**. **Open GitHub Link**
opens the public repository page and needs no connection.

<!-- [feature] msg:DEBUG_OT_GitPullLocal.local_git_pull_failed --> <!-- [feature] msg:DEBUG_OT_GitPullLocal.local_git_pull_timed_out -->
**GitHub Repo on Local.** **Git Pull (Local)** runs `git pull` in the add-on's
folder, updating the add-on, not the solver. It works only for a git checkout.
A zip install reports *Local git pull failed:* with git's error. After 60
seconds it reports *Local git pull timed out*. Follow it with **Reload Add-on
Now** to load the changes without restarting Blender.
:::

### Add-on Local Debug Server

<!-- [feature] msg:ADDON_OT_StartReloadServer.failed_to_start_reload_server --> <!-- [feature] msg:ADDON_OT_TriggerReload.failed_to_trigger_reload --> <!-- [feature] msg:ADDON_OT_TriggerFullReload.failed_to_trigger_full_reload -->
**Start** opens a local port (8765 by default) for **Reload Add-on Now**, **Full
Reload** and the `blender_addon/debug/main.py` tool. This development tool is
off until you press **Start** or use `blender_addon/launch.sh`. Until then, the
buttons report *Failed to trigger reload: Reload server is not running*
(*Failed to trigger full reload: ...* for **Full Reload**).

:::{warning}
While this server runs, any process on your machine can send it a JSON packet
that executes arbitrary Python inside Blender. There is no authentication and
no `Origin` check. Start it when you are debugging and stop it when you are
done. See [Debug Server](security.md#debug-server).
:::

:::{admonition} Under the hood
:class: toggle

**Start** binds a TCP socket on `localhost` at **Port**. The field is grayed out
while it runs.

- **Reload Add-on Now** reloads the add-on's code from disk.
- **Full Reload** does it in two steps, for a property definition change that
  did not show. Blender cannot always rebind properties, so you may need to
  restart it.
- After a reload, a running server restarts on its port. The command-line tool
  always uses 8765.

**Command-line tool messages.**

- *Error: MCP server not reachable on localhost:9633.*: no answer in 2 seconds.
  Start the MCP server from the panel, or run `python
  blender_addon/debug/main.py start-mcp`. That needs the **Add-on Local Debug
  Server** running. For an MCP **Port** other than 9633, pass
  `--mcp-port <port>`. The server only listens on the set port.
- *Debug/reload port (TCP 8765): unreachable*, from `status`: the debug server
  is not running. Registering the add-on does not start it. Tick **Debug
  Options** and press **Start** under **Add-on Local Debug Server**, or use
  `blender_addon/launch.sh`.
- *Reload timed out*: no finished reload on Blender's main thread after 30
  seconds; *Full reload timed out* after 60. The tool stops waiting at 45 and
  70 seconds. Reload errors print to the system console.
- A change not showing after a reload: run `python
  blender_addon/debug/main.py full-reload`. If that fails, restart Blender.
:::

## Operator Messages

Messages the add-on's buttons write to the status bar and the Info editor. A table per area lists the message, when it appears and what to do.

### Stale selections

A button acts on a row or object that is gone. Select it again, then retry.

#### Groups and objects

| Message | When | What to do |
| --- | --- | --- |
| *Group not found* | The group the button belongs to was deleted, or the list moved. | Click the group again. | <!-- [feature] msg:OBJECT_OT_BakeSingleFrame.group_not_found --> <!-- [feature] msg:OBJECT_OT_AddCollisionWindow.group_not_found --> <!-- [feature] msg:OBJECT_OT_RemoveCollisionWindow.group_not_found --> <!-- [feature] msg:OBJECT_OT_AddObjectsToGroup.group_not_found --> <!-- [feature] msg:OBJECT_OT_RemoveObjectFromGroup.group_not_found --> <!-- [feature] msg:_resolve.group_not_found --> <!-- [feature] msg:OBJECT_OT_ClearPinDeformation.group_not_found --> <!-- [feature] msg:OBJECT_OT_RefreshFullPinState.group_not_found --> <!-- [feature] msg:OBJECT_OT_CreatePinVertexGroup.group_not_found --> <!-- [feature] msg:OBJECT_OT_AddPinVertexGroup.group_not_found --> <!-- [feature] msg:OBJECT_OT_RemovePinVertexGroup.group_not_found --> <!-- [feature] msg:OBJECT_OT_RenamePinVertexGroup.group_not_found --> <!-- [feature] msg:_pin_select.group_not_found --> <!-- [feature] msg:OBJECT_OT_MakePinKeyframe.group_not_found --> <!-- [feature] msg:OBJECT_OT_DeletePinKeyframes.group_not_found --> <!-- [feature] msg:OBJECT_OT_ClearStaticDeformation.group_not_found --> <!-- [feature] msg:OBJECT_OT_AddVelocityKeyframe.group_not_found --> <!-- [feature] msg:OBJECT_OT_RemoveVelocityKeyframe.group_not_found --> <!-- [feature] msg:OBJECT_OT_CopyVelocityKeyframes.group_not_found --> <!-- [feature] msg:OBJECT_OT_PasteVelocityKeyframes.group_not_found -->
| *Group not found or not active* | Delete Group on a group that is gone or inactive. | Reselect the group. | <!-- [feature] msg:OBJECT_OT_DeleteGroup.group_not_found_or_not_active -->
| *Source group not found* | Duplicate Group on a group that is gone. | Reselect the group. | <!-- [feature] msg:OBJECT_OT_DuplicateGroup.source_group_not_found -->
| *Group with UUID '...' not found* | A `zozo_contact_solver.set` call names a group that does not exist. | Use a UUID from the scene. | <!-- [feature] msg:ZOZO_CTS_OT_Set.group_with_uuid_not_found -->
| *No object selected* | No row is selected in the group's **Assigned Objects** list. | Select a row. | <!-- [feature] msg:OBJECT_OT_BakeSingleFrame.no_object_selected --> <!-- [feature] msg:OBJECT_OT_AddCollisionWindow.no_object_selected --> <!-- [feature] msg:OBJECT_OT_RemoveCollisionWindow.no_object_selected --> <!-- [feature] msg:OBJECT_OT_RemoveIntersectionAllowanceObject.no_object_selected --> <!-- [feature] msg:OBJECT_OT_ClearStaticDeformation.no_object_selected --> <!-- [feature] msg:OBJECT_OT_AddVelocityKeyframe.no_object_selected --> <!-- [feature] msg:OBJECT_OT_RemoveVelocityKeyframe.no_object_selected --> <!-- [feature] msg:OBJECT_OT_CopyVelocityKeyframes.no_object_selected --> <!-- [feature] msg:OBJECT_OT_PasteVelocityKeyframes.no_object_selected -->
| *Object not found* | The assigned object was deleted, renamed or is not a mesh. | Assign it again. | <!-- [feature] msg:OBJECT_OT_ClearStaticDeformation.object_not_found -->
| *Object '...' not found* | The object was deleted, renamed, or is not a mesh or curve. | Assign it again. | <!-- [feature] msg:OBJECT_OT_BakeSingleFrame.object_not_found -->
| *'...' is not in this group* | The object is not assigned to the group. | Add it with **Add Selected Objects**. | <!-- [feature] msg:OBJECT_OT_CreatePinVertexGroup.is_not_in_this_group -->
| *Object '...' is already in another group* | An object belongs to one active group. | Remove it from the other group first. | <!-- [feature] msg:OBJECT_OT_AddObjectsToGroup.object_is_already_in_another_group -->
| *Object '...' was not added: curves go in a Rod group* | A curve was selected for a group of another type. | Add it to a group of type **Rod**. | <!-- [feature] msg:OBJECT_OT_AddObjectsToGroup.object_was_not_added_curves_go -->
| *Object '...' was not added: it is not a mesh* | Nothing was added, and this object cannot be simulated. | Select a mesh. For a text or surface, run **Object > Convert > Mesh** first. | <!-- [feature] msg:OBJECT_OT_AddObjectsToGroup.object_was_not_added_it_is -->
| *Not in group '...': ...* | Some objects you tried to add are not assigned to the group. The rest were added. | Assign them to the group first. | <!-- [feature] msg:OBJECT_OT_AddIntersectionAllowanceObjects.not_in_group -->

#### Material maps

| Message | When | What to do |
| --- | --- | --- |
| *No group in that slot* | A material-map button has no group behind it. | Create or select the group. | <!-- [feature] msg:OBJECT_OT_AddMaterialMap.no_group_in_that_slot --> <!-- [feature] msg:OBJECT_OT_RemoveMaterialMap.no_group_in_that_slot -->
| *No material map selected* | No row is selected in **Material Maps**. | Select a row. | <!-- [feature] msg:OBJECT_OT_RemoveMaterialMap.no_material_map_selected --> <!-- [feature] msg:OBJECT_OT_AddMaterialMapSample.no_material_map_selected --> <!-- [feature] msg:OBJECT_OT_RemoveMaterialMapSample.no_material_map_selected -->
| *No map sample selected* | No row is selected in the map's sample list. | Select a row. | <!-- [feature] msg:OBJECT_OT_RemoveMaterialMapSample.no_map_sample_selected -->

#### Vertices and pins

| Message | When | What to do |
| --- | --- | --- |
| *No vertices selected* | Edit Mode has no selected vertex. | Select vertices, then retry. | <!-- [feature] msg:OBJECT_OT_CreatePinVertexGroup.no_vertices_selected --> <!-- [feature] msg:OBJECT_OT_PickCenterFromSelected.no_vertices_selected -->
| *Pin index out of range* | The pin row no longer exists. | Select a pin row. | <!-- [feature] msg:OBJECT_OT_ClearPinDeformation.pin_index_out_of_range --> <!-- [feature] msg:OBJECT_OT_RefreshFullPinState.pin_index_out_of_range -->
| *Invalid pin identifier* | The pin has no object or vertex group name. | Remove the pin and add it again. | <!-- [feature] msg:OBJECT_OT_ClearPinDeformation.invalid_pin_identifier --> <!-- [feature] msg:_pin_select.invalid_pin_identifier --> <!-- [feature] msg:OBJECT_OT_MakePinKeyframe.invalid_pin_identifier --> <!-- [feature] msg:OBJECT_OT_DeletePinKeyframes.invalid_pin_identifier -->
| *Pin object not found* | The pin's object was deleted, or is not a mesh or curve. | Restore the object or remove the pin. | <!-- [feature] msg:OBJECT_OT_ClearPinDeformation.pin_object_not_found --> <!-- [feature] msg:OBJECT_OT_MakePinKeyframe.pin_object_not_found --> <!-- [feature] msg:OBJECT_OT_DeletePinKeyframes.pin_object_not_found -->
| *Cannot resolve pin* | The pin's object or vertex group cannot be found. | Restore it, or remove the pin. | <!-- [feature] msg:OBJECT_OT_RenamePinVertexGroup.cannot_resolve_pin -->
| *The pin's captured motion could not be moved* | The capture file is held by another program. The rename was undone. | Close the program, then rename again. | <!-- [feature] msg:OBJECT_OT_RenamePinVertexGroup.the_pin_s_captured_motion_could -->
| *Could not resolve pin object by UUID* | The object the pin was made for is gone. | Remove the pin. | <!-- [feature] msg:OBJECT_OT_AddPinVertexGroup.could_not_resolve_pin_object_by -->
| *No pin vertices found* | The pin's vertex group holds no vertex. | Assign vertices to the group. | <!-- [feature] msg:_pin_select.no_pin_vertices_found -->

### Pins, keyframes and profiles

#### Creating and keyframing pins

| Message | When | What to do |
| --- | --- | --- |
| *Created pin '...' with ... points* | **Create Pin** from the Edit Mode selection. | Nothing. | <!-- [feature] msg:OBJECT_OT_CreatePinVertexGroup.created_pin_with_points -->
| *Inserted keyframes on ... pin vertices at frame ...* | **Make Keyframe** finished. | Nothing. | <!-- [feature] msg:OBJECT_OT_MakePinKeyframe.inserted_keyframes_on_pin_vertices_at -->
| *Removed ... pin-vertex fcurves, ... EMBEDDED_MOVE ops* | **Delete All Keyframes** finished. | Nothing. | <!-- [feature] msg:OBJECT_OT_DeletePinKeyframes.removed_pin_vertex_fcurves_embedded_move -->
| *Pin is captured from the depsgraph; press Clear Deformation Cache first before adding manual keyframes* | **Make Keyframe** on a pin with a captured deformation. | Press **Clear Deformation Cache**, then retry. | <!-- [feature] msg:OBJECT_OT_MakePinKeyframe.pin_is_captured_from_the_depsgraph -->
| *The pin's vertex group has no vertices to keyframe* | **Make Keyframe** on a pin whose vertex group is empty. | Add vertices to the group, then retry. | <!-- [feature] msg:OBJECT_OT_MakePinKeyframe.the_pin_s_vertex_group_has -->

#### Captured deformation

| Message | When | What to do |
| --- | --- | --- |
| *Pin has manual keyframes (vertex-co fcurves); press Delete All Keyframes first, then re-run Capture Deformation* | **Capture Deformation** on a pin with manual keyframes. | Press **Delete All Keyframes**, then capture. | <!-- [feature] msg:OBJECT_OT_CapturePinDeformation.pin_has_manual_keyframes_vertex_co -->
| *Pin object has no deforming modifier (Armature, Lattice, Mesh Deform, ...; shape keys or drivers alone do not count), and a Hair Curves object nothing that moves it either; Capture Deformation has nothing to record* | **Capture Deformation** needs something that deforms the object. | Add a deforming modifier. | <!-- [feature] msg:OBJECT_OT_CapturePinDeformation.pin_object_has_no_deforming_modifier -->
| *Cleared captured deformation for pin '...' on '...'* | **Clear Deformation Cache** finished. | Nothing. | <!-- [feature] msg:OBJECT_OT_ClearPinDeformation.cleared_captured_deformation_for_pin_on -->
| *The captured deformation of pin '...' on '...' could not be deleted and is still used: ...* | The cache file is held by another program. | Close it, then retry. | <!-- [feature] msg:OBJECT_OT_ClearPinDeformation.the_captured_deformation_of_pin_on -->

#### Centers and pin operations

| Message | When | What to do |
| --- | --- | --- |
| *Center set from ... vertices* | **Pick from Selected** wrote the centroid. | Nothing. | <!-- [feature] msg:OBJECT_OT_PickCenterFromSelected.center_set_from_vertices -->
| *Center vertex set to ...* | **Pick Vertex** stored the vertex. | Nothing. | <!-- [feature] msg:OBJECT_OT_PickVertexCenter.center_vertex_set_to -->
| *The vertex must be picked on the pin's object '...': enter its Edit Mode* | The active object is not the pin's object. | Enter Edit Mode on that object. | <!-- [feature] msg:OBJECT_OT_PickVertexCenter.the_vertex_must_be_picked_on -->
| *Saved operations to '...'* | **Save** wrote the pin operations to the profile. | Nothing. | <!-- [feature] msg:OBJECT_OT_SavePinProfile.saved_operations_to -->
| *Pin operations pasted* | **Paste** finished. | Nothing. | <!-- [feature] msg:OBJECT_OT_PastePinOps.pin_operations_pasted -->
| *Nothing was saved: ...* | The profile file could not be written. | Fix the path or file, then retry. | <!-- [feature] msg:write_profile_entry.nothing_was_saved -->

#### File dialogs and copied values

| Message | When | What to do |
| --- | --- | --- |
| *The group this file dialog was opened for was deleted or replaced, so nothing was read or written.* | The group changed while a profile file dialog was open. | Open the dialog again from the group you mean. | <!-- [feature] msg:_dialog_group_gone.the_group_this_file_dialog_was -->
| *The selection this dialog was opened for has changed, so nothing was done.* | Another pin, object or group was selected while the dialog was open. | Select the one you mean and open it again. | <!-- [feature] msg:dialog_target_changed.the_selection_this_dialog_was_opened -->
| *Material params copied* | **Copy** stored the values. | Nothing. | <!-- [feature] msg:OBJECT_OT_CopyMaterialParams.material_params_copied -->

#### Keyframes, checkpoints and samples

| Message | When | What to do |
| --- | --- | --- |
| *Cannot remove the initial keyframe* | The first keyframe cannot be removed. | Select a later one. | <!-- [feature] msg:SCENE_OT_RemoveDynParamKeyframe.cannot_remove_the_initial_keyframe --> <!-- [feature] msg:SCENE_OT_RemoveColliderKeyframe.cannot_remove_the_initial_keyframe -->
| *Keyframe at frame ... already exists* | A keyframe is already there. | Move the playhead, or edit that one. | <!-- [feature] msg:SCENE_OT_AddDynParamKeyframe.keyframe_at_frame_already_exists --> <!-- [feature] msg:SCENE_OT_AddColliderKeyframe.keyframe_at_frame_already_exists -->
| *Checkpoint at frame ... already exists* | That frame is already a save checkpoint. | Pick another frame. | <!-- [feature] msg:SCENE_OT_AddSaveCheckpoint.checkpoint_at_frame_already_exists -->
| *No velocity keyframe to copy* | The object has no velocity keyframe. | Add one first. | <!-- [feature] msg:OBJECT_OT_CopyVelocityKeyframes.no_velocity_keyframe_to_copy -->
| *Copied ... velocity keyframe(s)* | **Copy** stored them. | Nothing. | <!-- [feature] msg:OBJECT_OT_CopyVelocityKeyframes.copied_velocity_keyframe_s -->
| *Pasted ... velocity keyframe(s)* | **Paste** finished. | Nothing. | <!-- [feature] msg:OBJECT_OT_PasteVelocityKeyframes.pasted_velocity_keyframe_s -->
| *Sample placed at frame ...: the map's own source is already the weights at the start frame.* | A sample at or before the start frame moves to the next frame. | Nothing. | <!-- [feature] msg:OBJECT_OT_AddMaterialMapSample.sample_placed_at_frame_the_map -->
| *'...' was not applied: ...* | A profile row was refused on selection. | Fix the reason, then choose it again. | <!-- [feature] msg:choose.was_not_applied -->

### Snap and merge

| Message | When | What to do |
| --- | --- | --- |
| *One or both objects not found* | A snap object was deleted or renamed. | Pick the objects again. | <!-- [feature] msg:_snap_pair_steps.one_or_both_objects_not_found -->
| *'...' is disabled in viewports or excluded from the view layer, so where it is cannot be read. Enable it first.* | A hidden object cannot be measured. | Enable it. | <!-- [feature] msg:_snap_pair_steps.is_disabled_in_viewports_or_excluded -->
| *Could not find snap points on one or both objects* | The object has no usable vertices. | Pick other objects. | <!-- [feature] msg:_snap_pair_steps.could_not_find_snap_points_on -->
| *Could not find a closest source/target feature* | The two objects offer no pair to snap. | Move them closer, or change the mode. | <!-- [feature] msg:_snap_pair_steps.could_not_find_a_closest_source -->
| *Cannot snap: one or both objects are library-linked (unwritable)* | A linked object cannot be moved. | Make it local first. | <!-- [feature] msg:_snap_pair_steps.cannot_snap_one_or_both_objects -->

### Mesh repair and intersections

#### Mesh repairs

| Message | When | What to do |
| --- | --- | --- |
| *Repairs run in Object Mode* | A repair was pressed in Edit Mode. | Switch to Object Mode. | <!-- [feature] msg:_RepairBase.repairs_run_in_object_mode -->
| *This repair changes the vertex count. Confirm the acknowledgement to apply it.* | The acknowledgement box is off. | Tick **I understand, apply anyway**. | <!-- [feature] msg:_RepairBase.this_repair_changes_the_vertex_count -->
| *Repeating this repair here would invalidate ... Run it from the panel or menu to confirm.* | Repeat Last on other meshes, where something depends on their vertex count. | Run the repair from its button and answer the dialog. | <!-- [feature] msg:_RepairBase.repeating_this_repair_here_would_invalidate -->
| *... ... on .... Re-scan to confirm.* | A repair finished. | Scan again. | <!-- [feature] msg:_RepairBase.on_re_scan_to_confirm -->
| *Cleared invalidated: .... Re-run Transfer.* | The repair removed caches that no longer matched. | Run **Transfer** again. | <!-- [feature] msg:_RepairBase.cleared_invalidated_re_run_transfer -->

#### Reference rest angle and resolving intersections

| Message | When | What to do |
| --- | --- | --- |
| *Select a shell object in the pulldown first.* | No shell object is chosen as the reference. | Pick one. | <!-- [feature] msg:_resolve_target_assigned.select_a_shell_object_in_the -->
| *Source object could not be resolved.* | The object was deleted or renamed. | Pick it again. | <!-- [feature] msg:OBJECT_OT_PickBendReference.source_object_could_not_be_resolved -->
| *Reference rest angle cleared.* | **Clear** removed the reference. | Nothing. | <!-- [feature] msg:OBJECT_OT_ClearBendReference.reference_rest_angle_cleared -->
| *Needs a SHELL object that may deform, or two or more closed objects in SOLID or PDRD groups* | Nothing to resolve. | Include such objects. | <!-- [feature] msg:OBJECT_OT_ResolveAllIntersections.needs_a_shell_object_that_may -->
| *Aborted: ... shell object(s) changed* | A cloth was edited while the solve ran. | Run it again. | <!-- [feature] msg:OBJECT_OT_ResolveAllIntersections.aborted_shell_object_s_changed -->
| *Leave Edit Mode of ... before baking: ...* | An object to bake is in Edit Mode. | Leave Edit Mode and bake again. |
| *Another scene is shown than the one the run read, ...* | The scene was switched while the solve ran. | Show the scene and run it again. |
| *The pins, the groups or a collider were changed while the run was going, ...* | A pin, a group or a collider changed while the solve ran. | Run it again. |
| *Shells not resolved: ...* | The cloth step could not separate the shells. | Read the reason. | <!-- [feature] msg:OBJECT_OT_ResolveAllIntersections.shells_not_resolved -->
| *Could not start a background process (...); running in the foreground* | The helper process failed to start. | Wait; Blender may stall. | <!-- [feature] msg:OBJECT_OT_ResolveAllIntersections.could_not_start_a_background_process -->

#### Triangulating faces

| Message | When | What to do |
| --- | --- | --- |
| *No degenerate tessellation found on the assigned meshes.* | **Triangulate Faces** found no flagged face. | Nothing. | <!-- [feature] msg:MESH_OT_TriangulateDegenerateFaces.no_degenerate_tessellation_found_on_the -->
| *Triangulated ... face(s) on .... Transfer again.* | The split finished. | Run **Transfer** again. | <!-- [feature] msg:MESH_OT_TriangulateDegenerateFaces.triangulated_face_s_on_transfer_again -->

### Baking, caches, statistics and examples

#### Baking

| Message | When | What to do |
| --- | --- | --- |
| *No animation data on '...'* | The object has no fetched animation. | Fetch first. | <!-- [feature] msg:_ModalBakeBase.no_animation_data_on --> <!-- [feature] msg:OBJECT_OT_BakeSingleFrame.no_animation_data_on -->
| *Cannot bake, and nothing was changed: the curves would need ... animation curves and ... keyframes, over the limits of ...* | A rod bake would write more than 50 million keyframes or make more than 250,000 animation curves. | Bake fewer frames, use fewer control points, or export the cached animation with **Export Alembic (ABC)** or **Export USD**. |
| *No bakeable objects* | No object holds fetched animation. | Fetch first. | <!-- [feature] msg:SOLVER_OT_BakeAllSingleFrame.no_bakeable_objects -->

#### Deformation caches and data folders

| Message | When | What to do |
| --- | --- | --- |
| *No deformations to capture* | **Re-capture All Deformations** found no object or pin to record. | Add objects or pins with a deforming modifier. | <!-- [feature] msg:SOLVER_OT_RecaptureAllDeformations.no_deformations_to_capture -->
| *Nothing to capture* | No object or pin can be captured. | Add deforming pins or objects. | <!-- [feature] msg:SOLVER_OT_RecaptureAllDeformations.nothing_to_capture -->
| *Cleared deformation cache for ...; these could not be deleted and are still used: ...* | Some cache files are held by another program. | Close it, then retry. | <!-- [feature] msg:SOLVER_OT_ClearAllDeformations.cleared_deformation_cache_for_these_could -->
| *The deformation cache of '...' could not be deleted and is still used: ...* | The cache file is held by another program. | Close it, then retry. | <!-- [feature] msg:OBJECT_OT_ClearStaticDeformation.the_deformation_cache_of_could_not -->
| *No migration target detected.* | No data folder name differs from the project name. | Nothing. | <!-- [feature] msg:SOLVER_OT_MigratePC2Folder.no_migration_target_detected -->
| *data/.../ and data/.../ are one folder on this file system, so a copy cannot be kept beside it: migrate without keeping a copy* | The names differ only in case. | Turn off **Keep Copy**. | <!-- [feature] msg:SOLVER_OT_MigratePC2Folder.data_and_data_are_one_folder -->

#### Statistics

| Message | When | What to do |
| --- | --- | --- |
| *No statistics channel is available* | The run recorded no channel. | Run the simulation. | <!-- [feature] msg:SOLVER_OT_ExportStatisticsCSV.no_statistics_channel_is_available -->
| *CSV export failed: ...* | The file could not be written. | Fix the path. | <!-- [feature] msg:SOLVER_OT_ExportStatisticsCSV.csv_export_failed -->
| *Statistics are unavailable for this object* | The object has no statistics. | Pick another object. | <!-- [feature] msg:SOLVER_OT_ExportStatisticsCSV.statistics_are_unavailable_for_this_object -->
| *No statistics are recorded for this object yet* | No frame has arrived. | Run, then fetch. | <!-- [feature] msg:SOLVER_OT_ExportStatisticsCSV.no_statistics_are_recorded_for_this -->
| *Exported statistics to ...* | **Export CSV** finished. | Nothing. | <!-- [feature] msg:SOLVER_OT_ExportStatisticsCSV.exported_statistics_to -->

#### Particle meshes, examples and Static ops

| Message | When | What to do |
| --- | --- | --- |
| *Converted '...' to ... grain(s)* | **Convert To Solid Particle Mesh** finished. | Nothing. | <!-- [feature] msg:OBJECT_OT_ConvertToParticleMesh.converted_to_grain_s -->
| *No example selected* | **Populate** with no example chosen. | Pick one. | <!-- [feature] msg:EXAMPLES_OT_Populate.no_example_selected -->
| *Populated '...' into scene '...'* | **Populate** finished. | Nothing. | <!-- [feature] msg:EXAMPLES_OT_Populate.populated_into_scene -->
| *Object has a deformation cache — ops will be ignored at simulate time* | A Static op was added to an object that has a cache. | Clear the cache. | <!-- [feature] msg:OBJECT_OT_AddStaticOp.object_has_a_deformation_cache_ops -->
| *Object has Blender keyframes — ops will be ignored at simulate time* | A Static op was added to an animated object. | Remove the keyframes. | <!-- [feature] msg:OBJECT_OT_AddStaticOp.object_has_blender_keyframes_ops_will -->
| *There is no simulated group to add* | No group can take force fields. | Create a simulated group. | <!-- [feature] msg:SCENE_OT_ForceFieldAddGroup.there_is_no_simulated_group_to -->
| *Canceled before the scene was uploaded.* | The build was stopped early. | Run again. | <!-- [feature] msg:report_build_outcome_if_landed.canceled_before_the_scene_was_uploaded -->

### Connection, servers, debug tools and Python calls

#### Connecting and running

| Message | When | What to do |
| --- | --- | --- |
| *Solver path is not set* | **Connect** with an empty path. | Set **Solver Path**. | <!-- [feature] msg:REMOTE_OT_Connect.solver_path_is_not_set -->
| *Connection timed out* | The server did not answer in time. | Check the host and port. | <!-- [feature] msg:REMOTE_OT_Connect.connection_timed_out -->
| *Operation timed out* | A background operation did not finish in time. | Retry. | <!-- [feature] msg:AsyncOperator.operation_timed_out -->
| *Connect first: the GPU list is read from the solver host* | **Refresh GPU List** while offline. | Connect. | <!-- [feature] msg:REMOTE_OT_RefreshGpuDevices.connect_first_the_gpu_list_is -->
| *Connection settings cannot change now: ...* | A run or build is in flight. | Wait for it to end. | <!-- [feature] msg:REMOTE_OT_OpenProfile.connection_settings_cannot_change_now -->
| *Force Terminate Process finished without a report* | No kill report came back. | Check the port. | <!-- [feature] msg:SOLVER_OT_ForceTerminatePort.force_terminate_process_finished_without_a -->

#### MCP and reload servers

| Message | When | What to do |
| --- | --- | --- |
| *MCP server started successfully on port ...* | **Start MCP Server on Local** finished. | Nothing. | <!-- [feature] msg:MCP_OT_StartServer.mcp_server_started_successfully_on_port -->
| *MCP server stopped successfully* | **Stop MCP Server** finished. | Nothing. | <!-- [feature] msg:MCP_OT_StopServer.mcp_server_stopped_successfully -->
| *MCP server is not running* | **Stop** with no server. | Nothing. | <!-- [feature] msg:MCP_OT_StopServer.mcp_server_is_not_running -->
| *MCP server may still be running - check console for details* | The stop did not take. | Read the console. | <!-- [feature] msg:MCP_OT_StopServer.mcp_server_may_still_be_running -->
| *Error stopping MCP server: ...* | The stop failed. | Read the console. | <!-- [feature] msg:MCP_OT_StopServer.error_stopping_mcp_server -->
| *Reload server started on port ...* | **Start** finished. | Nothing. | <!-- [feature] msg:ADDON_OT_StartReloadServer.reload_server_started_on_port -->
| *Failed to stop reload server: ...* | The stop failed. | Read the console. | <!-- [feature] msg:ADDON_OT_StopReloadServer.failed_to_stop_reload_server -->
| *Add-on reload triggered* | **Reload Add-on Now** finished. | Nothing. | <!-- [feature] msg:ADDON_OT_TriggerReload.add_on_reload_triggered -->
| *Add-on full reload triggered* | **Full Reload** finished. | Nothing. | <!-- [feature] msg:ADDON_OT_TriggerFullReload.add_on_full_reload_triggered -->
| *Python script result ready.* | A remote script finished. | Read the console. | <!-- [feature] msg:DEBUG_OT_ExecuteServer.python_script_result_ready -->

#### Debug tools

| Message | When | What to do |
| --- | --- | --- |
| *Shell command is empty.* | **Execute Shell Command on Remote** with no command. | Type one. | <!-- [feature] msg:DEBUG_OT_ExecuteShell.shell_command_is_empty -->
| *Not connected; cannot send test data* | **Data Send** while offline. | Connect. | <!-- [feature] msg:DEBUG_OT_DataSend.not_connected_cannot_send_test_data -->
| *Connection lost during data transfer* | The link dropped. | Reconnect. | <!-- [feature] msg:DEBUG_OT_DataSend.connection_lost_during_data_transfer -->
| *Data was not received: ...* | **Data Receive** failed. | Read the reason. | <!-- [feature] msg:DEBUG_OT_DataReceive.data_was_not_received -->
| *Transfer completed successfully.* | **Transfer without Build** finished. | Nothing. | <!-- [feature] msg:DEBUG_OT_TransferWithoutBuild.transfer_completed_successfully -->
| *Transfer did not finish: ...* | The upload stopped. | Read the reason. | <!-- [feature] msg:DEBUG_OT_TransferWithoutBuild.transfer_did_not_finish -->
| *Git pull executed.* | The remote pull ran. | Nothing. | <!-- [feature] msg:DEBUG_OT_GitPull.git_pull_executed -->
| *Local git pull started...* | **Git Pull (Local)** is running. | Wait. | <!-- [feature] msg:DEBUG_OT_GitPullLocal.local_git_pull_started -->
| *Local git pull succeeded.* | The pull finished. | Nothing. | <!-- [feature] msg:DEBUG_OT_GitPullLocal.local_git_pull_succeeded -->
| *Deleted log file: ...* | **Delete Log** finished. | Nothing. | <!-- [feature] msg:DEBUG_OT_DeleteLog.deleted_log_file -->
| *Failed to delete log: ...* | The file is locked. | Close it. | <!-- [feature] msg:DEBUG_OT_DeleteLog.failed_to_delete_log -->
| *Log file does not exist.* | Nothing to delete. | Nothing. | <!-- [feature] msg:DEBUG_OT_DeleteLog.log_file_does_not_exist -->

#### Render Animation

| Message | When | What to do |
| --- | --- | --- |
| *Render Animation: frames ........ step ... -> ... frames* | **Render Animation** started. | Nothing. | <!-- [feature] msg:DEBUG_OT_RenderAnimation.render_animation_frames_step_frames -->
| *Stop requested; in-flight frame will finish, then halt* | **Stop** was pressed during **Render Animation**. | Wait. | <!-- [feature] msg:DEBUG_OT_StopRender.stop_requested_in_flight_frame_will -->

#### Python calls (`zozo_contact_solver`)

| Message | When | What to do |
| --- | --- | --- |
| *key is required* | `zozo_contact_solver.set` with no key. | Pass `key`. | <!-- [feature] msg:ZOZO_CTS_OT_Set.key_is_required -->
| *Property '...' not found on ObjectGroup* | `set` names a missing group property. | Use a real name. | <!-- [feature] msg:ZOZO_CTS_OT_Set.property_not_found_on_objectgroup -->
| *Failed to set group property '...': ...* | The value was refused. | Read the error. | <!-- [feature] msg:ZOZO_CTS_OT_Set.failed_to_set_group_property -->
| *Failed to set state....: ...* | The value was refused. | Read the error. | <!-- [feature] msg:ZOZO_CTS_OT_Set.failed_to_set_state -->
| *Failed to set ssh_state....: ...* | The setting is locked now. | Read the error. | <!-- [feature] msg:ZOZO_CTS_OT_Set.failed_to_set_ssh_state -->
| *Property '...' not found in addon state or ssh_state* | `set` names a missing key. | Use a real name. | <!-- [feature] msg:ZOZO_CTS_OT_Set.property_not_found_in_addon_state -->
| *Invalid JSON for parameter '...': ...* | A `zozo_contact_solver` call got bad JSON. | Fix the JSON. | <!-- [feature] msg:_build_operator_class.invalid_json_for_parameter -->
