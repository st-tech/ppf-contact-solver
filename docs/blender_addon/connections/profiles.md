# 📇 Connection Profiles

A connection profile saves the **Backend Communicator** connection fields under
a name, in a `.toml` file. One file holds any number of profiles. You can share
it, after checking for personal fields (see [File Format](#file-format)).

## Saving a Profile

The add-on creates the file on the first save.

1. Click **Disconnect** if connected. The profile row is disabled while
   connected.
2. Set **Type** and the **Connection** box fields. <!-- [feature] prop:State.show_connection -->
3. If a **Profile** dropdown shows, click X (**Clear Profile**) so the next save
   asks for a file. <!-- [feature] prop:SSHState.profile_path --> <!-- [feature] prop:SSHState.profile_selection -->
4. Click the floppy-disk icon (**Save Profile**).
5. Choose the `.toml` file (suggested `connection_profile.toml`); an existing
   file gains an entry. Set **Entry Name** (default `Default`) and confirm. <!-- [feature] prop:REMOTE_OT_SaveProfile.entry_name --> <!-- [feature] prop:SCENE_OT_SaveSceneProfile.entry_name --> <!-- [feature] prop:OBJECT_OT_SaveMaterialProfile.entry_name --> <!-- [feature] prop:OBJECT_OT_SavePinProfile.entry_name -->
6. The status bar reports `Saved to '<Entry Name>'` and the dropdown shows the
   entry.

```{figure} ../images/connections/profile_row.png
:alt: Backend Communicator panel with no profile loaded and the Connection box closed. The Open Profile button spans the top row, with the floppy-disk Save Profile icon at its right end
:width: 500px

The profile row with no file loaded.
```

With an entry selected, the icon overwrites it at once, without a file browser,
and reports `Saved to '<name>'`.
An existing **Entry Name** in the chosen file is replaced.

## The Profile Row

| State | What the row shows |
| ----- | ------------------ |
| No file loaded | An **Open Profile** button and the **Save Profile** icon. |
| File loaded | The **Profile** dropdown, followed by four icon buttons. |

The `.blend` remembers the loaded file. If the file is moved or deleted, the
row returns to no-file.

```{figure} ../images/connections/profile_loaded.png
:alt: Profile row with a file loaded: a Profile dropdown showing the entry Lab GPU, followed by the Open, Clear, Reload and Save icon buttons
:width: 500px

The row with a file loaded.
```

| Icon | Button | Effect |
| ---- | ------ | ------ |
| Folder | **Open Profile** | Pick a `.toml` file. The first entry in sorted order is applied. |
| X | **Clear Profile** | Forget the file. Fields keep their values. |
| Circular arrows | **Reload Profile** | Re-read the file and re-apply the fields the selected entry names. | <!-- [feature] op:ssh.reload_profile -->
| Floppy disk | **Save Profile** | Overwrite the selected entry with the panel values. With none selected, ask for a file and **Entry Name**. |

Other entries stay in the file.

:::{warning}
**Save Profile** rewrites the whole file, removing comments and formatting.
Back up hand-edited files.

A save is refused, writing nothing, for invalid TOML or a top-level non-table
key (such as `version = 2`). The dropdown lists such a key as if it were an
entry.

**Open Profile** refuses invalid TOML with *cannot read the profile file ...*.
A loaded file that turns invalid shows **(Unreadable profile file)**; the
tooltip names the error.
:::

## File Format

Each profile is a top-level table named after the entry. Quote names other than
ASCII letters, digits, `_` and `-`, as in `["GPU01 via bastion"]` or
`["Büro"]`. **Save Profile** quotes them for you.

Each table has a required `type` and up to fifteen connection fields:

| TOML key | Panel field | Notes |
| -------- | ----------- | ----- |
| `type` | **Type** | Required. One of `SSH`, `SSH Command`, `Docker`, `Docker over SSH`, `Docker over SSH Command`, `Windows Native`, `macOS Native`, `Linux Native`. |
| `host` | **Host** | SSH host or alias (SSH, Docker over SSH). Command types use `command`. |
| `port` | **Port** | SSH port (SSH, Docker over SSH). |
| `username` | **User** | SSH user (SSH, Docker over SSH). |
| `key_path` | **SSH Key** | Private key (SSH, Docker over SSH). Command types use `-i` in `command`. Write the full path: a `~` path fails **Connect**. Empty uses `IdentityFile` from `~/.ssh/config`. |
| `proxy_jump` | **Proxy Jump** | Jump host, in `ssh -J` form (SSH, Docker over SSH). Empty uses `~/.ssh/config`. Command types ignore it: put `-J` in `command`. |
| `command` | **SSH Command** | `ssh ...` string for the Command types. A leading `~` after `-i` is expanded. |
| `container` | **Container** | Docker container name. |
| `remote_path` | **Remote Path** | Solver directory on the host (SSH, SSH Command). |
| `docker_path` | **Container Path** | Solver directory in the container (Docker types). |
| `win_native_path` | **Solver Path** | Windows solver root (Windows Native). |
| `mac_native_path` | **Solver Path** | macOS solver root (macOS Native). |
| `linux_native_path` | **Solver Path** | Linux solver root (Linux Native). |
| `docker_port` | **Docker Port** | Server port (1024-65535), for every type. |
| `solver_gpu` | **GPU** | CUDA device index, or `-1` for Automatic. The launch uses `solver_gpu_uuid`. |
| `solver_gpu_uuid` | **GPU** | UUID of the GPU used at **Start Server on Remote**. `solver_gpu` without it clears the saved UUID. |

The solver-path keys are absolute paths on the Blender machine, or `//` plus a
path relative to the `.blend`. A leading `~` is not expanded.

To store another GPU: **Connect**, pick it, **Disconnect**, then **Save
Profile**. The **GPU** dropdown does not exist on **macOS Native** or **CPU**
(see {ref}`Picking a GPU <gpu-picker>`).

**Save Profile** writes `type` and all fifteen fields, whatever the type.
**Project Name**, **Compute Device** and **GPU Backend** are not saved (see
{ref}`Choosing the build <choosing-the-build>`).

Unrecognized keys are ignored on load. **Save Profile** drops them from the
overwritten entry. Other entries keep them if they hold plain values (see the
warning under [The Profile Row](#the-profile-row)).

:::{note}
Saved entries can hold your user name, SSH key path, jump host and SSH command.
Remove them before sharing. See
[Credential Files on Disk](../security.md#credential-files-on-disk).
:::

## Example
<!-- [feature] prop:EXAMPLES_PG_State.example -->

Loading changes only the fields an entry names, so these list only what each
type needs.

```toml
# connection_profile.toml: one entry per environment
["Workstation Linux"]
type = "Linux Native"
linux_native_path = "/home/alice/ppf-contact-solver"
docker_port = 9090

["Workstation Windows"]
type = "Windows Native"
win_native_path = "C:\\Users\\alice\\ppf-win"
docker_port = 9090

["Workstation Mac"]
type = "macOS Native"
mac_native_path = "/Users/alice/ppf-contact-solver-macos"
docker_port = 9090

[LocalDocker]
type = "Docker"
container = "ppf-contact-solver"
docker_path = "/root/ppf-contact-solver"
docker_port = 9090

[GPU01]
type = "SSH"
host = "gpu01.example.com"
port = 22
username = "alice"
key_path = "/home/alice/.ssh/id_ed25519"
remote_path = "/home/alice/ppf-contact-solver"
docker_port = 9090

["GPU01 via command"]
type = "SSH Command"
command = "ssh -p 22 -i ~/.ssh/id_ed25519 alice@gpu01.example.com"
remote_path = "/home/alice/ppf-contact-solver"
docker_port = 9090

["GPU01 via bastion"]
type = "SSH"
host = "gpu01.internal"
username = "alice"
key_path = "/home/alice/.ssh/id_ed25519"
proxy_jump = "bastion.example.com"
remote_path = "/home/alice/ppf-contact-solver"
docker_port = 9090

["GPU01 Docker"]
type = "Docker over SSH"
host = "gpu01.example.com"
port = 22
username = "alice"
key_path = "/home/alice/.ssh/id_ed25519"
container = "ppf-contact-solver"
docker_path = "/root/ppf-contact-solver"
docker_port = 9090

["GPU01 Docker via command"]
type = "Docker over SSH Command"
command = "ssh -i ~/.ssh/id_ed25519 alice@gpu01.example.com"
container = "ppf-contact-solver"
docker_path = "/root/ppf-contact-solver"
docker_port = 9090
```

Write Windows backslashes twice (`\\`), or use forward slashes.

## Loading a Profile

1. Click **Disconnect** if connected.
2. Click **Open Profile** and pick the file. The first entry, sorted by name, is
   applied at once.
3. To use another entry, pick it in the dropdown.
4. Check the fields. An entry changes only what it names, so SSH values such as
   **Host** survive a switch to Docker.
5. Edit if needed, then **Connect**. **Reload Profile** restores the named
   fields (all, for a saved entry); **Save Profile** writes your edits.

A refused entry changes no field. The dropdown keeps the last applied entry,
and the reason shows in red and in the status bar. An entry is refused when:

- its `type` is missing or not in [File Format](#file-format),
- a value is wrong or out of range, such as `docker_port = 80`,
- it holds no connection profile keys (another kind of profile).

If **Open Profile** or **Save Profile** would select a refused entry, the file
stays loaded with no selection. A warning reads *'`<name>`' was not applied:
...*. **Reload Profile** retries it.

## Profiles from MCP

<!-- [feature] tool:list_profiles --> <!-- [feature] tool:load_profile --> <!-- [feature] tool:clear_profile_path -->
The [MCP](../integrations/mcp.md) tools `list_profiles`, `load_profile`,
`save_profile` and `clear_profile_path` take `kind="CONNECTION"`.

- `path` selects another file than the loaded one.
- `save_profile` needs the entry `name`.
- All but `list_profiles` are refused while connected or connecting.

:::{note}
Other profile kinds refuse alike. Saving under the dropdown's no-selection name
is refused. An entry that *carries none of the keys* of this kind belongs to
another.
:::

## Related Profile Types

The same four icons manage three other kinds, each in its own file:

- [Scene profiles](../workflow/params/scene.md#scene-profiles), in **Scene
  Configuration**.
- [Material profiles](../workflow/params/material.md#material-profiles), per
  group.
- [Pin operation profiles](../workflow/constraints/pins.md#saving-operations-to-a-profile),
  under each pin's **Operations:** label.

Only connection profiles are disabled while connected.

:::{admonition} Under the hood
:class: toggle

**Operators**

| Button | Operator `bl_idname` |
| ------ | -------------------- |
| **Open Profile** | `ssh.open_profile` |
| **Clear Profile** | `ssh.clear_profile` |
| **Reload Profile** | `ssh.reload_profile` |
| **Save Profile** | `ssh.save_profile` |

**Save behavior**

**Save Profile** replaces only the selected entry and rewrites the file. Nested
tables become inline tables. The new text is parsed before the file is opened.

**`type` validation**

- `type` must be one of the eight strings in **File Format**.
- `Local` also works, meaning your platform's Native type.
- A `local_path` key means your platform's solver-path key.
- The dropdown, **Reload Profile**, Python API and `load_profile` run the same
  check.
:::
