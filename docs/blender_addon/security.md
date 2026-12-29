# 🔒 Security

Read this before you connect to a host you do not fully control, or one
reachable from the internet. The add-on does not verify the SSH host key (see
[Host-Key Verification](#host-key-verification)). So a networked connection is
only as secure as the SSH endpoint and the path to it.

This applies to [SSH](connections/ssh.md),
[SSH Command](connections/ssh.md#setup---command-mode),
[Docker over SSH](connections/docker_over_ssh.md#setup---custom-mode) and
[Docker over SSH Command](connections/docker_over_ssh.md#setup---command-mode).
The other types need less:

- [Windows Native](connections/windows.md),
  {ref}`macOS Native <macos-native>` and
  [Linux Native](connections/linux.md). The solver is a child process, and no
  TCP socket leaves your machine. Read
  [Code Execution Risk: MCP](#code-execution-risk-mcp) and
  [Credential Files on Disk](#credential-files-on-disk).
- [Docker](connections/docker.md): no SSH hop, but the container publishes its
  port on your workstation. The project README's `docker run` publishes port
  9090 on every interface. Read
  [Network Exposure of the Solver Port](#network-exposure-of-the-solver-port).

## Where the Trust Boundaries Are

The [Connections](connections/index.md) page draws the transport topology.

| Boundary | What crosses it | Protection |
| -------- | --------------- | ---------- |
| Blender workstation to solver host (the four SSH-based types) | SSH session | Public-key authentication and SSH encryption. The host key is not verified (see [Host-Key Verification](#host-key-verification)). |
| SSH session to `ppf-cts-server` on the solver host | A channel inside the SSH session, to the solver host's `localhost:<server_port>` | Stays inside the SSH session; not a separate network hop. |
| Blender workstation to local solver (native types and **Docker**) | Loopback TCP socket | No encryption, and none is needed: the traffic stays on the machine. |
| Blender workstation to local MCP server | Loopback TCP socket, default port `9633` | Bound to `localhost` only. A request whose `Origin` or `Host` header is not a loopback name is refused with `403`. No authentication. |
| Blender workstation to local debug server | Loopback TCP socket, default port `8765` | Bound to `localhost` only. No authentication. Off until started. |

With **SSH** and **SSH Command**, the network cannot reach the solver port. The
Docker types differ, because the container must publish its port. See
[Network Exposure of the Solver Port](#network-exposure-of-the-solver-port).

## SSH Authentication

Only **public-key** authentication is supported. There is no password field,
and paramiko is never asked to try passwords.

- Give a private key in **SSH Key** (**SSH**, **Docker over SSH**) or with `-i`
  (the Command types). Ed25519, ECDSA and RSA work; PuTTY `.ppk` does not.
- The public key must be in the remote account's `~/.ssh/authorized_keys`.
- Passphrase-protected keys are **not supported**. Load the key into
  `ssh-agent` (or `keychain`, `pageant`, `gnome-keyring`), or decrypt it first.
- Use a dedicated key where practical, so revoking solver access revokes
  nothing else.

Server hardening is yours, not the add-on's:

- Set `PasswordAuthentication no` in `sshd_config`.
- Keep `PermitRootLogin` tight.
- For a solver-only account, limit `authorized_keys` with `from=`, `command=`
  or `restrict`.

## Host-Key Verification

:::{warning}
The add-on does not store host keys. On every connection it accepts the key
the server presents, including a key that differs from the one it accepted
last time. A man-in-the-middle is therefore not detected on any connection,
the first or a later one. The add-on does not read `~/.ssh/known_hosts`,
and it ignores `StrictHostKeyChecking` and `UserKnownHostsFile` in
`~/.ssh/config`.
:::

No setting makes the add-on reject unknown keys, and it does not show the key
it accepted. To verify a host, use your own `ssh` client:

### Check the Host Once

**Check the host from a terminal first.** `ssh` shows the fingerprint and
records it in `known_hosts`. Compare it with the host's own (for example
`ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub`, run on the host). This
checks the host once. It does not change what the add-on accepts later; the
tunnel below does.

### Tunnel Through Your Own ssh

Keep a forward to the solver host's SSH port open in a terminal:

```bash
ssh -L 2222:localhost:22 gpu01.example.com
```

Set **Host** to `localhost` and **Port** to `2222` (Command types:
`ssh -p 2222 alice@localhost`). The terminal's `ssh` then verifies the solver
host, and the add-on reaches it through the tunnel.

### Bastions and Unverifiable Hosts

- **Verify the bastion too, if one is the only way in.** Use
  `ssh -J bastion.example.com -L 2222:localhost:22 gpu01.internal`. A forward
  ending at the bastion
  (`ssh -L 2222:gpu01.internal:22 bastion.example.com`) verifies only the
  bastion. The add-on still accepts any key from the solver host.
- **The panel's Proxy Jump is not a substitute.** The add-on dials the jump
  host itself and accepts any key from it.
- **Where you cannot verify the host, avoid public networks.** A home or office
  LAN is safer than hotel or airport Wi-Fi.

## Network Exposure of the Solver Port

`ppf-cts-server` listens on TCP, and the Docker image also runs JupyterLab.
Deployment decides who can reach them.

### SSH and Native Types

- **SSH and SSH Command.** The add-on passes no `--host` flag, so the server
  binds `127.0.0.1` (check with `ss`, below). The add-on reaches it through the
  SSH session. No other machine can connect, whatever the host firewall
  allows. To expose it for another tool, run `ppf-cts-server --host 0.0.0.0`
  yourself.
- **Windows Native, macOS Native and Linux Native.** The server binds to
  loopback only.

### Docker Types

For **Docker**, **Docker over SSH** and **Docker over SSH Command**, the add-on
runs `ppf-cts-server --host 0.0.0.0` in the container, because Docker forwards to
`eth0`, not loopback. Your `-p` mapping decides who can reach it:

- `-p 9090:9090`, the README's form (with variables), binds **all
  interfaces** of the Docker host. Any network reaching that host may reach
  the solver.
- `-p 127.0.0.1:9090:9090` is loopback-only, and the add-on still reaches it.
- The add-on requires a published port; see
  {ref}`Publishing the port for Docker <docker-port-publishing>`.

One exception: the **Docker** type accepts `--network host`, which publishes
nothing. The server then binds every interface of the Docker host, with no
`-p` to restrict it. Use a bridge network for loopback publishing.

### JupyterLab in the Docker Image

The image's JupyterLab has no token and no password, and listens on all
container interfaces. The README's `docker run` publishes its
port (8080 by default) on every host interface. Anyone who reaches the host
can then run code in the container. Publish `-p 127.0.0.1:8080:8080`, or not
at all. Outside Docker it listens on `127.0.0.1` only.

### Check What the Server Listens On

To check what the server listens on, run this on the solver host (**SSH** and
**SSH Command**) or inside the container (Docker types):

```bash
ss -tlnp | grep 9090
# LISTEN 0 ... 127.0.0.1:9090 ...  loopback only (SSH, SSH Command)
# LISTEN 0 ... 0.0.0.0:9090   ...  all interfaces inside the container; the host-side -p mapping decides who can reach it
```

## SSH Config Options That Affect Security

The bundled SSH parser silently ignores several security options. The full list
is in
{ref}`Supported ssh_config options <supported-ssh-config-options>`.

| Option | Consequence |
| ------ | ----------- |
| `StrictHostKeyChecking` | Ignored. See [Host-Key Verification](#host-key-verification). |
| `UserKnownHostsFile` | Ignored. `known_hosts` is never read. |
| `ProxyJump` | Honored. No hop's host key is verified, jump hosts included. |
| `ProxyCommand` | Ignored. Bring up the jump yourself with `ssh -L`. |
| `IdentitiesOnly` | Ignored. paramiko tries the configured key, then all agent keys, then any `id_rsa`, `id_ecdsa` or `id_ed25519` in `~/.ssh/`. |
| `PreferredAuthentications` | Ignored. paramiko picks the method. |
| `CertificateFile` | Ignored, including entries in `~/.ssh/config`. But a `<key>-cert.pub` next to a private key (**SSH Key** or an `id_*` key in `~/.ssh/`) is used automatically. |

If you depend on certificate-gated authentication or pinned host keys, run
`ssh -L` yourself (see [Host-Key Verification](#host-key-verification)).

## Shared Solver Hosts

Users of one host share its GPU, filesystem and, by default, maybe an account.
[SSH](connections/ssh.md#multiple-users-on-one-solver-host) does not recommend
sharing. If you must, give each user:

| Give each user | Why |
| -------------- | --- |
| **Their own Linux account** | It separates files and processes. |
| **A distinct Project Name** | A source build stores data in `~/.local/share/ppf-cts/git-<branch>/<Project Name>`. Users of one account with the same name share it, whatever their **Remote Path**. A self-contained distribution (and Windows) keeps data in its own folder, so a distinct **Remote Path** separates it there. |
| **A distinct Remote Path** | Two servers from one folder overwrite each other's `server.log` and `progress.log`. |
| **A distinct server port**, where you can | This avoids clashes but does not restrict access. **Docker Port** serves every connection type, so set `docker_port` per [connection profile](connections/profiles.md). See [Port usage at a glance](connections/index.md#port-usage-at-a-glance). |
| **Their own private key** | Revocation is then one line in `authorized_keys`. |

Also:

- The solver server has no authentication. Other accounts on the host can
  connect to its loopback port.
- The solver can access whatever its account can read. Do not run it under an
  account that owns sensitive data.

## Code Execution Risk: MCP

The MCP server and the debug server are local ports that run code for whoever
connects. Neither has a sandbox, an allowlist or authentication.

### MCP Server

The [MCP server](integrations/mcp.md) exposes `run_python_script` and
`execute_shell_command` by design. It runs only after you press **Start MCP
Server on Local** in the **Solver** panel's **MCP Server** box (see
[Starting the Server](integrations/mcp.md#starting-the-server)). The **Port**
defaults to `9633`. A busy port is refused, not replaced, so a client never
reaches another listener. The **MCP Server (Running :<port>)** header shows the
live port.

Protections:

- It binds to `localhost` only (see
  [Port usage at a glance](connections/index.md#port-usage-at-a-glance)). Do not
  forward the port over `ssh -R`, `ngrok`, `gh codespaces` or a reverse proxy,
  unless the machine is disposable.
- A non-loopback `Origin` or `Host` header (not `localhost`, `127.0.0.1` or
  `::1`) gets `403` (*Origin not allowed* or *Host not allowed*). This stops web
  pages driving it by DNS rebinding.
- A request with no `Origin` (curl, native MCP clients) is allowed, so this is
  not authentication.

What a client can do:

| Tool | What it reaches |
| ---- | --------------- |
| `run_python_script` | Runs inside Blender, as your account. |
| `execute_shell_command` | Runs on the connected solver host, as that connection's account (SSH user, container, or you for native types). Anything that can reach the MCP port can therefore act on the solver host too, while a connection is up. |
| `delete_log_file` | Deletes only the file in **Console Log Export**, on Blender's machine, as **Delete Log** does. But `set_console_log_path` points that field anywhere, so any file you can delete is exposed. <!-- [feature] op:debug.delete_log --> |
| `git_pull_local` | Runs `git pull` in the add-on's folder. |
| `git_pull_remote`, `compile_project` | Run `git pull` and a release build in the connected host's solver folder. |
| `install_paramiko`, `install_docker`, `install_cbor2` | Install `paramiko`, `docker` and `cbor2` into Blender's Python (`pip`). |
| `force_terminate_server` | Ends the processes holding the server port. On a native connection that can include a non-solver program. |
| `save_profile`, `capture_viewport_image`, `export_usd`, `export_alembic`, `export_statistics_csv`, `save_flow_pictures` | Take a path, and write anywhere your account can. |

These all work with **Debug Options** off, with no confirmation or
authentication. LLM output in `run_python_script` is effectively a shell on
your machine. Review the agent's tool calls before approving them; see
[MCP Security](integrations/mcp.md#security).

### Debug Server

The add-on's debug server, port `8765` by default, runs any Python it receives
inside Blender. It has no `Origin` check and no authentication.

- It is off in a plain Blender session. Tick **Debug Options** in the **Backend
  Communicator** panel and press **Start** under **Add-on Local Debug Server**.
- The developer script `blender_addon/launch.sh` also starts it, with the MCP
  server.
- **Reload Add-on Now** and **Full Reload** restart it only if it was running.
- Stop it when you finish debugging.

### Files From Someone Else

A `.blend` can carry node graphs and force scripts. Read them before you use
them.

- **Run Actions** lists steps that run code, delete data or change the
  connection, and waits for **Run**. See
  [What It Asks First](workflow/node_editor.md#what-it-asks-first).
- **Apply** asks before it changes where the solver runs.
- To draw a force, Blender runs only scripts inside the
  [script subset](workflow/params/force_fields.md#script).

### Shared Workstations

Every account on a shared workstation can reach both ports and run Python as
you. Start these servers only on a workstation you use alone.

## Credential Files on Disk

Connection details are stored in plain-text TOML
[connection profiles](connections/profiles.md) and in the `.blend`.

- A profile holds hosts, ports, usernames, container names, the `command`
  string and **paths to private keys**. It holds no keys or passphrases.
- A saved `.blend` holds the panel's connection fields: **Host**, **User**,
  **SSH Key** path, **Proxy Jump**, **SSH Command**, **Container** and paths.
  It never holds the key. Clear them, or share a copy.
- Make profiles readable only by you (`chmod 600 connection_profile.toml`; on
  Windows, **Properties** > **Security**). The add-on does not enforce this.
- **Save Profile** writes every field, even `command` and `key_path` for types
  that do not use them. Before sharing a profile, strip:
  - `username` and `key_path`, which identify you
  - `proxy_jump`, which names your bastion and can include `user@`
  - `command`, which can hold `user@host`, a `-i` path and a `-J` host

  Host, container and port fields are usually safe.
- Keep the private key mode `600` and owned by you
  (`chmod 600 ~/.ssh/id_ed25519`; on Windows, restrict it to your account).
  paramiko uses a world-readable key without warning.

## Logs

`server.log` and `progress.log` are in the solver directory. That is **Remote
Path** (SSH types), **Container Path** (Docker types) or **Solver Path**
(native types, on your machine).

- `server.log` is the server's console output: a hardware summary, project
  directories, build worker and solver commands, request warnings, and build
  errors with tracebacks. It can contain absolute paths, object names and
  parameter values.
- `progress.log` holds only startup lines: `SERVER_STARTING`, then `SERVER_READY` or
  `SERVER_FAILED: <reason>`.

Neither contains your SSH key or scene geometry. On a shared machine, check the
solver directory's permissions.

The MCP and debug servers log to Blender's console (the launching terminal or
Python console), not to disk.

## Quick Checklist Before Connecting to an Untrusted Network

1. Use an Ed25519 key dedicated to the solver host.
2. Load it into `ssh-agent`, or keep it unencrypted but safeguarded.
3. Open a tunnel from a terminal
   (`ssh -L 2222:localhost:22 gpu01.example.com`; add
   `-J bastion.example.com` for a bastion). Do not let the add-on cross the
   untrusted network itself, directly or through **Proxy Jump**.
4. Set **Host** to `localhost` and **Port** to `2222`.
5. With **SSH** or **SSH Command**, confirm `ss -tlnp | grep 9090` shows
   `127.0.0.1:9090`, not `0.0.0.0:9090`.
6. With Docker, publish `127.0.0.1:9090:9090`. Publish JupyterLab as
   `127.0.0.1:8080:8080`, or not at all.
7. Keep the MCP and debug ports on `localhost`, never `ssh -R` or proxied.
   Review an MCP client's tool calls before they run.

:::{admonition} Under the hood
:class: toggle

**Host keys.** Each connection and jump host gets a new paramiko `SSHClient`
with `AutoAddPolicy`. Keys go into an in-memory table discarded with the
client. No known-hosts file is loaded.

**Server traffic.** SSH-based types open a `direct-tcpip` channel inside the
SSH session to `localhost:<server_port>` on the solver host. **Docker** uses a
plain socket to `localhost:<server_port>`.
:::
