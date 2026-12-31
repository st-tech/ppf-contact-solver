# 🌐 SSH (Direct)

For a solver running **directly** on a remote Linux host, without Docker (else
see [Docker over SSH](docker_over_ssh.md)). **SSH** uses separate fields. **SSH
Command** reads a pasted `ssh ...` command. Once connected, they behave alike.

```{figure} ../images/connections/ssh_topology.svg
:alt: Block diagram split into two boxes. The left box (Blender workstation) holds only the add-on. The right box (remote Linux host) holds ppf-cts-server running directly as a native binary bound to 127.0.0.1; there is no Docker daemon and no container. A blue solid arrow carries start and stop commands over SSH; a purple dashed arrow, an SSH tunnel to the remote host's localhost port 9090, carries server traffic.
:width: 760px

Blue carries start and stop commands; purple is an SSH tunnel to the server.
`ppf-cts-server` listens only on `127.0.0.1`, so the host's network cannot
reach it.
```

:::{warning}
Not recommended. Setting up the host with
[`warmup.py`](https://github.com/st-tech/ppf-contact-solver/blob/main/warmup.py)
changes the whole machine and does not undo it:

- system packages (`apt`), the CUDA toolkit, shell startup files
- a user-level Python environment, Node.js (nvm), Rust (rustup), NTP

Prefer [Docker over SSH](docker_over_ssh.md). Use SSH (Direct) only on a
disposable VM or short-lived environment.
:::

## When to Use It

- The GPU is on another, disposable machine.
- You want a remote project that survives Blender restarts. The project stays
  on the host. The server stays up until its
  [idle stop](index.md#idle-server-stop).

## Before You Start

- All SSH-backed types (**SSH**, **SSH Command**, **Docker over SSH**, **Docker
  over SSH Command**) need `paramiko`. If missing, click **Install Paramiko to
  Add-on Directory** and wait. pip needs network access.
- The host must already hold a built solver; connecting installs nothing.
  **Remote Path** names its folder, laid out as on [Linux Native](linux.md).
  Otherwise the panel reports no server (see
  [Troubleshooting](#troubleshooting)).

## Setup - Custom Mode

For the **SSH** type:

1. Set **Type** to **SSH**.
2. Fill in the fields below.
3. Click **Connect**, then **Start Server**.

```{figure} ../images/connections/ssh.png
:alt: Backend Communicator panel with Type set to SSH, showing the Host, Port, User, SSH Key, Proxy Jump, Remote Path, and Project Name fields, a collapsed Advanced box, and the Connect button highlighted
:width: 500px

**Type** set to **SSH**, with **Connect** highlighted.
```

| Field | Default | Description |
| ----- | ------- | ----------- |
| **Host** | empty | Hostname or `~/.ssh/config` alias. Required. |
| **Port** | `22` | SSH port. At `22`, the alias's `Port` is used instead. |
| **User** | empty | Remote user. Empty uses the alias's `User`. |
| **SSH Key** | `~/.ssh/id_ed25519` if it exists, else `~/.ssh/id_rsa` | Private key (see [SSH Keys](#ssh-keys)). Clear it to use the alias's `IdentityFile`. |
| **Proxy Jump** | empty | Jump hosts, as `ssh -J` takes them: `[user@]host[:port]`, comma separated. Empty uses the alias's `ProxyJump`. See [Jump Hosts](#jump-hosts). |
| **Remote Path** | empty (for example `/root/ppf-contact-solver`) | Solver root holding `ppf-cts-server` under `target/release/`, `target/cuda/release/`, `target/rocm/release/`, or `target/cpu/release/`. Not `target/release` itself. Empty connects but reports *The connection names no directory on the solver host*. |

Aliases, including `Include`d ones, resolve at connect; `HostName` replaces the
alias. See
{ref}`Supported ssh_config options <supported-ssh-config-options>`.

## Setup - Command Mode

For the **SSH Command** type, such as a line copied from a cloud provider:

1. Set **Type** to **SSH Command**.
2. Paste into **SSH Command**, for example:

   ```text
   ssh -p 2222 -i ~/.ssh/gpu_key alice@gpu01.example.com
   ```

3. Set **Remote Path** (see the [table](#setup---custom-mode)) and **Project
   Name**. Click **Connect**, then **Start Server**. See
   [The Server Port](#the-server-port) and
   [When Connect Is Unavailable](#when-connect-is-unavailable).

The parser reads:

- The destination: `[user@]host` or `ssh://user@host:port`.
- `-p` (port), `-i` (key), `-l` (login), `-J` (jump hosts).
- The same as `-o Port=`, `-o IdentityFile=`, `-o User=`, `-o ProxyJump=`.

How it behaves:

- Other `ssh` options are ignored, including `-F`: `~/.ssh/config` is always read.
- A repeated setting keeps the first value.
- Missing settings come from the alias's `~/.ssh/config` entry.
- As in `ssh`, options may follow the destination. The second bare word and
  everything after it are ignored.

**Connect** reports and refuses:

- an unknown option, or one missing its argument
- an unbalanced quote
- a port outside 1 to 65535
- a malformed destination (empty user, unclosed `[`), or no host

## When Connect Is Unavailable

**Connect** stays unavailable while any of these holds:

- paramiko is not installed (see [Before You Start](#before-you-start)).
- **Host** (**SSH**) or **SSH Command** (**SSH Command**) is empty.
- **Project Name** is empty, or has characters other than letters, digits, `.`,
  `-`, and `_`.
- **SSH Key** (**SSH** only) or **Remote Path** has a character no file name
  can hold.

See {ref}`When Connect is unavailable <connect-unavailable>` for messages.

## After You Connect

The Connection box adds:

- the **GPU** / **CPU** toggle (**Compute Device**)
- **GPU Backend**, with more than one GPU build
- the **GPU** dropdown and refresh button

Builds and GPUs are read at **Connect** and applied at **Start Server
**. To switch, **Stop Server**, pick, then start. See
{ref}`Choosing the build <choosing-the-build>` and
{ref}`Picking a GPU <gpu-picker>`.

**Disconnect** leaves the server running until its
[idle stop](index.md#idle-server-stop). **Stop Server** ends only the
server on this connection's port.

## The Server Port

The server port is the **Docker Port** setting (default `9090`, range
1024–65535), drawn only for Docker types. To change it, pick a Docker type,
edit it, and switch back. Or set `docker_port` in a
[connection profile](profiles.md). See
[Port Usage at a Glance](index.md#port-usage-at-a-glance).

(supported-ssh-config-options)=
## Supported `ssh_config` Options

The add-on has its own parser; it does **not** run `ssh`. It reads only:

| Keyword | Notes |
| ------- | ----- |
| `Host` | `*` and `?` wildcards; several patterns per line. `!` excludes. |
| `HostName` | `%h` is the **Host** text, `%%` is `%`. |
| `Port` | Used as written. |
| `User` | Used as written. |
| `IdentityFile` | `~` is expanded. The first matching block wins; within a block, the last line. Only one is tried. |
| `ProxyJump` | `none` connects directly. See [Jump Hosts](#jump-hosts). |
| `Include` | Relative to `~/.ssh/`. Globs (`*`, `?`) expand. |

- `Match` blocks are skipped, except `Match all`.
- All other keywords, such as `ProxyCommand` or `StrictHostKeyChecking`, are
  silently ignored.
- Unknown host keys are always accepted. Keepalive is 30 seconds.
- Each handshake phase (TCP connect, banner, authentication) times out after 20
  seconds.

(jump-hosts)=
## Jump Hosts

To reach a host behind a bastion, name the bastion; the add-on opens the hops.

- **SSH**, **Docker over SSH**: fill **Proxy Jump**, like `ssh -J`
  (`[user@]host[:port]`, comma separated, ordered outward from you).
- **Command types**: put `-J` or `-o ProxyJump=` in the command.
- Empty uses `ProxyJump` from `~/.ssh/config`.

For a bastion in front of `gpu01.internal`, the command is:

```text
ssh -J bastion.example.com gpu01.internal
```

and the **Proxy Jump** field takes:

| Value | Meaning |
| ----- | ------- |
| `bastion.example.com` | One hop. |
| `alice@bastion.example.com:2222,inner.internal` | Two hops: `bastion.example.com` on port 2222 as `alice`, then `inner.internal`. |

Bracket IPv6 addresses, with the port after: `[2001:db8::1]:2222`. Without
brackets, colons are part of the address.

**Connect** refuses, with the reason, when:

- a hop is empty (`a,,b`, trailing comma): *has an empty jump host*
- a hop has no host (`alice@`) or an empty user (`@host`)
- a port is not a number from 1 to 65535
- a `[` is unclosed, or text other than `:port` follows `]`
- `none` is mixed with other hops (alone, it connects directly, even if
  `~/.ssh/config` sets `ProxyJump`)
- hops loop: *jump hosts loop back on themselves*, followed by the trail

Each hop is looked up in `~/.ssh/config`, including its own `ProxyJump`. A user
or port in the spec overrides the config. A hop with no `IdentityFile` uses
your agent and default keys.

A failed hop is named (`Jump host bastion.example.com:22 failed: ...`) and
opened hops are closed.

:::{warning}
Every hop accepts unknown host keys silently. See
[Host-key verification](../security.md#host-key-verification).
:::

## SSH Keys

- Ed25519, ECDSA and RSA keys work.
- There is no passphrase prompt. Use a key without one, or load it into
  `ssh-agent` (start Blender with `SSH_AUTH_SOCK` set).
- Convert PuTTY `.ppk` keys to OpenSSH or PKCS#8.
- If the named key is refused, the agent's keys and `~/.ssh/id_*` keys are
  also tried. So a wrong **SSH Key** can still connect.

See [SSH Authentication](../security.md#ssh-authentication).

## Multiple Users on One Solver Host

Sharing a host is possible but not recommended:

- Users share the GPU.
- A run is refused while another solver runs on the host: *Another solver is
  running on this host*.
- On a shared account, **Stop Other Solvers** can end another user's run. See
  [Simulating](../workflow/sim/simulating.md).
- Servers from one **Remote Path** overwrite each other's logs, including
  `server.log`.
- All default to port `9090`; a second server is refused with *Server port N is
  already in use on the remote host*. See [The Server Port](#the-server-port).

See [Shared Solver Hosts](../security.md#shared-solver-hosts) for a safer
setup.

## Troubleshooting

### Connecting

- **`Connection timed out`**: **Connect** exceeded 60 seconds, covering jump
  hosts, handshake, and GPU and build listing. **Cancel** ends it sooner.
- **An SSH error message instead of `Connection timed out`**: a handshake phase
  failed, usually an unreachable host. Check the host name, port, and that the
  host is running.
- **`Jump host <host>:<port> failed: ...`**: the reason follows the colon. See
  [Jump Hosts](#jump-hosts).

### Keys and Authentication

- **`not a valid ... key`**: unreadable key format, typically `.ppk` or a
  public key (`.pub`). See [SSH Keys](#ssh-keys).
- **`Private key file is encrypted`**: the key has a passphrase. Load it into
  `ssh-agent`.
- **`Authentication failed.`**: the host accepted no key. Check **User**, **SSH
  Key** and the host's `authorized_keys`.
- **`No authentication methods available`**: no key was found. Set **SSH Key**.
- **`[Errno 2] No such file or directory: '...'`**: the **SSH Key** path is
  wrong. `~` is not expanded.

### Remote Path and Builds

- **`The connection names no directory on the solver host, so its solver
  builds could not be listed.`**: enter **Remote Path**.
- **`Listing the solver builds on the solver host failed: ...`**: the host's
  error follows the colon, such as a **Remote Path** that does not exist there.
- **`ppf-cts-server not found under <root> on the solver host, in any
  layout`**: point **Remote Path** at a built solver root. Or build there with
  `cargo build --release`, which puts the Python extension next to the server.
- **`The solver path <path> does not exist on the solver host. The server
  running on port <port> takes its runs from <folder>.`**, or **`The solver
  path <path> holds no <device> build. ...`**: a server left running on the
  port from another folder is being used, and runs use its build. Shown at
  **Connect**, in the Connection box, and as `connection_status.warning` of the
  `get_connection_info` MCP tool. Correct **Remote Path**, or press **Stop
  Server** and start the server you mean.
- **`The solver host holds the CPU build of the solver under <root> and no
  GPU build`** (or the reverse), and **`The solver host holds these GPU
  builds under <root>: cuda, and no rocm build`**: at **Start Server
  **. Fix the **GPU** / **CPU** toggle, or set **GPU Backend** to a
  listed build or **Automatic**.

### Server Start

- **`Server port N is already in use on the remote host`**: click **Force
  Terminate Process** to end a leftover `ppf-cts-server`. For another program,
  stop it or change `docker_port`.
- **`Server startup timed out.`**: no answer within 16 seconds. The panel prints
  the last 20 lines of the host's `server.log`.
- **`Server startup failed: <line>`**: the server's error is quoted. See
  `server.log` in **Remote Path** on the host.

See also [Troubleshooting](../troubleshooting.md).

:::{admonition} Under the hood
:class: toggle

**Command-mode parser**

The parser splits the string with `shlex` and follows ssh's own option list.
So option arguments are never mistaken for the destination: in `ssh -J
alice@bastion.example.com gpu01.example.com`, the `alice@...` is a jump host.
Options may cluster (`-Cv`) or attach arguments (`-p2222`). Unknown letters are
refused.

<!-- [feature] msg:REMOTE_OT_Connect.failed_to_parse_command_ensure_it -->
It keeps destination, port, login, identity file, and jump hosts. With no host,
it reports `Failed to parse command. Ensure it includes host.`. It never runs
`ssh`; values go straight to paramiko.

**`~/.ssh/config` resolution**

- The **Host** text (alias or DNS name) is matched, first match wins.
- Later matches, such as `Host *`, fill only blank fields.
- With no match, the text is used as the hostname.
- Only the {ref}`supported keywords <supported-ssh-config-options>` are read.
- Keywords are case-insensitive, followed by whitespace or `=`.
- Non-empty **User**, **SSH Key**, **Proxy Jump**, and a non-`22` **Port**
  override the config.

**Jump-host chain**

Hops with their own `ProxyJump` are expanded into one flat list, outward from
you; loops are refused. paramiko opens one client per hop, each over a
`direct-tcpip` channel on the previous one. Names are resolved on this
workstation. Keepalive covers every hop.

**Host-key policy**

Unknown host keys are accepted (paramiko `AutoAddPolicy`). This does not
protect against MITM attacks; do not rely on it on untrusted networks.

**paramiko install path**

The install button runs `pip install --target <dir>` into Blender's user
`scripts/addons/modules`. **Connect** checks that directory only, so a paramiko
installed elsewhere does not enable it.
:::
