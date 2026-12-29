# 🐳 Docker over SSH

For a solver in a Docker container on a **remote** Linux host. The add-on runs
`docker` commands there over SSH. Two types:

- **Docker over SSH** (Custom mode): explicit SSH fields.
- **Docker over SSH Command** (Command mode): parsed from an `ssh ...` string.

```{figure} ../images/connections/docker_ssh_topology.svg
:alt: Block diagram split into two boxes. The left box (Blender workstation) holds only the add-on. The right box (remote Linux host) holds the Docker daemon and the container running ppf-cts-server. Lifecycle commands travel add-on -> SSH -> remote -> docker exec -> container; server traffic rides an SSH tunnel from the add-on to the container's published port on the remote's localhost. A pill states that -p PORT:PORT must be published on the container.
:width: 760px

Blue solid arrows carry lifecycle commands (start/stop, `exec`, port check).
Purple dashed arrows carry TCP to `ppf-cts-server` through an SSH tunnel.
```

## When to Use It

- You reach a Docker GPU host over SSH.
- Several solvers share one remote GPU host and you want projects isolated.

## Before You Start

- Your SSH account can run `docker`, for example via the `docker` group. The
  add-on runs `docker container inspect`, `start`, `port`, and `exec`.
- A solver container exists on the remote host; the add-on never creates one.
  Create it as in [Docker (Local)](docker.md#setup): `--name
  ppf-contact-solver`, `--gpus all`, and `-p 9090:9090`.
- The container {ref}`publishes the server port <docker-port-publishing>`,
  which also exposes it on the network.
- `paramiko` is installed in Blender (see
  [Installing paramiko](#installing-paramiko)).

## Setup - Custom Mode

1. Set **Type** to **Docker over SSH**.
2. Fill **Host**, **Port**, **User**, and **SSH Key** for the Docker host, as in
   [SSH Custom mode](ssh.md#setup---custom-mode). Behind a bastion, also fill
   **Proxy Jump** (see {ref}`Jump Hosts <jump-hosts>`). <!-- [feature] prop:ZOZO_CTS_OT_Set.key --> <!-- [feature] prop:SSHState.host --> <!-- [feature] prop:SSHState.port --> <!-- [feature] prop:SSHState.username --> <!-- [feature] prop:SSHState.key_path --> <!-- [feature] prop:SSHState.proxy_jump -->
3. Set **Container** to its name on the *remote* daemon (default
   `ppf-contact-solver`).
4. Set **Container Path** to the solver root **inside** the container, for
   example `/root/ppf-contact-solver`. It holds
   `target/release/ppf-cts-server` or another layout. It is not the
   `target/release` folder itself.
5. Set **Project Name**: letters, digits, `.`, `-` and `_`.
6. Set **Docker Port** to the server port in the container (default `9090`).
7. Click **Connect**. The panel reads *Fill entries and click "Connect"* until the fields are set. <!-- [feature] hint:MAIN_PT_RemotePanel.fill_entries_and_click_connect -->
   It checks the container exists and starts it if
   stopped. See
   {ref}`When Connect is unavailable <connect-unavailable>`.
8. Click **Start Server on Remote**. The button reads **Server Starting...**.
   Within 16 seconds, the status reads
   *Status: Waiting for Data* (for a server with no scene yet).

**Container**, **Container Path**, **Docker Port** and **Project Name** match
[Docker (Local)](docker.md#fields), but refer to the remote daemon and
container.

**Once connected**, up to three more controls appear:

- **GPU** / **CPU** toggle (**Compute Device**).
- **GPU Backend** (**Automatic**, **CUDA**, or **ROCm**): on **GPU**, with more
  than one GPU build.
- **GPU** dropdown: on **GPU**. Lists the container's `nvidia-smi` devices. Its
  refresh button relists GPUs and builds.

Both lists are read at **Connect**; choices apply at **Start Server on
Remote**. See {ref}`Choosing the build <choosing-the-build>` and
{ref}`Picking a GPU <gpu-picker>`.

## Setup - Command Mode

1. Set **Type** to **Docker over SSH Command**.
2. Paste into **SSH Command**, for example
   `ssh -p 2222 -i ~/.ssh/gpu_key alice@gpu01.example.com`. For a bastion, add
   `-J` (see {ref}`Jump Hosts <jump-hosts>`). Parser rules are in
   [SSH Command](ssh.md#setup---command-mode). <!-- [feature] prop:SSHState.command -->
3. Set **Container** and **Container Path**, as in Custom mode. Neither is read
   from the command.
4. Set **Project Name** and **Docker Port**.
5. Click **Connect**, then **Start Server on Remote**.

Only the host, port, user, key path, and jump hosts come from the command.

```{figure} ../images/connections/docker_over_ssh.png
:alt: Backend Communicator panel with Type set to Docker over SSH Command, showing the SSH Command, Container, Container Path, Project Name and Docker Port fields above the Connect button
:width: 500px

**Type** set to **Docker over SSH Command**.
```

## Installing paramiko

<!-- [feature] op:ssh.install_paramiko -->
Only `paramiko` is needed, not docker-py. While it is missing, **Connect** is
grayed out. Click **Install Paramiko to Add-on Directory**.

It installs with pip into Blender's user `scripts/addons/modules`, so Blender
needs internet access. The panel shows *Installing...*, then any error.

## Troubleshooting

Find the message you see:

| Message | Cause and fix |
| ------- | ------------- |
| **`Error: ...`** after **Connect** | Remote `docker container inspect` failed. Docker may be missing or stopped, or your account may lack permission. |
| **`Container 'X' does not exist.`** | Wrong name, or removed. Run `docker ps -a` on the remote. |
| **`Error starting container 'X': ...`** | The daemon's reason follows the colon. |
| **`Docker port N is not exposed on container 'X' ...`** | Recreate it with `-p N:N` (see {ref}`publishing <docker-port-publishing>`). |
| **`Server port N is already in use on the remote host ...`** | A stale `ppf-cts-server` is likely: press **Force Terminate Process**. Or **Disconnect**, set another published **Docker Port**, and **Connect**. |
| **`Server reached SERVER_READY but the client cannot reach it ...`** | The SSH tunnel cannot reach the server. Check that the container {ref}`publishes the port <docker-port-publishing>` under the same number. |
| **`Server startup timed out.`** | The server was not ready within 16 seconds. Check `server.log` in **Container Path**; the panel prints its last 20 lines. |

For SSH errors, see [Troubleshooting](../troubleshooting.md) and
[SSH (Direct)](ssh.md).

:::{admonition} Under the hood
:class: toggle

**Transport**

One SSH session carries every Docker command. Solver commands are wrapped as
`docker exec -w <Container Path> <container> ...`. The solver TCP connection
uses an SSH tunnel to `localhost:<Docker Port>` on the remote host.

**Port publication check**

Before **Start Server on Remote** the add-on runs this on the remote host:

```sh
docker port <container> <port>
```

A non-zero exit aborts with the *Docker port N is not exposed on container 'X'*
message.

**Server startup path**

The launch matches the SSH backends (see
{ref}`Connections - Under the hood <connections-under-the-hood>`), with
`--host 0.0.0.0` on the configured port.
:::
