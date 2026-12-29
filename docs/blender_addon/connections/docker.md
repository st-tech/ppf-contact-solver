# 🐳 Docker (Local)

For a solver in a Docker container on the **same machine** as Blender. For a
remote host, see [Docker over SSH](docker_over_ssh.md).

```{figure} ../images/connections/docker_local_topology.svg
:alt: Block diagram showing the Blender add-on, the Docker daemon, and the container running ppf-cts-server all inside a single Blender workstation box. Lifecycle commands travel add-on -> docker-py -> daemon -> exec -> container; server traffic goes add-on -> socket to localhost:port -> container.
:width: 760px

Blue solid arrows carry lifecycle commands (start/stop, `exec`). Purple dashed
arrows carry TCP to `ppf-cts-server`, which needs the published server port.
```

## When to Use It

- You do not want to install the solver's CUDA toolkit or dependencies here.
  The host still needs the GPU driver.
- You want each project isolated.

## Setup

Before you start:

- Docker is installed and running.
- A solver container exists. The add-on starts a stopped one but never creates
  one.
  - Use the `docker run` command in the Docker section of the
    [project README](https://github.com/st-tech/ppf-contact-solver/blob/main/README.md).
  - It names the container `ppf-contact-solver` and passes `--gpus all`.
  - It publishes the server port (`MY_BLENDER_PORT`, default `9090`) and the
    JupyterLab port.
  - It passes `--rm`: stopping deletes the container, so run the command again.
- The `docker` Python package is installed in Blender (see
  [Installing docker-py](#installing-docker-py)).

Then, in the Connection box:

1. Set **Type** to **Docker**. <!-- [feature] prop:EXAMPLES_PG_Param.use_value --> <!-- [feature] prop:ObjectGroup.object_type --> <!-- [feature] prop:SSHState.server_type --> <!-- [feature] prop:InvisibleColliderItem.collider_type --> <!-- [feature] prop:StaticOpItem.op_type --> <!-- [feature] prop:PinOperation.op_type -->
2. Set **Container** to the name `docker ps -a` lists (default
   `ppf-contact-solver`). <!-- [feature] prop:SSHState.container -->
3. Set **Container Path** to the solver root **inside** the container (default
   `/root/ppf-contact-solver`). See [Fields](#fields). <!-- [feature] prop:JUPYTER_OT_Export.filepath --> <!-- [feature] prop:SSHState.docker_path -->
4. Set **Project Name**: letters, digits, `.`, `-` and `_`. <!-- [feature] prop:State.project_name --> <!-- [feature] prop:FetchedFrameItem.project -->
5. Set **Docker Port** to the server port inside the container (default
   `9090`). It must be {ref}`published <docker-port-publishing>`. <!-- [feature] prop:SSHState.docker_port -->
6. Click **Connect**. It starts a stopped container. It fails if the daemon is <!-- [feature] op:ssh.run_command -->
   unreachable, the container is missing, or the port is unpublished. See
   {ref}`When Connect is unavailable <connect-unavailable>`.
7. Click **Start Server on Remote**. The button reads **Server Starting...**. <!-- [feature] op:ssh.start_server -->
   Within 16 seconds, the status reads
   *Status: Waiting for Data* (for a server with no scene yet).

```{figure} ../images/connections/docker.png
:alt: Backend Communicator panel with Type set to Docker. A banner at the top reads Docker-Py needs to be installed and offers the Install Docker-Py to Add-on Directory button. The Connection box shows Container ppf-contact-solver, Container Path /root/ppf-contact-solver, a Project Name, and Docker Port 9090. The Connect button is outlined in red and grayed out.
:width: 500px

**Type** set to **Docker** before docker-py is installed. **Connect** (red
outline) stays grayed out until the install finishes.
```

### Fields

| Field | Default | Description |
| ----- | ------- | ----------- |
| Container | `ppf-contact-solver` | Container name. Must already exist. |
| Container Path | `/root/ppf-contact-solver` | Solver root **inside** the container, holding `ppf-cts-server` under `target/release/`, `target/cuda/release/`, `target/rocm/release/`, or `target/cpu/release/`. Not a local path, nor the `target/release` folder itself. |
| Project Name | `unnamed` | Letters, digits, `.`, `-` and `_` only. |
| Docker Port | `9090` | Server port inside the container, 1024-65535. Must be {ref}`published <docker-port-publishing>`. Read at **Connect**. |

**Once connected**, up to three more controls appear:

- **GPU** / **CPU** toggle (**Compute Device**). <!-- [feature] prop:SSHState.native_device --> <!-- [feature] prop:SSHState.solver_gpu -->
- **GPU Backend** (**Automatic**, **CUDA**, or **ROCm**): on **GPU**, with more
  than one GPU build. <!-- [feature] prop:SSHState.native_gpu_backend -->
- **GPU** dropdown: on **GPU**. Lists the container's `nvidia-smi` devices. Its
  refresh button relists GPUs and builds.

The README image has a GPU build and a CPU build, so both devices work. Choices
apply at **Start Server on Remote**. See
{ref}`Choosing the build <choosing-the-build>` and
{ref}`Picking a GPU <gpu-picker>`.

## Installing docker-py

While the `docker` package is missing, the panel shows *Docker-Py needs to be
installed.* and **Connect** is grayed out. Click **Install Docker-Py to Add-on
Directory**.

It installs with pip into Blender's user `scripts/addons/modules`, so Blender
needs internet access. The panel shows *Installing...*, then any error.

## Troubleshooting

<!-- [feature] op:ssh.disconnect -->
| Message or symptom | Cause and fix |
| ------------------ | ------------- |
| `Cannot reach the Docker daemon (...)` | The message ends with *Check that Docker is running, and on Linux that your user is in the 'docker' group.* Start Docker (Docker Desktop on Windows), or join the group and log in again. |
| The same message while `docker ps` works in a terminal | The CLI uses a context (such as rootless Docker) that the add-on does not read. Start Blender with `DOCKER_HOST` set to the daemon's socket, shown by `docker context ls`. |
| `Container 'X' does not exist. ...` | Wrong name, or removed. Check `docker ps -a`, or create it with the README command. |
| `Error starting container 'X': ...` | The daemon's reason follows the colon. |
| `Container 'X' does not publish port N to this machine ...` | Recreate it with `-p N:N` (see {ref}`publishing <docker-port-publishing>`). |
| `Server port N is already in use on the remote host ...` | Here **remote host** means the container. A stale `ppf-cts-server` is likely: press **Force Terminate Process**. Or **Disconnect**, set another published **Docker Port**, and **Connect**. <!-- [feature] op:solver.force_terminate_port --> |
| `Server reached SERVER_READY but the client cannot reach it ...` | Check that the container {ref}`publishes the port <docker-port-publishing>` under the same number. |
| `Server startup timed out.` | The server was not ready within 16 seconds. Check `server.log` in **Container Path**; the panel prints its last 20 lines. |

See also [Troubleshooting](../troubleshooting.md).

:::{admonition} Under the hood
:class: toggle

**Transport**

The add-on uses the `docker` Python client and finds the container by name.
Commands run via exec, in **Container Path**. The solver TCP connection goes
straight to `localhost:<Docker Port>`, bypassing the daemon.

**Server startup path**

The launch matches the SSH backends (see
{ref}`Connections - Under the hood <connections-under-the-hood>`), with
`--host 0.0.0.0` on the configured port. The port check runs at **Connect**.
It reads the container's port map through docker-py, not `docker port`. A
`--network host` container is accepted as is.
:::
