# License: GPL-3.0-or-later
"""Connection management handlers (SSH, Docker, and the three natives)."""

import contextlib

from typing import Literal, Optional

import bpy  # pyright: ignore

from ...core.client import RemoteStatus, communicator as com
from ...core import services
from ...core.connection import NATIVE_BACKENDS, trim_root
from ...core.ssh_command import parse_ssh_command
from ...models.defaults import DEFAULT_SERVER_PORT
from ...models.groups import get_addon_data
from ..decorators import (
    MCPError,
    connection_handler,
    mcp_handler,
)


def _get_connection_state():
    """The scene state and SSH properties, read without writing either."""
    addon_data = get_addon_data(bpy.context.scene)
    return addon_data.state, addon_data.ssh_state


@contextlib.contextmanager
def _settings_kept_unless_started(props, names):
    """Write *props* for an action, and put *names* back if it is refused.

    Connect and Start Server judge the settings the panel holds, so a tool
    writes them before pressing; a refused press then leaves them as the
    call found them.
    """
    before = {name: getattr(props, name) for name in names}
    try:
        yield
    except Exception:
        for name, value in before.items():
            setattr(props, name, value)
        raise


def _press_connect():
    """Start the connection the panel now describes, or raise why it cannot.

    The Connect operator's poll and this refusal are one function,
    ``connect_refusal``, so the tool refuses exactly what the button refuses
    and names the reason, where calling the operator directly would fail with
    Blender's "context is incorrect". The operator runs the modal timer loop
    the connection lifecycle needs.
    """
    from ...ui.connection_ops import connect_refusal

    reason = connect_refusal(bpy.context)
    if reason is not None:
        raise MCPError(f"Cannot initiate connection: {reason}")
    bpy.ops.ssh.run_command()


def _require_offline():
    """Raise MCPError unless a connection can actually be started.

    The state machine accepts a connect request only from the offline phase,
    so one issued while a connection is up, or while an earlier attempt is
    still handshaking, is dropped and changes nothing. Reporting that as an
    initiated connection would send a caller on to a transfer or a run
    against a host it never reached, so both states refuse here and the
    message names the one the session is in. The refusal comes before the
    connection settings are written, so a refused call leaves the panel
    holding the settings of the connection that is actually in play.
    """
    if com.is_connected():
        raise MCPError("Cannot initiate connection: already connected")
    if com.is_connecting():
        raise MCPError(
            "Cannot initiate connection: an earlier attempt is still connecting"
        )


# The identifiers of the scene's two selectors, plus the empty one that keeps
# what the scene holds. bl_mcp_contract_audit holds them to the properties.
ComputeDevice = Literal["", "GPU", "CPU"]
GpuBackend = Literal["", "AUTO", "CUDA", "ROCM"]


def _checked_device(props, device: str, gpu_backend: str) -> tuple[str, str]:
    """``device`` and ``gpu_backend`` upper-cased, or a refusal naming the choices.

    Checked against the two selectors' own items, before anything is written,
    so a refused call changes no setting. An empty string keeps what the scene
    already holds, which is what every caller before these arguments did.
    """
    checked = []
    for value, prop in ((device, "native_device"), (gpu_backend, "native_gpu_backend")):
        value = (value or "").strip().upper()
        if value:
            items = [item.identifier for item in props.bl_rna.properties[prop].enum_items]
            if value not in items:
                name = "device" if prop == "native_device" else "gpu_backend"
                raise MCPError(f"{name} must be one of {', '.join(items)}, got {value!r}")
        checked.append(value)
    return checked[0], checked[1]


def _apply_device(props, device: str, gpu_backend: str) -> None:
    """Write a choice ``_checked_device`` accepted; an empty one keeps the scene's."""
    if device:
        props.native_device = device
    if gpu_backend:
        props.native_gpu_backend = gpu_backend


@mcp_handler
def connect_ssh(
    host: str,
    username: str,
    key_path: str,
    remote_path: str,
    port: int = 22,
    container: Optional[str] = None,
    proxy_jump: Optional[str] = None,
):
    """Establish SSH connection to remote server for contact solver.

    Returns once the attempt has started: poll get_connection_info for
    `connection_status.connected`, or for `connection_status.error` naming
    why it failed.

    Args:
        host: SSH hostname or IP address
        username: SSH username
        key_path: Path to SSH private key
        remote_path: Solver directory on the host, or inside the container when
            `container` is given (the panel's Remote Path and Container Path)
        port: SSH port
        container: Docker container name (optional)
        proxy_jump: Jump host(s) to tunnel through, as ssh -J takes them,
            "[user@]host[:port]" comma separated (optional). Left unset, the
            ProxyJump entry in ~/.ssh/config for the host applies.
    """
    _require_offline()

    # Set connection parameters in scene state
    _, props = _get_connection_state()

    with _settings_kept_unless_started(props, (
        "server_type", "host", "username", "key_path", "ssh_remote_path",
        "port", "proxy_jump", "container", "docker_path",
    )):
        props.server_type = "CUSTOM"
        props.host = host
        props.username = username
        props.key_path = key_path
        props.port = port
        props.proxy_jump = proxy_jump or ""
        # Docker over SSH reads Container Path, plain SSH reads Remote Path.
        if container:
            props.container = container
            props.docker_path = remote_path
            props.server_type = "DOCKER_SSH"
        else:
            props.ssh_remote_path = remote_path
        _press_connect()

    return {
        "message": f"SSH connection initiated to {username}@{host}:{port}",
        "connection_type": "ssh",
        "host": host,
        "port": port,
        "container": container,
        "proxy_jump": proxy_jump,
    }


@mcp_handler
def connect_docker(container: str, path: str, port: int = DEFAULT_SERVER_PORT):
    """Establish Docker connection for contact solver.

    Returns once the attempt has started: poll get_connection_info for
    `connection_status.connected`, or for `connection_status.error` naming
    why it failed.

    Args:
        container: Docker container name
        path: Working directory path in container
        port: Port the solver server listens on inside the container.
            Must be within the range the port field itself accepts.
    """
    _require_offline()

    # Set connection parameters in scene state
    _, props = _get_connection_state()

    # The port's own range is held by mcp.rna_bindings before this runs, as
    # Blender would clamp an assignment outside it without saying so.

    with _settings_kept_unless_started(
        props, ("server_type", "container", "docker_path", "docker_port")
    ):
        props.server_type = "DOCKER"
        props.container = container
        props.docker_path = path
        props.docker_port = port
        _press_connect()

    return {
        "message": f"Docker connection initiated to container '{container}'",
        "connection_type": "docker",
        "container": container,
        "path": path,
    }


@mcp_handler
def connect_linux_native(
    path: str, port: int = DEFAULT_SERVER_PORT, gpu_backend: GpuBackend = "",
    device: ComputeDevice = "",
):
    """Establish Linux native connection for contact solver.

    Returns once the attempt has started: poll get_connection_info for
    `connection_status.connected`, or for `connection_status.error` naming
    why it failed.

    The Compute Device picks which build the server comes from, and a
    directory holding only the other device's build is refused by name;
    list_solver_builds reports what the directory holds.

    Args:
        path: Path to the Linux native build or distribution directory
        port: Port for the solver server
        gpu_backend: Which accelerator to run where the directory holds more
            than one GPU build: "AUTO", "CUDA" or "ROCM". Empty keeps whatever
            the scene already holds.
        device: Compute Device, "GPU" or "CPU". Empty keeps whatever the
            scene already holds.
    """
    _require_offline()

    # Set connection parameters in scene state
    _, props = _get_connection_state()
    device, gpu_backend = _checked_device(props, device, gpu_backend)

    with _settings_kept_unless_started(props, (
        "server_type", "linux_native_path", "docker_port", "native_device",
        "native_gpu_backend",
    )):
        props.server_type = "LINUX_NATIVE"
        props.linux_native_path = path
        props.docker_port = port
        _apply_device(props, device, gpu_backend)
        _press_connect()

    return {
        "message": f"Linux native connection initiated to path '{path}'",
        "connection_type": "linux_native",
        "path": path,
        "port": port,
        "device": props.native_device,
        "gpu_backend": props.native_gpu_backend,
    }


@mcp_handler
def connect_win_native(
    path: str, port: int = DEFAULT_SERVER_PORT, gpu_backend: GpuBackend = "",
    device: ComputeDevice = "",
):
    """Establish Windows native connection for contact solver.

    Returns once the attempt has started: poll get_connection_info for
    `connection_status.connected`, or for `connection_status.error` naming
    why it failed.

    The Compute Device picks which build the server comes from, and a
    directory holding only the other device's build is refused by name;
    list_solver_builds reports what the directory holds.

    Args:
        path: Path to the Windows native build or distribution directory
        port: Port for the solver server
        gpu_backend: Which accelerator to run where the directory holds more
            than one GPU build: "AUTO", "CUDA" or "ROCM". Empty keeps whatever
            the scene already holds, which is what every caller before this
            argument existed did.
        device: Compute Device, "GPU" or "CPU". Empty keeps whatever the
            scene already holds.
    """
    _require_offline()

    _, props = _get_connection_state()
    device, gpu_backend = _checked_device(props, device, gpu_backend)

    with _settings_kept_unless_started(props, (
        "server_type", "win_native_path", "docker_port", "native_device",
        "native_gpu_backend",
    )):
        props.server_type = "WIN_NATIVE"
        props.win_native_path = path
        props.docker_port = port
        _apply_device(props, device, gpu_backend)
        _press_connect()

    return {
        "message": f"Windows native connection initiated to path '{path}'",
        "connection_type": "win_native",
        "path": path,
        "port": port,
        "device": props.native_device,
        "gpu_backend": props.native_gpu_backend,
    }


@mcp_handler
def connect_mac_native(path: str, port: int = DEFAULT_SERVER_PORT, device: ComputeDevice = ""):
    """Establish macOS native connection for contact solver.

    Returns once the attempt has started: poll get_connection_info for
    `connection_status.connected`, or for `connection_status.error` naming
    why it failed.

    The Compute Device picks which build the server comes from (GPU runs on
    Metal), and a directory holding only the other device's build is refused
    by name; list_solver_builds reports what the directory holds.

    Args:
        path: Path to the macOS native build or distribution directory
        port: Port for the solver server
        device: Compute Device, "GPU" or "CPU". Empty keeps whatever the
            scene already holds.
    """
    # REFUSED BEFORE THE SETTINGS ARE WRITTEN, like every sibling here, so a
    # refused call leaves the panel holding the settings of the connection that
    # is actually in play rather than of one that was never started.
    _require_offline()

    _, props = _get_connection_state()
    device, _ = _checked_device(props, device, "")

    with _settings_kept_unless_started(
        props, ("server_type", "mac_native_path", "docker_port", "native_device")
    ):
        props.server_type = "MAC_NATIVE"
        props.mac_native_path = path
        props.docker_port = port
        _apply_device(props, device, "")
        _press_connect()

    return {
        "message": f"macOS native connection initiated to path '{path}'",
        "connection_type": "mac_native",
        "path": path,
        "port": port,
        "device": props.native_device,
    }


@mcp_handler
def disconnect():
    """Disconnect from the solver host, or cancel a connection still in progress."""
    if com.info.status.abortable():
        raise MCPError("Cannot disconnect: an abortable operation is in progress")
    services.disconnect()
    return "Disconnected from server"


@mcp_handler
def connect():
    """Connect using current connection settings, mimicking the connect button press.

    Returns once the attempt has started: poll get_connection_info for
    `connection_status.connected`, or for `connection_status.error` naming
    why it failed.
    """
    _require_offline()

    # Get current scene and connection state
    state, props = _get_connection_state()

    _press_connect()

    # Return current connection info
    return {
        "message": "Connection initiated using current settings",
        "connection_type": props.server_type,
        "project_name": state.project_name,
        "status": "connecting",
    }


@connection_handler
def start_remote_server(device: ComputeDevice = "", gpu_backend: GpuBackend = ""):
    """Start the remote server process.

    The Compute Device and GPU Backend of an SSH or Docker connection are
    applied here, at Start Server, not at connect: they pick which build on
    the solver host the server comes from, and list_solver_builds reports the
    builds the host holds. A selection the host cannot serve is refused by
    name when the server starts. To move a running server to another build,
    stop it first. A native connection settled both when it was made, so a
    value other than the one it holds is refused: disconnect, then connect
    with the other.

    Returns once the start has begun: poll get_connection_info until
    `connection_status.server_running` is true, or `connection_status.error`
    names why it did not start (get_console_lines carries the server's own
    lines).

    Args:
        device: Compute Device, "GPU" or "CPU". Empty keeps whatever the
            scene already holds.
        gpu_backend: Which accelerator to run where the host holds more than
            one GPU build: "AUTO", "CUDA" or "ROCM". Empty keeps whatever the
            scene already holds.
    """
    from ...ui.connection_ops import start_server_refusal

    reason = start_server_refusal()
    if reason is not None:
        raise MCPError(f"Cannot start remote server: {reason}")
    _, props = _get_connection_state()
    device, gpu_backend = _checked_device(props, device, gpu_backend)
    if _native_connection():
        for name, value, held in (
            ("device", device, props.native_device),
            ("gpu_backend", gpu_backend, props.native_gpu_backend),
        ):
            if value and value != held:
                raise MCPError(
                    f"Cannot start remote server: a native connection settled "
                    f"{name} ({held}) when it was made; disconnect, then "
                    f"connect with {value}"
                )
    # The button refuses a GPU the host lacks and a ping interval longer than
    # the idle stop, after the device choice is already written.
    with _settings_kept_unless_started(
        props,
        ("native_device", "native_gpu_backend", "solver_gpu_index", "solver_gpu_uuid"),
    ):
        _apply_device(props, device, gpu_backend)
        # Use bpy.ops for the modal timer loop
        bpy.ops.ssh.start_server()
    return "Remote server start initiated"


@connection_handler
def stop_remote_server():
    """Stop the remote server process, or cancel a start still in progress.

    A start still launching is canceled as the Cancel button beside Start
    Server cancels it. force_terminate_server ends a server this add-on did
    not start, or one the engine no longer believes is running.

    Stopping the server does not end a running simulation on a Linux or macOS
    solver host: the solver is a process of its own and goes on. To end the
    run, call terminate_simulation first; after the fact, start_remote_server
    reports the run again (kill_other_solvers ends it for another project).
    """
    if com.is_server_launching():
        bpy.ops.ssh.cancel_start_server()
        return "Remote server start canceled"
    from ...ui.connection_ops import stop_server_refusal

    reason = stop_server_refusal()
    if reason is not None:
        raise MCPError(f"Cannot stop remote server: {reason}")
    # Use bpy.ops for the modal timer loop
    bpy.ops.ssh.stop_server()
    return "Remote server stop initiated"


@connection_handler
def is_remote_server_running():
    """Report whether the solver server on the open connection is running.

    Refused while there is no connection, like get_remote_status. `server_running`
    is the add-on's own record of it, the same value get_remote_status carries:
    false while the server is launching or stopping, and when it was never
    started. Nothing is sent to the server; update_remote_status asks it.
    """
    running = com.is_server_running()
    return {
        "server_running": running,
        "message": f"Remote server is {'running' if running else 'not running'}",
    }


def _error_as_panel_shows() -> tuple[str, str | None]:
    """The connection error and the one the panel hides, as ``(error,
    superseded)``.

    The panel draws neither a port-in-use error nor the Force Terminate row
    once a solver server of ours answers on the port the message names (the
    attempt that failed on it has since attached to that server). The error
    stays in the add-on until the next attempt, so a tool that reported it
    would say "failed" about a port that answers. Then ``error`` is empty and
    the message moves to ``superseded``, so a client polling for a failed
    connect is not told of one, and still sees there was one.
    """
    from ...ui.main_panel import _stale_port_error

    error = com.error
    if error and _stale_port_error(error):
        return "", error
    return error, None


@connection_handler
def get_remote_status():
    """Get detailed remote server status.

    Refused while there is no connection (get_connection_info reports a
    disconnected add-on).

    `violations` is what a refused Transfer found, as the viewport overlay
    draws it: each entry names a kind (a self-intersection, a contact closer
    than its offsets) with its count and the element pairs. An edit that
    moves the geometry they point at, such as resolve_intersections or
    resolve_all_intersections, takes them down until the next upload.
    `exemptions` is what the latest successful build exempted (allowed
    existing intersections). `crash_kind` names the cause behind
    `server_error` when the solver crashed, and is empty otherwise.
    `exiting_refusal` is true when `server_error` is the server's refusal of
    a build because the solver of a run that has ended still holds the
    session (terminate_simulation ends it if it does not exit by itself),
    false when it is not, and null from a server that predates the field.
    `session_folder` is where the run's solver logs and status record are,
    on the machine the server runs on (the folder the panel's Open Session
    Folder button opens after a failure), or null. `kill_report` is what
    the latest stop_remote_server or force_terminate_server on the open
    connection found and did (disconnect drops it).
    `other_solvers` is how many solvers run on the server that are not this
    project's (a run left behind by an earlier session, or one started
    outside the server) and `other_solver_projects` the projects they belong
    to, where their command lines say; kill_other_solvers ends them.
    `busy_project` is the other project the server is building or running
    (`busy_with` says which), or null: it takes nothing for this project
    until that is done. `start_refusal` is why the server took up no run
    for the latest run_simulation, resume_simulation or
    resume_simulation_from, or null; it stays after `server_error` has
    moved on, until another start, a build, a new run or upload, or the
    end of the connection.

    `error` is the line the panel draws, empty when there is none. A
    port-in-use failure that a solver server of ours has since answered on
    is not drawn: `error` is empty then and the message is
    `superseded_error` (null otherwise).

    `server_response` counts frames as the solver does. `statistics` is the
    panel's Realtime or Average Statistics box (title and rows) and
    `scene_info` its Scene Info box, their frames as Blender frames, or null
    and empty when the panel draws none. `encode_progress` is the bar shown
    while Transfer or Run prepares the scene in Blender, or null. `traffic` is
    the transfer rate the panel's status line carries in parentheses while
    data moves to or from the server (such as "1.2 MB/s"), or null when it
    shows none. `frames_arriving` is true while frames from the server are on
    their way onto the objects: a Fetch All downloading or applying them, a
    run's frames downloading or waiting to be written, which goes on for a
    while after `current_status` has left Simulation Running (its last frames
    are fetched as it ends). A bake, a capture, Render Animation, Fetch All
    and a Resolve run are refused until it is false.
    """
    from ...core import encode_progress
    from ...ui.main_panel import displayed_scene_info, displayed_statistics
    from ...ui.solver_control_ops import SOLVER_OT_OpenSessionFolder

    response = com.response
    info = com.info
    error, superseded_error = _error_as_panel_shows()
    state = get_addon_data(bpy.context.scene).state
    statistics = displayed_statistics(response, state)
    encoding = None
    if encode_progress.is_active():
        done, total, label = encode_progress.snapshot()
        encoding = {"done": done, "total": total, "label": label}
    return {
        "server_running": com.is_server_running(),
        "server_response": response,
        "current_status": info.status.value,
        "progress": info.progress,
        "message": info.message,
        "error": error,
        "superseded_error": superseded_error,
        "server_error": info.server_error,
        "crash_kind": com.crash_kind,
        "exiting_refusal": com.exiting_refusal,
        "other_solvers": com.other_solvers,
        "other_solver_projects": list(com.other_solver_projects),
        "busy_project": com.busy_project or None,
        "busy_with": com.busy_with or None,
        "start_refusal": com.start_refusal or None,
        "violations": list(info.violations),
        "exemptions": list(info.exemptions),
        "session_folder": SOLVER_OT_OpenSessionFolder.session_path() or None,
        "kill_report": _kill_report(com.last_kill_report),
        "statistics": (
            None if statistics is None
            else {"title": statistics[0], "rows": statistics[1]}
        ),
        "scene_info": displayed_scene_info(response, state),
        "encode_progress": encoding,
        "traffic": info.traffic or None,
        "frames_arriving": com.frames_arriving(),
    }


@connection_handler
def update_remote_status():
    """Update remote server status.

    Refused while no server runs, and while another operation is in flight,
    as the panel's Update Status button is. During a build the status is
    refreshed several times a second by itself, so nothing is sent then (the
    button only redraws) and get_remote_status already has the latest.
    """
    if not com.is_server_running():
        raise MCPError(
            "Cannot update the status: the server is not running "
            "(start_remote_server first)"
        )
    if com.info.status == RemoteStatus.BUILDING:
        return "A build is going on, which refreshes the status by itself"
    services.update_status()
    return "Status update initiated"


@mcp_handler
def get_connection_info():
    """Get detailed connection information.

    `project_info` holds `project_name` (the panel's) and
    `connected_project_name` (the project the open connection works on, null
    while disconnected).

    `jupyter` is the JupyterLab section: its Port, the notebook last exported
    from this scene (`last_export`) and where the Open URL button would open
    it (`url`), both null before an export. `last_export_server` names the
    server that wrote that notebook (null when none is recorded); the notebook
    lives there, so delete_jupyter_notebook is refused over another
    connection. Reading it writes no notebook.

    `connection_status.type` names the connection in play: "ssh",
    "docker_over_ssh", "docker_local", "linux_native", "win_native" or
    "mac_native", and "unknown" while there is none. While connected,
    `ssh_config` and `docker_config` describe that connection only, so both
    are empty for a native one (get_connection_settings reports every stored
    field). While disconnected they show what the scene holds.

    For the two SSH Command types the connection is described by the command:
    `ssh_config.host`, `port`, `username`, `key_path` and `proxy_jump` are
    what it names, and one it does not name is left out. A command that does
    not parse is reported as `ssh_config.ssh_command_error`.

    The connect tools and start_remote_server return once the attempt has
    started. Poll this until `connection_status.connected` is true (and
    `server_running` after a start), or until `connection_status.error` names
    why the attempt failed or the connection was lost: that is the line the
    panel draws under the connection status, empty when there is none, and it
    is kept after a failed attempt or a lost connection (get_remote_status,
    which refuses while nothing is connected, cannot report it) until the
    next connection attempt.

    `connection_status.error` is empty while the panel draws none. A
    port-in-use failure that a solver server of ours has since answered on
    (the connect attached to it, or it was started meanwhile) is not drawn,
    so `error` is empty then and the message is `superseded_error` (null
    otherwise, and in get_remote_status too): the earlier attempt did fail,
    and what the port holds now is ours, so connect again to attach to it. A
    client waiting for a failed connect reads `error`; one that finds
    `connected` false with `superseded_error` set is not looking at a
    failure that stands.

    `force_terminate` is the Force Terminate Process row the Connection box
    draws under a failure whose way out is force_terminate_server:
    `offered` says whether the panel draws it now, and while it does,
    `port_status` is its status line (a solver server, another program or
    nothing on the port, or why the port cannot be checked from here) and
    `listener` the loopback verdict behind it for a local server type
    ("ours", "foreign" or "free"; null for a remote type). Both are null
    while the row is not drawn.

    `mcp_server` describes the server answering this call: `port` and
    `listening`, the addresses it answers on (127.0.0.1 and, where the host
    has IPv6, [::1] on the same port, so `localhost` works whichever family a
    client resolves it to). `ipv6_note` is null when IPv6 is served and
    otherwise says why only IPv4 is (a client resolving localhost to ::1
    cannot connect then).
    """
    from ..mcp_server import get_mcp_server

    scene = bpy.context.scene
    ssh_state = get_addon_data(scene).ssh_state
    state = get_addon_data(scene).state
    connection = com.connection
    info = com.info
    error, superseded_error = _error_as_panel_shows()

    # Determine connection type in snake_case
    connection_type = "unknown"
    if connection.type == "ssh":
        connection_type = "docker_over_ssh" if connection.container else "ssh"
    elif connection.type == "docker":
        connection_type = "docker_local"
    elif connection.type:
        connection_type = connection.type  # a native backend's own tag
    # A connection in play is described by itself, not by whatever other
    # kinds' fields the scene also holds.
    in_play = connection.type

    # Build SSH configuration info - show if there's any SSH config set
    ssh_config = {}
    show_ssh = in_play == "ssh" or (
        not in_play
        and (
            ssh_state.server_type in ["CUSTOM", "DOCKER_SSH", "DOCKER_SSH_COMMAND"]
            or bool(ssh_state.host)
        )
    )
    if show_ssh:
        # The command types connect with what the command names. The host,
        # port, user, key and jump fields are not drawn for them, and hold
        # whatever another type last left there.
        command_type = ssh_state.server_type in ["COMMAND", "DOCKER_SSH_COMMAND"]
        target = ssh_state
        if command_type:
            target = None
            if ssh_state.command:
                ssh_config["ssh_command"] = ssh_state.command
                try:
                    target = parse_ssh_command(ssh_state.command)
                except ValueError as exc:
                    ssh_config["ssh_command_error"] = str(exc)
        # Only include non-empty values
        if target is not None:
            for key in ("host", "port", "username", "key_path", "proxy_jump"):
                value = getattr(target, key)
                if value:
                    ssh_config[key] = value

        # Use the correct remote path based on server type
        if ssh_state.server_type in ["CUSTOM", "COMMAND"]:
            # Pure SSH connections use ssh_remote_path
            if ssh_state.ssh_remote_path:
                ssh_config["remote_path"] = ssh_state.ssh_remote_path
        else:
            # Docker over SSH connections use docker_path
            if ssh_state.docker_path:
                ssh_config["remote_path"] = ssh_state.docker_path

    # Build Docker configuration info - show if there's any Docker config set
    docker_config = {}
    show_docker = (
        in_play == "docker" or bool(connection.container)
        if in_play
        else ssh_state.server_type in ["DOCKER", "DOCKER_SSH", "DOCKER_SSH_COMMAND"]
        or bool(ssh_state.container)
    )
    if show_docker:
        container_name = connection.container or ssh_state.container
        if container_name:
            docker_config["container"] = container_name
        if ssh_state.docker_path:
            docker_config["docker_path"] = ssh_state.docker_path

    # Build project info. The connection can still be on another project than
    # the panel's name while that one has work in flight.
    project_info = {
        "project_name": state.project_name,
        "connected_project_name": com.project_name if com.is_connected() else None,
    }

    # Build connection status
    connection_status = {
        "connected": com.is_connected(),
        "server_running": connection.server_running,
        "type": connection_type,
        "current_directory": connection.current_directory,
        "status": info.status.value,
        "error": error,
        "superseded_error": superseded_error,
    }

    from ...ui.connection_ops import force_terminate_note
    from ...ui.jupyter_ops import notebook_url
    from ...ui.main_panel import force_terminate_row_drawn

    force_terminate = {"offered": False, "port_status": None, "listener": None}
    if force_terminate_row_drawn(ssh_state):
        _icon, line, values, listener = force_terminate_note(ssh_state)
        force_terminate = {
            "offered": True,
            "port_status": line.format(**values),
            "listener": listener,
        }

    return {
        "ssh_config": ssh_config,
        "docker_config": docker_config,
        "project_info": project_info,
        "connection_status": connection_status,
        "jupyter": {
            "port": state.jupyter_port,
            "last_export": state.jupyter_last_export.strip() or None,
            "last_export_server": state.jupyter_last_export_server or None,
            "url": notebook_url(bpy.context) or None,
        },
        "force_terminate": force_terminate,
        "mcp_server": {
            "port": get_mcp_server().port,
            "listening": get_mcp_server().listening_on(),
            "ipv6_note": get_mcp_server().ipv6_note,
        },
    }


# ---------------------------------------------------------------------------
# Solver GPU selection
# ---------------------------------------------------------------------------


@mcp_handler
def list_solver_gpus():
    """List the GPUs on the solver host, and which one is selected.

    The list is a cache filled by `refresh_solver_gpus`, which reads it from
    the solver host over the active connection. Before the first refresh the
    list is empty, which reports as `probed: false` rather than as a host with
    no GPUs.

    A selection is stored as both an index and a stable UUID, and the UUID
    wins: a .blend saved against one host and opened against another must not
    silently resolve to a different physical device. `selected_index` is -1
    and `selected_uuid` and `selected_name` are null for Automatic;
    `selected_name` is also null while the selected device is not in the
    list. `probe_error` is the error the last refresh reported, or null.

    `confirmation` is the line the panel draws under the GPU picker about
    the server it reached, each entry a `level` ("error" or "info") and its
    `text`: that the solver is on another GPU than the one selected, that the
    server resolved no CUDA device, or that it does not report its GPU. It is
    empty when the server is on the selected GPU (or Automatic), for a server
    not on CUDA, and while the panel draws no GPU picker (no connection, a
    CPU device, or macOS native).
    """
    from ...core import gpu_devices
    from ...ui.dynamics.status_notes import note_dict
    from ...ui.main_panel import gpu_confirmation_lines, gpu_section_drawn

    props = get_addon_data(bpy.context.scene).ssh_state
    devices = gpu_devices.cached_gpu_devices()
    selected = gpu_devices.selected_device(
        props.solver_gpu_index, props.solver_gpu_uuid, devices
    )
    return {
        "probed": gpu_devices.has_probed(),
        "probe_error": gpu_devices.gpu_probe_error() or None,
        "devices": [
            {"index": device.index, "uuid": device.uuid, "name": device.name}
            for device in devices
        ],
        "selected_index": props.solver_gpu_index,
        "selected_uuid": props.solver_gpu_uuid or None,
        "selected_name": selected.name if selected else None,
        "confirmation": (
            [note_dict(line) for line in gpu_confirmation_lines(props)]
            if gpu_section_drawn(props) else []
        ),
    }


@connection_handler
def refresh_solver_gpus():
    """Re-read the GPU list from the solver host.

    Requires an active connection: the list is produced by a command run on
    the host, so there is nowhere to read it from otherwise. The refreshed
    list is available from `list_solver_gpus`.
    """
    com.refresh_solver_host_gpus()
    return "Solver GPU list refresh requested"


@mcp_handler
def set_solver_gpu(uuid: Optional[str] = None, index: Optional[int] = None):
    """Choose which GPU on the solver host runs the simulation.

    Pass `uuid` to name a device stably, which is what the add-on stores and
    prefers. `index` alone selects by CUDA index and is only reliable while
    the host's device set does not change. Passing neither, or index -1
    alone, clears the selection back to automatic, which sets no
    CUDA_VISIBLE_DEVICES and reports a selected_index of -1. A uuid beside
    index -1 is refused, since the two name opposite things, and spaces around
    a uuid are not part of it.

    The choice is read at Start Server, so it is refused while a server is
    running or starting, as the panel disables the picker then. Picking a
    device is also refused where the panel shows no picker because no run
    would use it: Compute Device CPU, and the macOS Native type, which runs on
    the system's Metal device. Clearing to automatic stays open there.

    The selection is validated against the cached device list when one has
    been probed; with no list there is no evidence to contradict the request,
    so it is honored as given.

    Args:
        uuid: Stable device UUID, from list_solver_gpus
        index: CUDA device index, used when no uuid is given; -1 is automatic
    """
    from ...core import gpu_devices
    from ...core.connection import DEVICE_CPU

    _, props = _get_connection_state()

    # The panel disables the picker while a server is up: the choice is read
    # at Start Server, so a change now would reach no run until the server is
    # stopped and started again.
    if com.is_server_running() or com.is_server_launching():
        raise MCPError(
            "Cannot change the solver GPU while the server is running: it is "
            "read at Start Server. Stop the server, choose, then start it."
        )

    if uuid is not None and not uuid.strip():
        raise MCPError(
            "uuid is empty; leave both uuid and index out to select automatically"
        )
    if uuid is not None:
        # A UUID is matched exactly, at the pick below and at Start Server, so
        # one stored with the spaces it was typed with would match no device
        # for ever and be reported as a selection the host cannot satisfy.
        uuid = uuid.strip()
        if index == gpu_devices.AUTOMATIC:
            raise MCPError(
                "index -1 is automatic and uuid names one device: pass one of "
                "them (the uuid wins when both are given, so -1 beside it "
                "would be stored as a device that has no index)"
            )
    # index -1 is automatic itself, the stored value of a cleared selection,
    # so it is the clear and not a device to pick: refused where a pick is.
    if uuid is None and (index is None or index == gpu_devices.AUTOMATIC):
        # AUTOMATIC (-1) sets no CUDA_VISIBLE_DEVICES. Index 0 is the first
        # GPU, a choice of one device rather than no choice.
        props.solver_gpu_index = gpu_devices.AUTOMATIC
        props.solver_gpu_uuid = ""
        return {"message": "Solver GPU selection cleared to automatic"}

    if props.server_type == "MAC_NATIVE" or props.native_device == DEVICE_CPU:
        raise MCPError(
            "No run would use a chosen GPU: "
            + ("the macOS Native solver runs on the system's Metal device"
               if props.server_type == "MAC_NATIVE" else
               "Compute Device is CPU (set_connection_settings native_device "
               "GPU first)")
        )

    if uuid is not None:
        device = gpu_devices.find_device_by_uuid(uuid)
        if device is None and gpu_devices.has_probed():
            raise MCPError(
                f"No GPU with uuid {uuid!r} on the solver host. "
                "Call refresh_solver_gpus, then list_solver_gpus."
            )
        resolved_index = device.index if device else (index if index is not None else 0)
        props.solver_gpu_index = resolved_index
        props.solver_gpu_uuid = uuid
    else:
        try:
            gpu_devices.validate_selection(index)
        except Exception as exc:
            raise MCPError(str(exc)) from exc
        device = gpu_devices.find_device(index)
        props.solver_gpu_index = index
        props.solver_gpu_uuid = device.uuid if device else ""

    return {
        "message": "Solver GPU selected",
        "selected_index": props.solver_gpu_index,
        "selected_uuid": props.solver_gpu_uuid or None,
    }


# ---------------------------------------------------------------------------
# Connection settings
# ---------------------------------------------------------------------------

# The connection's settings are every property of the scene's SSHState, read
# off its registration, except these, which another tool owns.
_CONNECTION_SETTINGS_ELSEWHERE = {
    # Every PropertyGroup carries one; it names nothing the connection uses.
    "name": None,
    # A connection profile file and its selected entry: list_profiles,
    # load_profile, save_profile and clear_profile_path with kind CONNECTION.
    "profile_path": "load_profile",
    "profile_selection": "load_profile",
    # The GPU on the solver host: list_solver_gpus and set_solver_gpu, which
    # validate the choice against the host's device list.
    "solver_gpu": "set_solver_gpu",
    "solver_gpu_index": "set_solver_gpu",
    "solver_gpu_uuid": "set_solver_gpu",
}

# The panel keeps these two editable while connected, outside the column a
# connection disables: the idle stop is applied at Start Server and the ping
# interval at once, by the property's own update.
_LIVE_CONNECTION_SETTINGS = ("server_idle_timeout", "ping_interval")

# Read when the server is spawned: editable offline, and on an SSH or Docker
# connection until a server is running. A native connection settles them when
# it is made, and its Start Server does not read them again.
_SERVER_START_SETTINGS = ("native_device", "native_gpu_backend")


def _native_connection() -> bool:
    """Whether the connection up is one of the natives."""
    return com.is_connected() and com.connection.type in NATIVE_BACKENDS


def _connection_settings(props) -> dict:
    """``{name: RNA property}`` of every connection setting this surface owns."""
    return {
        prop.identifier: prop
        for prop in props.bl_rna.properties
        if prop.identifier not in _CONNECTION_SETTINGS_ELSEWHERE
        and prop.identifier != "rna_type"
        and not prop.is_readonly
    }


def _connection_setting_lock(name: str) -> str | None:
    """Why the panel would not let *name* be changed right now, or None."""
    if name in _LIVE_CONNECTION_SETTINGS:
        return None
    if name in _SERVER_START_SETTINGS:
        if com.is_server_running() or com.is_server_launching():
            return (
                "it is read when the server starts, and a server is running; "
                "stop it first"
            )
        if com.is_connected() and not _native_connection():
            return None
    if com.is_connected():
        return "the connection is up; disconnect first"
    if com.is_connecting():
        return "a connection is being established"
    return None


def _setting_warnings(props) -> list[str]:
    """What the panel warns about the connection settings as they stand."""
    from ...core.connection import idle_stop_in_force, ping_outlasts_idle_stop
    from ...core import utils

    from ...ui.connection_ops import path_warnings
    from ...ui.main_panel import name_warning

    # The lines under the path fields and the Project Name field.
    warnings = path_warnings(props)
    name = get_addon_data(bpy.context.scene).state.project_name
    named = name_warning(name)
    if named is not None:
        warnings.append(named)
    response = com.response
    running = com.is_server_running()
    try:
        idle = idle_stop_in_force(props.server_idle_timeout, response,
                                  server_running=running)
    except ValueError as exc:
        warnings.append(str(exc))
        idle = None
    if idle is not None and ping_outlasts_idle_stop(idle, props.ping_interval):
        source = ("the connected server's idle stop"
                  if running and "idle_timeout_s" in response else "server_idle_timeout")
        warnings.append(
            f"ping_interval ({props.ping_interval} s) is not shorter than "
            f"{source} ({idle} s): a server "
            "would stop while Blender is connected, and Start Server refuses "
            "this pair"
        )
    if props.server_type == "WIN_NATIVE" and not utils.windows_long_paths_enabled():
        reached = utils.windows_path_too_long(
            utils.resolve_local_path(props.win_native_path), name)
        if reached is not None:
            warnings.append(
                f"win_native_path is too long: cache files reach {reached} "
                f"characters (Windows limit {utils.WINDOWS_MAX_PATH}). Use a "
                "shorter solver path, or enable Windows long paths"
            )
    return warnings


@mcp_handler
def get_connection_settings():
    """Report every connection setting the panel holds, with its value.

    These are the settings of the Backend Communicator panel: the server
    type, the host, user, key, ports, paths and container of each type, the
    jump host, the Compute Device and GPU Backend, the idle stop and the ping
    interval. Each entry carries the current value, the add-on default, its
    description and its limits (min and max for a number, the accepted
    identifiers for an enum), the limits set_connection_settings holds a
    write to, and "editable", false with "locked_because" when the panel
    would not let it change now (most settings while connected, Compute
    Device and GPU Backend while a server runs or a native connection is
    up).

    `warnings` are the warning lines the panel draws about the settings as
    they stand: a path field of the server type in play holding a character a
    path cannot (which Connect refuses), a Project Name with a space or a
    special character, a Ping Interval not shorter than the idle stop, and on
    Windows a Windows Native solver path too long for the cache files of this
    project.

    The solver GPU is set with set_solver_gpu, and a connection profile with
    the profile tools; neither is listed here.
    """
    _, props = _get_connection_state()
    from ..rna_bindings import property_report

    settings = {}
    for name, prop in sorted(_connection_settings(props).items()):
        report = property_report(props, prop)
        if report is None:
            continue
        reason = _connection_setting_lock(name)
        report["editable"] = reason is None
        if reason is not None:
            report["locked_because"] = reason
        settings[name] = report
    return {
        "settings": settings,
        "setting_count": len(settings),
        "warnings": _setting_warnings(props),
    }


@mcp_handler
def set_connection_settings(settings: dict):
    """Set connection settings, as the Backend Communicator panel does.

    Takes any of the settings get_connection_settings reports, by name, and
    writes them without connecting; connect then uses them. Compute Device
    (native_device, "GPU" or "CPU") and GPU Backend are set here as well as
    by the `device` and `gpu_backend` arguments of the native connect tools
    and start_remote_server. This is the one tool that sets the command of
    the SSH Command types, the idle stop (server_idle_timeout, in seconds, 0
    for never, applied at Start Server) and the ping interval.

    A call is refused, writing nothing, when it names a setting that does not
    exist, gives a value of the wrong type, a number outside its limits or an
    identifier the enum does not offer, or changes a setting the panel would
    not let change now: the connection fields while connected or connecting,
    Compute Device and GPU Backend while a server runs or a native
    connection is up. A value the panel warns about (get_connection_settings
    `warnings`) is written and reported under "warnings": a ping interval not
    shorter than the idle stop is one, which Start Server refuses.

    An enum value is read as in every enum argument: the identifier, or its
    letters in another case or with spaces around them.

    Args:
        settings: Dict of setting name -> value.
    """
    from ..rna_bindings import (
        canonical_property_value,
        offered_enum_identifiers,
        value_refusal,
    )

    if not settings:
        raise MCPError("settings cannot be empty")
    _, props = _get_connection_state()
    known = _connection_settings(props)
    settings = {
        name: canonical_property_value(known[name], value) if name in known else value
        for name, value in settings.items()
    }
    # JSON does not tell 22.0 from 22, so a whole number sent as a float is
    # that integer, as it is for every integer argument of every tool.
    settings = {
        name: int(value)
        if name in known and known[name].type == "INT"
        and type(value) is float and value.is_integer() else value
        for name, value in settings.items()
    }
    unknown = sorted(name for name in settings if name not in known)
    if unknown:
        owned = sorted(
            name for name in unknown if _CONNECTION_SETTINGS_ELSEWHERE.get(name)
        )
        hint = "".join(
            f" {name} is set with {_CONNECTION_SETTINGS_ELSEWHERE[name]}."
            for name in owned
        )
        raise MCPError(
            f"No connection setting {', '.join(unknown)}.{hint} The settings "
            f"are: {', '.join(sorted(known))}."
        )

    expected = {"BOOLEAN": (bool,), "INT": (int,), "FLOAT": (int, float),
                "STRING": (str,), "ENUM": (str,)}
    for name, value in settings.items():
        prop = known[name]
        kinds = expected.get(prop.type, ())
        if isinstance(value, bool) and prop.type != "BOOLEAN":
            kinds = ()
        if not isinstance(value, kinds):
            raise MCPError(
                f"{name} takes a {prop.type.lower()}, got {value!r}"
            )
        refusal = value_refusal(prop, name, value)
        if refusal is not None:
            raise MCPError(refusal)
        if prop.type == "ENUM":
            offered = offered_enum_identifiers(prop)
            if value not in offered:
                raise MCPError(
                    f"{name} accepts {', '.join(offered)}, got {value!r}"
                )
        reason = _connection_setting_lock(name)
        if reason is not None:
            raise MCPError(f"Cannot change {name}: {reason}")

    # The type first, so a path or port written beside it lands on the type
    # it belongs to whatever order the caller gave.
    for name in sorted(settings, key=lambda n: n != "server_type"):
        setattr(props, name, settings[name])

    warnings = _setting_warnings(props)
    return {
        "message": f"Updated {len(settings)} connection settings",
        "settings": {name: getattr(props, name) for name in sorted(settings)},
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Solver builds and the server process
# ---------------------------------------------------------------------------


def _kill_report(report) -> dict | None:
    """A ``KillReport`` as JSON, or None when there is none."""
    if report is None:
        return None
    return {
        "where": report.where,
        "port": report.port,
        "killed": list(report.killed),
        "survivors": list(report.survivors),
        "error": report.error or None,
        "checked": report.checked,
        "nothing_found": report.nothing_found,
        "description": report.describe(),
    }


@mcp_handler
def list_solver_builds():
    """List the solver builds the connection can run, per Compute Device.

    The Compute Device (GPU or CPU) and, where a root holds more than one GPU
    build, the GPU Backend choose which build directory the server comes
    from. This answers what the Compute Device and GPU Backend rows of the
    connection panel answer, from the same resolvers, for the server type the
    scene is set to.

    A native type (LINUX_NATIVE, WIN_NATIVE, MAC_NATIVE) is answered from this
    machine's disk under the type's Solver Path, which is resolved to its
    root as Connect resolves it. A remote type (SSH or Docker) is answered
    from the listing the solver host gave when the connection was made, so
    it needs a connection; refresh_solver_gpus asks the host again.

    `builds` maps GPU and CPU to the server that device would run, or null
    when the root holds none; `gpu_backends` maps each GPU build's backend
    (cuda, rocm, metal; "" for an unmarked one) to its server. `device` and
    `gpu_backend` are the scene's selection, and `selection_refused` is the
    refusal Connect or Start Server would give it, or null.
    """
    from ...core import remote_builds
    from ...core.connection import (
        DEVICE_CPU,
        DEVICE_GPU,
        native_path_check,
        native_resolvers,
        remote_gpu_builds,
        remote_not_found_message,
        remote_server_binary,
    )
    from ...core.utils import resolve_local_path
    from ...ui.connection_ops import (
        NATIVE_PATH_FIELDS,
        REMOTE_SERVER_TYPES,
        SERVER_TYPE_BACKENDS,
    )

    props = get_addon_data(bpy.context.scene).ssh_state
    server_type = props.server_type
    device, gpu_backend = props.native_device, props.native_gpu_backend
    answer = {
        "server_type": server_type,
        "device": device,
        "gpu_backend": gpu_backend,
    }
    if server_type in NATIVE_PATH_FIELDS:
        backend_type = SERVER_TYPE_BACKENDS[server_type]
        resolver, _, builds, resolve_root = native_resolvers(backend_type)
        path = resolve_local_path(getattr(props, NATIVE_PATH_FIELDS[server_type]) or "")
        path = trim_root(path)
        root = (resolve_root(path) or path) if path else ""
        if not root:
            raise MCPError(
                f"The {server_type} Solver Path is empty; set it with "
                f"connect_{backend_type}, which takes the path"
            )
        answer.update({
            "location": "local",
            "root": root,
            "probed": True,
            "probe_error": None,
            "builds": {d: resolver(root, d) for d in (DEVICE_GPU, DEVICE_CPU)},
            "gpu_backends": dict(builds(root)),
            "selection_refused": native_path_check(backend_type, root, device, gpu_backend),
        })
        return answer
    if server_type not in REMOTE_SERVER_TYPES:
        raise MCPError(f"Server type {server_type} has no solver builds to list")
    if not com.is_connected():
        raise MCPError(
            "A remote solver host is asked which builds it holds when the "
            "connection is made; connect first"
        )
    error = remote_builds.probe_error() or None
    probed = remote_builds.has_probed()
    root = remote_builds.probed_root() if probed else None
    listing = remote_builds.cached_builds() if probed else None
    answer.update({
        "location": "remote",
        "root": root,
        "probed": probed,
        "probe_error": error,
        "builds": (
            {d: remote_server_binary(root, listing, d) for d in (DEVICE_GPU, DEVICE_CPU)}
            if probed and error is None else None
        ),
        "gpu_backends": (dict(remote_gpu_builds(root, listing))
                         if probed and error is None else None),
        # A failed listing is the refusal Start Server gives (it names the
        # probe's failure), not "no solver under ''" judged on an empty one.
        "selection_refused": (
            error if error is not None
            else remote_not_found_message(root, listing, device, gpu_backend)
            if probed else None
        ),
    })
    return answer


@mcp_handler
def force_terminate_server():
    """End the ppf-cts-server process on the configured port, whether or not
    this add-on started it.

    This is the Force Terminate Process button. Not connected, with a native
    server type, the process listening on the loopback port is killed at
    once and the connection state is reset as disconnect resets it, which
    clears a native Connect refused because a server from an earlier session
    still holds the port; the result carries `kill_report`. Connected, with
    any server type, the kill goes through the connection as Stop Server's
    does and the connection stays up; it returns once the kill has started,
    and get_remote_status reports `server_running`, the `kill_report` and,
    when the kill could not tell or left the server running, `error`. Not
    connected, such a kill fails this call.

    Only the server is ended: as with stop_remote_server, a simulation running
    on a Linux or macOS solver host goes on, and the next server started
    there reports it again.

    Refused while a transfer, a connection attempt, a server start or stop,
    or another abortable operation is in progress, and for a remote server
    type with no connection to act through.
    """
    from ...ui.connection_ops import force_terminate_refusal, terminate_local_server

    reason = force_terminate_refusal(bpy.context)
    if reason is not None:
        raise MCPError(f"Cannot force terminate the server: {reason}")
    if com.is_connected():
        # The button's own path: the kill runs on the worker thread, and the
        # operator's modal reports the outcome in the panel when it lands.
        status = bpy.ops.solver.force_terminate_port()
        if "CANCELLED" in status:
            raise MCPError(
                "Cannot force terminate the server: the connection is busy, "
                "try again"
            )
        return {
            "message": "Server kill initiated through the connection",
            "connected": True,
        }
    report = terminate_local_server(bpy.context)
    # What the connected kill reports as an error: the port could not be
    # inspected, or the server is still there.
    if not report.checked or report.survivors or report.error:
        raise MCPError(
            f"The server was not ended: {report.describe()} (the connection "
            "state was reset, as disconnect resets it)"
        )
    return {
        "message": report.describe(),
        "connected": False,
        "kill_report": _kill_report(report),
    }
