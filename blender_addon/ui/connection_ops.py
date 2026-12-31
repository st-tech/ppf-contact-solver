# File: connection_ops.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# SSH/Docker/Local connection operators.

import sys
import time

import bpy  # pyright: ignore
from ..i18n.text import iface_, join
from bpy.props import StringProperty  # pyright: ignore
from bpy.types import Operator  # pyright: ignore

from ..core.async_op import AsyncOperator
from ..core.client import RemoteStatus
from ..core.client import communicator as com
from ..core import remote_builds
from ..core.module import module_exists
from ..core.ssh_command import parse_ssh_command
from ..core.utils import (
    attach_modal,
    find_invalid_name_char,
    find_unusable_path_char,
    find_unusable_solver_root_char,
    get_timer_wait_time,
    redraw_all_areas,
    resolve_local_path,
)
from ..models.groups import get_addon_data
from .profile_selection import bind_saved, choose, reload_selected
from ..core.availability import not_taken_up, refuse_when_unavailable

# WHAT EACH REMOTE CONNECTION TYPE NEEDS BEFORE CONNECT CAN START IT, in the
# order a refusal names them: a field that must not be empty, a path that must
# hold only what its filesystem allows (a directory on the POSIX solver host,
# or the SSH key on this machine), and a module the transport imports. Every
# remote command quotes the path (`core.remote_shell`), so a space or a shell
# metacharacter in it is carried rather than refused.
#
# DOCKER takes no SSH key. Local Docker reaches the daemon over the Docker
# socket, so no key takes part in the connection and the panel does not draw
# the SSH Key field in this mode. Gating the button on that field made it
# unpressable for a reason nothing on screen could explain: the default key
# path is derived from the user's home directory, so a Windows account whose
# name holds a space put a space in it, and the shell-safety test rejected a
# value the user could neither see nor edit here.
_CONNECT_REQUIREMENTS = {
    "COMMAND": (
        ("nonempty", "command"), ("remote_path", "ssh_remote_path"), ("module", "paramiko"),
    ),
    "CUSTOM": (
        ("nonempty", "host"), ("local_path", "key_path"), ("remote_path", "ssh_remote_path"),
        ("module", "paramiko"),
    ),
    "DOCKER": (
        ("nonempty", "container"), ("container_path", "docker_path"), ("module", "docker"),
    ),
    "DOCKER_SSH": (
        ("nonempty", "host"), ("nonempty", "container"), ("local_path", "key_path"),
        ("container_path", "docker_path"), ("module", "paramiko"),
    ),
    "DOCKER_SSH_COMMAND": (
        ("nonempty", "command"), ("nonempty", "container"),
        ("container_path", "docker_path"), ("module", "paramiko"),
    ),
}

# The MCP tool that installs each module a transport imports, which is what a
# refusal for a missing one tells the caller to run.
_MODULE_INSTALLERS = {"paramiko": "install_paramiko", "docker": "install_docker"}


def _names_windows_path(rule: str, kind: str) -> bool:
    """Whether a path checked under *rule* names a Windows directory.

    A remote path is on the solver host, which is POSIX. The SSH key and a
    native root are on this machine, and only the Windows Native root and a
    key on a Windows client are Windows paths.
    """
    if rule in ("remote_path", "container_path"):
        return False
    if rule == "native_path":
        return kind == "WIN_NATIVE"
    return sys.platform == "win32"


# `docker exec -w` and the Docker API take the directory verbatim, with no shell
# to expand "~" or to resolve a relative path.
CONTAINER_PATH_NOT_ABSOLUTE = "Container Path must start with '/' ('~' is not expanded)"


def path_warnings(props) -> list[str]:
    """The ``Path cannot contain ...`` lines the Connection box draws under
    the path fields of the server type in play, in English.

    The same rule as the Connect gate (``_CONNECT_REQUIREMENTS`` and
    ``find_unusable_path_char``), over the same fields the gate checks, so the
    warning, the gate and a caller reading the settings cannot disagree. Each
    line names its field.
    """
    kind = props.server_type
    if kind in NATIVE_PATH_FIELDS:
        checks = (("native_path", NATIVE_PATH_FIELDS[kind]),)
    else:
        checks = tuple(
            (rule, what) for rule, what in _CONNECT_REQUIREMENTS.get(kind, ())
            if rule in ("local_path", "remote_path", "container_path")
        )
    lines = []
    for rule, what in checks:
        check = (find_unusable_solver_root_char if rule == "native_path"
                 else find_unusable_path_char)
        ch = check(getattr(props, what), windows=_names_windows_path(rule, kind))
        if ch is not None:
            lines.append(f"{what}: Path cannot contain {ch!r}")
        elif rule == "container_path" and not getattr(props, what).startswith("/"):
            lines.append(f"{what}: {CONTAINER_PATH_NOT_ABSOLUTE}")
    return lines


def connect_refusal(context) -> str | None:
    """Why Connect cannot start a connection now, or ``None`` when it can.

    ONE ANSWER FOR THE BUTTON AND FOR EVERY CALLER THAT PRESSES IT: the
    Connect operator's ``poll`` is ``connect_refusal(context) is None``, and
    the MCP connect tools raise the returned reason. A poll that answers only
    False tells a caller nothing it can act on, and Blender reports the call
    as "context is incorrect", which names no field and no missing module.
    """
    # A SECOND REQUEST WHILE ONE IS HANDSHAKING CHANGES NOTHING, because the
    # reducer accepts a connect only from the offline phase. Refusing it here
    # keeps a click that would start a modal watching an attempt it did not
    # start from being possible at all.
    if com.is_connecting():
        return "an earlier connection attempt is still connecting"
    if com.is_connected():
        return "already connected"
    root = get_addon_data(context.scene)
    props = root.ssh_state
    name = root.state.project_name
    if name.strip() == "":
        return "the project name is empty"
    bad = find_invalid_name_char(name)
    if bad is not None:
        return (
            f"the project name contains {bad!r}; a project name holds only "
            "letters, digits, '.', '-' and '_'"
        )
    kind = props.server_type
    if kind in NATIVE_PATH_FIELDS:
        # A NATIVE ROOT IS A DIRECTORY ON THIS MACHINE, held to what its
        # filesystem allows and nothing more. It is an os.path.join base and a
        # Popen argv element here, and the session launcher the server writes
        # for each solve quotes it (`scripts.rs`), so a space, `(`, `&` or `%`
        # in it is ordinary.
        field = NATIVE_PATH_FIELDS[kind]
        checks = (("nonempty", field), ("native_path", field))
    else:
        checks = _CONNECT_REQUIREMENTS.get(kind)
        if checks is None:
            return f"the connection type {kind!r} is not one Connect can start"
    for rule, what in checks:
        if rule == "module":
            if not module_exists([what]):
                return (
                    f"{what} is not installed in Blender's Python, and this "
                    f"connection type needs it; install it with "
                    f"{_MODULE_INSTALLERS[what]} (the connection panel's "
                    "install button)"
                )
            continue
        value = getattr(props, what)
        label = props.bl_rna.properties[what].name
        if rule == "nonempty":
            if value.strip() == "":
                return f"{label} is empty"
            continue
        check = (find_unusable_solver_root_char if rule == "native_path"
                 else find_unusable_path_char)
        ch = check(value, windows=_names_windows_path(rule, kind))
        if ch is not None:
            return f"{label} contains {ch!r}, which a path here cannot hold"
        if rule == "container_path" and not value.startswith("/"):
            return CONTAINER_PATH_NOT_ABSOLUTE
    return None


# THE CONNECTION TYPES WHOSE SERVER RUNS ON THIS MACHINE, mapped to the property
# holding the folder it runs from.
#
# One per platform, because a solver root is a path on THIS machine and the
# three platforms spell and pick one differently; the artist sees one "Solver
# Path" field either way, since only their own platform's type is usable.
#
# ONE MAP, SO THE PANEL, THE CONNECT GATE AND THE FORCE-TERMINATE BUTTON CANNOT
# DISAGREE. A list of native types in each of them is a place a type can be
# added to two of the three, and that gap is silent: the gate simply returns
# None, which reads as "cannot connect" with no reason given, and the button
# simply hides.
NATIVE_PATH_FIELDS = {
    "WIN_NATIVE": "win_native_path",
    "MAC_NATIVE": "mac_native_path",
    "LINUX_NATIVE": "linux_native_path",
}

# The backend each native connection type creates. The panel needs the backend's
# name to reach its resolvers, and the two spellings differ only in case and
# order, which is exactly the kind of thing that is worth writing down once
# rather than deriving with `.lower()` at four call sites.
SERVER_TYPE_BACKENDS = {
    "WIN_NATIVE": "win_native",
    "MAC_NATIVE": "mac_native",
    "LINUX_NATIVE": "linux_native",
}

# The connection types that reach a server on ANOTHER machine, which is where
# the solver builds have to be asked for rather than looked at.
REMOTE_SERVER_TYPES = (
    "CUSTOM",
    "COMMAND",
    "DOCKER",
    "DOCKER_SSH",
    "DOCKER_SSH_COMMAND",
)


def _refresh_ssh_panel_bridge():
    """Forward to main_panel.refresh_ssh_panel (the canonical implementation).

    This wrapper uses a lazy import to break a circular dependency:
    main_panel.py imports operator classes from connection_ops.py, so
    connection_ops.py cannot import from main_panel.py at module level.
    """
    from .main_panel import refresh_ssh_panel
    refresh_ssh_panel()


# [node] action.connect
# [feature] op:ssh.run_command
@refuse_when_unavailable
class REMOTE_OT_Connect(Operator):
    """Connect to the solver with the connection settings in this panel."""

    # This operator intentionally does NOT use AsyncOperator because its modal
    # covers only the handshake: it polls until the connection is up, fails, or
    # times out, then finishes. It must NOT stay alive for the connection's
    # lifetime. Blender skips its auto-save for as long as any modal operator
    # handler is attached to a window, re-arming the auto-save timer every 10 ms
    # instead of writing, so a modal held open across a working session leaves
    # the user with no recovery file at all. Watching for the disconnect and
    # refreshing the SSH panel need no modal context, since both only tag a
    # redraw, and run from the persistent tick in ``core.facade`` instead.

    bl_idname = "ssh.run_command"
    bl_label = "Connect"

    _timer = None
    _connection_established = False
    _start_time: float = 0.0
    timeout: float = 60.0

    def get_remote_path(self, props):
        """Return the solver directory for the selected connection type.

        The SSH and Docker paths name a directory on the SOLVER HOST, where the
        client's .blend location has no meaning, so they are returned verbatim.
        A native path names a directory on the machine Blender runs on and goes
        through ``resolve_local_path`` at its own call site instead, because the
        picker stores it in Blender's ``//``-relative notation whenever the
        .blend is saved and relative paths are enabled, and ``os.path`` cannot
        read that form.
        """
        if props.server_type in ["CUSTOM", "COMMAND"]:
            return props.ssh_remote_path
        else:
            return props.docker_path

    @classmethod
    def poll(cls, context):
        return connect_refusal(context) is None

    def _connect_ssh(self, **kwargs) -> bool:
        """Ask the facade for an SSH connection; report a bad jump spec.

        The jump chain is resolved before anything is dispatched, so a spec
        that names no host, or one whose hosts jump back to each other, is
        refused here with the reason rather than surfacing as a traceback from
        the operator.
        """
        try:
            com.connect_ssh(**kwargs)
        except ValueError as exc:
            self.report({"ERROR"}, str(exc))
            return False
        return True

    def execute(self, context):
        root = get_addon_data(context.scene)
        props = root.ssh_state
        com.set_project_name(root.state.project_name)
        if props.server_type == "COMMAND" or props.server_type == "DOCKER_SSH_COMMAND":
            try:
                parsed = parse_ssh_command(props.command)
            except ValueError as exc:
                self.report({"ERROR"}, str(exc))
                return {"CANCELLED"}
            if not parsed.host:
                # [feature] msg:REMOTE_OT_Connect.failed_to_parse_command_ensure_it
                self.report(
                    {"ERROR"},
                    iface_("Failed to parse command. Ensure it includes host."),
                )
                return {"CANCELLED"}
            container = props.container if "DOCKER" in props.server_type else None
            # The panel's own Proxy Jump field is not drawn for the command
            # backends, where -J is where a jump host belongs, so the command
            # is the only source here.
            if not self._connect_ssh(
                host=parsed.host,
                port=parsed.port,
                username=parsed.username,
                key_path=parsed.key_path,
                path=self.get_remote_path(props),
                container=container,
                server_port=props.docker_port,
                proxy_jump=parsed.proxy_jump,
                device=props.native_device,
                gpu_backend=props.native_gpu_backend,
            ):
                return {"CANCELLED"}
        elif props.server_type == "CUSTOM" or props.server_type == "DOCKER_SSH":
            container = props.container if "DOCKER" in props.server_type else None
            if not self._connect_ssh(
                host=props.host,
                # The field's default is unset, so ~/.ssh/config decides.
                port=None if props.port == 22 else props.port,
                username=props.username,
                key_path=props.key_path,
                path=self.get_remote_path(props),
                container=container,
                server_port=props.docker_port,
                proxy_jump=props.proxy_jump.strip(),
                device=props.native_device,
                gpu_backend=props.native_gpu_backend,
            ):
                return {"CANCELLED"}
        elif props.server_type == "DOCKER":
            com.connect_docker(
                props.container,
                self.get_remote_path(props),
                server_port=props.docker_port,
                device=props.native_device,
                gpu_backend=props.native_gpu_backend,
            )
        elif props.server_type == "WIN_NATIVE":
            win_path = resolve_local_path(props.win_native_path)
            if not win_path:
                # [feature] msg:REMOTE_OT_Connect.solver_path_is_not_set
                self.report({"ERROR"}, iface_("Solver path is not set"))
                return {"CANCELLED"}
            com.connect_win_native(
                win_path,
                props.docker_port,
                props.native_device,
                props.native_gpu_backend,
            )
        elif props.server_type == "MAC_NATIVE":
            mac_path = resolve_local_path(props.mac_native_path)
            if not mac_path:
                self.report({"ERROR"}, iface_("Solver path is not set"))
                return {"CANCELLED"}
            com.connect_mac_native(
                mac_path, props.docker_port, props.native_device
            )
        elif props.server_type == "LINUX_NATIVE":
            linux_path = resolve_local_path(props.linux_native_path)
            if not linux_path:
                self.report({"ERROR"}, iface_("Solver path is not set"))
                return {"CANCELLED"}
            com.connect_linux_native(
                linux_path,
                props.docker_port,
                props.native_device,
                props.native_gpu_backend,
            )

        self._connection_established = False
        self._start_time = time.time()
        self._attempt = com.connect_serial
        try:
            self._timer = attach_modal(self, context, get_timer_wait_time())
        except BaseException:
            # The attempt is started and nothing is left to watch it: it
            # stayed Connecting, and every later connect was refused.
            com.disconnect()
            raise
        return {"RUNNING_MODAL"}

    def _detach_timer(self, context):
        if self._timer:
            context.window_manager.event_timer_remove(self._timer)
            self._timer = None

    def cancel(self, context):
        self._detach_timer(context)

    def modal(self, context, event):
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        # A later attempt has its own watcher: this one's clock and its
        # disconnect are not that attempt's.
        if com.connect_serial != self._attempt:
            self._detach_timer(context)
            return {"CANCELLED"}
        # Check is_connected() before the cancel/timeout branches: a fast connect
        # (e.g. a native) can reach ONLINE before the first timer tick, which would
        # otherwise be misread as a cancellation since is_connecting() is False.
        if com.is_connected():
            self._connection_established = True
            warning = remote_builds.server_warning()
            if warning:
                self.report({"WARNING"}, warning)
            self._detach_timer(context)
            redraw_all_areas(context)
            return {"FINISHED"}
        # Detect cancellation (user canceled or connection failed). Reaching
        # here means the connection is not up, so the established flag can
        # only be False and does not need testing.
        if not com.is_connecting():
            self._detach_timer(context)
            return {"CANCELLED"}
        # Still handshaking, so the timeout applies on every tick that
        # gets this far.
        if time.time() - self._start_time > self.timeout:
            self._detach_timer(context)
            # THE TIMEOUT TEARS THE ATTEMPT DOWN, exactly as Cancel does. The
            # phase is CONNECTING and this operator is the only thing watching
            # it, so returning without disconnecting leaves the state machine
            # in a phase nothing owns: the reducer accepts a connect request
            # only from OFFLINE, so every later click is dropped without a word
            # and the panel reads "Connecting..." until Blender is restarted.
            com.disconnect()
            # [feature] msg:REMOTE_OT_Connect.connection_timed_out
            self.report({"ERROR"}, iface_("Connection timed out"))
            redraw_all_areas(context)
            return {"CANCELLED"}
        _refresh_ssh_panel_bridge()
        return {"PASS_THROUGH"}


# [node] action.disconnect
# [feature] op:ssh.cancel_connect
@refuse_when_unavailable
class REMOTE_OT_CancelConnect(Operator):
    """Cancel a pending connection attempt."""

    bl_idname = "ssh.cancel_connect"
    bl_label = "Cancel"

    @classmethod
    def poll(cls, _):
        return com.is_connecting()

    def execute(self, context):
        com.disconnect()
        redraw_all_areas(context)
        return {"FINISHED"}


# [node] action.disconnect
# [feature] op:ssh.disconnect
@refuse_when_unavailable
class REMOTE_OT_Disconnect(Operator):
    """Disconnect from the solver."""

    bl_idname = "ssh.disconnect"
    bl_label = "Disconnect"

    @classmethod
    def poll(cls, _):
        return com.is_connected() and not com.info.status.abortable()

    def execute(self, context):
        com.disconnect()
        redraw_all_areas(context)
        return {"FINISHED"}


def work_in_flight() -> bool:
    """Whether a transfer, a fetch or a build is there to abort."""
    status = com.info.status
    return status == RemoteStatus.BUILDING or (com.busy() and status.abortable())


# [node] action.abort_operation
# [feature] op:ssh.abort
@refuse_when_unavailable
class REMOTE_OT_Abort(Operator):
    """Abort the current in-progress operation."""

    bl_idname = "ssh.abort"
    bl_label = "Abort"

    @classmethod
    def poll(cls, _):
        # Something in flight that the panel offers Abort or Cancel for: a
        # transfer, a fetch or a build. A command or query in flight, and an
        # abort still taking effect, have no button.
        # A build shows BUILDING whether or not this add-on started it.
        from ..nodes import passes

        return work_in_flight() or passes.running()

    def execute(self, context):
        from ..nodes import passes

        stopped = passes.abandon()
        if work_in_flight() and not com.abort() and not stopped:
            return not_taken_up(self)
        redraw_all_areas(context)
        return {"FINISHED"}


def start_server_refusal() -> str | None:
    """Why Start Server cannot run now, or ``None`` when it can.

    The button's poll and the MCP tool's refusal, so the two refuse exactly
    the same states and the tool can say which one it met.
    """
    if not com.is_connected():
        return "not connected"
    if com.is_server_running():
        return "the server is already running"
    if com.is_server_launching():
        return "the server is still starting"
    if com.is_server_stopping():
        return "the server is stopping"
    if com.busy():
        return "an operation is in progress"
    return None


def stop_server_refusal() -> str | None:
    """Why Stop Server cannot run now, or ``None`` when it can."""
    if not com.is_connected():
        return "not connected"
    if not com.is_server_running():
        return "no server is running"
    if com.info.status.abortable():
        return "an abortable operation is in progress (abort_operation ends it)"
    return None


# [node] action.start_remote_server
# [feature] op:ssh.start_server
@refuse_when_unavailable
class REMOTE_OT_StartServer(AsyncOperator):
    """Start the remote server process."""

    bl_idname = "ssh.start_server"
    bl_label = "Start Server"

    timeout: float = 60.0
    auto_redraw: bool = True

    @classmethod
    def poll(cls, _):
        # A start or a stop still in progress is not one to start over: the
        # panel greys the button while the server is starting.
        return start_server_refusal() is None

    def execute(self, context):
        from ..core.gpu_devices import selected_device, validate_selection

        props = get_addon_data(context.scene).ssh_state
        selected = props.solver_gpu_index
        device = selected_device(selected, props.solver_gpu_uuid)
        if device is not None:
            selected = device.index
            props.solver_gpu_index = selected
            props.solver_gpu_uuid = device.uuid
        # Refuse a GPU the solver host does not have rather than starting a
        # server against an empty CUDA device set, which surfaces much later as
        # a solver error that names no GPU.
        try:
            validate_selection(selected, props.solver_gpu_uuid)
        except ValueError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        from ..core.connection import ping_outlasts_idle_stop

        # A server stopping sooner than the next ping would stop under a
        # connected Blender, which reads as a crash rather than a setting.
        if ping_outlasts_idle_stop(props.server_idle_timeout, props.ping_interval):
            # [feature] msg:REMOTE_OT_StartServer.ping_interval_s_must_be_shorter
            self.report({"ERROR"}, iface_(
                "Ping Interval ({ping} s) must be shorter than Stop Idle Server "
                "After ({idle} s), or the server stops while connected"
            ).format(ping=props.ping_interval, idle=props.server_idle_timeout))
            return {"CANCELLED"}
        if not com.start_server(
            selected,
            props.solver_gpu_uuid,
            props.native_device,
            props.native_gpu_backend,
            idle_timeout=props.server_idle_timeout,
        ):
            return not_taken_up(self)
        self.setup_modal(context)
        return {"RUNNING_MODAL"}

    def is_complete(self) -> bool:
        return com.is_server_running()

    def is_cancelled(self) -> bool:
        return not com.is_server_launching() and not com.is_server_running()

    def on_complete(self, context):
        redraw_all_areas(context)


# [node] action.stop_remote_server
# [feature] op:ssh.cancel_start_server
@refuse_when_unavailable
class REMOTE_OT_CancelStartServer(Operator):
    """Cancel a pending server start."""

    bl_idname = "ssh.cancel_start_server"
    bl_label = "Cancel"

    @classmethod
    def poll(cls, _):
        return com.is_server_launching()

    def execute(self, context):
        if not com.stop_server():
            return not_taken_up(self)
        redraw_all_areas(context)
        return {"FINISHED"}


# [node] action.stop_remote_server
# [feature] op:ssh.stop_server
@refuse_when_unavailable
class REMOTE_OT_StopServer(AsyncOperator):
    """Stop the remote server process."""

    bl_idname = "ssh.stop_server"
    bl_label = "Stop Server"

    timeout: float = 60.0
    auto_redraw: bool = True

    @classmethod
    def poll(cls, _):
        return stop_server_refusal() is None

    def execute(self, context):
        if not com.stop_server():
            return not_taken_up(self)
        self.setup_modal(context)
        return {"RUNNING_MODAL"}

    def is_complete(self) -> bool:
        return not com.is_server_running()

    def on_complete(self, context):
        redraw_all_areas(context)


# Server types whose server runs on THIS machine, on a loopback port. For
# these the Force Terminate Process button works without a connection: the port is
# inspectable from here, and a native Connect is refused exactly while a
# server from an earlier session still holds it.
LOCAL_SERVER_TYPES = tuple(NATIVE_PATH_FIELDS)

# The panel redraws many times a second, so the loopback probe behind the
# Force Terminate Process status line is cached for this long. One (port, timestamp,
# verdict) tuple: only the configured port is ever asked.
_LISTENER_TTL_S = 1.5
_listener_cache: tuple[int, float, str] | None = None

# Verdicts of ``local_listener_verdict``.
LISTENER_OURS = "ours"
LISTENER_FOREIGN = "foreign"
LISTENER_FREE = "free"
LISTENER_SILENT = "silent"


def is_local_server_type(server_type: str) -> bool:
    return server_type in LOCAL_SERVER_TYPES


def local_listener_verdict(port: int) -> str:
    """Whether a ppf-cts-server, some other program, or nothing listens on
    loopback *port*, cached for ``_LISTENER_TTL_S``. A listener that has not
    answered within the short wait a panel draw allows is ``LISTENER_SILENT``:
    a busy host's server of ours looks like that."""
    import time

    global _listener_cache
    from ..core.connection import _port_is_in_use, _query_ppf_cts_server

    now = time.monotonic()
    if (
        _listener_cache
        and _listener_cache[0] == port
        and now - _listener_cache[1] < _LISTENER_TTL_S
    ):
        return _listener_cache[2]
    silence: list = []
    if _query_ppf_cts_server(port, timeout=0.5, silence=silence) is not None:
        verdict = LISTENER_OURS
    elif not _port_is_in_use(port):
        verdict = LISTENER_FREE
    elif silence:
        verdict = LISTENER_SILENT
    else:
        verdict = LISTENER_FOREIGN
    _listener_cache = (port, now, verdict)
    return verdict


def force_terminate_note(props) -> tuple[str, str, dict, str | None]:
    """The status line under the Force Terminate Process button, untranslated,
    as ``(icon, message, values, listener)``.

    The answers: a server of ours is listening on the port, another program
    holds it, its holder has not answered, nothing does, or the port cannot be
    checked from here and why. A local type is asked on the loopback, and
    ``listener`` is the verdict (``LISTENER_OURS``, ``LISTENER_FOREIGN``,
    ``LISTENER_SILENT`` or ``LISTENER_FREE``); a remote type is reachable
    only through the connection, and a panel draw must never issue a backend
    command, so its answer is read off the engine's own view of the server
    and ``listener`` is None. The panel draws it translated
    (``force_terminate_status``) and get_connection_info reports it in English.
    """
    port = props.docker_port
    if is_local_server_type(props.server_type):
        verdict = local_listener_verdict(port)
        if verdict == LISTENER_OURS:
            return ("CHECKMARK", "A solver server is listening on port {port}",
                    {"port": port}, verdict)
        if verdict == LISTENER_FOREIGN:
            return ("ERROR", "Port {port} is held by another program",
                    {"port": port}, verdict)
        if verdict == LISTENER_SILENT:
            return ("QUESTION", "The program on port {port} has not answered",
                    {"port": port}, verdict)
        return ("INFO", "Nothing is listening on port {port}", {"port": port}, verdict)
    if com.is_server_running():
        return ("CHECKMARK",
                "A solver server is listening on port {port} of the solver host",
                {"port": port}, None)
    return (
        "QUESTION",
        "Cannot check port {port} from here: Force Terminate Process ends the ppf-cts-server on that port",
        {"port": port},
        None,
    )


def force_terminate_status(props) -> tuple[str, str]:
    """The status line under the Force Terminate Process button, as
    ``(text, icon)`` in the interface language: ``force_terminate_note``
    translated."""
    icon, message, values, _listener = force_terminate_note(props)
    return iface_(message).format(**values), icon


def force_terminate_refusal(context) -> str | None:
    """Why Force Terminate Process cannot run now, or ``None`` when it can.

    The button's poll and the MCP tool's refusal, so the two refuse exactly
    the same states. Work in flight is left alone: a kill under a transfer,
    a launch or a stop would race the transition that work is waiting on. A
    remote server type with no connection has no transport to act through.
    """
    props = get_addon_data(context.scene).ssh_state
    if com.busy():
        return "an operation is in progress"
    if com.is_connecting():
        return "a connection attempt is still in progress"
    if com.is_server_launching():
        return "the server is still starting"
    if com.is_server_stopping():
        return "the server is already stopping"
    if com.info.status.abortable():
        return "an abortable operation is in progress"
    if not com.is_connected() and not is_local_server_type(props.server_type):
        return (
            "this server type is reached through a connection, and there is "
            "none; connect first"
        )
    return None


def terminate_local_server(context):
    """End the server on the configured loopback port, with no connection.

    The path a native Connect refused because a server from an earlier
    session still holds its port, where Stop Server is unreachable. The
    refusal is in the connection error, and a fresh Connect must start from a
    clean state, so the connection state is then reset the way Disconnect
    resets it. Returns the ``KillReport``.
    """
    from ..core.server_kill import kill_local_server

    props = get_addon_data(context.scene).ssh_state
    report = kill_local_server(props.docker_port)
    com.disconnect()
    return report


# [node] action.force_terminate_server
# [feature] op:solver.force_terminate_port
@refuse_when_unavailable
class SOLVER_OT_ForceTerminatePort(AsyncOperator):
    """End the ppf-cts-server process, whether or not this add-on started it.

    Two paths, decided by whether the add-on is connected:

    - Not connected, local server type: the loopback port is killed directly
      (``kill_local_server``), and the connection state is reset the way
      Disconnect resets it, so the refusal the artist was looking at is gone
      and a fresh Connect starts clean. This is the state the button exists
      for: a native Connect refused because a server from an earlier session
      still holds the port, where Stop Server is unreachable.
    - Connected, any server type: the kill goes through the live backend on
      the worker thread (``KillServerRequested``, the same effect Stop Server
        runs), and the state is left the way Stop Server leaves it:
      connected to the host, server stopped, Start Server next.

    A remote type with no connection has no transport to act through, so
    the poll refuses it and the panel does not draw the button then.
    """

    bl_idname = "solver.force_terminate_port"
    bl_label = "Force Terminate Process"
    bl_description = (
        "End the solver server process on the configured port, whether or "
        "not this add-on started it"
    )

    timeout: float = 60.0
    auto_redraw: bool = True

    @classmethod
    def poll(cls, context):
        return force_terminate_refusal(context) is None

    def execute(self, context):
        props = get_addon_data(context.scene).ssh_state
        if com.is_connected():
            com.kill_server()
            if not com.is_server_stopping():
                # The transition guard refused it: something started between
                # the poll and the click.
                # [feature] msg:SOLVER_OT_ForceTerminatePort.force_terminate_process_the_connection_is
                self.report({"WARNING"}, iface_("Force Terminate Process: the connection is busy, try again"))
                return {"CANCELLED"}
            self.setup_modal(context)
            return {"RUNNING_MODAL"}
        if not is_local_server_type(props.server_type):
            # [feature] msg:SOLVER_OT_ForceTerminatePort.force_terminate_process_needs_a_connection
            self.report(
                {"ERROR"},
                iface_("Force Terminate Process needs a connection for this server type"),
            )
            return {"CANCELLED"}
        report = terminate_local_server(context)
        self._report(report, next_step=iface_("Press Connect to start a new one."))
        redraw_all_areas(context)
        return {"FINISHED"}

    def is_complete(self) -> bool:
        return not com.is_server_stopping()

    def on_complete(self, context):
        report = com.last_kill_report
        if report is None:
            # [feature] msg:SOLVER_OT_ForceTerminatePort.force_terminate_process_finished_without_a
            self.report({"WARNING"}, iface_("Force Terminate Process finished without a report"))
        else:
            self._report(
                report, next_step=iface_("Press Start Server to launch a new one.")
            )
        redraw_all_areas(context)

    def _report(self, report, *, next_step: str) -> None:
        """Say what was killed (pid, port, where) or why nothing was."""
        pids = ", ".join(str(p) for p in report.killed)
        if not report.checked:
            # [feature] msg:SOLVER_OT_ForceTerminatePort.could_not_inspect_port
            self.report(
                {"ERROR"},
                iface_("Could not inspect port {port} ({where}): {error}").format(
                    port=report.port, where=report.where, error=report.error
                ),
            )
            return
        if report.nothing_found:
            self.report(
                {"WARNING"},
                join(" ", [
                    iface_("No ppf-cts-server was listening on port {port} ({where}).").format(
                        port=report.port, where=report.where
                    ),
                    next_step,
                ]),
            )
            return
        text = iface_("Killed pid {pids} on port {port} ({where}).").format(
            pids=pids, port=report.port, where=report.where
        )
        level = "INFO"
        if report.survivors:
            left = ", ".join(str(p) for p in report.survivors)
            text = join(" ", [
                text, iface_("Still running after the kill: pid {pids}.").format(pids=left)])
            level = "WARNING"
        if report.error:
            text = join(" ", [text, report.error])
            level = "WARNING"
        self.report({level}, join(" ", [text, next_step]))


def connection_settings_open(cls=None) -> bool:
    """Whether the connection settings may change now: not while a connection
    is up or being made, the lock the MCP tools and the scripting API apply.

    The panel's connection fields and profile row, and the profile operators
    that apply an entry, all follow it. With *cls* (an operator's poll) the
    reason becomes the greyed button's tooltip.
    """
    from ..mcp.handlers.connection import _connection_setting_lock

    reason = _connection_setting_lock("server_type")
    if reason is not None and cls is not None:
        cls.poll_message_set(reason)
    return reason is None


# [node] action.load_profile
# [feature] op:ssh.open_profile
@refuse_when_unavailable
class REMOTE_OT_OpenProfile(Operator):
    """Open a TOML connection profile file."""

    bl_idname = "ssh.open_profile"
    bl_label = "Open Profile"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:REMOTE_OT_OpenProfile.filepath
    filepath: StringProperty(subtype="FILE_PATH")  # pyright: ignore
    # [feature] prop:REMOTE_OT_OpenProfile.filter_glob
    filter_glob: StringProperty(default="*.toml", options={"HIDDEN"})  # pyright: ignore

    @classmethod
    def poll(cls, context):
        return connection_settings_open(cls)

    def invoke(self, context, event):
        if not self.filepath:
            self.filepath = "connection_profile.toml"
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        from ..mcp.handlers.connection import _connection_setting_lock
        from .dynamics.profile_ops import read_profile_names

        # Blender asks the poll before it opens the file browser, not when
        # the browser's Accept runs this, and a connection can come up in
        # between; applying the entry then would rewrite the settings the
        # live connection was made with.
        reason = _connection_setting_lock("server_type")
        if reason is not None:
            # [feature] msg:REMOTE_OT_OpenProfile.connection_settings_cannot_change_now
            self.report(
                {"ERROR"},
                iface_("Connection settings cannot change now: {reason}").format(
                    reason=reason),
            )
            return {"CANCELLED"}
        root = get_addon_data(context.scene)
        props = root.ssh_state
        names = read_profile_names(self, self.filepath)
        if names is None:
            return {"CANCELLED"}
        props.profile_path = self.filepath
        if names:
            choose(self, props, "profile_selection", names[0])
        redraw_all_areas(context)
        return {"FINISHED"}


# [node] action.clear_profile_path
# [feature] op:ssh.clear_profile
class REMOTE_OT_ClearProfile(Operator):
    """Clear the loaded connection profile."""

    bl_idname = "ssh.clear_profile"
    bl_label = "Clear Profile"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        root = get_addon_data(context.scene)
        root.ssh_state.profile_path = ""
        redraw_all_areas(context)
        return {"FINISHED"}


# [node] action.load_profile
# [feature] op:ssh.reload_profile
@refuse_when_unavailable
class REMOTE_OT_ReloadProfile(Operator):
    """Re-apply the currently selected connection profile."""

    bl_idname = "ssh.reload_profile"
    bl_label = "Reload Profile"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return connection_settings_open(cls)

    def execute(self, context):
        root = get_addon_data(context.scene)
        return reload_selected(self, context, root.ssh_state, "profile_selection")


# [node] action.refresh_solver_gpus
# [feature] op:ssh.refresh_gpu_devices
class REMOTE_OT_RefreshGpuDevices(Operator):
    """Re-run nvidia-smi and rebuild the GPU list."""

    bl_idname = "ssh.refresh_gpu_devices"
    bl_label = "Refresh GPU List"

    def execute(self, context):
        # The solver host is reachable only through the connection, whichever
        # backend it is, and that command belongs on the worker thread that
        # owns it. The list lands in the cache and the panel redraws with it.
        if not com.is_connected():
            # [feature] msg:REMOTE_OT_RefreshGpuDevices.connect_first_the_gpu_list_is
            self.report(
                {"ERROR"},
                iface_("Connect first: the GPU list is read from the solver host"),
            )
            return {"CANCELLED"}
        com.refresh_solver_host_gpus()
        return {"FINISHED"}


# [node] action.save_profile
# [feature] op:ssh.save_profile
class REMOTE_OT_SaveProfile(Operator):
    """Save current connection settings to a profile."""

    bl_idname = "ssh.save_profile"
    bl_label = "Save Profile"

    # [feature] prop:REMOTE_OT_SaveProfile.filepath
    filepath: StringProperty(subtype="FILE_PATH", options={"SKIP_SAVE"})  # pyright: ignore
    # [feature] prop:REMOTE_OT_SaveProfile.filter_glob
    filter_glob: StringProperty(default="*.toml", options={"HIDDEN"})  # pyright: ignore
    # [feature] prop:REMOTE_OT_SaveProfile.entry_name
    entry_name: StringProperty(name="Entry Name", default="Default")  # pyright: ignore

    def invoke(self, context, event):
        root = get_addon_data(context.scene)
        props = root.ssh_state
        if props.profile_path and props.profile_selection != "NONE":
            return self.execute(context)
        if not self.filepath:
            self.filepath = "connection_profile.toml"
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        from ..core.profile import profile_entry_refusal, read_connection_profile
        from .dynamics.profile_ops import write_profile_entry

        root = get_addon_data(context.scene)
        props = root.ssh_state
        data = read_connection_profile(props)
        # A file named by the caller, or picked in the dialog, is written
        # even when the row has been bound meanwhile.
        if not self.filepath and props.profile_path and props.profile_selection != "NONE":
            abs_path = bpy.path.abspath(props.profile_path)
            if not write_profile_entry(self, abs_path, props.profile_selection, data):
                return {"CANCELLED"}
            self.report({"INFO"}, iface_("Saved to '{name}'").format(name=props.profile_selection))
        else:
            entry = self.entry_name.strip()
            refusal = profile_entry_refusal(entry)
            if refusal:
                self.report({"ERROR"}, refusal)
                return {"CANCELLED"}
            if not write_profile_entry(self, self.filepath, entry, data):
                return {"CANCELLED"}
            bind_saved(props, "profile_selection", self.filepath, entry)
            self.report({"INFO"}, iface_("Saved to '{name}'").format(name=entry))
        redraw_all_areas(context)
        return {"FINISHED"}


classes = [
    REMOTE_OT_Connect,
    REMOTE_OT_CancelConnect,
    REMOTE_OT_Disconnect,
    REMOTE_OT_Abort,
    REMOTE_OT_StartServer,
    REMOTE_OT_CancelStartServer,
    REMOTE_OT_StopServer,
    SOLVER_OT_ForceTerminatePort,
    REMOTE_OT_OpenProfile,
    REMOTE_OT_ClearProfile,
    REMOTE_OT_ReloadProfile,
    REMOTE_OT_RefreshGpuDevices,
    REMOTE_OT_SaveProfile,
]
