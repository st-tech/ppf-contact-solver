# File: backends.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Connection backend abstraction.
#
# A ``ConnectionBackend`` encapsulates everything needed to talk to a remote
# (or local) solver: opening channels, executing commands, querying the
# server, and sending/receiving data.  Four concrete implementations cover
# SSH, Docker, and the three native modes.
#
# The old ``connection.type`` string checks scattered across protocol.py,
# client.py, and connection.py are replaced by polymorphic dispatch on the
# backend instance.

from __future__ import annotations

import json
import os
import posixpath
import shlex
import signal
import socket
import subprocess
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any, Callable, Protocol, runtime_checkable

from .protocol import (
    DATA_SEND_PICKLE_REJECT,
    DEFAULT_CHUNK_SIZE,
    HEADER_TEXT_CMD,
    _read_ok_response,
    _send_json_header,
    format_traffic,
    socket_data_send,
    socket_data_receive,
    socket_upload_atomic,
)
from .connection import DEVICE_GPU
from .protocol import PROTOCOL_VERSION
from .gpu_devices import AUTOMATIC
from . import remote_shell
from ..i18n.text import iface_
from .child_process import NO_WINDOW
from .server_kill import CONSOLE_CODEC, KillReport, kill_local_server
from .status import BytesPerSecondCalculator
from ..models.console import console
from ..models.defaults import DEFAULT_SERVER_PORT, DEFAULT_SSH_KEEPALIVE_INTERVAL

# The two scene payloads land at these fixed basenames under the
# project root; data_send refuses them (only upload_atomic writes them)
# and the direct-disk path writes them straight to disk.
DATA_PICKLE = "data.pickle"
PARAM_PICKLE = "param.pickle"
# Where the direct-disk upload stages them: beside the projects, never in
# one (ppf_cts_formats::files::UPLOAD_STAGING_DIR, staged_upload_filename).
UPLOAD_STAGING_DIR = "upload staging"


def staged_upload_path(project_root: str, project_name: str, pickle: str, upload_id: str) -> str:
    """Where pickle ``pickle`` of upload ``upload_id`` is staged."""
    return os.path.join(os.path.dirname(project_root), UPLOAD_STAGING_DIR,
                        f"{project_name}.{pickle}.staged.{upload_id}")

def bounded_command(command: str, seconds: float) -> str:
    """``command`` as a shell command that the solver host kills after
    ``seconds``, on any POSIX host.

    GNU ``timeout`` where the host has it, and otherwise the same thing in
    Perl: macOS ships no ``timeout``, so a bare ``timeout --signal=KILL``
    fails every bounded command to a Mac solver host with ``command not
    found: timeout`` before it starts, and Connect stops at the build
    listing. Every macOS has ``/usr/bin/perl``. Both put the command in a
    process group of its own and kill the GROUP, because ``/bin/sh -c`` runs a
    command as its child: killing the shell alone left the child running and
    holding the channel open (measured: a ``sleep 30`` bounded at 1 s runs 30 s).
    The exit status is the command's, or 137 when it was killed, as
    ``timeout --signal=KILL`` reports. The command runs under ``/bin/sh -c``
    either way, so the login shell (zsh on a Mac, fish on some boxes) parses
    nothing but the wrapper.
    """
    limit = f"{seconds:g}"
    perl = (
        "$t = shift; $p = fork; die \"fork: $!\" unless defined $p; "
        "if (!$p) { setpgrp(0, 0); exec @ARGV; exit 127 } "
        "$SIG{ALRM} = sub { kill \"KILL\", -$p; waitpid($p, 0); exit 137 }; "
        "alarm $t; waitpid($p, 0); "
        "exit($? & 127 ? 128 + ($? & 127) : $? >> 8)"
    )
    script = (
        "if command -v timeout >/dev/null 2>&1; then "
        f'exec timeout --signal=KILL {limit}s /bin/sh -c "$0"; '
        "else "
        f'exec perl -e {shlex.quote(perl)} {limit} /bin/sh -c "$0"; '
        "fi"
    )
    return f"/bin/sh -c {shlex.quote(script)} {shlex.quote(command)}"


def command_lines(text: str) -> list[str]:
    """One command's output as lines, keeping a LEADING TAB on the first one.

    STRIPPED OF LINE ENDINGS ONLY, never of whitespace in general, and this is
    the one place every backend gets that from.

    The build probe (`core.remote_builds.probe_command`) prints
    `<marker><TAB><directory>` per build directory, and a directory with no
    `.ppf-backend` marker prints its separator with nothing before it. That is
    not a corner case: it is the shape of a downloaded distribution, which the
    probe's own docstring names as expected. `str.strip()` on the whole output
    takes the leading TAB off the FIRST line, the line no longer carries the
    separator, `parse_listing` ignores it, and a host holding exactly one
    unmarked build is reported as holding none. The panel then draws "No solver
    build found under ...", which reads as a wrong path.

    `parse_listing` rstrips line endings only, deliberately and with a comment
    saying why; stripping here defeated that one layer above it. Measured
    against a container serving an unmarked build: the probe printed
    `"\t/root/ppf-contact-solver/target/release"` and the add-on cached `{}`.

    `splitlines` needs no trailing strip of its own: it does not invent a final
    empty line for text that ends in a newline.
    """
    return text.strip("\r\n").splitlines()


# Status-query channels (DockerBackend and the three native backends open a
# raw socket; SSHBackend a paramiko direct-tcpip
# channel) carry a short request/response round-trip, so they must complete in
# well under a second on any backend. None of the open_channel implementations
# set a timeout, so a blocking recv() waits forever if the server accepts the
# connection but never answers -- e.g. its accept loop is momentarily stalled
# while the solver finalizes and writes finished.txt. Because the single I/O
# worker thread runs one operation at a time, one such stuck query wedges the
# whole worker: the addon stops polling and hangs indefinitely with a stale
# solver=RUNNING even though the solve already finished (observed
# intermittently, and made more likely by build-time timing shifts such as a
# newer scipy). Capping the query channel lets the `_query_via_channel` except
# -> (alive=False) path fire on a stall so the next background poll retries on
# a fresh connection, which the now-freed server answers. Both socket and
# paramiko Channel expose settimeout.
_QUERY_CHANNEL_TIMEOUT_S = 30.0

# The long wait above is for a server that has answered before. Until one has,
# what accepts and stays silent may be another program holding the port, and
# every job queued behind the query (Start Server among them) waits with it.
# A healthy server that is only slow to give its first answer is asked again by
# the next poll.
_FIRST_ANSWER_TIMEOUT_S = 5.0

# The data-transfer and upload-notify channels need the same guard as the query
# channel above. Their recv()/send() loops otherwise block forever when the
# co-located server accepts the connection but stalls mid-exchange (never writes
# the OK line or the advertised payload bytes, and never closes), wedging the
# single serial I/O worker the same way a stuck query does. This is a
# per-recv/per-send INACTIVITY bound, not a whole-transfer deadline, so a large
# but healthy transfer (bytes keep moving) is never killed; only a genuine stall
# trips it, and the worker loop's except path (see effect_runner _worker_loop)
# turns that into a loud ErrorOccurred / ConnectionLost instead of a silent hang.
_TRANSFER_CHANNEL_TIMEOUT_S = 30.0

# THE SSH HANDSHAKE IS BOUNDED, because an unbounded one does not report as a
# failure but as a hang. paramiko takes no timeout by default, so a `connect`
# to a host that is powered off waits out the OS TCP retry schedule (about two
# minutes on Linux) with nothing on screen but "Connecting...", and one that
# accepts the connection and then says nothing waits on the banner. The three
# phases are capped separately because paramiko caps them separately: the TCP
# connect (`timeout`), the protocol banner (`banner_timeout`) and
# authentication (`auth_timeout`). The value is generous for a healthy host on
# a slow link and short enough that a dead one is REPORTED, which is what the
# user can act on.
SSH_HANDSHAKE_TIMEOUT_S = 20.0

# How long an SSH host is given to answer a liveness probe (``SSHBackend.
# is_alive``). A keepalive sends and expects no answer, so a connection whose
# other end vanished without closing it (a host powered off, a NAT that dropped
# the flow) stays "active" to paramiko until the OS gives up retransmitting,
# many minutes later.
_SSH_PROBE_TIMEOUT_S = 10.0


# paramiko's own text for a handshake that ran out of time. Its three timers
# (connect, banner, authentication) expire together, so which of two messages
# the caller sees is a race: the authentication step finding the transport
# already closed ("No existing session"), or the banner read itself giving up
# ("Error reading SSH protocol banner", with nothing after it for a timeout).
# On Windows the banner read can also be cut by the timer closing the socket
# under it, which appends "[WinError 10038]" (an operation on a non-socket).
# A reset or a refusal appends its own errno, so those stay as paramiko says.
_BANNER_TIMEOUT_TEXTS = (
    "Error reading SSH protocol banner",
    "Error reading SSH protocol banner[WinError 10038]",
)


def _is_stalled_handshake(exc: Exception) -> bool:
    if type(exc).__name__ != "SSHException":
        return False
    text = str(exc)
    if text == "No existing session":
        return True
    return any(
        text == known or text.startswith(known + " ") for known in _BANNER_TIMEOUT_TEXTS
    )


def _handshake_failure(exc: Exception, host: str, port: int) -> Exception:
    """*exc* as the user should read it, for a connect to *host*:*port*.

    A host that accepts the TCP connection and then does not finish the SSH
    handshake within ``SSH_HANDSHAKE_TIMEOUT_S`` ends paramiko's connect with
    "No existing session" or with "Error reading SSH protocol banner",
    whichever of its timers is read first: they run out together, the
    transport is closed by the banner timer, and the authentication step then
    finds no session. Neither names anything the user can act on, so both
    are replaced by what happened. Any other failure is returned as it is.
    """
    if _is_stalled_handshake(exc):
        return Exception(
            f"The SSH handshake with {host}:{port} did not finish within "
            f"{SSH_HANDSHAKE_TIMEOUT_S:.0f} s: the host accepted the "
            f"connection but did not complete the key exchange"
        )
    return exc


def _force_tcp() -> bool:
    """True when ``PPF_FORCE_TCP_TRANSFER`` is set to a truthy value.

    Co-located backends (``win_native`` / ``mac_native`` / ``linux_native``)
    default to direct disk I/O: they write/read the project pickles
    straight to/from the shared filesystem instead of streaming them
    through the localhost socket. This knob routes them back through
    the wire handlers so the test rig can keep exercising the streamed
    path that SSH/Docker rely on in production. SSH/Docker never
    consult it (they have no disk to share).
    """
    val = os.environ.get("PPF_FORCE_TCP_TRANSFER", "").strip().lower()
    return val not in ("", "0", "false", "no", "off")


def _reject_scene_pickles(remote_path: str) -> None:
    """Refuse a data_send aimed at the scene pickles, on any transport.

    The scene payloads only ever land via upload_atomic (atomic + hashed),
    never via data_send. The server enforces this server-side, but the
    streamed path (channel) and the direct-disk path both pre-check here so
    both reject identically and the disk path -- which never contacts the
    server -- is guarded too. The wording is shared with the Rust server via
    ``DATA_SEND_PICKLE_REJECT``.
    """
    basename = os.path.basename(remote_path)
    if basename in (DATA_PICKLE, PARAM_PICKLE):
        raise Exception(DATA_SEND_PICKLE_REJECT.format(basename=basename))


# ---------------------------------------------------------------------------
# Backend protocol (interface)
# ---------------------------------------------------------------------------

@runtime_checkable
class ConnectionBackend(Protocol):
    """Abstract interface for all connection types."""

    @property
    def backend_type(self) -> str:
        """The type tag: "ssh", "docker", "win_native", "mac_native" or "linux_native"."""
        ...

    @property
    def current_directory(self) -> str:
        ...

    @property
    def server_port(self) -> int:
        ...

    @property
    def container(self) -> str:
        """Return the Docker container name, or "" if not containerized."""
        return ""

    def open_channel(self) -> Any:
        """Open a socket or SSH channel to the solver server."""
        ...

    def exec_command(
        self,
        command: str,
        *,
        shell: bool = False,
        cwd: str | None = None,
        timeout: float | None = None,
    ) -> dict:
        """Execute a command on the remote.

        Returns ``{"exit_code": int, "stdout": [str], "stderr": [str]}``.
        """
        ...

    def query(
        self,
        args: dict[str, Any],
        project_name: str,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
    ) -> tuple[dict, bool]:
        """Send a query to the solver server.

        Returns ``(response_dict, server_running_bool)``.
        """
        ...

    def send_data(
        self,
        remote_path: str,
        data: bytes,
        project_name: str,
        *,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        progress_cb: Callable | None = None,
        interrupt_cb: Callable | None = None,
        bps_window: float = 3.0,
    ) -> None:
        """Send binary data to the remote."""
        ...

    def upload_atomic(
        self,
        project_root: str,
        data: bytes,
        param: bytes,
        project_name: str,
        *,
        data_hash: str = "",
        param_hash: str = "",
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        progress_cb: Callable | None = None,
        interrupt_cb: Callable | None = None,
        bps_window: float = 3.0,
    ) -> None:
        """Upload (data.pickle, param.pickle) atomically to *project_root*.

        Either payload may be empty — the server skips that file — but at
        least one must be non-empty. The server mints a fresh upload_id,
        renames both payloads into place under a single transaction, and
        dispatches one UploadLanded event.
        """
        ...

    def receive_data(
        self,
        remote_path: str,
        project_name: str,
        *,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        progress_cb: Callable | None = None,
        interrupt_cb: Callable | None = None,
        bps_window: float = 3.0,
    ) -> bytes:
        """Receive binary data from the remote."""
        ...

    def disconnect(self) -> None:
        """Close the connection and release resources."""
        ...

    def is_alive(self) -> bool:
        """Return True if the connection is still usable."""
        ...


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

# Last query failure written to the console, so a repeating one is written
# once rather than once per background poll. Cleared by a successful query,
# which is what makes the same failure after a recovery a new report rather
# than a suppressed duplicate.
_last_query_failure = ""

# Whether the last failed query could not open a connection at all, as against
# one that connected and then got no answer. The two mean different things:
# nothing accepts a connection once the server process is gone (it crashed,
# stopped on its idle timeout, or was killed, or the host is down), while a
# live server can accept and then stall past the channel timeout (see
# _QUERY_CHANNEL_TIMEOUT_S). Only the first is evidence the server is gone.
_last_query_unreachable = False
# Whether it failed because the other end closed the connection without a
# word, which is what a published Docker port does once nothing listens behind
# it: the server is gone, though the request may have reached it.
_last_query_closed = False


def _clear_query_failure() -> None:
    global _last_query_failure, _last_query_unreachable, _last_query_closed
    _last_query_failure = ""
    _last_query_unreachable = False
    _last_query_closed = False


def last_query_unreachable() -> bool:
    """True if the last failed status query could not connect to the server."""
    return _last_query_unreachable


def last_query_closed() -> bool:
    """True if the last failed status query's connection was closed on it
    with no answer."""
    return _last_query_closed


class _ClosedUnanswered(Exception):
    pass


def _query_via_channel(
    channel_opener: Callable,
    args: dict,
    project_name: str,
    chunk_size: int,
) -> tuple[dict, bool]:
    """Send a text-command query over a channel and parse the JSON response.

    Wire format (TCMD): ``b"TCMD"`` header (4 bytes), then a
    big-endian u32 payload-length prefix, then exactly that many
    payload bytes (the ``--key value`` argument string). The server
    reads the length, then exactly that many bytes, so we never need
    ``shutdown(SHUT_WR)`` to signal end of input. The previous wire did
    rely on the half-close, which on Windows tokio failed to deliver
    EOF to the server's AsyncRead and pinned every query in FIN_WAIT_2
    until the server's task pool drained.
    """
    if project_name is None:
        return {}, False

    args = dict(args)
    args["name"] = project_name
    flattened = ""
    for key, value in args.items():
        flattened += f"--{key} {value} "

    global _last_query_unreachable, _last_query_closed
    _last_query_closed = False
    # The backend whose channel this is, which remembers that a server answered.
    backend = getattr(channel_opener, "__self__", None)
    channel = None
    try:
        try:
            channel = channel_opener()
        except Exception:
            _last_query_unreachable = True
            raise
        _last_query_unreachable = False
        # Bound every send/recv so a wedged server can't block the I/O worker
        # forever; on timeout the except below returns (alive=False) and the
        # caller retries on the next poll. See _QUERY_CHANNEL_TIMEOUT_S.
        channel.settimeout(
            _QUERY_CHANNEL_TIMEOUT_S
            if getattr(backend, "server_answered", False)
            else _FIRST_ANSWER_TIMEOUT_S
        )
        payload = flattened.encode()
        channel.sendall(HEADER_TEXT_CMD)
        channel.sendall(len(payload).to_bytes(4, "big"))
        total_sent = 0
        while total_sent < len(payload):
            sent = channel.send(payload[total_sent : total_sent + chunk_size])
            if sent == 0:
                raise RuntimeError("Socket connection broken during send")
            total_sent += sent
        # No half-close: server already knows the exact payload length
        # from the prefix and is expected to write the response and
        # then fully close, which is observable on every platform.
        response_data = b""
        while True:
            chunk = channel.recv(chunk_size)
            if not chunk:
                break
            response_data += chunk
        if not response_data:
            raise _ClosedUnanswered("Empty JSON response.")
        response = json.loads(response_data.decode())
        _clear_query_failure()
        if backend is not None:
            backend.server_answered = True
        return response, True
    except Exception as e:
        # The contract here is (response, alive), so the cause has nowhere to
        # go in the return value, and the background poll stays quiet on a
        # failed query by design: a server that has not finished booting must
        # not trip a connection-lost reset. The console is therefore the only
        # place the cause can be recorded, and it is what separates "not up
        # yet" from a port nothing forwards, which are otherwise the same
        # silence.
        #
        # Written only when it CHANGES. The background poll repeats for as
        # long as the connection is held, so an unreachable server would
        # otherwise put one identical line in the console per tick and bury
        # everything else in it. One line per distinct cause is what a
        # diagnosis needs, and a cause that alternates still shows both.
        global _last_query_failure
        _last_query_closed = isinstance(
            e, (_ClosedUnanswered, ConnectionResetError, BrokenPipeError))
        cause = f"{type(e).__name__}: {e}"
        if cause != _last_query_failure:
            _last_query_failure = cause
            console.write(f"Server query failed: {cause}")
        return {}, False
    finally:
        if channel:
            channel.close()


def _send_via_channel(
    channel_opener: Callable,
    remote_path: str,
    data: bytes,
    project_name: str,
    chunk_size: int,
    progress_cb: Callable | None,
    interrupt_cb: Callable | None,
    bps_window: float,
) -> None:
    """Send data over a channel (socket or SSH)."""
    if project_name is None:
        raise Exception("Project name is not set.")
    if data is None or len(data) == 0:
        if progress_cb:
            progress_cb(1.0, "")
        raise Exception("No data to send.")
    # Pre-check so the streamed path rejects the scene pickles with the
    # same provenance as the disk path, instead of relying on the server.
    _reject_scene_pickles(remote_path)

    if progress_cb:
        progress_cb(0.0, format_traffic(0))

    bps = BytesPerSecondCalculator(bps_window)
    request_data = {
        "request": "data_send",
        "path": remote_path,
        "size": len(data),
        "name": project_name,
    }
    channel = channel_opener()
    channel.settimeout(_TRANSFER_CHANNEL_TIMEOUT_S)
    try:
        socket_data_send(channel, request_data, data, chunk_size,
                         progress_cb, interrupt_cb, bps)
    finally:
        channel.close()
    if progress_cb:
        progress_cb(1.0, "")


def _upload_atomic_via_channel(
    channel_opener: Callable,
    project_root: str,
    data: bytes,
    param: bytes,
    project_name: str,
    chunk_size: int,
    progress_cb: Callable | None,
    interrupt_cb: Callable | None,
    bps_window: float,
    data_hash: str = "",
    param_hash: str = "",
) -> None:
    """Upload (data.pickle, param.pickle) in a single atomic transaction.

    Either payload may be empty — the server will skip the corresponding
    write — but at least one must be non-empty. The server stamps a new
    upload_id.txt and dispatches a single UploadLanded event once both
    files are renamed into place.
    """
    if project_name is None:
        raise Exception("Project name is not set.")
    if not data and not param:
        raise Exception("upload_atomic requires at least one payload.")

    if progress_cb:
        progress_cb(0.0, format_traffic(0))

    bps = BytesPerSecondCalculator(bps_window)
    request_data = {
        "request": "upload_atomic",
        "path": project_root,
        "name": project_name,
        "data_size": len(data),
        "param_size": len(param),
        "data_hash": data_hash,
        "param_hash": param_hash,
    }
    channel = channel_opener()
    channel.settimeout(_TRANSFER_CHANNEL_TIMEOUT_S)
    try:
        socket_upload_atomic(channel, request_data, data, param,
                             chunk_size, progress_cb, interrupt_cb, bps)
    finally:
        channel.close()
    if progress_cb:
        progress_cb(1.0, "")


def _receive_via_channel(
    channel_opener: Callable,
    remote_path: str,
    project_name: str,
    chunk_size: int,
    progress_cb: Callable | None,
    interrupt_cb: Callable | None,
    bps_window: float,
) -> bytes:
    """Receive data over a channel (socket or SSH)."""
    if progress_cb:
        progress_cb(0.0, format_traffic(0))

    bps = BytesPerSecondCalculator(bps_window)
    request_data = {
        "request": "data_receive",
        "path": remote_path,
        "name": project_name,
    }
    channel = channel_opener()
    channel.settimeout(_TRANSFER_CHANNEL_TIMEOUT_S)
    try:
        data = socket_data_receive(channel, request_data, chunk_size,
                                   progress_cb, interrupt_cb, bps)
    finally:
        channel.close()
    if progress_cb:
        progress_cb(1.0, "")
    return data


# ---------------------------------------------------------------------------
# Direct-disk helpers (the co-located natives' fast path)
#
# When the addon and server share a filesystem, the payloads never need
# to cross the socket: the addon writes/reads them on disk directly.
# Only upload_atomic still touches the socket, and just for a tiny
# upload_notify_staged control message so the server's state machine advances
# exactly as the streamed path would (UploadLanded -> Data::Uploaded,
# stale-build invalidation).
# ---------------------------------------------------------------------------

def _atomic_write_disk(path: str, data: bytes) -> None:
    """Write *data* to *path* via a sibling tempfile + ``os.replace``.

    ``os.replace`` is atomic on POSIX and on Windows NTFS, so a reader
    (a racing status reconcile, the build worker) never observes a
    half-written file. Mirrors the server's temp+rename staging.
    """
    directory = os.path.dirname(path) or "."
    tmp = os.path.join(
        directory,
        f"{os.path.basename(path)}.tmp.{os.getpid()}.{uuid.uuid4().hex}",
    )
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def _notify_upload_via_channel(channel_opener: Callable, request_data: dict,
                               sent: list) -> None:
    """Send a payload-free upload notice and await OK. ``sent`` gets True
    once the notice is on the wire whole: from then on the staged files are
    the server's to put in place or remove."""
    channel = channel_opener()
    channel.settimeout(_TRANSFER_CHANNEL_TIMEOUT_S)
    try:
        _send_json_header(channel, request_data)
        sent.append(True)
        _read_ok_response(channel)
    finally:
        channel.close()


def _upload_atomic_via_disk(
    channel_opener: Callable,
    project_root: str,
    data: bytes,
    param: bytes,
    project_name: str,
    progress_cb: Callable | None,
    interrupt_cb: Callable | None,
    data_hash: str,
    param_hash: str,
) -> None:
    """Write the pickles to disk, then notify the co-located server.

    The addon mints the ``upload_id`` and carries it on the notify so
    the server stamps that exact id (the streamed path mints its own
    server-side). The pickles are written to the staging folder beside the
    projects, under the upload's id, and the server moves them in as it takes
    the upload: written in place, an upload the server refused (a build in
    flight, another project running) or an Abort between the two had already
    replaced them. Not in the project's folder, which is the server's to make:
    staged there, a Delete removing the folder met them (and failed on a
    folder not empty), or the staging made the deleted folder again.
    """
    if project_name is None:
        raise Exception("Project name is not set.")
    if not data and not param:
        raise Exception("upload_atomic requires at least one payload.")
    if progress_cb:
        progress_cb(0.0, format_traffic(0))

    upload_id = uuid.uuid4().hex[:12]
    os.makedirs(os.path.dirname(staged_upload_path(project_root, project_name, DATA_PICKLE, upload_id)),
                exist_ok=True)
    has_data = bool(data)
    has_param = bool(param)

    staged = []
    sent: list = []
    try:
        for present, name, payload in ((has_data, DATA_PICKLE, data),
                                       (has_param, PARAM_PICKLE, param)):
            if not present:
                continue
            if interrupt_cb and interrupt_cb():
                raise Exception("Upload interrupted.")
            path = staged_upload_path(project_root, project_name, name, upload_id)
            _atomic_write_disk(path, payload)
            staged.append(path)

        # The big bytes are on disk now; only this tiny control message
        # crosses the socket so the server advances its state machine.
        _notify_upload_via_channel(
            channel_opener,
            {
                "request": "upload_notify_staged",
                "name": project_name,
                "upload_id": upload_id,
                "data_hash": data_hash,
                "param_hash": param_hash,
                "has_data": has_data,
                "has_param": has_param,
            },
            sent,
        )
    finally:
        # The staged files are removed here only while the server never had
        # the notice. Once it has, they are the server's: put in place as the
        # upload lands, removed by the server as it refuses it. Removed here
        # as well, the removal raced the server's (its refusal, "busy with
        # project ...", was replaced by this file not being found), and a
        # notice whose answer timed out while the server still committed had
        # its files removed under the commit, the upload lost.
        if not sent:
            for path in staged:
                os.remove(path)
    if progress_cb:
        progress_cb(1.0, "")


def _open_shared_for_read(path: str):
    """Open ``path`` to read it in binary, letting another process remove or
    replace it meanwhile.

    The files read here are a co-located solver's, which it removes and
    renames over (the frames past a resume point, old frames, a frame's file
    put in place): on Windows a file Python's ``open`` holds cannot be
    removed or renamed over, and the solver, refused, stopped with a panic
    and the run was reported crashed. Elsewhere ``open`` already allows it."""
    if sys.platform != "win32":
        return open(path, "rb")
    import ctypes
    import msvcrt
    from ctypes import wintypes

    GENERIC_READ = 0x80000000
    SHARE_ALL = 0x1 | 0x2 | 0x4  # FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE
    OPEN_EXISTING = 3
    FILE_ATTRIBUTE_NORMAL = 0x80
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateFileW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    kernel32.CreateFileW.restype = wintypes.HANDLE
    handle = kernel32.CreateFileW(path, GENERIC_READ, SHARE_ALL, None,
                                  OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, None)
    if handle is None or handle == wintypes.HANDLE(-1).value:
        error = ctypes.get_last_error()
        raise OSError(error, ctypes.FormatError(error), path)
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except Exception:
        kernel32.CloseHandle(handle)
        raise
    return os.fdopen(fd, "rb")


def _receive_via_disk(
    remote_path: str,
    progress_cb: Callable | None,
    interrupt_cb: Callable | None,
) -> bytes:
    """Read a file straight off disk (data_receive equivalent)."""
    if progress_cb:
        progress_cb(0.0, format_traffic(0))
    if interrupt_cb and interrupt_cb():
        raise Exception("Data receive interrupted.")
    if not os.path.isfile(remote_path):
        raise Exception(f"File not found: {remote_path}")
    with _open_shared_for_read(remote_path) as f:
        data = f.read()
    if progress_cb:
        progress_cb(1.0, "")
    return data


# ---------------------------------------------------------------------------
# The build check of a server on the solver host
# ---------------------------------------------------------------------------

def _remote_other_build(self, response: dict) -> str:
    """Why the server that answered on the solver host is not one to use, or "".

    A server left running there (by an earlier connection, another Blender or a
    terminal) takes its solves from its own build, whatever Compute Device and
    GPU Backend are shown, so it is held to them as a local server is: the
    selection the connection was made with, replaced by the one Start Server
    was last given. Nothing to compare (another protocol version, which the
    handshake stops, or a host listing holding no build for the selection,
    which Start Server refuses by name) is not refused.
    """
    from . import remote_builds
    from .connection import (
        DEVICE_CPU,
        DEVICE_GPU,
        remote_server_binary,
        remote_target_dir,
    )

    if str(response.get("protocol_version")) != PROTOCOL_VERSION:
        return ""
    root = remote_builds.normalize_root(self._directory)

    def target_dir(device):
        found = remote_server_binary(
            root, remote_builds.cached_builds(), device, self._gpu_backend)
        if found is None:
            return None
        return remote_target_dir(found) or posixpath.join(root, "target")

    expected = target_dir(self._device)
    if expected is None:
        return ""
    found = str(response.get("solver_target_dir") or "")
    if found and _same_remote_directory(self, found, expected):
        return ""
    other = DEVICE_CPU if self._device == DEVICE_GPU else DEVICE_GPU
    there = target_dir(other)
    remedy = (
        f"Press Force Terminate Process to end the server on port "
        f"{self._port}, then Start Server"
    )
    if found and there and _same_remote_directory(self, found, there):
        remedy += f", or set Compute Device to {other} and Start Server to use it"
    what = f"the build in {found}" if found else "a build it does not report"
    return (
        f"A solver server is already running on port {self._port} of the "
        f"solver host, and its runs use {what}. Compute Device is set to "
        f"{self._device}, whose build is in {expected}. {remedy}."
    )


def _remote_lacks_selected_build(self) -> bool:
    """Whether the solver host was listed and holds no build of the connection's
    selection under its path, so no server there can be held to one."""
    from . import remote_builds
    from .connection import remote_server_binary

    return remote_builds.has_probed() and remote_server_binary(
        remote_builds.normalize_root(self._directory),
        remote_builds.cached_builds(), self._device, self._gpu_backend) is None


def _remote_foreign_tree_warning(self, response: dict) -> str:
    """The warning for a server taken although it runs from outside the
    connection's path, or "".

    With no build of the selection under the path (a mistyped path, a tree not
    built), :func:`_remote_other_build` has nothing to compare and accepts a
    server some other tree left on the port. It reads as ready to run, so the
    user is told whose build the runs take. Not a refusal.
    """
    from . import remote_builds

    if str(response.get("protocol_version")) != PROTOCOL_VERSION:
        return ""
    found = str(response.get("solver_target_dir") or "")
    if not found or not self.lacks_selected_build():
        return ""
    root = remote_builds.normalize_root(self._directory)
    where = _where_is_remote_build(self, root, found)
    if where == "missing":
        return iface_(
            "The solver path {path} does not exist on the solver host. The "
            "server running on port {port} takes its runs from {found}."
        ).format(path=root, port=self._port, found=found)
    if where == "outside":
        return iface_(
            "The solver path {path} holds no {device} build. The server "
            "running on port {port} takes its runs from {found}, outside "
            "that path."
        ).format(path=root, device=self._device, port=self._port, found=found)
    return ""


def _where_is_remote_build(self, root: str, found: str) -> str:
    """"missing" for a *root* the solver host does not have, else whether
    *found* is "inside" or "outside" it; "" when the host could not be asked."""
    cache = self.__dict__.setdefault("_build_places", {})
    if (root, found) not in cache:
        there = remote_shell.path_word(found)
        # A relative path is relative to the login's home, as every command of
        # an SSH connection takes it. The path itself may not exist, so the
        # command is not run from it.
        home = self.backend_type == "ssh" and not self.container
        result = self.exec_command(
            f"if [ ! -d {remote_shell.path_word(root)} ]; then echo missing; "
            f"else r=$(cd {remote_shell.path_word(root)} && pwd -P); "
            f"f=$(cd {there} 2>/dev/null && pwd -P) || f={there}; "
            'case "$f/" in "${r%/}"/*) echo inside;; *) echo outside;; esac; fi',
            shell=True,
            cwd="~" if home else "/",
        )
        answer = [line.strip() for line in result.get("stdout", [])]
        said = [word for word in ("missing", "inside", "outside") if word in answer]
        if not said:
            return ""
        # A path that does not exist may be made while connected.
        if said[0] == "missing":
            return "missing"
        cache[(root, found)] = said[0]
    return cache[(root, found)]


def _same_remote_directory(self, left: str, right: str) -> bool:
    """Whether two paths name one directory on the solver host, which only the
    host can say: the root may be spelled with ``~`` or through a link."""
    if left == right:
        return True
    cache = self.__dict__.setdefault("_same_directories", {})
    if (left, right) not in cache:
        result = self.exec_command(
            f"if [ {remote_shell.path_word(left)} -ef "
            f"{remote_shell.path_word(right)} ]; then echo same; "
            "else echo differ; fi",
            shell=True,
        )
        answer = [line.strip() for line in result.get("stdout", [])]
        if "same" not in answer and "differ" not in answer:
            # The command did not run, which says nothing about the paths:
            # not remembered, so the next answer asks again.
            raise ConnectionError(
                "Could not compare the solver host's build directories: "
                + " ".join(result.get("stderr", []))
            )
        cache[(left, right)] = "same" in answer
    return cache[(left, right)]


# ---------------------------------------------------------------------------
# SSH backend
# ---------------------------------------------------------------------------

class SSHBackend:
    """Connection via paramiko SSH client, optionally forwarded into Docker."""

    def __init__(
        self,
        instance: Any,  # paramiko.SSHClient
        directory: str,
        port: int,
        container: str = "",
        jump_clients: list | None = None,
        device: str = "GPU",
        gpu_backend: str = "AUTO",
    ) -> None:
        self._instance = instance
        self._directory = directory
        self._port = port
        self._container = container
        # The jump hosts the session is tunneled through, ordered outward from
        # this machine. Each one carries the channel the next hop runs over, so
        # the backend owns them for as long as it owns the session and closes
        # them in reverse on disconnect.
        self._jump_clients = list(jump_clients or [])
        # WHICH BUILD ON THE SOLVER HOST A RUN USES, held here for the same
        # reason the natives hold it: the launch happens at Start Server rather
        # than at connect, so a Stop/Start cycle has to make the same two
        # choices the connection did. Which DIRECTORY each answers to is asked
        # of the host, once, by `core.remote_builds`.
        self._device = device
        self._gpu_backend = gpu_backend

    other_build_refusal = _remote_other_build
    lacks_selected_build = _remote_lacks_selected_build
    foreign_tree_warning = _remote_foreign_tree_warning

    @property
    def backend_type(self) -> str:
        return "ssh"

    @property
    def current_directory(self) -> str:
        return self._directory

    @property
    def server_port(self) -> int:
        return self._port

    @property
    def container(self) -> str:
        return self._container

    def open_channel(self) -> Any:
        transport = self._instance.get_transport()
        return transport.open_channel(
            kind="direct-tcpip",
            dest_addr=("localhost", self._port),
            src_addr=("localhost", 0),
            # Unbounded, paramiko waits an hour for a host that has stopped
            # answering, on the I/O worker or Blender's main thread.
            timeout=_QUERY_CHANNEL_TIMEOUT_S,
        )

    def exec_command(
        self, command: str, *, shell: bool = False, cwd: str | None = None,
        timeout: float | None = None,
    ) -> dict:
        cwd = cwd or self._directory
        if shell:
            command = f"/bin/sh -c {shlex.quote(command)}"
        if timeout is not None:
            command = bounded_command(command, timeout)
        if self._container and not command.startswith("docker"):
            command = remote_shell.docker_exec(cwd, self._container, command)
        elif not self._container:
            command = remote_shell.in_directory(cwd, command)
        try:
            _stdin, stdout, stderr = self._instance.exec_command(
                command,
                timeout=None if timeout is None else timeout + 1.0,
            )
            # No command here is given input. Left open, one that reads it
            # (a bare ``cat``, a prompt for a password) waits forever.
            stdout.channel.shutdown_write()
            # Both streams are read to their ends, side by side, before the
            # exit status is asked for. The far side stops writing a stream
            # once its channel window is full, so a command with more output
            # than the window never exits while nothing reads it, and the
            # wait for its status then never returns.
            with ThreadPoolExecutor(max_workers=1) as pool:
                pending = pool.submit(stderr.read)
                output = stdout.read().decode(errors="replace")
                error_output = pending.result().decode(errors="replace")
            exit_code = stdout.channel.recv_exit_status()
        except Exception as e:
            return {"exit_code": 1, "stdout": [], "stderr": [str(e)]}
        return {
            "exit_code": exit_code,
            "stdout": command_lines(output),
            "stderr": command_lines(error_output),
        }

    def query(self, args: dict, project_name: str, chunk_size: int = DEFAULT_CHUNK_SIZE) -> tuple[dict, bool]:
        return _query_via_channel(self.open_channel, args, project_name, chunk_size)

    def send_data(self, remote_path, data, project_name, *, chunk_size=DEFAULT_CHUNK_SIZE,
                  progress_cb=None, interrupt_cb=None, bps_window=3.0):
        _send_via_channel(self.open_channel, remote_path, data, project_name,
                          chunk_size, progress_cb, interrupt_cb, bps_window)

    def upload_atomic(self, project_root, data, param, project_name, *,
                      data_hash="", param_hash="",
                      chunk_size=DEFAULT_CHUNK_SIZE,
                      progress_cb=None, interrupt_cb=None, bps_window=3.0):
        _upload_atomic_via_channel(
            self.open_channel, project_root, data, param, project_name,
            chunk_size, progress_cb, interrupt_cb, bps_window,
            data_hash=data_hash, param_hash=param_hash,
        )

    def receive_data(self, remote_path, project_name, *, chunk_size=DEFAULT_CHUNK_SIZE,
                     progress_cb=None, interrupt_cb=None, bps_window=3.0):
        return _receive_via_channel(self.open_channel, remote_path, project_name,
                                    chunk_size, progress_cb, interrupt_cb, bps_window)

    def disconnect(self) -> None:
        # The hops are closed whatever the target's close raises; the error
        # still propagates.
        try:
            if self._instance:
                instance, self._instance = self._instance, None
                instance.close()
        finally:
            # Closed from the far end inward, so a hop is only torn down once
            # nothing is still tunneled over it.
            _close_jump_clients(self._jump_clients)

    def is_alive(self) -> bool:
        """Whether the host still answers over this connection.

        Asked after an exchange failed, and it asks the host rather than the
        transport's own flag: a half-open connection keeps that flag set.
        """
        if not self._instance:
            return False
        try:
            transport = self._instance.get_transport()
            if transport is None or not transport.is_active():
                return False
            transport.open_session(timeout=_SSH_PROBE_TIMEOUT_S).close()
        except Exception as exc:
            # A refusal of the session (``ChannelException``, which carries
            # the host's reason code) is an answer.
            return isinstance(getattr(exc, "code", None), int)
        return True


# ---------------------------------------------------------------------------
# Docker backend
# ---------------------------------------------------------------------------

class DockerBackend:
    """Connection via Docker API (local Docker socket)."""

    def __init__(
        self,
        instance: Any,
        directory: str,
        port: int,
        container: str = "",
        device: str = "GPU",
        gpu_backend: str = "AUTO",
    ) -> None:
        self._instance = instance  # docker container object
        self._directory = directory
        self._port = port
        self._container = container
        # The same two answers the SSH backend holds, for the same reason.
        self._device = device
        self._gpu_backend = gpu_backend

    other_build_refusal = _remote_other_build
    lacks_selected_build = _remote_lacks_selected_build
    foreign_tree_warning = _remote_foreign_tree_warning

    @property
    def backend_type(self) -> str:
        return "docker"

    @property
    def current_directory(self) -> str:
        return self._directory

    @property
    def server_port(self) -> int:
        return self._port

    @property
    def container(self) -> str:
        return self._container

    def open_channel(self) -> socket.socket:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.connect(("localhost", self._port))
        return s

    def exec_command(
        self, command: str, *, shell: bool = False, cwd: str | None = None,
        timeout: float | None = None,
    ) -> dict:
        cwd = cwd or self._directory
        if shell:
            command = f"/bin/sh -c {shlex.quote(command)}"
        if timeout is not None:
            command = bounded_command(command, timeout)
        try:
            # ``demux=True`` keeps the container's two streams apart. Muxed
            # together they cannot both be reported: the caller that reads
            # stdout (the launch loop polling progress.log) would swallow a
            # diagnostic written to stderr, and a caller that reads stderr
            # would swallow the output it asked for. Keeping stdout on a
            # failing command matters for the same reason: a script that
            # printed how far it got before exiting non-zero is the only
            # description of that failure there is, and a Start Server whose
            # container-side script died has nothing else to show for it.
            exit_code, streams = self._instance.exec_run(
                command, workdir=cwd, demux=True
            )
            raw_out, raw_err = streams if isinstance(streams, tuple) else (streams, None)
        except Exception as e:
            return {"exit_code": 1, "stdout": [], "stderr": [str(e)]}
        return {
            "exit_code": exit_code,
            "stdout": command_lines((raw_out or b"").decode(errors="replace")),
            "stderr": command_lines((raw_err or b"").decode(errors="replace")),
        }

    def query(self, args: dict, project_name: str, chunk_size: int = DEFAULT_CHUNK_SIZE) -> tuple[dict, bool]:
        return _query_via_channel(self.open_channel, args, project_name, chunk_size)

    def send_data(self, remote_path, data, project_name, *, chunk_size=DEFAULT_CHUNK_SIZE,
                  progress_cb=None, interrupt_cb=None, bps_window=3.0):
        _send_via_channel(self.open_channel, remote_path, data, project_name,
                          chunk_size, progress_cb, interrupt_cb, bps_window)

    def upload_atomic(self, project_root, data, param, project_name, *,
                      data_hash="", param_hash="",
                      chunk_size=DEFAULT_CHUNK_SIZE,
                      progress_cb=None, interrupt_cb=None, bps_window=3.0):
        _upload_atomic_via_channel(
            self.open_channel, project_root, data, param, project_name,
            chunk_size, progress_cb, interrupt_cb, bps_window,
            data_hash=data_hash, param_hash=param_hash,
        )

    def receive_data(self, remote_path, project_name, *, chunk_size=DEFAULT_CHUNK_SIZE,
                     progress_cb=None, interrupt_cb=None, bps_window=3.0):
        return _receive_via_channel(self.open_channel, remote_path, project_name,
                                    chunk_size, progress_cb, interrupt_cb, bps_window)

    def disconnect(self) -> None:
        self._instance = None

    def is_alive(self) -> bool:
        # Cheap pre-gate: disconnect() nulls the handle.
        if self._instance is None:
            return False
        # The connection is the container: ask the daemon whether it still
        # runs, so a stopped or crashed container is detected rather than
        # reported alive just because the handle was set. Not the server's
        # port, which is closed whenever the server is (before Start Server,
        # after Stop Server, after a crash): read as the connection, a launch
        # that failed or an upload into a stopped server tore down a working
        # connection, where over SSH the same failure is an error the panel
        # shows on the connection it keeps.
        try:
            self._instance.reload()
            return self._instance.status == "running"
        except Exception:
            return False


# ---------------------------------------------------------------------------
# What the three native backends share
#
# Windows, macOS and Linux each run the solver on this machine and talk to it
# over localhost, so they do the same thing for every member below. Each
# backend class takes these as its methods.
# ---------------------------------------------------------------------------

def _native_open_channel(self) -> socket.socket:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.connect(("localhost", self._port))
    return s


def local_command_text(raw: bytes) -> str:
    """The text a command run on this machine wrote.

    Elsewhere that is UTF-8. On Windows a program writes in whatever its
    author chose: cmd's own commands and most console tools write in the
    console's code page (cp932 on a Japanese Windows), the solver, Python and
    git in UTF-8. Read only as UTF-8, a localized ``dir`` came back as a row of
    replacement characters. Output that is valid UTF-8 is read as such, which
    text in a legacy code page practically never is; any other is read in the
    console's code page.
    """
    if os.name != "nt":
        return raw.decode("utf-8", "replace")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode(CONSOLE_CODEC, "replace")


def _kill_process_tree(process: subprocess.Popen) -> None:
    """End *process* and everything it started.

    ``kill`` alone ends the shell of a ``shell=True`` command: what the shell
    started runs on and holds the output pipes, so the read after it waits for
    that to finish, and the timeout bounds nothing. On POSIX the process leads
    a session of its own (see the caller), so its group is all of them.
    """
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(process.pid)],
            stdin=subprocess.DEVNULL, capture_output=True, timeout=30,
            creationflags=NO_WINDOW,
        )
        process.kill()
        return
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        # The whole group has already ended.
        pass


def _native_exec_command(
    self, command: str, *, shell: bool = False, cwd: str | None = None,
    timeout: float | None = None,
) -> dict:
    cwd = cwd or self._directory
    try:
        # Without a shell a POSIX ``Popen`` takes the whole string as the name
        # of one program, so "git pull" would be a program called "git pull".
        # It is split into words, as ``docker exec`` splits it; Windows takes
        # a command line as it is.
        if isinstance(command, str) and not shell and os.name != "nt":
            command = shlex.split(command)
        # No input, as on the other backends: inherited, a command that
        # reads waits on whatever Blender was started from.
        process = subprocess.Popen(
            command, shell=shell, cwd=cwd, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=NO_WINDOW,
            start_new_session=os.name != "nt",
        )
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            _kill_process_tree(process)
            # Bounded as well: a process that left the tree (its own session,
            # or orphaned on Windows) can still hold a pipe.
            stdout, stderr = process.communicate(timeout=10)
            return {
                "exit_code": 124,
                "stdout": command_lines(local_command_text(stdout)),
                "stderr": ["command timed out"],
            }
        return {
            "exit_code": process.returncode,
            "stdout": command_lines(local_command_text(stdout)),
            "stderr": command_lines(local_command_text(stderr)),
        }
    except Exception as e:
        return {"exit_code": 1, "stdout": [], "stderr": [str(e)]}


def _native_send_data(self, remote_path, data, project_name, *,
                      chunk_size=DEFAULT_CHUNK_SIZE,
                      progress_cb=None, interrupt_cb=None, bps_window=3.0):
    # Over the channel even when co-located: the server confines the write
    # to the project's transfer folder and refuses it while the project is
    # being deleted, under its files lock. Written straight to the shared
    # filesystem, it reached any path (the build marker among them) and made
    # a deleted folder again. It carries small debug payloads only.
    _send_via_channel(self.open_channel, remote_path, data, project_name,
                      chunk_size, progress_cb, interrupt_cb, bps_window)


def _native_upload_atomic(self, project_root, data, param, project_name, *,
                          data_hash="", param_hash="",
                          chunk_size=DEFAULT_CHUNK_SIZE,
                          progress_cb=None, interrupt_cb=None, bps_window=3.0):
    if _force_tcp():
        _upload_atomic_via_channel(
            self.open_channel, project_root, data, param, project_name,
            chunk_size, progress_cb, interrupt_cb, bps_window,
            data_hash=data_hash, param_hash=param_hash,
        )
    else:
        _upload_atomic_via_disk(
            self.open_channel, project_root, data, param, project_name,
            progress_cb, interrupt_cb, data_hash, param_hash,
        )


def _native_receive_data(self, remote_path, project_name, *,
                         chunk_size=DEFAULT_CHUNK_SIZE,
                         progress_cb=None, interrupt_cb=None, bps_window=3.0):
    if _force_tcp():
        return _receive_via_channel(self.open_channel, remote_path, project_name,
                                    chunk_size, progress_cb, interrupt_cb, bps_window)
    return _receive_via_disk(remote_path, progress_cb, interrupt_cb)


def _native_stop_server(self) -> KillReport:
    """Terminate the local server subprocess but keep the backend alive.

    Two paths:

    - **Owned** (we spawned it): terminate the Popen handle.
    - **Attach mode** (``_process is None``): the addon adopted a
      pre-existing ``ppf-cts-server`` (Blender restart, addon reload,
      etc). ``kill_local_server`` ends the listener on ``self._port``,
      which gives the user a working Stop button regardless of how the
      server was started. On Windows it ends that listener with its
      process tree. On macOS and Linux it finds the process listening on
      the port and kills that one: SIGTERM first, because the server
      passes a cancel to an in-flight build worker on its own shutdown
      path, then SIGKILL for a survivor.

    THE ATTACH KILL IS SCOPED TO THIS BACKEND'S PORT, and a name match
    would be wrong here. The binary name is unique to this project but not
    unique on the host: the rig runs one ``ppf-cts-server`` per worker slot,
    each on its own port, and every worker sets
    ``PPF_{WIN,MAC,LINUX}_NATIVE_NO_SPAWN``, so this branch is the only
    stop path a native connection takes. A name-wide kill would reach into
    another worker's run and end its solve mid-flight, which
    ``bl_server_stop_is_real`` states as the invariant both POSIX kill
    patterns must carry the port. On Windows the listener's pid is read
    from ``netstat``, scoped the same way.
    """
    if self._process and self._process.poll() is None:
        pid = self._process.pid
        if os.name == "nt":
            # A terminate ends the server alone, and the solver it spawned
            # inherited the listen socket and keeps the port bound: the tree
            # goes with it, as for a server this process did not start.
            report = kill_local_server(self._port)
            if self._process.poll() is None:
                self._process.kill()
                self._process.wait(timeout=5)
        else:
            self._process.terminate()
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.kill()
            report = KillReport("this machine", self._port, killed=(pid,))
    else:
        # None spawned here, or ours has exited: what listens on the port now
        # is what the artist asks to stop.
        report = kill_local_server(self._port)
    self._process = None
    return report


def _native_server_alive(self) -> bool:
    """Whether the server runs: what ``start_server`` asks before it spawns."""
    # Owned process: cheap poll on the Popen handle.
    if self._process is not None:
        return self._process.poll() is None
    # Attach mode (and test mode): we don't own the process, so
    # poll the port instead. A successful TCMD probe is the
    # liveness signal the rest of the backend cares about.
    from .connection import _probe_ppf_cts_server
    return _probe_ppf_cts_server(self._port)


def _native_build_resolver(self, server_binary: str):
    """*server_binary* of ``connection`` for the GPU build this backend runs."""
    from . import connection
    resolve = getattr(connection, server_binary)
    if server_binary == "mac_native_server_binary":
        return resolve
    return lambda root, device: resolve(root, device, self._gpu_backend)


def _native_refuse_other_build(self, server_binary: str) -> None:
    """Refuse a server Start Server would attach to that runs another build.

    One this backend spawned is its own while it runs. Another may have taken
    the port since Connect looked, from another Blender or a terminal, with
    the other Compute Device's build. *server_binary* names the platform's
    binary resolver in ``connection``.
    """
    if self._process is not None and self._process.poll() is None:
        return
    from . import connection
    connection.check_running_server(
        connection._query_ppf_cts_server(self._port), self._directory,
        self._port, self._device, _native_build_resolver(self, server_binary),
    )


def _native_other_build(server_binary: str):
    """A backend's ``other_build_refusal``: why the server that answered is
    not one to use, or "".

    One this backend spawned and that still runs is its own. Any other server
    on the port (started from a terminal or another Blender since Connect
    looked, or in the place of one that exited) is held to the same build
    check as Connect: its runs take the solver of its own build, whatever
    Compute Device is shown.
    """
    def other_build_refusal(self, response: dict) -> str:
        if self._process is not None and self._process.poll() is None:
            return ""
        from . import connection
        try:
            connection.check_running_server(
                response, self._directory, self._port, self._device,
                _native_build_resolver(self, server_binary),
            )
        except connection.NativeServerMismatch as e:
            return str(e)
        return ""

    return other_build_refusal


def _native_is_alive(self) -> bool:
    # The connection is this machine, which a stopped server does not take
    # away: there is no transport to lose, so it is always usable. Read as
    # the server's process or port, as the Docker backend once read its port,
    # a failure while the server was down (an upload into a server that had
    # stopped or crashed, or before Start Server) tore down the connection,
    # where over SSH the same failure is an error shown on the connection it
    # keeps.
    return True


# ---------------------------------------------------------------------------
# Windows native backend
# ---------------------------------------------------------------------------

class WinNativeBackend:
    """Connection to a locally-launched Windows native solver."""

    def __init__(
        self,
        directory: str,
        port: int,
        process: subprocess.Popen,
        device: str = "GPU",
        gpu_backend: str = "AUTO",
    ) -> None:
        self._directory = directory
        self._port = port
        self._process = process
        # HELD FOR THE RESTART PATH. `start_server` re-spawns after a
        # user-issued Stop, and a restart that forgot the choice would come
        # back on the other build with nothing saying so. The accelerator is
        # held for the same reason: a root carrying CUDA and ROCm would
        # otherwise restart on whichever one the rule picks rather than on the
        # one the artist chose.
        self._device = device
        self._gpu_backend = gpu_backend

    @property
    def backend_type(self) -> str:
        return "win_native"

    @property
    def current_directory(self) -> str:
        return self._directory

    @property
    def server_port(self) -> int:
        return self._port

    open_channel = _native_open_channel
    exec_command = _native_exec_command

    def query(self, args: dict, project_name: str, chunk_size: int = DEFAULT_CHUNK_SIZE) -> tuple[dict, bool]:
        return _query_via_channel(self.open_channel, args, project_name, chunk_size)

    send_data = _native_send_data
    upload_atomic = _native_upload_atomic
    receive_data = _native_receive_data
    stop_server = _native_stop_server

    def start_server(
        self, cuda_device: int = AUTOMATIC, cuda_device_uuid: str = "",
        idle_timeout: int | None = None,
    ) -> bool:
        """Launch ``ppf-cts-server.exe`` on CUDA device *cuda_device*.

        No-op if the process is already alive (Start clicked twice) or in test
        mode where an external orchestrator owns the server.
        ``spawn_win_native_server`` also returns None when a ppf-cts-server is
        already on the port (attach mode), so ``_process`` legitimately stays
        None there.

        Returns True when a server was actually spawned, so the caller can say
        whether the device selection reached anything."""
        if self._server_alive():
            self._refuse_other_build("win_native_server_binary")
            return False
        from .connection import spawn_win_native_server
        self._process = spawn_win_native_server(
            self._directory,
            self._port,
            cuda_device,
            cuda_device_uuid,
            self._device,
            self._gpu_backend,
            idle_timeout,
        )
        return self._process is not None

    def disconnect(self) -> None:
        """Sever the addon's reference to the server without stopping it.

        Matches its sibling natives: the server keeps running so a
        subsequent Connect attaches via the probe path in
        ``spawn_win_native_server`` instead of trying to spawn a new
        ``ppf-cts-server.exe`` and colliding with the still-bound port.

        Why this is a no-op rather than a terminate: on Windows the
        spawned ``ppf-contact-solver.exe`` solver subprocess inherits
        the listen socket from its parent (Rust's ``Command::spawn``
        defaults to ``bInheritHandles=TRUE``, tokio's ``TcpListener``
        doesn't mark sockets non-inheritable). Killing the parent
        leaves the orphan solver squatting on port 9090: netstat shows
        it bound to a non-existent PID and the probe times out
        because no one's accepting, surfacing as ``Port N is in use``
        on the next Connect attempt.

        Explicit teardown (Stop button) still goes through
        ``stop_server`` if the user really wants to terminate the
        server -- this just decouples it from the routine disconnect
        triggered by ``load_pre`` / atexit / the addon's own
        DisconnectRequested flow.
        """
        return

    is_alive = _native_is_alive
    _server_alive = _native_server_alive
    _refuse_other_build = _native_refuse_other_build
    other_build_refusal = _native_other_build("win_native_server_binary")


# ---------------------------------------------------------------------------
# macOS native backend
# ---------------------------------------------------------------------------

class MacNativeBackend:
    """Connection to a locally-launched macOS native solver."""

    def __init__(
        self,
        directory: str,
        port: int,
        process: subprocess.Popen,
        device: str = "GPU",
    ) -> None:
        self._directory = directory
        self._port = port
        self._process = process
        # HELD FOR THE RESTART PATH. `start_server` re-spawns after a
        # user-issued Stop, and a restart that forgot the choice would come
        # back on the other build with nothing saying so.
        self._device = device

    @property
    def backend_type(self) -> str:
        return "mac_native"

    @property
    def current_directory(self) -> str:
        return self._directory

    @property
    def server_port(self) -> int:
        return self._port

    open_channel = _native_open_channel
    exec_command = _native_exec_command

    def query(self, args: dict, project_name: str, chunk_size: int = DEFAULT_CHUNK_SIZE) -> tuple[dict, bool]:
        return _query_via_channel(self.open_channel, args, project_name, chunk_size)

    send_data = _native_send_data
    upload_atomic = _native_upload_atomic
    receive_data = _native_receive_data
    stop_server = _native_stop_server

    def start_server(self, idle_timeout: int | None = None) -> bool:
        """Launch ``ppf-cts-server`` from the solver root.

        Takes no device argument: the Metal backend opens the system default
        device and offers no way to name another, so there is no selection to
        deliver.

        No-op if the process is already alive (Start clicked twice) or in test
        mode where an external orchestrator owns the server.
        ``spawn_mac_native_server`` also returns None when a ppf-cts-server is
        already on the port (attach mode), so ``_process`` legitimately stays
        None there.

        Returns True when a server was actually spawned, so the caller can say
        whether it started one or attached to one already running.
        """
        if self._server_alive():
            self._refuse_other_build("mac_native_server_binary")
            return False
        from .connection import spawn_mac_native_server
        self._process = spawn_mac_native_server(
            self._directory, self._port, self._device, idle_timeout
        )
        return self._process is not None

    def disconnect(self) -> None:
        """Sever the addon's reference to the server without stopping it.

        Matches its sibling natives: the server keeps running so a
        subsequent Connect attaches through the probe path in
        ``spawn_mac_native_server`` instead of spawning a second
        ``ppf-cts-server`` against a port the first one still holds.

        Explicit teardown (Stop button) still goes through ``stop_server`` if
        the user wants the server gone; this only decouples that from the
        routine disconnect triggered by ``load_pre`` / atexit / the addon's
        own DisconnectRequested flow.
        """
        return

    is_alive = _native_is_alive
    _server_alive = _native_server_alive
    _refuse_other_build = _native_refuse_other_build
    other_build_refusal = _native_other_build("mac_native_server_binary")


# ---------------------------------------------------------------------------
# Linux native backend
# ---------------------------------------------------------------------------

class LinuxNativeBackend:
    """Connection to a locally-launched Linux native solver."""

    def __init__(
        self,
        directory: str,
        port: int,
        process: subprocess.Popen,
        device: str = "GPU",
        gpu_backend: str = "AUTO",
    ) -> None:
        self._directory = directory
        self._port = port
        self._process = process
        # HELD FOR THE RESTART PATH. `start_server` re-spawns after a
        # user-issued Stop, and a restart that forgot the choice would come
        # back on the other build with nothing saying so. The accelerator is
        # held for the same reason: a root carrying CUDA and ROCm would
        # otherwise restart on whichever one the rule picks rather than on the
        # one the artist chose.
        self._device = device
        self._gpu_backend = gpu_backend

    @property
    def backend_type(self) -> str:
        return "linux_native"

    @property
    def current_directory(self) -> str:
        return self._directory

    @property
    def server_port(self) -> int:
        return self._port

    open_channel = _native_open_channel
    exec_command = _native_exec_command

    def query(self, args: dict, project_name: str, chunk_size: int = DEFAULT_CHUNK_SIZE) -> tuple[dict, bool]:
        return _query_via_channel(self.open_channel, args, project_name, chunk_size)

    send_data = _native_send_data
    upload_atomic = _native_upload_atomic
    receive_data = _native_receive_data
    stop_server = _native_stop_server

    def start_server(
        self, cuda_device: int = AUTOMATIC, cuda_device_uuid: str = "",
        idle_timeout: int | None = None,
    ) -> bool:
        """Launch ``ppf-cts-server`` from the solver root, on CUDA device *cuda_device*.

        IT TAKES A DEVICE AND THE macOS TWIN DOES NOT. Linux is where the GPU
        picker has something to say: a CUDA machine numbers its cards, so the
        panel's choice has to reach the launch. Metal opens the system default
        device and offers no way to name another.

        No-op if the process is already alive (Start clicked twice) or in test
        mode where an external orchestrator owns the server.
        ``spawn_linux_native_server`` also returns None when a ppf-cts-server is
        already on the port (attach mode), so ``_process`` legitimately stays
        None there.

        Returns True when a server was actually spawned, so the caller can say
        whether the device selection reached anything.
        """
        if self._server_alive():
            self._refuse_other_build("linux_native_server_binary")
            return False
        from .connection import spawn_linux_native_server
        self._process = spawn_linux_native_server(
            self._directory,
            self._port,
            cuda_device,
            cuda_device_uuid,
            self._device,
            self._gpu_backend,
            idle_timeout,
        )
        return self._process is not None

    def disconnect(self) -> None:
        """Sever the addon's reference to the server without stopping it.

        Matches its Windows and macOS twins: the server keeps running so a
        subsequent Connect attaches through the probe path in
        ``spawn_linux_native_server`` instead of spawning a second
        ``ppf-cts-server`` against a port the first one still holds.

        Explicit teardown (Stop button) still goes through ``stop_server`` if
        the user wants the server gone; this only decouples that from the
        routine disconnect triggered by ``load_pre`` / atexit / the addon's
        own DisconnectRequested flow.
        """
        return

    is_alive = _native_is_alive
    _server_alive = _native_server_alive
    _refuse_other_build = _native_refuse_other_build
    other_build_refusal = _native_other_build("linux_native_server_binary")


# The backends on a solver host, and all those whose server the status poll
# holds to the selected build (``other_build_refusal``).
REMOTE_BACKEND_CLASSES = (SSHBackend, DockerBackend)
BUILD_CHECKED_BACKEND_CLASSES = REMOTE_BACKEND_CLASSES + (
    WinNativeBackend, MacNativeBackend, LinuxNativeBackend)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def _close_jump_clients(clients: list) -> None:
    """Close and drop every jump client, from the far end inward.

    A close that fails is not worth reporting: the caller is either tearing
    the session down or already carrying the error that brought it here, and
    a hop left half-closed is dropped with the transport either way.
    """
    while clients:
        try:
            clients.pop().close()
        except Exception:
            pass


def _open_jump_chain(
    paramiko: Any, jumps: list, target_host: str, target_port: int, keepalive: int
) -> tuple[list, Any]:
    """Connect through *jumps* in order and return the clients and the socket.

    Each hop is opened over the channel the previous hop forwards, and the
    returned socket is a channel from the last hop to the target, which is
    what paramiko's ``sock`` argument expects. The chain is torn down before
    the error is re-raised if any hop fails, since a half-open chain would
    otherwise hold sockets open with nothing left to close them.

    The channel destination is the address as this machine resolved it, which
    is what ssh sends a jump host as well: the name is resolved once, here,
    rather than depending on what the bastion's own resolver would answer.
    """
    clients: list = []
    sock = None
    connecting = None
    try:
        for index, hop in enumerate(jumps):
            client = paramiko.SSHClient()
            client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            connecting = client
            client.connect(
                hostname=hop["host"],
                port=hop.get("port", 22),
                username=hop.get("username"),
                key_filename=hop.get("key_path"),
                sock=sock,
                compress=True,
                timeout=SSH_HANDSHAKE_TIMEOUT_S,
                banner_timeout=SSH_HANDSHAKE_TIMEOUT_S,
                auth_timeout=SSH_HANDSHAKE_TIMEOUT_S,
            )
            transport = client.get_transport()
            transport.set_keepalive(keepalive)
            clients.append(client)
            connecting = None
            if index + 1 < len(jumps):
                next_hop = jumps[index + 1]
                dest = (next_hop["host"], next_hop.get("port", 22))
            else:
                dest = (target_host, target_port)
            sock = transport.open_channel(
                kind="direct-tcpip",
                dest_addr=dest,
                src_addr=("localhost", 0),
                timeout=SSH_HANDSHAKE_TIMEOUT_S,
            )
    except Exception as exc:
        # Read the hop that failed before the teardown empties the list: it is
        # the one past the last connected client, and the channel to the next
        # hop is opened in the same iteration that connected it.
        failed = jumps[min(len(clients), len(jumps) - 1)]
        exc = _handshake_failure(exc, failed["host"], failed.get("port", 22))
        # A hop whose connect raised was never listed, and holds a socket and
        # a transport thread until it is collected.
        if connecting is not None:
            connecting.close()
        _close_jump_clients(clients)
        raise Exception(
            f"Jump host {failed['host']}:{failed.get('port', 22)} failed: {exc}"
        ) from exc
    return clients, sock


def _require_published_port(instance, container: str, port: int) -> None:
    """Raise unless *container* publishes *port* to the host.

    ``NetworkSettings.Ports`` maps a container port to the host bindings
    ``docker run -p`` created, and is empty (or maps to ``None``) for a port
    that was never published. A container reachable through host networking
    publishes nothing and needs nothing, so a container on that mode is
    accepted as is rather than refused on a map it will never fill.
    """
    attrs = getattr(instance, "attrs", None) or {}
    settings = attrs.get("NetworkSettings") or {}
    if (attrs.get("HostConfig") or {}).get("NetworkMode") == "host":
        return
    ports = settings.get("Ports") or {}
    bindings = ports.get(f"{port}/tcp") or []
    if any(str(b.get("HostPort")) == str(port) for b in bindings):
        return
    # The add-on connects to the same number on the host as the server listens
    # on inside, so a port published under another number is not reached.
    others = sorted({str(b.get("HostPort")) for b in bindings})
    if others:
        raise Exception(
            f"Container '{container}' publishes port {port} as "
            f"{', '.join(others)} on the Docker host, and the add-on connects "
            f"to port {port} there. Recreate it with '-p {port}:{port}'."
        )
    raise Exception(
        f"Container '{container}' does not publish port {port} to this "
        f"machine, so the add-on cannot reach the solver inside it. Recreate "
        f"it with '-p {port}:{port}'."
    )


_PORTS_FORMAT = (
    '{"HostConfig":{"NetworkMode":{{json .HostConfig.NetworkMode}}},'
    '"NetworkSettings":{"Ports":{{json .NetworkSettings.Ports}}}}'
)


def _require_published_port_over_ssh(backend, container: str, port: int) -> None:
    """:func:`_require_published_port` for a container on an SSH host, so both
    Docker connections hold a container to one rule."""
    result = backend.exec_command(
        f"docker container inspect -f {shlex.quote(_PORTS_FORMAT)} "
        f"{shlex.quote(container)}",
    )
    if result["exit_code"] != 0:
        detail = "\n".join(result["stderr"]).strip()
        raise Exception(f"Could not read the ports of container '{container}': {detail}")
    attrs = json.loads("".join(result["stdout"]))
    _require_published_port(SimpleNamespace(attrs=attrs), container, port)


def _require_running_container(backend, container: str) -> None:
    """Start the container named *container* on *backend*'s host if stopped.

    Asked of that container alone: ``docker ps --filter name=`` matches any
    container whose name holds the text, so a missing one passed the check
    whenever another's name contained its.
    """
    name = shlex.quote(container)
    result = backend.exec_command(
        f"docker container inspect -f '{{{{.State.Running}}}}' {name}",
    )
    if result["exit_code"] != 0:
        detail = "\n".join(result["stderr"]).strip()
        if "no such container" in detail.lower():
            raise Exception(f"Container '{container}' does not exist.")
        raise Exception(f"Error: {detail}")
    if "\n".join(result["stdout"]).strip() == "true":
        return
    start_result = backend.exec_command(f"docker start {name}")
    # exec_command always returns a dict, so the truth of the dict says
    # nothing about the command. The exit code is what says whether the
    # container started.
    if start_result["exit_code"] != 0:
        detail = "\n".join(start_result.get("stderr", [])).strip()
        raise Exception(
            f"Error starting container '{container}'"
            + (f": {detail}" if detail else "")
        )


def create_backend(backend_type: str, config: dict) -> ConnectionBackend:
    """Create a ConnectionBackend from a type tag and config dict.

    The *config* dict keys vary by backend_type:

    - ``ssh``: host, port, username, key_path, path, container,
               keepalive_interval, jumps, server_port
    - ``docker``: container, path, server_port
    - ``local``: path, server_port
    - ``win_native``: path, server_port
    - ``mac_native``: path, server_port

    ``jumps`` is the resolved ProxyJump chain: one dict per hop, ordered
    outward from this machine, each holding the same host / port / username /
    key_path keys as the target.
    """
    if backend_type == "ssh":
        from .module import import_module
        paramiko = import_module("paramiko")
        keepalive = config.get("keepalive_interval", DEFAULT_SSH_KEEPALIVE_INTERVAL)
        jump_clients, sock = _open_jump_chain(
            paramiko,
            config.get("jumps") or [],
            config["host"],
            config.get("port", 22),
            keepalive,
        )
        instance = paramiko.SSHClient()
        instance.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        try:
            instance.connect(
                hostname=config["host"],
                port=config.get("port", 22),
                username=config.get("username"),
                key_filename=config.get("key_path"),
                sock=sock,
                compress=True,
                timeout=SSH_HANDSHAKE_TIMEOUT_S,
                banner_timeout=SSH_HANDSHAKE_TIMEOUT_S,
                auth_timeout=SSH_HANDSHAKE_TIMEOUT_S,
            )
        except Exception as exc:
            # The client that failed to connect holds a socket and a transport
            # thread of its own; only the hops were closed.
            instance.close()
            _close_jump_clients(jump_clients)
            clear = _handshake_failure(exc, config["host"], config.get("port", 22))
            if clear is exc:
                raise
            raise clear from exc
        instance.get_transport().set_keepalive(keepalive)

        backend = SSHBackend(
            instance=instance,
            directory=config["path"],
            port=config.get("server_port", DEFAULT_SERVER_PORT),
            container=config.get("container", ""),
            jump_clients=jump_clients,
            device=config.get("device", DEVICE_GPU),
            gpu_backend=config.get("gpu_backend", "AUTO"),
        )

        # If there's a Docker container over SSH, verify it's running
        if config.get("container", ""):
            try:
                _require_running_container(backend, config["container"])
                _require_published_port_over_ssh(
                    backend, config["container"], backend.server_port)
            except Exception:
                backend.disconnect()
                raise

        return backend

    elif backend_type == "docker":
        from . import docker_endpoint
        from .module import import_module
        docker = import_module("docker")
        container = config["container"]
        # Every failure below reaches the user as the whole text of
        # "Connection failed: <e>", so each one has to name what is wrong and
        # what to do about it. Left to docker-py these arrive as transport
        # noise: a container that is not there raises
        # ``404 Client Error for http+docker://localhost/v1.54/containers/
        # <name>/json: Not Found ("No such container: <name>")``, and a daemon
        # the user cannot reach raises a urllib connection error. Neither
        # names the field to correct. The wording for a missing container is
        # the same sentence the Docker-over-SSH path already produces, so the
        # two Docker modes report the same condition identically.
        client = docker_endpoint.client(docker)
        try:
            container_instance = client.containers.get(container)
        except docker.errors.NotFound as e:
            raise Exception(
                f"Container '{container}' does not exist. Run 'docker ps -a' "
                f"to list the containers on this daemon, and set Container to "
                f"the name of the one running the solver."
            ) from e
        if container_instance.status != "running":
            try:
                container_instance.start()
            except Exception as e:
                raise Exception(
                    f"Error starting container '{container}': {e}"
                ) from e
            container_instance.reload()
        # The add-on reaches the server through the host's loopback, so the
        # container has to publish the port. Docker-over-SSH already asks
        # `docker port` for this; ask the daemon here for the same answer,
        # which docker-py has already fetched as part of the container's
        # attributes. Without this the connection succeeds, Start Server
        # reports the server ready inside the container, and every query then
        # fails against a port nothing forwards, which is a much harder
        # failure to read than a refusal naming the missing flag.
        _require_published_port(container_instance, container,
                                config.get("server_port", DEFAULT_SERVER_PORT))
        return DockerBackend(
            instance=container_instance,
            directory=config["path"],
            port=config.get("server_port", DEFAULT_SERVER_PORT),
            container=config["container"],
            device=config.get("device", DEVICE_GPU),
            gpu_backend=config.get("gpu_backend", "AUTO"),
        )

    elif backend_type == "win_native":
        from .connection import connect_win_native
        # THE DEVICE IS REMEMBERED ON THE BACKEND, not only used once here.
        # `start_server` re-spawns after a user-issued Stop, and a restart that
        # forgot the choice would silently come back on the other build.
        device = config.get("device", DEVICE_GPU)
        # The accelerator rides beside the device for the same reason: both are
        # answers about WHICH BUILD to run, and a restart has to make the same
        # two choices the connection did.
        gpu_backend = config.get("gpu_backend", "AUTO")
        info, process = connect_win_native(
            config["path"],
            config.get("server_port", DEFAULT_SERVER_PORT),
            device,
            config.get("project_name", ""),
            gpu_backend,
        )
        return WinNativeBackend(
            directory=info.current_directory,
            port=info.server_port,
            process=process,
            device=device,
            gpu_backend=gpu_backend,
        )

    elif backend_type == "mac_native":
        from .connection import connect_mac_native
        # Same contract as win_native above.
        device = config.get("device", DEVICE_GPU)
        info, process = connect_mac_native(
            config["path"],
            config.get("server_port", DEFAULT_SERVER_PORT),
            device,
            config.get("project_name", ""),
        )
        return MacNativeBackend(
            directory=info.current_directory,
            port=info.server_port,
            process=process,
            device=device,
        )

    elif backend_type == "linux_native":
        from .connection import connect_linux_native
        # Same contract as win_native above, and Linux carries both halves of
        # it: a distribution here ships CUDA and ROCm side by side.
        device = config.get("device", DEVICE_GPU)
        gpu_backend = config.get("gpu_backend", "AUTO")
        info, process = connect_linux_native(
            config["path"],
            config.get("server_port", DEFAULT_SERVER_PORT),
            device,
            config.get("project_name", ""),
            gpu_backend,
        )
        return LinuxNativeBackend(
            directory=info.current_directory,
            port=info.server_port,
            process=process,
            device=device,
            gpu_backend=gpu_backend,
        )

    else:
        raise ValueError(f"Unknown backend type: {backend_type}")
