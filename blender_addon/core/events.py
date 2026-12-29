# File: events.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Typed, frozen event classes for the event-driven state machine.
# Every external stimulus (user action, server response, background I/O
# completion, error) is modeled as an ``Event`` subclass.  Events carry
# data but have *no* behavior -- they are pure descriptions of "what happened."

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class Event:
    """Base class for all events in the state machine."""


# ---------------------------------------------------------------------------
# Connection events
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ConnectRequested(Event):
    """User requested a connection (SSH, Docker, local, win_native, mac_native)."""
    # "ssh" | "docker" | "local" | "win_native" | "mac_native"
    backend_type: str = ""
    config: dict = field(default_factory=dict)
    server_port: int = 0


@dataclass(frozen=True)
class Connected(Event):
    """Background thread successfully established the connection.

    ``session_id`` and ``saved_session_id`` are computed by the
    ``EffectRunner`` (which owns the uuid mint and the ``bpy`` read) and
    passed in as data so the ``transition()`` arm that consumes them stays
    pure and deterministic. ``session_id`` is the freshly minted id for
    this connect; ``saved_session_id`` is the id stored in the scene at
    last save (empty when none), used to emit the reconcile log.
    """
    remote_root: str = ""
    session_id: str = ""
    saved_session_id: str = ""
    # The run the scene's record of fetched frames was taken under (empty for
    # an empty record, or one saved before runs were named), read with
    # ``saved_session_id``.
    saved_run_id: str = ""
    # The upload the scene's record of fetched frames was taken under, as
    # ``saved_run_id`` is read.
    saved_upload_id: str = ""


@dataclass(frozen=True)
class ConnectionFailed(Event):
    """Background connect attempt failed."""
    error: str = ""


@dataclass(frozen=True)
class DisconnectRequested(Event):
    """User explicitly requested disconnection."""

    # A start request (Run, Resume) was still queued and is withdrawn: it
    # never left, so the server cannot have started the run.
    unsent: bool = False


@dataclass(frozen=True)
class ConnectionLost(Event):
    """Connection dropped unexpectedly (e.g. SSH transport dead).

    ``cause`` is the text of the exception that ended the operation, when
    there was one. The panel shows it after the headline, because the
    headline alone cannot distinguish the cases the user has to tell apart:
    a container whose server port was never published with ``-p`` reads
    exactly like a dead SSH transport once the cause is dropped, and only
    one of the two has an action attached to it.
    """

    cause: str = ""
    # As DisconnectRequested.unsent.
    unsent: bool = False


# ---------------------------------------------------------------------------
# Server lifecycle events
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StartServerRequested(Event):
    """User requested remote server start.

    ``cuda_device`` is the display index and ``cuda_device_uuid`` the stable
    launch identity, or ``gpu_devices.AUTOMATIC`` plus an empty UUID to set
    nothing. They ride the event rather than being stored at connect because
    the panel lets the selection change between Stop and the next Start.

    ``device`` and ``gpu_backend`` ride it for the SAME reason, and only a
    REMOTE connection reads them. They name which BUILD on the solver host the
    server comes out of, the panel draws those rows once a connection is up,
    and a value stored at connect would leave a row the artist can move and
    that changes nothing. A native connection is different: its device is
    settled when the connection is made, because the connect itself refuses a
    root that holds no build for it, and the backend keeps that answer for its
    own restart path. Empty means "whatever the backend already holds", which
    is what every caller that names no device gets.
    """

    cuda_device: int = -1
    cuda_device_uuid: str = ""
    device: str = ""
    gpu_backend: str = ""
    # Seconds with no request and nothing running after which the server stops
    # itself (`--idle-timeout`), 0 for never, None for the server's default.
    idle_timeout: int | None = None


@dataclass(frozen=True)
class ServerLaunched(Event):
    """Server process is up and responding to queries."""


@dataclass(frozen=True)
class StopServerRequested(Event):
    """User requested remote server stop."""


@dataclass(frozen=True)
class KillServerRequested(Event):
    """User pressed Force Terminate Process while connected.

    Differs from ``StopServerRequested`` in its guard only: Stop is accepted
    while the server is RUNNING or LAUNCHING, Kill whenever the connection is
    up and idle, because the case it exists for is a server the engine does
    not know about (Start Server refused because a stale one holds the port,
    or a server left by an earlier session that the attach path did not
    take). Both run ``DoStopServer``.
    """


@dataclass(frozen=True)
class ServerStopped(Event):
    """Server process has been killed."""


@dataclass(frozen=True)
class ServerLost(Event):
    """Server stopped responding (empty response to query)."""
    # The server was lost on a start or resume request: the start went
    # unanswered, so none is still to be waited for.
    answers_start: bool = False
    # The same for a build request.
    answers_build: bool = False
    # No connection could be opened for the request, so the server never had
    # it: a start lost this way started no run.
    unsent: bool = False
    # The transport itself is gone (``backend.is_alive()`` is false: an SSH
    # session closed, a container stopped), not only the server: the
    # connection is lost, as ``ConnectionLost`` says.
    transport_dead: bool = False
    # The user's named query (DoQuery.command_id) whose request found the
    # server gone: the loss is that query's report, and ends it.
    command_id: int = 0


# ---------------------------------------------------------------------------
# Server response
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ServerPolled(Event):
    """A server query returned a response dict.

    This is the central event that replaces the old ``_update_status()``
    conditional.  The pure ``transition()`` function interprets the response
    and derives the new solver state.
    """
    response: dict[str, Any] = field(default_factory=dict)
    # The response is the server's answer to a start or resume request, as
    # opposed to a status poll or the answer to anything else. Until it
    # arrives, what the server says is from before it had the request.
    answers_start: bool = False
    # The same for a build request: until its answer, the server's verdict
    # is on the build before it.
    answers_build: bool = False
    # The id of the user's query (DoQuery.command_id) this is the answer to;
    # 0 for a poll or any other request's answer.
    command_id: int = 0


# ---------------------------------------------------------------------------
# Solver operation events
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BuildRequested(Event):
    """User requested a scene build."""


@dataclass(frozen=True)
class RunRequested(Event):
    """User requested simulation start.

    ``fetched`` is the list of frames the runner is to take as fetched once
    the request is accepted (none, for a fresh run), or ``None`` to keep its
    list. It rides on the request rather than being handed to the runner
    before it, so a request the engine refuses changes nothing: a Fetch All
    in flight checks that list and fails when it is replaced under it.
    """

    fetched: tuple[int, ...] | None = None


@dataclass(frozen=True)
class ResumeRequested(Event):
    """User requested simulation resume.

    ``from_frame`` is ``None`` to resume from the latest checkpoint
    (the historical behavior), or an explicit frame index to resume
    from that saved checkpoint.
    """

    from_frame: int | None = None
    # As on ``RunRequested``: the scene's applied frames up to the resume
    # point, or ``None`` to keep the runner's list.
    fetched: tuple[int, ...] | None = None
    # The frame the run resumes from, as the facade read it off the last
    # answer (``from_frame``, else the latest checkpoint), or -1 when it
    # knows none.
    point: int = -1


@dataclass(frozen=True)
class AbortRequested(Event):
    """User requested abort of current operation."""


@dataclass(frozen=True)
class TerminateRequested(Event):
    """User requested solver termination (kill simulation)."""


@dataclass(frozen=True)
class SaveAndQuitRequested(Event):
    """User requested save-and-quit."""


# ---------------------------------------------------------------------------
# Data transfer events
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SendDataRequested(Event):
    """User requested sending data to the remote.

    ``command_id`` names this request (see ``AppState.command_id``); the
    facade gives every data send, data receive and shell command a new one,
    and its report carries it back.
    """
    remote_path: str = ""
    data: bytes = b""
    message: str = ""
    command_id: int = 0


@dataclass(frozen=True)
class SendDataComplete(Event):
    """Data send finished successfully."""
    command_id: int = 0


@dataclass(frozen=True)
class BuildPipelineRequested(Event):
    """Atomic (upload data+param) → build pipeline.

    Replaces the old SOLVER_OT_Transfer modal orchestration: a single
    event carries the two pickle payloads, the engine drives upload and
    build as sequenced effects, and the UI just watches ``activity``.

    Either payload may be empty to skip that file (params-only update),
    but at least one must be non-empty. ``param_hash`` is the
    quick-fingerprint of the param payload computed via
    ``encoder.params.compute_param_hash``; the server stores it and
    echoes it on every status response so the UI can detect drift.
    """
    data: bytes = b""
    param: bytes = b""
    data_hash: str = ""
    param_hash: str = ""
    message: str = ""
    # When True the chained build keeps the session/output/ checkpoints
    # in place (a resume-rebuild that re-decodes edited scene input);
    # False is a fresh build that wipes the output directory.
    preserve_output: bool = False
    # The facade names every upload request (``AppState.upload_req``); the
    # report of the upload carries it back.
    upload_id: int = 0


@dataclass(frozen=True)
class UploadOnlyRequested(Event):
    """Atomic upload of data.pickle / param.pickle without chaining a build.

    Used by debug-only transfer tests that want to isolate the upload
    path from the build path.
    """
    data: bytes = b""
    param: bytes = b""
    data_hash: str = ""
    param_hash: str = ""
    message: str = ""
    upload_id: int = 0


@dataclass(frozen=True)
class UploadPipelineComplete(Event):
    """Atomic upload finished: the server took it. Whether a build follows is
    driven by ``state.pending_build`` which the transition sets from whichever
    upstream event (BuildPipelineRequested vs UploadOnlyRequested)
    initiated the upload.

    ``upload_id`` is the request's (``BuildPipelineRequested.upload_id``,
    ``UploadOnlyRequested.upload_id``). The request's scene record is made
    when the report arrives: an Abort or a Terminate that gave the upload up
    meanwhile does not undo the server taking it.
    """
    upload_id: int = 0


@dataclass(frozen=True)
class ReceiveDataRequested(Event):
    """User requested receiving data from the remote (``command_id`` as on
    ``SendDataRequested``)."""
    remote_path: str = ""
    message: str = ""
    command_id: int = 0


@dataclass(frozen=True)
class ReceiveDataComplete(Event):
    """Data receive finished successfully."""
    data: bytes = b""
    command_id: int = 0


# ---------------------------------------------------------------------------
# Fetch / animation events
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FetchRequested(Event):
    """User requested fetching animation frames.

    ``fetch_id`` names this fetch (see ``AppState.fetch_id``); the facade
    gives every request a new one. ``fetched`` is as on ``RunRequested``: the
    frames the scene has applied, or ``None`` to keep the runner's list.
    """
    fetch_id: int = 0
    fetched: tuple[int, ...] | None = None


@dataclass(frozen=True)
class FetchMapComplete(Event):
    """Animation map and surface_map downloads finished."""
    # map_data: dict[str, numpy.ndarray]; surface_map: dict
    map_data: Any = None
    surface_map: Any = None
    fetch_id: int = 0


@dataclass(frozen=True)
class FetchComplete(Event):
    """All requested frames have been downloaded."""
    total_frames: int = 0
    fetch_id: int = 0


@dataclass(frozen=True)
class FetchFailed(Event):
    """A fetch or apply step failed; state must leave FETCHING/APPLYING.

    Dispatched by worker-thread fetch paths (on precondition miss or
    exception), by the apply side (on exception), and by the liveness
    watchdog (on stuck progress). ``fetch_id`` is the fetch it reports on:
    the one the worker job was started for, or the one the main thread
    finds in flight.
    """
    reason: str = ""
    fetch_id: int = 0


@dataclass(frozen=True)
class AllFramesApplied(Event):
    """Main-thread animation application is done (buffer drained)."""


# ---------------------------------------------------------------------------
# Exec events
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ExecRequested(Event):
    """User requested command execution on the remote (``command_id`` as on
    ``SendDataRequested``)."""
    command: str = ""
    shell: bool = False
    command_id: int = 0


@dataclass(frozen=True)
class ExecComplete(Event):
    """Remote command execution finished."""
    output: dict = field(default_factory=dict)
    command_id: int = 0


# ---------------------------------------------------------------------------
# Query events (explicit user-initiated queries)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ProjectSwitched(Event):
    """The open connection now works on another project of the same server.

    The runner already sends the new name (``EffectRunner.switch_project``);
    the state still describes the old project, down to the directory an upload
    would land in, until the new project's first status response replaces it.
    """
    name: str = ""


@dataclass(frozen=True)
class QueryRequested(Event):
    """User-initiated server query with optional payload."""
    request: dict[str, Any] = field(default_factory=dict)
    message: str = ""
    # The id the facade gives the query (facade._command_id). A query with a
    # request (Delete, Stop Other Solvers, the debug query) is named by it and
    # ended only by its own answer; a status update, whose request is the
    # status poll itself, is not named (the reducer drops the id).
    command_id: int = 0


# ---------------------------------------------------------------------------
# Progress / status events (from background threads)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ProgressUpdated(Event):
    """Progress callback from a background I/O operation."""
    progress: float = 0.0
    traffic: str = ""


@dataclass(frozen=True)
class LocalError(Event):
    """An error of something this add-on did by itself, or the clearing of
    one. It ends nothing in flight: a mesh repair or a refused click says
    nothing about a transfer, a fetch or a launch under way."""
    error: str = ""


@dataclass(frozen=True)
class ConnectionTypeChanged(Event):
    """The connection's Type was set. Offline, the error shown is of the
    connection tried before the change, so it is cleared."""


@dataclass(frozen=True)
class ErrorOccurred(Event):
    """An error happened in a background operation."""
    error: str = ""
    # which subsystem raised it
    source: str = ""
    # The error is a start or resume request failing: the server gave no
    # answer to it, so none is still to be waited for.
    answers_start: bool = False
    # The same for a build request.
    answers_build: bool = False
    # The error is the report of a Start Server job (ends_launch) or a Stop
    # Server job (ends_stop): it ends the launch or the stop it is for, and
    # only that. Another job's error, the other one's included, leaves a
    # server launching or stopping as it is.
    ends_launch: bool = False
    ends_stop: bool = False
    # A request query that a server accepting the connection never answered
    # (``_do_query``): it ends only what that request is waited on for (its
    # build, its named query ``command_id``, an Abort's cancel), not another
    # request shown since.
    query_failed: bool = False
    command_id: int = 0
    # The failed request is the cancel of a build (``cancel_build``): the one
    # an Abort or a Terminate waits on, with no id of its own.
    answers_cancel: bool = False
    # The job a worker job's error is of, as its own report names it: the
    # upload (``upload_id``), the Fetch All (``fetch_id``), the data send,
    # receive or shell command (``command_id``). An error naming no job (a
    # Terminate's, a path check's) ends nothing shown: it is another job's.
    upload_id: int = 0
    fetch_id: int = 0


@dataclass(frozen=True)
class ViolationsDismissed(Event):
    """An edit moved the geometry the violation overlay points at.

    The violations a refused build reports are positions in the scene AS IT
    WAS UPLOADED. Once the artist moves those objects, by Resolve
    Intersections, the highlights mark places the surfaces have left, so they
    are taken down until the next upload reports its own.
    """


# ---------------------------------------------------------------------------
# Internal scheduling events
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PollTick(Event):
    """Scheduled re-query of the server (replaces the sleep-poll loop)."""
