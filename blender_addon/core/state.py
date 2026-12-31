# File: state.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Immutable application state and orthogonal phase enums for the
# event-driven state machine.  The entire addon state is captured by
# a single frozen ``AppState`` dataclass whose fields are only ever
# changed inside the pure ``transition()`` function (see transitions.py).

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto


# ---------------------------------------------------------------------------
# Orthogonal state dimensions
# ---------------------------------------------------------------------------

class Phase(Enum):
    """Connection lifecycle."""
    OFFLINE = auto()
    CONNECTING = auto()
    ONLINE = auto()


class Server(Enum):
    """Remote server process status."""
    UNKNOWN = auto()
    LAUNCHING = auto()
    RUNNING = auto()
    STOPPING = auto()


class Solver(Enum):
    """Solver readiness as reported by the remote server."""
    NO_DATA = auto()
    NO_BUILD = auto()
    BUILDING = auto()
    READY = auto()
    RESUMABLE = auto()
    STARTING = auto()
    RUNNING = auto()
    SAVING = auto()
    FAILED = auto()


class Activity(Enum):
    """What the *client* is currently doing (local blocking operation)."""
    IDLE = auto()
    BUILDING = auto()
    SENDING = auto()
    RECEIVING = auto()
    FETCHING = auto()
    APPLYING = auto()
    EXECUTING = auto()
    ABORTING = auto()


# ---------------------------------------------------------------------------
# Application state
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AppState:
    """Complete, immutable snapshot of the addon state.

    Every field is replaced atomically via ``dataclasses.replace()`` inside the
    pure ``transition()`` function.  No part of the code base should mutate
    an ``AppState`` directly.
    """

    phase: Phase = Phase.OFFLINE
    server: Server = Server.UNKNOWN
    solver: Solver = Solver.NO_DATA
    activity: Activity = Activity.IDLE

    # Context carried across transitions
    remote_root: str = ""
    # Session id: stamped on every artifact this run produces (PC2 headers,
    # MESH_CACHE binds, remote directories, project manifest).  Fresh value
    # is generated on each Connected event, cleared when the connection ends.
    session_id: str = ""
    # Last upload_id reported by the server in its status response.
    # Mirrors what's on disk in the project's upload_id.txt.
    server_upload_id: str = ""
    # upload_id that the current in-flight build is tied to. Pinned on
    # the first poll after BuildRequested; any subsequent poll where
    # server_upload_id differs means the server state was reset
    # (restart, external deletion, or another client's upload) and the
    # build target is gone. Cleared when activity returns to IDLE.
    active_upload_id: str = ""
    # The server has answered the request of the build waited on. From then
    # on an answer of NO_BUILD with no error means the build is gone without
    # a verdict (the server was restarted, or the build cancelled), and the
    # wait ends; before it, NO_BUILD, or a verdict, or BUILDING, is only an
    # answer given before the build request arrived. Cleared when activity
    # leaves BUILDING.
    server_building: bool = False
    # Build requests sent on this connection and not yet resolved: answered,
    # lost, or failed. They go out in order and are resolved in order, so an
    # answer to a build request is the answer to the latest one only when it
    # is the last still unresolved; one before it answers an earlier build
    # (a wait an Abort, an error or a refusal ended while its request was
    # still queued, then Build again).
    build_requests: int = 0
    # True when an upload is in flight whose successful completion
    # should immediately kick off a build. Set by BuildPipelineRequested,
    # cleared by UploadPipelineComplete (once the build request is
    # dispatched) or by any error / abort path that resets activity.
    pending_build: bool = False
    # Carries the preserve-output flag from the upload start to the
    # chained build: when True the chained build keeps session/output/
    # checkpoints in place (a resume-rebuild). Set by
    # BuildPipelineRequested, cleared in UploadPipelineComplete alongside
    # pending_build.
    pending_build_preserve_output: bool = False
    # This add-on's upload has landed and no answer has named another upload
    # than the one known before it.
    # The server mints the id of an upload and names no uploader, so the
    # first id an answer names after it is this upload's; any other change of
    # the id is an upload another client made.
    own_upload: bool = False
    # The upload the latest answer naming one named, on this connection and
    # project. ``server_upload_id`` mirrors every answer, and an answer that
    # names no upload (a refusal, an error-only answer, a server holding no
    # data) blanks it; the change of upload is judged against this instead,
    # so an upload named after such an answer is still seen as replacing the
    # one before it.
    known_upload_id: str = ""
    # The run the frames fetched so far are of: the run the latest answer
    # naming one (the response's ``run_id``, the solver's launch id) named on
    # this connection and project, or, until an answer names one, the run the
    # scene's record of fetched frames was taken under (``Connected``). Empty
    # when nothing names a run (a server that predates the field, a record
    # saved before runs were named): then no change of run can be seen.
    known_run_id: str = ""
    # The parameter hash that run was made with, or "" when nothing named it.
    # Update Params keeps the run's frames on the server, so this is what tells
    # a finished run from parameters nothing has run with yet.
    run_param_hash: str = ""
    # A Run or Resume this add-on made was accepted, and no answer has named a
    # run other than ``known_run_id`` since. The server keeps naming the run
    # before it until it has read the new run's first record, so the first
    # other run an answer names after the start's own answer is this one; any
    # other change of the run is a run this add-on did not start. Held only
    # while a run is starting, running or saving.
    own_start: bool = False
    # That start was a Resume. Its run takes up the output of the run the
    # frames are of, and the server names that run as its parent; a run named
    # with another parent is not this one. Held only with ``own_start``.
    own_resume: bool = False
    # The frame a Resume this add-on asked for resumes from, as the facade
    # read it off the last answer (-1: none), held from the request until the
    # start is settled (``starting_poll_guard`` down). The resumed run rewrites
    # the frames after it, so the scene's record drops them then, unless the
    # server's answer says it took the Resume up not: refused, the earlier
    # run's frames are still the ones on disk.
    resume_point: int = -1
    # A Run this add-on asked for clears the scene's animation and its record
    # of fetched frames (``DoRunTakenUp``), held from the request until the
    # start is settled, as ``resume_point``: the new run rewrites every frame,
    # but a Run the server refused or answered busy rewrote none.
    run_clears_record: bool = False
    # A Run or a Resume this add-on asked for drops the runner's frame buffer,
    # takes its interrupt flag down and hands it its list of fetched frames
    # (``start_fetched``, as the request carried it) once the start is
    # settled, as ``resume_point``: frames fetched and not yet applied are the
    # earlier run's, still wanted when the server turns the request down.
    start_drops_buffer: bool = False
    start_fetched: tuple[int, ...] | None = None
    # The id of the upload in flight (``BuildPipelineRequested.upload_id``,
    # ``UploadOnlyRequested.upload_id``): the report of an upload names it,
    # and the one this state waits on is the report it takes as its own.
    upload_req: int = 0
    # Quick fingerprints of the data.pickle / param.pickle currently
    # on the server, mirrored from each status response. The Run /
    # UpdateParams operators recompute the live scene's hashes at
    # click time and compare against these to detect drift -- there
    # is no client-side cache. ``UpdateParams`` is always clickable
    # (subject to base connection / state guards) and just does the
    # right thing if the scene happens to be in sync; ``Run``
    # refuses with a "Click Update Params" message when params drift,
    # and a "Click Transfer" message when geometry drifts.
    server_data_hash: str = ""
    server_param_hash: str = ""
    error: str = ""
    # ``error`` when it came of polling the server (a failed background poll,
    # another protocol version, a scene description the server cannot read),
    # else "". The next good answer clears only this: the failure of something
    # the artist or a tool asked for stays until the next request.
    poll_error: str = ""
    server_error: str = ""
    # Stable snake_case name of the crash cause behind ``server_error`` (the
    # server's ``crash_kind`` field), or "" when the error is not a solver
    # crash. The panel maps it to a localized one-line headline and leaves the
    # full multi-line report to the Console. Always set from the same response
    # that sets ``server_error``, so the two cannot disagree.
    crash_kind: str = ""
    # Whether ``server_error`` is the server's refusal of a build while the
    # solver of a run that has ended still holds the session (the server's
    # ``exiting_refusal`` field), or None when the server predates the field.
    # Set from the same response as ``server_error``.
    exiting_refusal: bool | None = None
    # Why the server did not take up the latest Run or Resume this add-on
    # asked for (the answer's ``start_refused``), or "" when it took it up or
    # nothing was refused. The server's error is mirrored from every answer,
    # so the reason it carries is gone at the next poll; this keeps it until
    # something supersedes it: another Run, Resume or Build asked for, a run
    # or an upload named other than the one known, the server busy with
    # another project or stopped, a project switch, or the connection's end.
    start_refusal: str = ""
    violations: list = field(default_factory=list)
    # The upload whose violations the artist has answered by an edit that
    # moved the geometry they point at (``ViolationsDismissed``). The server
    # goes on reporting a refused upload's violations for as long as it holds
    # that upload, so a clear of ``violations`` alone would last one poll;
    # responses for this upload are mirrored without them instead. The next
    # upload has another id, and its violations are shown.
    violations_dismissed_for: str = ""
    # Allow Existing Intersections: what the server's latest successful build
    # exempted (the response's ``exemptions``), in the violation record shape.
    # Mirrored from every response, so it empties when a build starts, fails,
    # or exempts nothing.
    exemptions: list = field(default_factory=list)
    message: str = ""
    progress: float = 0.0
    traffic: str = ""
    frame: int = 0
    version_ok: bool = True
    # Up (1) from a Run or Resume until the server answers that start
    # request. While it is, an answer that does not show the run (anything
    # but BUSY / SAVING, with no error) is one the server gave before it had
    # the request, and is discarded: ``solver`` stays STARTING and ``frame``
    # 0. The answer to the start request itself lowers it, as does seeing
    # the server at work, an error, or any other way out of STARTING, so a
    # run that finishes between two polls is then read as finished.
    starting_poll_guard: int = 0
    # The solver program of the run in flight is up (the response's
    # ``loaded``). A start goes through three stages: the program loads, sets
    # the scene up in its initialize(), then steps frames. ``solver`` is
    # STARTING for the first two and this tells them apart, so the panel says
    # Loading Solver until the program is up and Initializing after.
    solver_loaded: bool = False
    # The project the server is busy building or running, when it is not this
    # one: the server then answers every request for this project with a
    # refusal naming that project (``busy_project``) and what it is doing for
    # it (``busy_with``: "build" or "run"), and acts on none of them. Non-empty
    # for as long as the latest answer was such a refusal. Nothing the server
    # last said about THIS project is shown while it is set, since the server
    # is not tracking this project at all.
    busy_project: str = ""
    busy_with: str = ""
    # Solvers on the server's host that are not this project's (the
    # response's ``other_solvers``), and the projects they belong to where
    # their command lines say. Mirrored from every answer, so the panel's
    # count and its Stop Other Solvers button follow the host.
    other_solvers: int = 0
    other_solver_projects: tuple = ()
    # The Fetch All in flight, or the last one (``FetchRequested.fetch_id``).
    # Its map job, its frame loop and their reports carry the fetch they were
    # started for, and only this one takes them: a report of a fetch that an
    # Abort or the watchdog already ended is dropped, so it cannot fail a
    # fetch started since, or move that one on.
    fetch_id: int = 0
    # The last Fetch All that got every frame it asked for and applied it.
    # A fetch that failed, was aborted or lost its connection ends idle too,
    # so idle alone does not say one finished.
    completed_fetch: int = 0
    # The data send, data receive or shell command shown in flight: the id
    # its request carried (``ExecRequested.command_id`` and the like). Its
    # worker job reports with that id, and only that report ends it: a
    # command an Abort or an error stopped showing still runs on the worker,
    # and its report must not end a later one. 0 for every other activity:
    # an upload is SENDING and a status query the user asked for is EXECUTING
    # too, and neither is ended by a command's report.
    command_id: int = 0

    # -- derived helpers (no mutation) --

    @property
    def busy(self) -> bool:
        return self.activity != Activity.IDLE

    @property
    def can_operate(self) -> bool:
        """True when the user may issue solver commands."""
        return (
            self.phase == Phase.ONLINE
            and self.server == Server.RUNNING
            and not self.busy
            and self.version_ok
            and not self.busy_project
        )

    @property
    def watching(self) -> bool:
        """True while something outside this project is to be watched for:
        the server is busy with another project, or solvers that are not this
        project's are running on its host. Both end without this client doing
        anything, so the status is polled for as long as either holds."""
        return (
            self.phase == Phase.ONLINE
            and self.server == Server.RUNNING
            and (bool(self.busy_project) or self.other_solvers > 0)
        )

    @property
    def unheard(self) -> bool:
        """True while connected with nothing in flight and no server known to
        answer: only a poll can find it, after a lost request or a server
        started from outside, so the timer keeps asking."""
        return (
            self.phase == Phase.ONLINE
            and self.server == Server.UNKNOWN
            and self.activity == Activity.IDLE
        )

    # -- backward compatibility --

    def to_remote_status(self) -> "RemoteStatus":
        """Map the composite state to the legacy flat ``RemoteStatus`` enum.

        This keeps existing UI panels, operator ``poll()`` methods, and MCP
        handlers working while the migration is in progress.
        """
        from .status import RemoteStatus

        # Phase takes priority
        if self.phase == Phase.OFFLINE:
            return RemoteStatus.DISCONNECTED
        if self.phase == Phase.CONNECTING:
            return RemoteStatus.CONNECTING
        if not self.version_ok:
            return RemoteStatus.PROTOCOL_VERSION_MISMATCH

        # Server lifecycle
        if self.server == Server.UNKNOWN:
            return RemoteStatus.SERVER_NOT_RUNNING
        if self.server == Server.LAUNCHING:
            return RemoteStatus.SERVER_LAUNCHING
        if self.server == Server.STOPPING:
            return RemoteStatus.STOPPING_SERVER

        # Activity overlay (client-side blocking operation)
        _ACTIVITY_MAP = {
            Activity.BUILDING: RemoteStatus.BUILDING,
            Activity.SENDING: RemoteStatus.DATA_SENDING,
            Activity.RECEIVING: RemoteStatus.DATA_RECEIVING,
            Activity.FETCHING: RemoteStatus.FETCHING,
            Activity.APPLYING: RemoteStatus.APPLYING_DOWNLOADED_ANIM,
            Activity.EXECUTING: RemoteStatus.EXECUTING_COMMAND,
            Activity.ABORTING: RemoteStatus.ABORTING,
        }
        if self.activity in _ACTIVITY_MAP:
            return _ACTIVITY_MAP[self.activity]

        # The server is working for another project and tracks nothing of
        # this one, so there is no solver state of this project to report.
        if self.busy_project:
            return RemoteStatus.SERVER_BUSY_ELSEWHERE
        if self.solver == Solver.STARTING and not self.solver_loaded:
            return RemoteStatus.LOADING_SOLVER

        # Solver readiness
        _SOLVER_MAP = {
            Solver.NO_DATA: RemoteStatus.WAITING_FOR_DATA,
            Solver.NO_BUILD: RemoteStatus.WAITING_FOR_BUILD,
            Solver.BUILDING: RemoteStatus.BUILDING,
            Solver.READY: RemoteStatus.READY,
            Solver.RESUMABLE: RemoteStatus.RESUMABLE,
            Solver.STARTING: RemoteStatus.STARTING_SOLVER,
            Solver.RUNNING: RemoteStatus.SIMULATION_IN_PROGRESS,
            Solver.SAVING: RemoteStatus.SAVING_IN_PROGRESS,
            Solver.FAILED: RemoteStatus.SIMULATION_FAILED,
        }
        # _SOLVER_MAP is exhaustive over the Solver enum, so this always
        # returns. A future Solver member without a map entry raises KeyError
        # (fail-loud) rather than silently falling through.
        return _SOLVER_MAP[self.solver]
