# File: transitions.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Pure state-transition function for the event-driven state machine.
#
# ``transition(state, event) -> (new_state, effects)``
#
# This module is the **single source of truth** for every state change in the
# addon.  It contains ZERO side-effects: no I/O, no locks, no ``bpy`` calls,
# no network access.  It is fully unit-testable with plain ``assert``
# statements.
#
# The function returns a list of ``Effect`` objects that describe what the
# system should *do* in response to the transition.  The ``EffectRunner``
# (effect_runner.py) is responsible for actually executing them.
#
# This is the ADDON-side state machine operating on ``AppState`` (Phase /
# Activity / Server / Solver as observed from the Blender side). It is
# distinct from the SERVER-side state machine in
# ``crates/ppf-cts-core/src/transitions/``, which operates on ``ServerState``
# (Build / Data / Solver as tracked by the solver host). The two state
# machines run on different processes, observe different events, and emit
# different effect sets; they share no types and must not be merged.
# If you change addon-visible state semantics here, also review the server
# transitions for any cross-side invariants (e.g. handshake order).

from __future__ import annotations

from dataclasses import replace

from .protocol import (
    PROTOCOL_VERSION,
    STATUS_BUILDING,
    STATUS_BUSY,
    STATUS_FAILED,
    STATUS_NO_BUILD,
    STATUS_NO_DATA,
    STATUS_READY,
    STATUS_RESUMABLE,
    STATUS_SAVE_AND_QUIT,
)
from .state import Activity, AppState, Phase, Server, Solver
from .events import (
    AbortRequested,
    AllFramesApplied,
    BuildPipelineRequested,
    BuildRequested,
    UploadOnlyRequested,
    Connected,
    ConnectionFailed,
    ConnectionLost,
    ConnectionTypeChanged,
    DisconnectRequested,
    ConnectRequested,
    ErrorOccurred,
    Event,
    ExecComplete,
    ExecRequested,
    FetchComplete,
    FetchFailed,
    FetchMapComplete,
    FetchRequested,
    KillServerRequested,
    PollTick,
    ProgressUpdated,
    ProjectSwitched,
    QueryRequested,
    ReceiveDataComplete,
    ReceiveDataRequested,
    ResumeRequested,
    RunRequested,
    SaveAndQuitRequested,
    SendDataComplete,
    SendDataRequested,
    ServerLaunched,
    LocalError,
    ServerLost,
    ServerPolled,
    ServerStopped,
    StartServerRequested,
    StopServerRequested,
    TerminateRequested,
    UploadPipelineComplete,
    ViolationsDismissed,
)
from .effects import (
    DoClearAnimation,
    DoClearFetchedRecord,
    DoClearInterrupt,
    DoConnect,
    DoDisconnect,
    DoExec,
    DoFetchFrames,
    DoFetchMap,
    DoDropFetchedAfter,
    DoKeepFetchedUpTo,
    DoLaunchServer,
    DoLog,
    DoQuery,
    DoReceiveData,
    DoRedrawUI,
    DoResetAnimationBuffer,
    DoRunTakenUp,
    DoSaveAndQuit,
    DoSendData,
    DoSetFetchedFrames,
    DoSetInterrupt,
    DoStopServer,
    DoTerminate,
    DoUploadAtomic,
    DoUploadLanded,
    DoValidateRemotePath,
    Effect,
)


# ---------------------------------------------------------------------------
# Tunables
# ---------------------------------------------------------------------------

# What the panel says when a build the server reported in progress is gone
# without a verdict (see the ServerPolled arm).
_BUILD_GONE = (
    "The server no longer holds the build it was running (it was restarted, "
    "or the build was cancelled). Transfer again to rebuild."
)

# ``starting_poll_guard`` while a start request is unanswered. Set by
# RunRequested / ResumeRequested, lowered by the answer to that request (see
# the guard in _interpret_response).
_START_UNANSWERED = 1


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

# The events that ask for work. Each one taken up clears the error line.
_USER_REQUESTS = (
    ConnectRequested, DisconnectRequested, StartServerRequested,
    StopServerRequested, KillServerRequested, BuildRequested, RunRequested,
    ResumeRequested, AbortRequested, TerminateRequested, SaveAndQuitRequested,
    SendDataRequested, BuildPipelineRequested, UploadOnlyRequested,
    ReceiveDataRequested, FetchRequested, ExecRequested, ProjectSwitched,
    QueryRequested,
)


def transition(state: AppState, event: Event) -> tuple[AppState, list[Effect]]:
    """Pure function: (AppState, Event) -> (new AppState, [Effect ...]).

    This is the ONLY place where ``AppState`` is replaced.  Every ``match``
    arm returns ``(replace(state, ...), [effects])`` or ``(state, [])`` for
    no-op / guard-rejected events.
    """
    new_state, effects = _transition(state, event)
    new_state = _scoped(new_state)
    if new_state.error and isinstance(event, _USER_REQUESTS) \
            and any(not isinstance(f, (DoLog, DoRedrawUI)) for f in effects):
        # An accepted request is the next thing asked for: what an earlier
        # one left on the error line goes with it.
        new_state = replace(new_state, error="")
    if new_state.poll_error and new_state.poll_error != new_state.error:
        new_state = replace(new_state, poll_error="")
    if state.start_drops_buffer and new_state.starting_poll_guard == 0:
        # A RUN OR A RESUME DROPS THE RUNNER'S FRAME BUFFER ONCE ITS START IS
        # SETTLED, as the record below: the frames the buffer holds were
        # fetched and not yet applied, and a request the server turned down
        # leaves them to be applied. The runner's list of fetched frames and
        # its interrupt flag go with the buffer.
        if not _start_turned_down(state, event):
            effects = [DoSetFetchedFrames(state.start_fetched),
                       DoClearAnimation(), DoClearInterrupt(), *effects]
        new_state = replace(new_state, start_drops_buffer=False,
                            start_fetched=None)
    if state.resume_point >= 0 and new_state.starting_poll_guard == 0:
        # A RESUME'S RECORD IS TRIMMED ONCE THE START IS SETTLED, not when the
        # add-on accepts the request: trimmed then, a Resume the server
        # refused left the frames after the resume point recorded as
        # unfetched though nothing rewrote them, so the panel reported them
        # missing and Bake Animation refused until a Fetch All downloaded
        # them again. Only an answer that says the server took no run up
        # keeps them; any other way the start is settled (its answer, the
        # server lost or stopped under it, a failed request) may have
        # started the run, which rewrites them.
        if not _start_turned_down(state, event):
            effects = [DoDropFetchedAfter(frame=state.resume_point), *effects]
        new_state = replace(new_state, resume_point=-1)
    if state.run_clears_record and new_state.starting_poll_guard == 0:
        # A RUN CLEARS THE SCENE'S ANIMATION AND RECORD ONCE ITS START IS
        # SETTLED, as a Resume trims its record above: cleared when the
        # add-on accepted the request, a Run the server refused or answered
        # busy left the earlier run's animation deleted, though no run
        # rewrote it.
        taken_up = not _start_turned_down(state, event)
        if taken_up:
            effects = [DoRunTakenUp(), *effects]
        new_state = replace(new_state, run_clears_record=False)
    if new_state.activity != Activity.ABORTING \
            and (state.activity == Activity.ABORTING
                 or any(isinstance(f, DoSetInterrupt) for f in effects)) \
            and not any(isinstance(f, DoClearInterrupt) for f in effects):
        # THE INTERRUPT FLAG IS UP ONLY WHILE ABORTING: a step that ends the
        # abort (its answer, a refusal, the server lost or stopped), or an
        # Abort over with nothing to wait for, takes it down (see below
        # for where). Left up, every job queued after it carried the raised flag,
        # so the live fetch of a run followed later (one started outside, or
        # seen after a reconnect) stopped before its first frame and nothing
        # but a Run, a Fetch or a transfer took it down. A job queued before
        # keeps the flag it was queued under, raised, and stays aborted.
        #
        # It goes down AHEAD of the step's other effects (after a flag the
        # step raises itself): an answer that ends the abort may queue a
        # fetch, the final frame of a run that just finished among them,
        # which queued after the abort's flag and before its clear stopped
        # before its first frame.
        last_set = max((i for i, f in enumerate(effects) if isinstance(f, DoSetInterrupt)),
                       default=-1)
        effects = [*effects[:last_set + 1], DoClearInterrupt(), *effects[last_set + 1:]]
    return new_state, effects


def _start_refusal_in(r: dict) -> str:
    """The reason an answer gives for taking up no run (``start_refused``)."""
    return str(r.get("start_refused", "") or "")


def _error_only(r: dict) -> bool:
    """The answer carries an error and no status (a busy server's among them):
    the server gives it before it applies the request."""
    return not r.get("status") and bool(r.get("error"))


def _build_refusal_in(r: dict) -> str:
    """The reason an answer gives for taking up no build (``request_refused``)."""
    return str(r.get("request_refused", "") or "")


def _busy_refusal(r: dict) -> bool:
    """The answer is the refusal of a server busy with another project: an
    error-only answer that names that project."""
    return (not r.get("status", "") and bool(r.get("error", ""))
            and bool(str(r.get("busy_project", "") or "")))


def _bare_error(r: dict) -> bool:
    """An error-only answer that is not the busy refusal: the server could not
    examine the project (wire/mod.rs answers it before any request is applied).
    It states nothing of the solver or of a build."""
    return (not r.get("status") and bool(r.get("error"))
            and not _busy_refusal(r))


def _start_turned_down(state: AppState, event: Event) -> bool:
    """*event* is the server's answer to this add-on's start request, taken
    over the connection, saying the server took no run up for it: refused
    (``start_refused``) or busy with another project."""
    if isinstance(event, ServerLost):
        # A transport found gone by another request: a start still waiting
        # for its answer never reached the server. Had it run before, its own
        # answer came first (the worker is serial) and settled it; one queued
        # meanwhile, before or after this report, runs over the dead transport
        # or is dropped with it. Taken for sent, its acceptance cleared the
        # scene's fetched frames and animation for a run that never started.
        if event.transport_dead and not event.answers_start:
            return True
        # The request never left, so the server cannot have started the run.
        return event.answers_start and event.unsent
    if isinstance(event, ConnectionLost):
        # A command found the transport gone (the worker reports it; a start
        # request reports its own loss as ServerLost): a start still waiting
        # for its answer never reached the server, by the same reading. Its
        # ``unsent``, taken as the loss is reported, misses a Run clicked
        # between that report and this.
        return True
    if isinstance(event, DisconnectRequested):
        # The connection ended with the start still queued.
        return event.unsent
    if not (isinstance(event, ServerPolled) and event.answers_start
            and state.phase == Phase.ONLINE and event.response):
        return False
    r = event.response
    return bool(_start_refusal_in(r)) or _error_only(r)


def _outside_build(state: AppState) -> bool:
    """A build the server runs that the add-on shows no activity for."""
    return (not state.busy and state.server == Server.RUNNING
            and state.solver == Solver.BUILDING)


def _cancel_build(state: AppState) -> list[Effect]:
    """The server's cancel of the build waited on, for a request that ends
    what is in flight (Abort, Terminate), decided on the activity the request
    meets: none when no build is waited on."""
    if state.activity == Activity.BUILDING:
        return [DoQuery({"request": "cancel_build"})]
    return []


# The activities a data send, a data receive and a shell command show. An
# upload shows SENDING and a status query the user asked for EXECUTING too;
# those carry no ``command_id``.
_COMMAND_ACTIVITIES = (Activity.SENDING, Activity.RECEIVING, Activity.EXECUTING)


def _command_report(state: AppState, activity: Activity, command_id: int) -> bool:
    """The report of the command ``command_id`` is the one the state waits
    on: that command is shown in flight (``activity``) under its own id.

    The worker runs one job at a time and a command runs to its end whatever
    the add-on shows meanwhile: an Abort, an error from another job or a
    stopped server ends the command shown while it is still queued or
    running. Its report then arrives into whatever was asked for next: taken
    by activity alone, a send's report ended a Transfer's upload, which then
    landed with its build never asked for, and a command's report ended the
    next command shown, whose result was read as the earlier one's.
    """
    #
    # A report never names no command: the worker reports the id of the
    # effect it ran, and the reducer issues one only for a request that names
    # an id (the SendData, ReceiveData and Exec arms refuse one naming none).
    return state.activity == activity and state.command_id == command_id


def _run_active(state: AppState) -> bool:
    """A run is starting, running or saving: no Build or Transfer then.

    A build or an upload issued while the solver is starting or running
    would replace the data or the app under it, and the server does not
    refuse a build then. The Transfer button is already greyed out for the
    whole run; the engine refuses the requests itself, so no caller (a
    script, the MCP server, a click that lands before the panel redraws)
    can start one.
    """
    return state.solver in (Solver.STARTING, Solver.RUNNING, Solver.SAVING)


def _scoped(state: AppState) -> AppState:
    """Drop the fields that belong to a phase the state has left.

    These fields mean something only within one phase, and every way out of
    that phase has to clear them:

    * ``pending_build`` and ``pending_build_preserve_output`` exist only while
      a Transfer's upload is in flight (``activity`` SENDING);
    * ``upload_req`` names the upload in flight (``activity`` SENDING);
    * ``active_upload_id`` and ``server_building`` exist only while a build is
      waited on (``activity`` BUILDING);
    * ``starting_poll_guard`` exists only while a run is starting (``solver``
      STARTING);
    * ``solver_loaded`` and ``own_start`` describe the run in flight
      (``solver`` STARTING, RUNNING or SAVING), and ``own_resume`` the
      start ``own_start`` holds;
    * ``command_id`` names the data send, data receive or shell command in
      flight (``activity`` SENDING, RECEIVING or EXECUTING).

    Clearing them in each arm missed exits: a server stopped mid-upload (a
    Stop Server queued ahead of the Transfer's upload) left the add-on IDLE
    still owing a build, a build abandoned by Abort kept its pinned
    upload, and a build or a lost server during STARTING kept the guard. Held
    here, the scope is a property of every transition rather than a rule each
    arm must remember. A state already in scope is returned as is.
    """
    changes: dict = {}
    if state.activity != Activity.SENDING and (
        state.pending_build or state.pending_build_preserve_output
    ):
        changes["pending_build"] = False
        changes["pending_build_preserve_output"] = False
    if state.activity != Activity.SENDING and state.upload_req:
        changes["upload_req"] = 0
    if state.activity != Activity.BUILDING and state.active_upload_id:
        changes["active_upload_id"] = ""
    if state.activity != Activity.BUILDING and state.server_building:
        changes["server_building"] = False
    if state.solver != Solver.STARTING and state.starting_poll_guard:
        changes["starting_poll_guard"] = 0
    if state.solver_loaded and state.solver not in (
        Solver.STARTING, Solver.RUNNING, Solver.SAVING,
    ):
        changes["solver_loaded"] = False
    if state.own_start and state.solver not in (
        Solver.STARTING, Solver.RUNNING, Solver.SAVING,
    ):
        changes["own_start"] = False
    if state.own_resume and not changes.get("own_start", state.own_start):
        changes["own_resume"] = False
    if state.command_id and state.activity not in _COMMAND_ACTIVITIES:
        changes["command_id"] = 0
    return replace(state, **changes) if changes else state


def _transition(state: AppState, event: Event) -> tuple[AppState, list[Effect]]:
    """The event arms; ``transition`` holds their result to its scope."""

    match event:

        # ── Connection ─────────────────────────────────────
        case ConnectRequested(backend_type=bt, config=cfg, server_port=sp) \
                if state.phase == Phase.OFFLINE:
            return (
                replace(
                    state,
                    phase=Phase.CONNECTING,
                    error="",
                    server_error="",
                    crash_kind="",
                ),
                [DoConnect(bt, cfg, sp)],
            )

        case ConnectRequested():
            # THE ARM ABOVE IS PHASE-GUARDED, AND A REQUEST IT REJECTS MUST
            # NOT VANISH. A connect means something only from OFFLINE: one issued
            # while a connection is up, or while an earlier attempt is still
            # handshaking, changes nothing, and a caller that read it as an
            # initiated connection would go on to a transfer or a run against a
            # host it never reached. Both callers refuse it before it arrives
            # here (the panel's ``poll``, and ``_require_offline`` on the MCP
            # tool), so this arm exists to say so out loud when a third one
            # appears rather than to be reached in normal use.
            return (
                state,
                [DoLog(
                    "Connect request ignored: "
                    + ("already connected." if state.phase == Phase.ONLINE
                       else "an earlier attempt is still connecting.")
                )],
            )

        case Connected(remote_root=root, session_id=sid, saved_session_id=saved,
                       saved_run_id=saved_run,
                       saved_upload_id=saved_upload) \
                if state.phase == Phase.CONNECTING:
            # A fresh session id is minted on every successful connect so
            # downstream artifacts (PC2 headers, modifier binds, remote
            # directories) can be correlated with THIS run. The id and the
            # last-saved id both arrive on the event: the EffectRunner owns
            # the uuid mint and the bpy read, so this arm stays pure and
            # deterministic. ``sid`` may be empty if the runner could not
            # mint one; treat it as "" rather than substituting a value.
            effects = [DoValidateRemotePath(), DoQuery(), DoLog(f"Connected (session {sid}).")]
            # Reconcile log: warn the user when the .blend was last
            # saved under a different session so they know the on-disk
            # PC2 files may not correspond to anything on this server.
            if saved and saved != sid:
                effects.append(DoLog(
                    f"Reconcile: previous session {saved} differs "
                    f"from new session {sid}; cached PC2 files may "
                    f"not match the remote."
                ))
            return (
                replace(
                    state,
                    phase=Phase.ONLINE,
                    remote_root=root or state.remote_root,
                    session_id=sid,
                    activity=Activity.IDLE,
                    error="",
                    server_error="",
                    crash_kind="",
                    # The frames the scene holds are of the run they were
                    # taken under until an answer names another (see
                    # ``_interpret_response``).
                    known_run_id=saved_run,
                    run_param_hash="",
                    # And of the upload: one made by another client while
                    # this add-on was not connected keeps the run's name, and
                    # is the foreign upload the first answer naming it shows.
                    known_upload_id=saved_upload,
                ),
                effects,
            )

        case ConnectionFailed(error=e) if state.phase == Phase.CONNECTING:
            return (
                replace(state, phase=Phase.OFFLINE, error=e),
                [DoLog(f"Connection failed: {e}")],
            )

        case Connected() | ConnectionFailed():
            # An attempt's answer means something only while it is awaited. A
            # Cancel (DisconnectRequested) queued ahead of the answer of an
            # attempt that had already passed its ticket check went first:
            # taken after it, Connected put the add-on ONLINE over the
            # backend the disconnect had just closed, with nothing to notice.
            return state, [DoLog(
                f"Ignored a connection report for an attempt no longer "
                f"awaited ({state.phase.name.lower()}).")]

        # Offline, the error shown is of the connection tried before the
        # change. Over a live connection or an attempt it is theirs and stays
        # (a script can set the Type then; the panel cannot).
        case ConnectionTypeChanged() if state.phase == Phase.OFFLINE:
            return replace(state, error=""), []

        case DisconnectRequested():
            return (
                _reset_state(state),
                [DoDisconnect(), DoClearAnimation(), DoLog("Disconnected.")],
            )

        case ConnectionLost(cause=cause):
            # The lost connection is torn down as a disconnect tears it down.
            # Left published, its dead backend outlived the reset, and a job
            # queued for it before the loss was processed still ran on it:
            # that job's own loss then reset a connection attempt started
            # since, whose backend stayed published with the add-on offline.
            message = f"Connection lost: {cause}" if cause else "Connection lost."
            return (
                _reset_state(state, error=message),
                [DoDisconnect(), DoClearAnimation(), DoLog(message)],
            )

        # ── Server lifecycle ───────────────────────────────
        # Not over a server known to run. Start Server is offered while it is
        # not, but an answer queued ahead of the click can say it is; taken,
        # the launch went over the running server, and a launch that failed
        # left the state showing the server not running beside what that
        # answer said of it (the other project it is busy with). Nor while a
        # launch or a stop is under way, which only its own report ends: a
        # Start taken during a stop was queued behind it, the stop's report
        # then showed the server not running, and the launch that followed
        # brought it up unseen (its report no longer waited for). The button
        # and the MCP tool refuse these too (start_server_refusal); the engine
        # refuses them itself, for any caller.
        case StartServerRequested(
            cuda_device=device,
            cuda_device_uuid=device_uuid,
            device=compute_device,
            gpu_backend=gpu_backend,
            idle_timeout=idle_timeout,
        ) if state.phase == Phase.ONLINE and not state.busy \
                and state.server not in (Server.RUNNING, Server.LAUNCHING, Server.STOPPING):
            return (
                replace(state, server=Server.LAUNCHING),
                [DoLaunchServer(
                    cuda_device=device,
                    cuda_device_uuid=device_uuid,
                    device=compute_device,
                    gpu_backend=gpu_backend,
                    idle_timeout=idle_timeout,
                )],
            )

        # Only while the launch is waited on: its report arriving after a
        # Cancel had asked for the stop showed the server running again, and
        # a Run accepted then was settled by the stop that followed.
        case ServerLaunched() if state.server == Server.LAUNCHING:
            return (
                replace(state, server=Server.RUNNING),
                [DoQuery(), DoLog("Server ready.")],
            )

        case StopServerRequested() if state.server in (Server.RUNNING, Server.LAUNCHING):
            return (
                replace(state, server=Server.STOPPING),
                [DoStopServer()],
            )

        case KillServerRequested() if (
            state.phase == Phase.ONLINE
            and not state.busy
            and state.server != Server.STOPPING
        ):
            # The refusal the button answers ("port already in use", "a
            # server is already running") is in ``error``; acting on it
            # clears it, as a new Connect would.
            return (
                replace(state, server=Server.STOPPING, error=""),
                [DoStopServer()],
            )

        # Only the stop's own report: a stop that found the server still
        # answering reports its error first, which ends STOPPING, and a Start
        # Server accepted then was overwritten by this report (its launch
        # report then dropped, the server shown not running).
        case ServerStopped() if state.server == Server.STOPPING:
            # Deliberate stop: same per-operation status reset as the
            # transient-loss paths, plus a clear of the last server error
            # since this was an intentional shutdown. A job of the worker's
            # queued behind the stop (an upload, a Fetch All, a command) ends
            # with its own report, as over a loss (``_server_lost``): ended
            # here, a command not yet run was shown done with the output of the
            # one before it.
            return (
                replace(_server_lost(state, False, False), server_error="", crash_kind="",
                        start_refusal=""),
                [DoClearInterrupt(), DoLog("Server stopped.")],
            )

        case ServerLost(transport_dead=True):
            # A poll found the transport itself gone: the connection is lost,
            # and torn down as ``ConnectionLost`` tears it down. Through the
            # arms, not ``transition``: the start this loss settles is settled
            # once, by the ``transition`` already running for it.
            return _transition(state, ConnectionLost(
                cause="the connection to the solver host is closed"))

        case ServerLost(answers_start=start_lost, answers_build=build_lost,
                        command_id=lost_id):
            own_build, build_requests = _build_answer(state, build_lost)
            lost = replace(_server_lost(state, start_lost, own_build, lost_id),
                           build_requests=build_requests)
            # A stop or a launch is settled by its own report, never by a
            # poll: a loss read in between (the poll asked the server before
            # the Stop was taken) ended STOPPING, the stop's report was then
            # ignored by its guard, its error and the crash kind stayed, and
            # Start Server was offered while the kill still ran.
            if state.server in (Server.STOPPING, Server.LAUNCHING):
                lost = replace(lost, server=state.server)
            return lost, [DoLog("Server not responding.")]

        # ── Server response interpretation ─────────────────
        case ServerPolled(response=r, answers_start=answers_start,
                          answers_build=answers_build, command_id=answer_id) \
                if state.phase == Phase.ONLINE:
            # Only over the connection: an answer processed after a
            # disconnect (a poll the worker reported while the disconnect
            # waited in the queue) is about the connection that is gone, and
            # taken, it put an offline add-on's server back to RUNNING, which
            # an Abort then waited on with no transport to answer it.
            own_build, build_requests = _build_answer(state, answers_build)
            new_state, effects = _interpret_response(
                state, r, answers_start, own_build, answer_id)
            new_state = replace(new_state, build_requests=build_requests)
            if state.server == Server.STOPPING and new_state.server == Server.RUNNING:
                # A stop is settled by its own report (ServerStopped, or the
                # error of a stop that failed), never by an answer: the
                # answer of a poll in flight when the stop was asked for
                # showed the server running again, so Force Terminate ended
                # at once with the kill report of an earlier stop, and Stop
                # was offered again while the first one ran.
                new_state = replace(new_state, server=Server.STOPPING)
            # A user-initiated query (EXECUTING) completes as soon as the
            # response arrives — independent of what solver state the
            # server reports. BUILDING/ABORTING are long-running client
            # activities that wait for the solver to reach a terminal
            # state before they're considered done.
            #
            # A shell command is EXECUTING too, and no answer is its end: it
            # runs on the worker and ends with its own report. Ended by the
            # answer of a poll already in flight when it was asked for, it
            # was shown done while it ran, and a caller waiting for it read
            # the output of the command before it.
            build_refusal = _build_refusal_in(r) if own_build else ""
            if state.activity == Activity.EXECUTING and (
                    not state.command_id or answer_id == state.command_id):
                # A status update ends on any answer (its request is the poll);
                # a named query on its own.
                new_state = replace(new_state, activity=Activity.IDLE, message="", command_id=0)
            elif new_state.activity == Activity.IDLE:
                # Activity already cleared by _interpret_response (desync
                # path). Nothing further to do.
                pass
            elif state.activity == Activity.BUILDING and build_refusal:
                # The server did not take up the build waited on
                # (``request_refused``): no build of this request will ever
                # answer, so the wait ends with its reason. Waited on, it
                # ended only when the project's status happened to be
                # terminal, and over NO_DATA or a live run never did.
                new_state = replace(
                    new_state,
                    activity=Activity.IDLE,
                    message="",
                    active_upload_id="",
                    error=build_refusal,
                )
            else:
                # Truly terminal solver states — the build/abort definitely
                # resolved. NO_DATA / NO_BUILD are NOT in this set when
                # state.activity is BUILDING, because the upload+build
                # pipeline has a race: ``engine.dispatch`` is asynchronous
                # (queues to main-thread tick), so the worker's inline
                # auto-query-after-upload can land a ``ping`` at the server
                # *before* the queued ``DoQuery("build")`` runs. That ping
                # returns NO_BUILD (data uploaded, build not yet requested),
                # and if we treated it as terminal we'd clear BUILDING
                # prematurely and the modal would report completion before
                # the build even started. Desync-detection inside
                # _interpret_response still catches the true "server state
                # was reset" case via upload_id mismatch.
                # NO_BUILD with no error ends the wait once the server has
                # reported this build in progress: the build is gone without a
                # verdict (a server restarted under it rebuilds its state from
                # disk, where an unfinished build left nothing; another client
                # cancelled it). NO_BUILD does not keep the tick polling, and
                # the ping's answers say the same, so nothing else ends it.
                build_gone = (
                    state.activity == Activity.BUILDING
                    and state.server_building
                    and new_state.solver == Solver.NO_BUILD
                )
                if state.activity == Activity.BUILDING:
                    solver_terminal = build_gone or new_state.solver in (
                        Solver.READY, Solver.RESUMABLE, Solver.FAILED,
                    )
                else:
                    # ABORTING cares about NO_DATA / NO_BUILD too — those
                    # are expected after delete/cancel.
                    solver_terminal = new_state.solver in (
                        Solver.READY, Solver.RESUMABLE, Solver.FAILED,
                        Solver.NO_DATA, Solver.NO_BUILD,
                    )
                # An answer that states nothing of the solver (an error with
                # no status) is no word that the build or the run an Abort
                # waits on is over: read from the state it left, the solver
                # that was there before ended the wait with the cancel still
                # queued, and Build was offered over a build still running.
                if solver_terminal and not _bare_error(r) and state.activity in (
                    Activity.BUILDING, Activity.ABORTING,
                ):
                    new_state = replace(
                        new_state,
                        activity=Activity.IDLE,
                        message="",
                        active_upload_id="",
                    )
                    if build_gone:
                        new_state = replace(new_state, error=_BUILD_GONE)
                        effects = [*effects, DoLog(_BUILD_GONE)]
            return new_state, effects

        case PollTick():
            # Re-query during simulation or build
            if state.solver in (Solver.RUNNING, Solver.STARTING, Solver.SAVING,
                                Solver.BUILDING):
                return state, [DoQuery()]
            # A pending abort must keep polling until a status response
            # confirms the solver reached a terminal state; the ServerPolled
            # handler above turns that into ``activity=IDLE``. The
            # solver-state branch is not enough: an abort issued while the
            # solver is already terminal (cancelling a fetch/send/apply, where
            # the solver stays READY/RESUMABLE the whole time, or a build that
            # finished just before the abort) leaves ABORTING with no reason
            # to re-query, so the engine would sit in ABORTING forever and
            # ``com.busy()`` gate every button (Fetch, Clear, ...) off.
            if state.activity == Activity.ABORTING:
                return state, [DoQuery()]
            # Another project's work, or a solver that is not this project's,
            # ends without this client doing anything, and nothing above
            # polls for it: this project's solver is at rest. Keep asking, so
            # the busy status and the stale-solver count leave the panel when
            # what they report is over (the timer in facade.py paces these).
            if state.watching and state.activity == Activity.IDLE:
                return state, [DoQuery()]
            # Heartbeat probe: when we're connected but the engine
            # thinks the server is UNKNOWN (a failed request, or a poll
            # that found the server gone, dispatched ServerLost), let an
            # empty background poll re-confirm liveness. _do_query
            # dispatches ServerLost for a failed background poll only
            # while the server is RUNNING, so an empty heartbeat that
            # fails stays silent and an empty heartbeat that succeeds
            # flips server back to RUNNING via _interpret_response.
            # Without this branch the addon stays stuck at "Waiting for
            # Server Start..." with a live server until the user
            # manually disconnects and reconnects.
            if state.unheard:
                return state, [DoQuery()]
            return state, []

        # ── Build ──────────────────────────────────────────
        case BuildRequested() if state.can_operate and not _run_active(state):
            # Reset active_upload_id; the first poll after this request
            # pins it from the server's response.  Any subsequent change
            # in the server's upload_id is then an explicit desync.
            # Reset progress and error so the build UI doesn't carry
            # residue from a prior run/build into this one.
            return (
                replace(
                    state,
                    activity=Activity.BUILDING,
                    solver=Solver.BUILDING,
                    active_upload_id="",
                    build_requests=state.build_requests + 1,
                    progress=0.0,
                    error="",
                    start_refusal="",
                ),
                [DoQuery({"request": "build"}), DoLog("Start build...")],
            )

        # ── Run / Resume ───────────────────────────────────
        case RunRequested(fetched=fetched) \
                if state.can_operate \
                and state.solver in (Solver.READY, Solver.RESUMABLE, Solver.FAILED):
            # Reset frame/error so a poll that lands between this
            # transition and the server's start-command response can't
            # surface the prior run's tail (e.g. frame=9 from run N) as
            # if it belonged to run N+1. Without this, waiters that
            # treat ``state.frame > 0`` as "the run advanced" can short-
            # circuit before run N+1 has actually started — the
            # bl_chain_reconnect (applied=9, total=0) regression.
            return (
                replace(
                    state,
                    solver=Solver.STARTING,
                    solver_loaded=False,
                    message="",
                    progress=0.0,
                    frame=0,
                    error="",
                    # Answers the server gave before it has this start
                    # request are not about this run. See the guard in
                    # _interpret_response.
                    starting_poll_guard=_START_UNANSWERED,
                    own_start=True,
                    own_resume=False,
                    start_refusal="",
                    run_clears_record=True,
                    start_drops_buffer=True,
                    start_fetched=fetched,
                ),
                [DoQuery({"request": "start"})],
            )

        case ResumeRequested(from_frame=ff, fetched=fetched, point=point) \
                if state.can_operate \
                and state.solver in (Solver.RESUMABLE, Solver.FAILED):
            # Accept Solver.FAILED as well as RESUMABLE: after a failed
            # simulation the server still holds the saved checkpoints, so
            # resuming from one is valid (mirrors RunRequested, which also
            # accepts FAILED). Without FAILED here the event falls through
            # and is silently dropped — the dialog's OK does nothing.
            # Same staleness reset as RunRequested. The server's first
            # response after resume will repopulate ``frame`` with the
            # saved frame index; until that lands, ``frame=0`` keeps
            # waiters from false-positive on the pre-save tail.
            # The frames still queued for the pump go, as a Run drops them:
            # the earlier run's frames past the resume point are rewritten,
            # and applied after the Resume they were recorded as fetched.
            resume_request = {"request": "resume"}
            if ff is not None:
                resume_request["resume_from"] = int(ff)
            return (
                replace(state, solver=Solver.STARTING, solver_loaded=False,
                        message="", progress=0.0,
                        frame=0, error="",
                        starting_poll_guard=_START_UNANSWERED, own_start=True,
                        own_resume=True, start_refusal="",
                        resume_point=point, start_drops_buffer=True,
                        start_fetched=fetched),
                [DoQuery(resume_request)],
            )

        # ── Terminate / Save-and-quit ──────────────────────
        case TerminateRequested() if state.phase == Phase.ONLINE:
            # Terminate is an abort path, so it drops a pipeline's owed build
            # as Abort does: with the flag left set, the add-on sat IDLE with
            # a build still owed to an upload it had given up on.
            #
            # Only over a connection: with none, the request has no transport
            # to go out on and nothing answers it, so ABORTING never ended,
            # and with it busy, Force Terminate Process stayed refused while
            # offline. The Terminate operator and the MCP tool do not check
            # for a connection first.
            #
            # A build waited on is cancelled, as Abort cancels it. The server's
            # terminate ends a run and leaves a build alone, so the add-on
            # showed Aborting... until the build finished, with no Abort left
            # to cancel it (the MCP tool and the operator reach this during a
            # build).
            return (
                replace(state, activity=Activity.ABORTING, pending_build=False,
                        pending_build_preserve_output=False),
                [*_cancel_build(state), DoSetInterrupt(), DoClearAnimation(),
                 DoTerminate()],
            )

        # Only a run can save and quit. Asked for with none at work, the
        # server left the request lying for no run to read. A server known to
        # be running is one over a live connection.
        case SaveAndQuitRequested() \
                if state.server == Server.RUNNING \
                and state.solver in (Solver.STARTING, Solver.RUNNING, Solver.SAVING):
            return state, [DoSaveAndQuit()]

        # ── Abort ──────────────────────────────────────────
        case AbortRequested() if (state.busy or _outside_build(state)) and state.activity != Activity.ABORTING:
            # An abort already waited on is not asked again: the second one
            # found no build to wait on (the activity was ABORTING, not
            # BUILDING) and ended the wait at once, with the server still
            # cancelling or terminating, which the add-on then showed idle and
            # offered Build, Transfer and Fetch over.
            #
            # An abort waits for a status answer that shows the solver at
            # rest. With no server running there is none to wait for: a poll
            # of a server not known to run reports nothing when it fails, so
            # ABORTING would never end, and with it busy, Start Server would
            # stay refused. The abort is then over at once. The Abort operator
            # and the MCP tool do not check for a server first.
            #
            # A build waited on is cancelled on the server, decided here from
            # the activity the abort finds. The facade decided it before
            # dispatching, from the activity it read then, and the events
            # queued ahead of the abort could change it: an upload that
            # completed meanwhile started its build after the click, which
            # then ran to its end with the add-on ABORTING the whole time.
            #
            # ONLY A BUILD IS WAITED ON: its cancel is the server's, and the
            # answer showing the solver at rest is its end. Any other job
            # aborted (a fetch, a transfer, a command, a status query) is the
            # add-on's own, and its reports are told apart by their own ids
            # (fetch_id, upload_req, command_id), so it is over at once. Kept
            # ABORTING over a run (a status query or a command asked during
            # it, or a run started outside just after a Fetch All was
            # aborted), nothing but the run's end ended it, and every live
            # fetch queued meanwhile carried the raised flag.
            #
            # A build this add-on did not start (another client's, or one
            # found running at Connect) is cancelled the same way: it is
            # shown with no activity, and only the server says it runs.
            outside = _outside_build(state)
            waits = state.server == Server.RUNNING and (
                outside or state.activity == Activity.BUILDING)
            cancel = ([DoQuery({"request": "cancel_build"})] if outside
                      else _cancel_build(state))
            return (
                replace(state,
                        activity=Activity.ABORTING if waits else Activity.IDLE,
                        # An abort that ends the job at once ends what it
                        # showed: its message, its progress and its rate stayed
                        # on the panel's status line until a poll replaced them.
                        message=state.message if waits else "",
                        progress=state.progress if waits else 0.0,
                        traffic=state.traffic if waits else "",
                        pending_build=False,
                        pending_build_preserve_output=False),
                [*cancel, DoSetInterrupt(), DoClearAnimation()],
            )

        case AbortRequested():
            # Nothing is in flight: there is nothing to abort. Accepted, it
            # showed Aborting... with nothing to end it but the solver coming
            # to rest, so during a run it lasted the whole run, and the
            # interrupt it raised stopped every live frame download of that
            # run. Terminate is what ends a run. The MCP abort tool and the
            # scripting API reach this without the button's check.
            return state, []

        # ── Data transfer ──────────────────────────────────
        # A data send, a data receive and a shell command go over the
        # connection, so only while there is one. Offline, the runner holds no
        # backend and its job returns reporting nothing, and the activity was
        # shown until an Abort; the callers check for a connection, but a loss
        # queued ahead of the click is processed first, by the same tick. Each
        # report ends only the activity of its own kind: a command still
        # running when a lost server ended it reported into whatever was
        # clicked next, and ended the wait on a build with its request queued.
        #
        # A request names its id, which its report carries back (see
        # ``_command_report``); one that names none could not be told from
        # another's report, and is refused.
        case SendDataRequested(remote_path=p, data=d, message=m, command_id=c) \
                if state.phase == Phase.ONLINE and not state.busy and c:
            return (
                replace(
                    state,
                    activity=Activity.SENDING,
                    command_id=c,
                    progress=0.0,
                    traffic="",
                    message=m,
                ),
                [DoClearInterrupt(), DoSendData(p, d, command_id=c)],
            )

        case SendDataComplete(command_id=c) \
                if _command_report(state, Activity.SENDING, c):
            return (
                replace(
                    state,
                    activity=Activity.IDLE,
                    progress=0.0,
                    traffic="",
                    message="",
                ),
                [DoRedrawUI()],
            )

        # ── Atomic upload + build pipeline ─────────────────
        # Transfer button dispatches one event; the engine sequences
        # upload then build. Replaces the old modal operator that
        # watched ``com.busy()`` and chained three separate operations
        # (data_send → param_send → build).
        case BuildPipelineRequested(data=d, param=p, data_hash=dh,
                                    param_hash=ph, message=m,
                                    preserve_output=po, upload_id=uid) \
                if state.can_operate and state.remote_root \
                and not _run_active(state):
            if not d and not p:
                # Refused: no effects, so the caller reads it refused (a log
                # alone read as accepted, and the upload's hook waited for a
                # landing that never came).
                return state, []
            return (
                replace(
                    state,
                    activity=Activity.SENDING,
                    pending_build=True,
                    pending_build_preserve_output=po,
                    upload_req=uid,
                    progress=0.0,
                    traffic="",
                    message=m or "Uploading scene...",
                ),
                [
                    DoClearInterrupt(),
                    DoUploadAtomic(
                        project_root=state.remote_root, data=d, param=p,
                        data_hash=dh, param_hash=ph, upload_id=uid,
                    ),
                ],
            )

        case UploadOnlyRequested(data=d, param=p, data_hash=dh,
                                 param_hash=ph, message=m, upload_id=uid) \
                if state.can_operate and state.remote_root \
                and not _run_active(state):
            if not d and not p:
                # Refused: no effects, so the caller reads it refused (a log
                # alone read as accepted, and the upload's hook waited for a
                # landing that never came).
                return state, []
            return (
                replace(
                    state,
                    activity=Activity.SENDING,
                    pending_build=False,
                    upload_req=uid,
                    progress=0.0,
                    traffic="",
                    message=m or "Uploading scene...",
                ),
                [
                    DoClearInterrupt(),
                    DoUploadAtomic(
                        project_root=state.remote_root, data=d, param=p,
                        data_hash=dh, param_hash=ph, upload_id=uid,
                    ),
                ],
            )

        # The upload's own SENDING only: a data send's is ended by its report,
        # and the report of an upload this state does not wait on (one an
        # Abort or a Terminate gave up, perhaps with another request sent
        # since) ends nothing of it.
        case UploadPipelineComplete(upload_id=uid) \
                if state.activity == Activity.SENDING and not state.command_id \
                and state.upload_req == uid:
            # Upload finished. If the upload was part of a pipeline
            # (BuildPipelineRequested), kick off the build now. Otherwise
            # (UploadOnlyRequested) return to IDLE. Either way the server
            # now holds this scene, which is recorded here.
            if state.pending_build:
                build_request = {"request": "build"}
                if state.pending_build_preserve_output:
                    build_request["preserve_output"] = 1
                # THE REQUEST'S LOCAL RECORD IS MADE HERE, once the server has
                # the upload, not when the add-on accepts the request: an
                # upload the server refused (it is building, or busy with
                # another project) or one the transport lost left the scene
                # recorded as transferred, with the world matrices of data
                # the server never took.
                return (
                    replace(
                        state,
                        activity=Activity.BUILDING,
                        solver=Solver.BUILDING,
                        active_upload_id="",
                        build_requests=state.build_requests + 1,
                        own_upload=True,
                        pending_build=False,
                        pending_build_preserve_output=False,
                        progress=0.0,
                        traffic="",
                        message="",
                    ),
                    [
                        DoUploadLanded(upload_id=uid),
                        DoClearAnimation(),
                        DoQuery(build_request),
                        DoLog("Upload complete; starting build..."),
                    ],
                )
            return (
                replace(
                    state,
                    activity=Activity.IDLE,
                    own_upload=True,
                    pending_build=False,
                    pending_build_preserve_output=False,
                    progress=0.0,
                    traffic="",
                    message="",
                ),
                [DoUploadLanded(upload_id=uid), DoClearAnimation(), DoRedrawUI()],
            )

        # THE SERVER TOOK THE UPLOAD, whatever became of the request that sent
        # it: an Abort or a Terminate between the server taking it and its
        # report arriving gave up the wait, not the data. The data the server
        # holds is this add-on's (the next answer names its id as its own),
        # and the upload's scene record is of it: left unrecorded, the
        # objects' transferred matrices stayed those of the data before, and a
        # Fetch All placed frames with them.
        case UploadPipelineComplete(upload_id=uid):
            return (
                replace(state, own_upload=True),
                [DoUploadLanded(upload_id=uid), DoClearAnimation()],
            )

        case ReceiveDataRequested(remote_path=p, message=m, command_id=c) \
                if state.phase == Phase.ONLINE and not state.busy and c:
            return (
                replace(
                    state,
                    activity=Activity.RECEIVING,
                    command_id=c,
                    progress=0.0,
                    traffic="",
                    message=m,
                ),
                [DoClearInterrupt(), DoReceiveData(p, command_id=c)],
            )

        case ReceiveDataComplete(command_id=c) \
                if _command_report(state, Activity.RECEIVING, c):
            return (
                replace(
                    state,
                    activity=Activity.IDLE,
                    progress=0.0,
                    traffic="",
                    message="",
                ),
                [DoRedrawUI()],
            )

        # ── Fetch animation ────────────────────────────────
        # A Fetch, a Run and a Resume carry the frames the runner is to take
        # as fetched, and only the accepted request hands them over. A Fetch
        # All in flight checks that list before and during its download, so a
        # request refused while it runs (the last stage of a Run whose staging
        # began before the fetch, or any caller that skips the operators'
        # checks) must leave it alone.
        #
        # Not while a run is starting: until the solver sets the scene up, the
        # output holds the run before it, and a Fetch All took those frames
        # as this run's and recorded them fetched. Nor while it runs or saves
        # (a poll answer naming a run, queued ahead of the click): the live
        # fetch brings that run's frames, and an Abort of a Fetch All taken
        # up then waited, ABORTING, for the run to end, every live frame's
        # download stopped by the interrupt it raised. The panel's Fetch is
        # greyed out then; the engine refuses it itself, for any caller.
        case FetchRequested(fetch_id=f, fetched=fetched) \
                if state.remote_root \
                and not state.busy and not _run_active(state):
            return (
                replace(
                    state,
                    activity=Activity.FETCHING,
                    progress=0.0,
                    traffic="",
                    fetch_id=f,
                ),
                [
                    DoSetFetchedFrames(fetched),
                    DoResetAnimationBuffer(),
                    DoClearInterrupt(),
                    DoFetchMap(state.remote_root, fetch_id=f),
                ],
            )

        # A report moves on only the fetch it is for, and only while that
        # fetch is in flight. The worker runs one job at a time, so a fetch an
        # Abort or the watchdog ended can still have its map job, or the
        # frame download its map started, waiting behind other work: a map
        # arriving after the Abort started a download nobody was waiting on,
        # and once the artist had pressed Fetch again, that download's
        # FetchFailed ("context reset") failed the new fetch, and its
        # FetchComplete moved the new fetch on with frames it never asked for.
        case FetchMapComplete(fetch_id=f) \
                if state.activity == Activity.FETCHING and f == state.fetch_id:
            # Map downloaded, now fetch the actual frames. ``state.frame``
            # mirrors the server's last-reported frame index — that's
            # sufficient; no need to reach into the raw response dict.
            return (
                state,
                [DoFetchFrames(
                    root=state.remote_root,
                    frame_count=int(state.frame),
                    fetch_id=f,
                )],
            )

        # Only the fetch this client is still waiting on moves it on. The
        # worker reports the frames it got when an Abort stops it between
        # frames, and an Abort has already cleared those frames: taken as an
        # apply, it left the client APPLYING with nothing to apply, no poll
        # to end it, and every button off until the fetch watchdog fired.
        case FetchComplete(total_frames=total, fetch_id=f) \
                if state.activity == Activity.FETCHING and f == state.fetch_id:
            if total > 0:
                # Download phase filled 0→1; apply phase restarts its
                # own 0→1 bar. Status label disambiguates the phase.
                return (
                    replace(
                        state,
                        activity=Activity.APPLYING,
                        progress=0.0,
                        message="",
                    ),
                    [],
                )
            return (
                replace(state, activity=Activity.IDLE, progress=0.0, message="",
                        completed_fetch=f),
                [DoRedrawUI()],
            )

        case AllFramesApplied() if state.activity == Activity.APPLYING:
            return (
                replace(
                    state,
                    completed_fetch=state.fetch_id,
                    activity=Activity.IDLE,
                    progress=0.0,
                    message="",
                ),
                [DoRedrawUI()],
            )

        case FetchFailed(reason=r, fetch_id=f) \
                if state.activity in (Activity.FETCHING, Activity.APPLYING) \
                and f == state.fetch_id:
            return (
                replace(
                    state,
                    activity=Activity.IDLE,
                    progress=0.0,
                    error=r,
                    message="",
                ),
                [DoClearAnimation(), DoLog(f"Fetch failed: {r}"), DoRedrawUI()],
            )

        # ── Exec ───────────────────────────────────────────
        # Over the connection only, and ended by its own report (see Data
        # transfer above).
        case ExecRequested(command=c, shell=s, command_id=i) \
                if state.phase == Phase.ONLINE and not state.busy and i:
            return (
                replace(state, activity=Activity.EXECUTING, command_id=i),
                [DoExec(c, s, command_id=i)],
            )

        case ExecComplete(command_id=i) \
                if _command_report(state, Activity.EXECUTING, i):
            return (
                replace(state, activity=Activity.IDLE),
                [DoRedrawUI()],
            )

        # ── Query (user-initiated) ─────────────────────────
        # ── Another project on the same server ────────────
        case ProjectSwitched(name=n) if state.phase == Phase.ONLINE and not state.busy:
            # Everything the state holds about the project it leaves goes,
            # first of all the directory an upload lands in: an upload sent
            # before the new project's first response would otherwise reach
            # the old project's folder. That response restores every field
            # for the new one; until it arrives, the actions that need the
            # root (Transfer, Fetch) see none and stay unavailable.
            return (
                replace(
                    state,
                    remote_root="",
                    solver=Solver.NO_DATA,
                    server_upload_id="",
                    known_upload_id="",
                    known_run_id="",
                    run_param_hash="",
                    active_upload_id="",
                    server_data_hash="",
                    server_param_hash="",
                    error="",
                    server_error="",
                    crash_kind="",
                    start_refusal="",
                    violations=[],
                    violations_dismissed_for="",
                    exemptions=[],
                    message="",
                    progress=0.0,
                    frame=0,
                ),
                [DoQuery(), DoLog(f"Switched to project '{n}'.")],
            )

        # Only of a server known to run, over a connection. A status query is
        # a poll, and a poll of a server not known to run reports nothing when
        # it fails, while one taken offline is answered into nothing: either
        # way EXECUTING never ended. The callers check for both, but a loss
        # queued ahead of the click (a ConnectionLost or a ServerLost the
        # worker reported) is processed first, by the same tick.
        case QueryRequested(request=req, message=m, command_id=cid) \
                if state.server == Server.RUNNING and not state.busy:
            # A query with a request is named (``command_id``) and ended by
            # its own answer only: a poll already in flight when it was asked
            # for answered first, the query was shown done while its request
            # was still queued, and Stop Other Solvers was offered again.
            return (
                replace(state, activity=Activity.EXECUTING, message=m,
                        command_id=cid if req else 0),
                [DoQuery(req, command_id=cid if req else 0)],
            )

        # ── Progress from background threads ───────────────
        case ProgressUpdated(progress=p, traffic=t):
            return replace(state, progress=p, traffic=t), []

        # ── The violation overlay ──────────────────────────
        case ViolationsDismissed():
            # Keyed on the upload the violations belong to, because the
            # server reports them again on every response while it holds
            # that upload (see `_interpret_response`).
            return (
                replace(
                    state,
                    violations=[],
                    violations_dismissed_for=state.server_upload_id,
                ),
                [DoRedrawUI()],
            )

        # ── Errors ─────────────────────────────────────────
        case LocalError(error=e):
            return replace(state, error=e, poll_error=""), ([DoLog(e)] if e else [])

        case ErrorOccurred(error=e, source=src, answers_start=start_failed,
                           answers_build=build_failed, ends_launch=launch_job,
                           ends_stop=stop_job, query_failed=query_failed,
                           command_id=failed_id, answers_cancel=cancel_failed,
                           upload_id=failed_upload, fetch_id=failed_fetch):
            msg = f"[{src}] {e}" if src else e
            # A launch that errors out (e.g. the server bound its port on the
            # remote but the client can't reach it because the port isn't
            # forwarded) must not leave the UI pinned at "Server Launching...".
            # LAUNCHING is a transient state with no other exit once the launch
            # effect fails, so drop it back to SERVER_NOT_RUNNING; the error is
            # shown and the user can retry. A RUNNING server that hit an
            # unrelated error (a failed data send, say) keeps its state.
            # STOPPING likewise: a stop job that raises reports only this.
            # Only the launch's or the stop's own report: another job's error
            # (a shell command, a build request ahead of a queued Stop Server)
            # ended the stop shown, Start Server was offered over it, and the
            # stop then ran and showed the server just launched as not running.
            # And only its own job's: a Cancel of a launch queues the stop
            # behind it, and the launch failing then ended the STOPPING shown;
            # Start Server was offered with the stop still to run.
            server = (
                Server.UNKNOWN
                if (launch_job and state.server == Server.LAUNCHING)
                or (stop_job and state.server == Server.STOPPING)
                else state.server
            )
            # A start request that fails while no server is known to run (a
            # loss kept the run starting, see _server_lost) ends the run
            # shown: no poll reports a server it never saw running as gone,
            # so the run would be shown starting until the server came back.
            solver = (
                Solver.NO_DATA
                if start_failed and state.solver == Solver.STARTING
                and server != Server.RUNNING
                else state.solver
            )
            # A server no longer known to run is shown with nothing of what an
            # answer once told of it (as ``_server_lost`` leaves it): a Stop
            # Server that failed while another project held the server went on
            # showing the server busy with that project, and its solvers,
            # beside a status that said it was not known.
            unknown = server == Server.UNKNOWN
            # A request query left unanswered ends only what it is waited on
            # for: its build, its own named query, an Abort's cancel. Another
            # request shown since (a Fetch All accepted while an Abort's
            # cancel was still queued, a Transfer) went on running unseen,
            # its reports dropped against an idle add-on.
            #
            # A build ends on its own request only: the request of a build an
            # Abort ended, still queued and failing late, ended the wait on a
            # Build clicked since, and Run was offered over a build request
            # still to go out. An Abort's wait ends on that build's request or
            # its own cancel, never on another query's (a named query an Abort
            # had left behind), nor on another job's error: the panel offered
            # Build again over the build the server still ran.
            # A worker job's error ends what that job is shown for, named as
            # its own report names it (an upload, a Fetch All, a command); an
            # error naming none (a launch's, a stop's, a Terminate's) ends
            # nothing shown: a Run, a command or a Transfer accepted while it
            # was queued was shown done before its own job ran, a Transfer
            # losing the build it owed.
            # An error the add-on reads from an answer (a refusal of the start
            # or build it answers, an answer that breaks the protocol) is that
            # query's: it ended a Transfer's upload, and the build owed it.
            own_build, build_left = _build_answer(state, build_failed)
            ends = (
                state.activity == Activity.IDLE
                or (failed_upload != 0 and failed_upload == state.upload_req
                    and state.activity == Activity.SENDING and not state.command_id)
                or (failed_fetch != 0 and failed_fetch == state.fetch_id
                    and state.activity in (Activity.FETCHING, Activity.APPLYING))
                or (own_build and state.activity in (Activity.BUILDING, Activity.ABORTING))
                or (cancel_failed and state.activity == Activity.ABORTING)
                or (failed_id != 0 and failed_id == state.command_id)
                # A status update ends on any answer (its request is the poll),
                # so on any query's failure too.
                or (query_failed and state.activity == Activity.EXECUTING
                    and not state.command_id)
                # A stop that failed leaves a server no longer known to run,
                # which nothing polls: a build the server took up, waited on
                # for its polls, ended with none (one under way when a
                # protocol mismatch asked for the stop stayed shown with
                # nothing to end it). What still has a request or a job to
                # report keeps its wait.
                or (stop_job and state.server == Server.STOPPING
                    and state.activity == Activity.BUILDING and state.server_building))
            return (
                replace(
                    state,
                    server=server,
                    solver=solver,
                    error=e,
                    # A query nobody named or waits on is a poll of the server.
                    poll_error=e if query_failed and not (
                        failed_id or start_failed or build_failed
                        or cancel_failed) else "",
                    activity=Activity.IDLE if ends else state.activity,
                    progress=0.0 if ends else state.progress,
                    # What the ended job showed goes with it: the panel printed
                    # its rate beside the next build's message.
                    traffic="" if ends else state.traffic,
                    pending_build=False if ends else state.pending_build,
                    pending_build_preserve_output=(
                        False if ends else state.pending_build_preserve_output),
                    command_id=0 if ends else state.command_id,
                    solver_loaded=False if unknown else state.solver_loaded,
                    busy_project="" if unknown else state.busy_project,
                    busy_with="" if unknown else state.busy_with,
                    other_solvers=0 if unknown else state.other_solvers,
                    other_solver_projects=(
                        () if unknown else state.other_solver_projects),
                    # A start request that failed is not going to be
                    # answered: the next poll says where the server is. Any
                    # other error (an earlier command's, landing after the
                    # Run) leaves the start still to be answered.
                    starting_poll_guard=(
                        0 if start_failed else state.starting_poll_guard
                    ),
                    # Nor does any answer then say which run was there when
                    # the server took the start up: until its run's first
                    # record the server goes on naming that one, which may be
                    # a run no answer named before (one started outside since
                    # the last look). A run named from here on is not taken
                    # for this start's.
                    own_start=state.own_start and not start_failed,
                    build_requests=build_left,
                    # As ``_server_gone``: a mismatch whose stop failed left
                    # the panel naming a protocol mismatch over a server not
                    # known to run.
                    version_ok=True if unknown else state.version_ok,
                ),
                # An abort that failed leaves the run at work: the flag goes
                # down as ABORTING ends (``transition``), or none of its
                # frames were fetched.
                [DoLog(msg)],
            )

        # ── Guard-rejected or unknown events ───────────────
        case _:
            return state, []


# ---------------------------------------------------------------------------
# Server response interpretation
# ---------------------------------------------------------------------------

# Maps server status strings to Solver phases.  This replaces the 11-branch
# elif chain in the old ``_update_status()``.
_STATUS_MAP: dict[str, Solver] = {
    STATUS_NO_DATA: Solver.NO_DATA,
    STATUS_NO_BUILD: Solver.NO_BUILD,
    STATUS_BUILDING: Solver.BUILDING,
    STATUS_READY: Solver.READY,
    STATUS_RESUMABLE: Solver.RESUMABLE,
    STATUS_FAILED: Solver.FAILED,
}


# Why a Fetch All ended when an answer named another client's upload.
_FETCH_OVER_FOREIGN_UPLOAD = (
    "Fetch stopped: the server now holds a scene another client uploaded."
)
# Why a Fetch All ended when an answer showed a run this add-on did not start.
_FETCH_OVER_OUTSIDE_RUN = (
    "Fetch stopped: a run started outside this add-on is rewriting the frames."
)


def _remote_log_lines(error_msg: str, prefix: str = "Remote: ") -> list[Effect]:
    """Split a multi-line server error into one DoLog per line.

    The default ``Remote: `` prefix tags out-of-band server errors in the
    Console panel; pass ``prefix=""`` to log the raw lines (used for the
    terminal / build-failure path, where the bare lines are deliberate).
    """
    return [DoLog(f"{prefix}{line}") for line in error_msg.split("\n")]


def _malformed_answer(
    state: AppState,
    why: str,
    answers_start: bool,
    answers_build: bool,
    command_id: int,
) -> tuple[AppState, list[Effect]]:
    """An answer that breaks the protocol (no version, no upload id, no status
    and no error): the server is not one this add-on can read, so version_ok
    goes down, and an answer that was to settle a start, a build or a named
    query is the exchange failing, as a request that errors out is. Left
    unsettled, the start's guard (or the build's wait) stayed up: every poll
    after it was read as answered before the request, Run and Build stayed
    refused, and only Disconnect cleared it.

    (``_transition``, not ``transition``: the settling that follows an event is
    done once, by ``transition``, around the arm.)
    """
    gone = replace(state, version_ok=False)
    if not (answers_start or answers_build or command_id):
        return gone, [DoLog(why)]
    settled, effects = _transition(gone, ErrorOccurred(
        error=why,
        source="server",
        answers_start=answers_start,
        answers_build=answers_build,
        query_failed=True,
        command_id=command_id,
    ))
    return replace(settled, version_ok=False), [DoLog(why), *effects]


_ANSWER_STRINGS = ("status", "error", "root", "info", "run_id", "run_parent_id", "upload_id")
_ANSWER_LISTS = ("violations", "exemptions", "other_solver_projects", "saved_states")


def _malformed_join(found) -> bool:
    """Whether *found*, the server's ``stitch_join``, is not what it sends."""
    def count(value):
        return isinstance(value, int) and not isinstance(value, bool) and value >= 0

    return not (
        isinstance(found, dict) and count(found.get("stitches")) and count(found.get("joined"))
        and isinstance(found.get("left"), list)
        and all(isinstance(row, dict)
                and "cross_stitch" in row and (row["cross_stitch"] is None or count(row["cross_stitch"]))
                and isinstance(row.get("objects"), list) and all(isinstance(name, str) for name in row["objects"])
                and all(isinstance(row.get(cause), list) and all(map(count, row[cause]))
                        for cause in ("open", "unsound", "blocked"))
                for row in found["left"]))


def _answer_shape_error(r: dict) -> str:
    """What is wrong with the types of the fields of an answer the reducer
    reads, or "" when they are the types the server sends (response/shape.rs:
    strings, a number for the frame and the progress, lists). A field of
    another type raised inside the reducer, which left the request it
    answered waiting, or was stored as it came and broke a later reader."""
    for key in _ANSWER_STRINGS:
        if key in r and not isinstance(r[key], str):
            return f"Server response has a malformed {key} ({type(r[key]).__name__}): protocol error."
    for key in _ANSWER_LISTS:
        if key in r and not isinstance(r[key], (list, tuple)):
            return f"Server response has a malformed {key} ({type(r[key]).__name__}): protocol error."
    # The checkpoint frames are whole numbers (response/mod.rs): one that is
    # not would be dropped by the reader, and a checkpoint the server holds
    # would read as one it does not have.
    for n in (r["saved_states"] if "saved_states" in r and isinstance(
            r["saved_states"], (list, tuple)) else ()):
        if isinstance(n, bool) or not isinstance(n, int) or n < 0:
            return f"Server response has a malformed saved_states entry ({n!r}): protocol error."
    easing = r.get("rest_easing")
    if easing is not None:
        waiting = easing.get("waiting") if isinstance(easing, dict) else None
        worst = easing.get("worst_stretch") if isinstance(easing, dict) else None
        if (isinstance(waiting, bool) or not isinstance(waiting, int) or waiting < 0
                or isinstance(worst, bool) or not isinstance(worst, (int, float))
                or not abs(worst) < float("inf")):
            return f"Server response has a malformed rest_easing ({easing!r}): protocol error."
    widest = r.get("stitch_gap")
    if widest is not None:
        numbers = [widest.get(k) if isinstance(widest, dict) else None for k in ("gap", "closing")]
        if (any(isinstance(n, bool) or not isinstance(n, (int, float)) or not 0.0 <= n < float("inf")
                for n in numbers)
                or "object" not in widest or not isinstance(widest["object"], (str, type(None)))):
            return f"Server response has a malformed stitch_gap ({widest!r}): protocol error."
    if r.get("stitch_join") is not None and _malformed_join(r["stitch_join"]):
        return f"Server response has a malformed stitch_join ({r['stitch_join']!r}): protocol error."
    for key in ("frame", "progress"):
        if key not in r or (key == "progress" and r[key] is None):
            continue
        v = r[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v or v in (
                float("inf"), float("-inf")):
            return f"Server response has a malformed {key} ({v!r}): protocol error."
    return ""


def _interpret_response(
    state: AppState,
    r: dict,
    answers_start: bool = False,
    answers_build: bool = False,
    command_id: int = 0,
) -> tuple[AppState, list[Effect]]:
    """Interpret a server query response and derive new state + effects.

    ``answers_start`` says the response is the server's answer to a start or
    resume request (``ServerPolled.answers_start``), ``answers_build`` to the
    build request waited on (see ``_build_answer``).

    This is the pure equivalent of the old ``Communicator._update_status()``.
    """
    effects: list[Effect] = []

    # Empty response means we lost contact with the server. Treat the
    # same as ServerLost: clear solver and any in-flight activity so
    # the UI doesn't sit in ABORTING / BUILDING / SENDING forever after
    # the server stops responding mid-operation. The previous form set
    # only ``server=Server.UNKNOWN`` and left activity alone, which
    # surfaced as "Status: Aborting…" stuck indefinitely after a
    # mid-simulation server crash or kill.
    if not r:
        return (
            _server_lost(state, answers_start, answers_build),
            [DoLog("Empty server response.")],
        )

    # Protocol version check. Server MUST supply protocol_version on every
    # response; a missing field means we're talking to something other than
    # a protocol-compliant server and we bail loudly rather than guessing.
    version = r.get("protocol_version")
    if version is None:
        return _malformed_answer(
            state, "Server response missing protocol_version field.",
            answers_start, answers_build, command_id)
    if str(version) != PROTOCOL_VERSION:
        # Take the mismatched server down on detection. Reason: a stale
        # server orphaned from a previous binary version can keep its
        # in-memory image alive across the user's update step (they
        # download a new addon or rebuild the server on disk but the
        # already-running process keeps serving its old PROTOCOL_VERSION).
        # If we just log and stay connected, the next Transfer / Run
        # round-trip hits the same mismatch and the user keeps wondering
        # why the bump did nothing. Stopping the server forces a clean
        # restart against the on-disk binary, which is the version the
        # user actually intended to run. DoStopServer routes through the
        # current backend (local/win_native/mac_native: subprocess.terminate;
        # ssh/docker: pkill -f ppf-cts-server on the remote).
        # The two version numbers are the whole diagnosis, so they go on the
        # panel as well as into the Console. A restart is the fix only when
        # the on-disk binary is already the matching one; a solver that came
        # as a Docker image, a Windows bundle or a macOS bundle carries its
        # version with it, and for those the only fix is to update whichever
        # side is behind, so the message has to name that rather than just
        # say restart.
        mismatch = (
            f"Protocol version mismatch: server reports {version}, add-on "
            f"expects {PROTOCOL_VERSION}. The server is being stopped; press "
            f"Start Server so the restart picks up the on-disk binary. If it "
            f"reports the same version again, the two halves are different "
            f"releases: update the add-on, or pull the solver image, Windows "
            f"bundle or macOS bundle that matches it."
        )
        # The stop is shown (STOPPING, as Stop Server shows it) and asked for
        # once: every answer of the mismatched server meanwhile (a poll in
        # flight, the queued commands' answers) asked for another, and the
        # panel offered Stop and Run over a server being stopped.
        if state.server == Server.STOPPING:
            stopped, stop = replace(state, version_ok=False, error=mismatch,
                                    poll_error=mismatch), []
        else:
            stopped = replace(state, version_ok=False, error=mismatch,
                              poll_error=mismatch, server=Server.STOPPING)
            stop = [DoLog(mismatch), DoStopServer()]
        if not (answers_start or answers_build or command_id):
            return stopped, stop
        # An answer that was to settle a start, a build or a named query is
        # the exchange failing, as a malformed one is (`_malformed_answer`).
        # Left unsettled, the start's guard stayed up through the restart and
        # discarded every poll after it: Run, Resume and Build stayed refused
        # and an Abort found no activity, so only Disconnect cleared it.
        settled, effects = _transition(stopped, ErrorOccurred(
            error=mismatch,
            source="server",
            answers_start=answers_start,
            answers_build=answers_build,
            query_failed=True,
            command_id=command_id,
        ))
        return (
            replace(settled, version_ok=False, server=Server.STOPPING),
            [*stop, *effects],
        )

    # upload_id is mandatory in the current wire protocol; absence
    # indicates a malformed response, treat as version mismatch
    # rather than silently coping.
    if "upload_id" not in r:
        return _malformed_answer(
            state, "Server response missing upload_id field.",
            answers_start, answers_build, command_id)
    shape = _answer_shape_error(r)
    if shape:
        return _malformed_answer(state, shape, answers_start, answers_build, command_id)
    server_upload_id = r["upload_id"]
    # data_hash / param_hash are best-effort: a server that predates
    # the fields (or an error-only response) returns "" and the UI
    # treats every client edit as divergent, which is the safe default.
    server_data_hash = str(r.get("data_hash", "") or "")
    server_param_hash = str(r.get("param_hash", "") or "")
    status_str = r.get("status", "")
    error_msg = r.get("error", "")
    # Why the server took up no run for this start request (``start_refused``,
    # see ``AppState.start_refusal``); only its own answer says so.
    refusal = _start_refusal_in(r) if answers_start else ""
    # Stable snake_case name of the crash cause, empty when the error is
    # not a solver crash or the server predates the field. Read from the
    # same response as ``error_msg`` so the headline and the report the
    # Console shows always describe the same failure.
    crash_kind = str(r.get("crash_kind", "") or "")
    # Whether ``error_msg`` is the refusal of a build under an ended run's
    # still-exiting solver; None when the server predates the field.
    exiting_refusal = (
        bool(r["exiting_refusal"]) if "exiting_refusal" in r else None
    )
    violations = r.get("violations", [])
    # An upload whose violations the artist answered is mirrored without
    # them. The server cannot know the scene moved: it holds the upload it
    # refused, and says so until the next one arrives under another id.
    if server_upload_id and server_upload_id == state.violations_dismissed_for:
        violations = []
    # Allow Existing Intersections: the server holds what its latest build
    # exempted and sends it on every response, so the client mirrors it. An
    # unchanged list keeps its previous object, which is what the overlay keys
    # its cached batches on, so a poll does not rebuild them.
    exemptions = r.get("exemptions", []) or []
    if exemptions == state.exemptions:
        exemptions = state.exemptions
    info_msg = r.get("info", "")
    # The folder the project's files are in. The answer to a delete names none
    # ("root": ""): the server forgets its selection of the project with its
    # data and takes it up again with the next request, so until that answer
    # arrives an upload made on the strength of the delete's own would find
    # no folder and be refused, though nothing about the connection changed.
    # An answer that names none leaves the record as it is; a project switch
    # clears it (ProjectSwitched) until the new project's answer names one.
    root = r.get("root", state.remote_root)
    if not root:
        root = state.remote_root
    frame = int(r.get("frame", 0))
    # ``initialized`` reflects whether the running solver has finished
    # its in-process initialize() call (the server flips it on observing
    # ``initialize_finish.txt``). When true we promote the local solver
    # state to RUNNING immediately rather than waiting for the first
    # advance to complete, so the status banner does not sit at
    # "Initializing" for the entire first frame under heavy contact load.
    initialized = bool(r.get("initialized", False))
    # Whether the solver program is up (see ``AppState.solver_loaded``).
    loaded = bool(r.get("loaded", False))
    # Solvers on the host that are not this project's, and their projects. An
    # answer that carries no count (an error-only answer) names no solver; a
    # count that is not a non-negative integer breaks the protocol.
    other_solvers = r.get("other_solvers", 0)
    if (
        isinstance(other_solvers, bool)
        or not isinstance(other_solvers, int)
        or other_solvers < 0
    ):
        # The exchange failed: the same outcome as a request that errors out,
        # which also settles the start or build this answer was to answer.
        # (``_transition``, not ``transition``: the settling that follows an
        # event is done once, by ``transition``, around this arm.)
        return _transition(state, ErrorOccurred(
            error=(
                f"Server response has a malformed other_solvers count "
                f"{other_solvers!r}: protocol error."
            ),
            source="server",
            answers_start=answers_start,
            answers_build=answers_build,
            query_failed=True,
            command_id=command_id,
        ))
    # The server names a scene description it could not read, instead of
    # leaving the answer without one. The error shows over the status the
    # answer carries: discarded with it, a project whose summary is damaged
    # never showed its server running, so the Transfer that rewrites the
    # summary was refused for good.
    scene_info_error = r.get("scene_info_error")
    if scene_info_error is not None:
        status = {k: v for k, v in r.items() if k != "scene_info_error"}
        new_state, effects = _interpret_response(
            state, status, answers_start, answers_build, command_id)
        unread = f"Server could not read the scene description: {scene_info_error}"
        return replace(new_state, error=unread, poll_error=unread), effects
    other_solver_projects = tuple(
        str(p) for p in (r.get("other_solver_projects") or ()) if p
    )
    if other_solver_projects == state.other_solver_projects:
        other_solver_projects = state.other_solver_projects
    # Only accept progress from the response when the solver is active;
    # stale/zero values from idle responses would flicker the progress bar.
    raw_progress = r.get("progress")
    progress = float(raw_progress) if raw_progress and raw_progress > 0 else None

    # Error-only response: the server's error-only response path
    # sends ``{error, protocol_version, upload_id: "", status: ""}``.
    # This is NOT a status update; the server hit an unexpected failure
    # (e.g. select_project raised on a malformed project dir) and is
    # reporting it out-of-band. Surface the error and preserve current
    # solver/activity so the client doesn't misinterpret an empty status
    # as a phase transition. Handled explicitly here so a future change
    # to the status-mapping else-branch can't silently break the invariant.
    #
    # ONE SUCH ANSWER IS A REFUSAL, NOT A FAILURE: the server is building or
    # running another project (``busy_project``) and stays on it. Nothing it
    # holds is about this project, so what this client last mirrored (a solver
    # state, a frame, a progress text, possibly from a project open earlier in
    # this session) describes nothing any more and is dropped: the panel says
    # the server is busy and with what, and offers no command. A build or an
    # abort this client was waiting on will not be answered either, so the
    # wait ends here. The refusal repeats on every poll until the other
    # project is done, so it is logged when it starts, not each time.
    busy_project = str(r.get("busy_project", "") or "")
    if _busy_refusal(r):
        # While a start request is unanswered, a refusal that is not its
        # answer was given before the server had it, like any other answer
        # then (see the guard below): the start's own answer says whether
        # the server is still busy.
        if state.solver == Solver.STARTING and state.starting_poll_guard > 0 \
                and not answers_start:
            return state, []
        waiting = state.activity in (Activity.BUILDING, Activity.ABORTING)
        return (
            replace(
                state,
                server=Server.RUNNING,
                solver=Solver.NO_DATA,
                solver_loaded=False,
                activity=Activity.IDLE if waiting else state.activity,
                active_upload_id="" if waiting else state.active_upload_id,
                busy_project=busy_project,
                busy_with=str(r.get("busy_with", "") or ""),
                other_solvers=other_solvers,
                other_solver_projects=other_solver_projects,
                server_error="",
                crash_kind="",
                # Nothing about this project is shown while the server is busy
                # elsewhere: what its last answer carried goes with it.
                exiting_refusal=None,
                violations=[],
                exemptions=[],
                start_refusal="",
                message="",
                progress=0.0,
                frame=0,
                version_ok=True,
                starting_poll_guard=0,
                server_upload_id=server_upload_id,
                server_data_hash=server_data_hash,
                server_param_hash=server_param_hash,
            ),
            [] if busy_project == state.busy_project
            else _remote_log_lines(error_msg),
        )
    if not status_str and error_msg:
        log_effects = _remote_log_lines(error_msg)
        if answers_start or answers_build:
            # The request this answers was not applied, so the wait for it
            # ends here: later answers are of a server that never had it.
            settled, effects = _transition(
                replace(state, server=Server.RUNNING),
                ErrorOccurred(
                    error=error_msg,
                    source="server",
                    answers_start=answers_start,
                    answers_build=answers_build,
                    query_failed=True,
                    command_id=command_id,
                ),
            )
            if answers_start and settled.solver == Solver.STARTING:
                settled = replace(settled, solver=Solver.NO_DATA)
            return replace(settled, version_ok=True), effects
        return (
            replace(
                state,
                server=Server.RUNNING,
                server_error=error_msg,
                crash_kind=crash_kind,
                exiting_refusal=exiting_refusal,
                version_ok=True,
                busy_project="",
                busy_with="",
                other_solvers=other_solvers,
                other_solver_projects=other_solver_projects,
                # The upload id and hashes stay as they were: an answer that
                # is only an error carries none, and blanked they read as
                # "unknown", which Run and Resume let through.
            ),
            log_effects,
        )

    # Determine solver phase from server status string.
    #
    # A RUN IS STARTING UNTIL THE SOLVER HAS SET THE SCENE UP, whatever frame
    # it names. A resume names its resume point from the start, and the
    # frames after that point are the earlier run's until the solver discards
    # them, which it does just before it reports itself initialized. Read as
    # running from its frame, the resumed run let a Fetch All through (it is
    # refused only while a run starts): the fetch took the earlier run's
    # frames past the resume point as fetched, and the live fetch then
    # skipped the resumed run's own frames of those numbers.
    if status_str == STATUS_BUSY:
        solver = Solver.RUNNING if initialized else Solver.STARTING
    elif status_str == STATUS_SAVE_AND_QUIT:
        solver = Solver.SAVING
    elif status_str in _STATUS_MAP:
        solver = _STATUS_MAP[status_str]
    elif status_str:
        # Unknown non-empty status: keep current solver and log loudly so
        # a protocol mismatch is visible rather than silently ignored.
        solver = state.solver
        effects.append(DoLog(f"Unknown server status: {status_str}"))
    else:
        # status_str == "" reaches here only when error_msg is also empty
        # (the error-only path above handled the error+empty-status case).
        # That combination shouldn't happen against a conforming server;
        # treat it as a malformed response.
        return _malformed_answer(
            state,
            "Server response has empty status and no error: malformed "
            "protocol reply.",
            answers_start, answers_build, command_id)

    # Stale-answer guard during STARTING. After RunRequested or
    # ResumeRequested puts us in Solver.STARTING, answers that the server
    # gave BEFORE it received the start request can still arrive: a status
    # poll already in flight on the I/O worker, or any number of polls while
    # the start request waits its turn behind other commands. They report
    # the pre-start state (e.g. ``READY`` with the prior run's frame). If we
    # accept one, the engine state is dragged back to READY+frame=N before
    # the run has started, and any waiter that treats ``solver in (READY,
    # RESUMABLE)`` as "run done" fires too early — the bl_chain_reconnect
    # (applied=9, total=0) regression.
    #
    # ``starting_poll_guard`` is up from the request until the start is
    # answered, and such answers are discarded while it is. It comes down on
    # the answer to the start request itself (``answers_start``), so
    # whatever the server says from then on is about this run: a fast-finish
    # run — the solver goes BUSY → READY between two polls — reads
    # READY/RESUMABLE, and a start the server did not act on reads what it
    # reports. It used to come down after three discarded answers instead,
    # which a start request queued behind other commands outlasted: the
    # run was then read as over before the server had heard of it.
    #
    # AN ERROR IN SUCH AN ANSWER IS FROM BEFORE THE START TOO. A run that
    # failed keeps being reported with its error until the next one starts,
    # so a Run pressed on a failed project meets polls that still carry it;
    # taking an error as "the start was rejected" read the NEW run as failed
    # before the server had heard of it. A start the server rejects says so
    # in the answer to the start request, which is never discarded.
    #
    # SO IS AN ANSWER SHOWING THE SERVER AT WORK. The start's own answer is
    # the first about this run, so one before it is about a run the server
    # had already: one started outside the add-on (a notebook), which the
    # server follows. Taken as the start taken up, it lowered the guard, and
    # that run's verdict, given still before the start request, read as this
    # run's: a Run clicked over a verdict while such a run was at work was
    # over before the server had heard of it. Its frame, progress and load
    # state are that run's too, and are not shown.
    #
    # The start request failing ends the wait too (``ErrorOccurred`` lowers
    # the guard).
    if state.solver == Solver.STARTING \
            and not answers_start \
            and state.starting_poll_guard > 0:
        solver = Solver.STARTING
        frame = 0
        loaded = False
        progress = None
        starting_poll_guard_after = state.starting_poll_guard
    else:
        # The start is answered.
        starting_poll_guard_after = 0

    # THE SAME HOLDS FOR A BUILD. Until the build request is answered, a
    # verdict the server reports is the one on the build before it: a status
    # poll already in flight when Build was pressed over a built (or refused)
    # scene read READY (or the old refusal) and ended the wait at once, "Build
    # done.", with the build request still queued behind it. Such an answer
    # leaves the build waited on. So does one that shows the server building:
    # that is an earlier build (one whose request is still ahead of this
    # one's, or answered after its wait ended), and taken as this one's, a
    # lost server or its end without a verdict ended the wait with this
    # build's request still queued.
    server_building = state.server_building or (
        state.activity == Activity.BUILDING and answers_build
    )
    build_unanswered = (
        state.activity == Activity.BUILDING
        and not state.server_building
        and not answers_build
    )
    if build_unanswered and solver in (
        Solver.READY, Solver.RESUMABLE, Solver.FAILED,
    ):
        solver = Solver.BUILDING

    # Log error and mark as failed when server reports an error.
    #
    # Two paths converge on Solver.FAILED:
    #
    #   1. status was already a "would-be terminal" (READY / RESUMABLE
    #      / FAILED) and the server attached an error -- promote to
    #      FAILED.
    #   2. status was NO_BUILD with a non-empty error while the addon
    #      was BUILDING. The server's status_string maps both
    #      ``Build.NONE`` (never attempted) and ``Build.FAILED``
    #      (attempted, decoding failed) to "NO_BUILD" because in
    #      either case there is no usable scene artifact; the error
    #      field is what distinguishes "build failed" from the inflight
    #      race-window ping (status="NO_BUILD" before DoQuery("build")
    #      runs). Promote to FAILED so the BUILDING-terminal-set in
    #      ``ServerPolled`` clears activity and the user can fix the
    #      scene and re-upload.
    #
    # A VERDICT IS READ THE SAME WAY EVERY TIME IT IS REPORTED. The server
    # repeats a refused build on every status response until an upload
    # replaces the payload, and responses keep arriving after this client has
    # stopped waiting: the ping polls an idle connection, and a poll already
    # in flight lands behind the one that ended the build. Path 2 therefore
    # also holds for a response about the upload this client has already read
    # as failed. Keyed on ``activity`` alone, the first such response reads
    # FAILED and clears the activity, and the next one, identical, reads
    # NO_BUILD: the panel falls back to waiting for a build that was refused,
    # and a caller waiting for the verdict never sees it.
    is_terminal_with_error = solver in (
        Solver.READY, Solver.RESUMABLE, Solver.FAILED,
    )
    is_build_failure = solver == Solver.NO_BUILD and (
        (state.activity == Activity.BUILDING and not build_unanswered)
        or (
            state.solver == Solver.FAILED
            and server_upload_id == state.server_upload_id
        )
    )
    #
    # A START THE SERVER DID NOT TAKE UP IS NO VERDICT. The answer to it carries
    # the reason as its error when the server has none of its own (wire/mod.rs),
    # and the state it reports is the one the start found: a Resume refused
    # over a resumable run read as a failed run, and the next poll, with no
    # error, read it resumable again, the reason gone with it. The reason is
    # kept apart (``start_refusal``) and the state is the server's.
    request_refusal = "" if answers_build else _build_refusal_in(r)
    refusal_only = (bool(refusal) and error_msg == refusal) or (
        bool(request_refusal) and error_msg == request_refusal)
    if error_msg and (is_terminal_with_error or is_build_failure) \
            and not refusal_only:
        solver = Solver.FAILED
        # Raw lines (no prefix) for the terminal / build-failure path; the
        # bare-line output here is deliberate, unlike the "Remote: "-tagged
        # out-of-band errors elsewhere. Logged when the verdict is reached,
        # not on each response that repeats it: the Console appends whatever
        # it is given, so a failure reported again by every ping would be
        # written there again every ping.
        if not (state.solver == Solver.FAILED
                and error_msg == state.server_error):
            effects.extend(_remote_log_lines(error_msg, prefix=""))
    # Log newly-raised server errors even in non-terminal solver states
    # (e.g. NO_BUILD without an active build, ping race window) so they
    # surface in the Console panel, not only on the top-of-panel ERROR
    # label.
    elif error_msg and error_msg != state.server_error:
        effects.extend(_remote_log_lines(error_msg))

    # --- Solver-driven polling and side-effects ---
    # Poll and fetch decisions are based purely on solver state,
    # never on activity (which tracks client-side operations).

    is_sim_running = solver in (Solver.RUNNING, Solver.STARTING, Solver.SAVING)
    is_building = solver == Solver.BUILDING
    # The very first ServerPolled response that shows the run has finished
    # (RUNNING -> READY/RESUMABLE) is also the response that carries the
    # final frame count. Without an auto-fetch on this transition the
    # trailing frame's vertex data never makes it to the client: the
    # previous in-RUNNING fetch ran with the prior frame count, and after
    # this poll is_sim_running is False so no further auto-fetch fires.
    # Surfaces in bl_live_frame_end_tracking as final_frame_end == 10
    # when FRAME_COUNT is 12.
    # A run that ends in a crash ends the same way: the frames it wrote after
    # the last live fetch are of it too. The answer FAILED with no fetch left
    # the animation short of what the run had written, and the panel said the
    # run was over. (A start that fails is not one: ``state.solver != STARTING``
    # below keeps the earlier run's frame from being fetched.)
    just_finished_sim = (
        state.solver in (Solver.RUNNING, Solver.STARTING, Solver.SAVING)
        and (solver in (Solver.READY, Solver.RESUMABLE)
             or (solver == Solver.FAILED and state.solver != Solver.STARTING))
    )

    # Build-target desync detection.  When Activity.BUILDING is in flight,
    # we pin state.active_upload_id to the server's reported upload_id on
    # the first poll after BuildRequested.  Any subsequent poll where the
    # server's upload_id differs means the server state was reset under
    # us: restart, external project wipe, or another client uploaded new
    # data.  We then clear BUILDING with an explicit error rather than
    # pinning the client to BUILDING forever (the bug that motivated this
    # design).  No anti-regression guard any more — the upload_id
    # comparison replaces it.
    new_active_upload_id = state.active_upload_id
    desync = False
    if state.activity == Activity.BUILDING:
        if state.active_upload_id == "":
            # First poll after BuildRequested -- pin whatever the server
            # currently reports.  An empty upload_id here means the
            # server has no data at all; that's a desync too.
            if server_upload_id == "":
                desync = True
            else:
                new_active_upload_id = server_upload_id
        elif server_upload_id != state.active_upload_id:
            desync = True

    # A status answer is about this project, so the server is not busy with
    # another; what it says of the host and of the launch is mirrored.
    outside = dict(
        busy_project="",
        busy_with="",
        other_solvers=other_solvers,
        other_solver_projects=other_solver_projects,
        solver_loaded=loaded and solver in (
            Solver.STARTING, Solver.RUNNING, Solver.SAVING,
        ),
    )

    if desync:
        effects.append(DoLog(
            f"Build desync: expected upload_id '{state.active_upload_id}', "
            f"server reports '{server_upload_id}'. Server state was reset; "
            f"re-upload the scene and rebuild."
        ))

    # AN UPLOAD THIS ADD-ON DID NOT MAKE replaces what the frames applied so
    # far came from: another client's Transfer. The scene's record of fetched
    # frames goes, with the animation still being applied, or Fetch All
    # skipped every frame it lists and left the earlier upload's in place.
    # An id named for the first time (a new connection, another project) is
    # no change, and neither is an answer that names none: the change is
    # judged against the upload last named (``known_upload_id``). Judged
    # against the mirror, a refusal or a server holding no data in between
    # blanked it, and the next upload, another client's, read as the first.
    # The runner's list of fetched frames goes too, as an accepted Run drops
    # it: kept, a run of that client's upload met next while the add-on showed
    # it waiting for a build had its frames below the last one fetched refused
    # as going back by the live fetch, and those the list named skipped.
    #
    # A FETCH ALL UNDER WAY ENDS THERE. Its frames are the replaced upload's,
    # drawn against that upload's map: kept, the pump applied them and
    # recorded them fetched under the new upload, the record cleared a moment
    # before. The animation goes with the rest, which stops the frame loop at
    # its next frame and abandons the frame the pump is part way through.
    known_upload_id = server_upload_id or state.known_upload_id
    foreign_upload = (
        bool(state.known_upload_id) and bool(server_upload_id)
        and server_upload_id != state.known_upload_id
        and not state.own_upload
    )
    # A RUN THIS ADD-ON DID NOT START rewrites the frames after the point it
    # started from: a run resumed or started outside (a notebook) over a
    # verdict this add-on holds, a crash among them, or another client's
    # build and run met while the add-on showed the project waiting for a
    # build or building. A run this add-on starts passes through STARTING, so
    # any other state followed by a run at work is another's, except NO_DATA:
    # that is what a connection's first answer, or one after the server was
    # lost, meets, and it may be this add-on's own run. Its frames are dropped as an accepted Run drops them: the
    # runner's list, the animation still queued and the scene's record. Kept,
    # the live fetch refused each new frame below the last one fetched as
    # going back, the frames up to it were skipped as fetched, and Fetch All
    # skipped them too, so the earlier run's stayed on screen. Unless the
    # answer says where the run started and from which run (below), nothing
    # is kept. A Fetch All under way
    # ends as it does over another client's upload: its frames are the
    # earlier run's.
    #
    # THE ANSWER NAMES ITS RUN, where the server says (``run_id``), and a run
    # it names that is not the one the frames fetched so far are of is
    # another run's output, whatever state either answer showed: a run started
    # outside right after the one the add-on watched, met with the add-on
    # still showing a run; a run met by a connection's first answer, or one
    # after the server was lost; one that ran while Blender was closed, met
    # over the record of fetched frames the scene was saved with (its run
    # comes in on ``Connected``). Each of those kept the earlier run's frames
    # as fetched. A run this add-on starts is named only once the server has
    # read its first record, which is after it answered the start, so the
    # first other run named after the start's own answer is that run, while
    # one named by that answer or before it is a run already there (the
    # server takes up no start over a run at work, and answers it with that
    # run). An answer that names no run is no change, as for the upload.
    server_run_id = str(r.get("run_id", "") or "")
    answer_before_start = (
        state.solver == Solver.STARTING
        and not answers_start
        and state.starting_poll_guard > 0
    )
    #
    # NOR IS A RUN NAMED WITH ANOTHER LINEAGE THAN THE START'S. A Resume's run
    # takes up the output of the run the frames are of, and the server names
    # that run as its parent: one named with another parent (a run resumed or
    # started over outside after this add-on's own ended with no answer
    # naming it) is another's, and the first run named settles the start
    # either way.
    #
    # A START THE SERVER DID NOT TAKE UP says so in its answer
    # (``start_refused``, whose reason the answer's error carries and the
    # panel and the Console show): over a run started outside that it follows
    # and has not named yet, the next run it names is that one, not a run
    # this add-on started.
    run_parent_id = str(r.get("run_parent_id", "") or "")
    run_start_frame = r.get("run_start_frame")
    start_named = (
        isinstance(run_start_frame, int)
        and not isinstance(run_start_frame, bool)
        and run_start_frame >= 0
    )
    start_refused = bool(refusal)
    run_changed = bool(server_run_id) and server_run_id != state.known_run_id
    first_run_named = (
        run_changed and state.own_start
        and not answers_start and not answer_before_start
    )
    own_run_named = first_run_named and (
        not state.own_resume or not start_named
        or run_parent_id == state.known_run_id
    )
    other_run = run_changed and bool(state.known_run_id) and not own_run_named
    known_run_id = server_run_id or state.known_run_id
    # A run that is going, or first named here, was made with the parameters
    # the server holds now: it takes no Update Params while a solver runs.
    run_param_hash = (
        server_param_hash
        if run_changed or solver in (Solver.RUNNING, Solver.STARTING, Solver.SAVING)
        else state.run_param_hash
    )
    own_start = state.own_start and not first_run_named and not start_refused
    outside_run = other_run or (
        state.solver not in (
            Solver.STARTING, Solver.RUNNING, Solver.SAVING, Solver.NO_DATA)
        and solver in (Solver.STARTING, Solver.RUNNING, Solver.SAVING)
    )
    # A RUN RESUMED FROM THE ONE THE FRAMES ARE OF rewrites only the frames
    # after its start, where the server says both (``run_parent_id``, the run
    # whose output the resume took up, and ``run_start_frame``): the frames
    # up to that point are the same files in both runs, so they stay fetched
    # and only those after it go. Without either field, or with a parent
    # other than the run the frames are of (a run between the two that no
    # answer named), nothing says which of them the new run kept.
    resumed_from_known = (
        other_run and not foreign_upload
        and run_parent_id == state.known_run_id
        and start_named
    )
    fetch_abandoned = (foreign_upload or outside_run) and state.activity in (
        Activity.FETCHING, Activity.APPLYING)
    fetch_stopped = (
        _FETCH_OVER_FOREIGN_UPLOAD if foreign_upload else _FETCH_OVER_OUTSIDE_RUN)
    if foreign_upload or outside_run:
        effects.append(DoClearAnimation())
        if resumed_from_known:
            effects.append(
                DoKeepFetchedUpTo(frame=run_start_frame, run=known_run_id))
        else:
            effects.append(DoClearFetchedRecord())
            effects.append(DoSetFetchedFrames(()))
    if fetch_abandoned:
        effects.append(DoLog(fetch_stopped))
    # The first change of the id after this add-on's upload landed is that
    # upload; an answer still naming the id before it (given before the
    # landing) says nothing of it.
    upload_changed = bool(server_upload_id) and server_upload_id != state.known_upload_id
    own_upload = state.own_upload and not upload_changed
    # The reason a start was refused stays until an answer names another run
    # or another upload than the one known: what it was about has moved on.
    start_refusal = refusal or (
        "" if run_changed or upload_changed else state.start_refusal)

    # Auto-fetch latest frame during simulation, plus one more on the
    # transition out so the final frame doesn't get stranded server-side.
    #
    # Only of a frame the answer names. Asked for frame 0, the runner takes
    # the newest frame on disk instead, and while a run is starting that is
    # the earlier run's: the solver replaces the output only once it sets
    # the scene up, and an answer from before the start request reads frame
    # 0 too. That frame was applied as the new run's and recorded fetched,
    # so the new run's frames below it were refused as going back, and its
    # own frame of that number was never fetched. Frame 0 is asked for only
    # at the end of a run seen at work, whose output it is: a server
    # restarted under the run reports its end with frame 0.
    if (is_sim_running or just_finished_sim) and (
        frame >= 1
        or (just_finished_sim and state.solver != Solver.STARTING)
    ):
        effects.append(DoFetchFrames(
            root=root,
            frame_count=frame,
            only_latest=True,
        ))

    # Polling is handled by the persistent Blender timer in facade.py
    # which dispatches PollTick every 0.25s. The PollTick transition
    # decides whether to emit DoQuery based on solver state.

    # Log build progress to console
    if is_building and info_msg:
        progress_pct = progress if progress is not None else 0.0
        effects.append(DoLog(f"[BUILD] {progress_pct:.0%} {info_msg}"))

    # Log build completion
    if state.solver == Solver.BUILDING and solver in (
        Solver.READY, Solver.RESUMABLE, Solver.FAILED,
    ):
        effects.append(DoLog("Build done."))

    # On desync, snap activity back to IDLE, clear pinned upload_id, and
    # surface a user-visible error.  Leave solver as whatever the server
    # now reports (usually NO_DATA) so the UI reflects the server's
    # actual state instead of an illusion.
    if desync:
        new_state = replace(
            state,
            solver=solver,
            server=Server.RUNNING,
            remote_root=root,
            activity=Activity.IDLE,
            active_upload_id="",
            server_upload_id=server_upload_id,
            server_data_hash=server_data_hash,
            server_param_hash=server_param_hash,
            error="Server state lost during build; re-upload and rebuild.",
            server_error=error_msg,
            crash_kind=crash_kind,
            exiting_refusal=exiting_refusal,
            violations=violations,
            exemptions=exemptions,
            message="",
            progress=0.0,
            frame=frame,
            version_ok=True,
            starting_poll_guard=starting_poll_guard_after,
            own_upload=own_upload,
            known_upload_id=known_upload_id,
            known_run_id=known_run_id,
            run_param_hash=run_param_hash,
            own_start=own_start,
            start_refusal=start_refusal,
            **outside,
        )
        return new_state, effects

    # Build new state. A good answer ends the error a poll left, and only that.
    new_state = replace(
        state,
        **outside,
        solver=solver,
        server=Server.RUNNING,
        remote_root=root,
        error="" if state.error == state.poll_error else state.error,
        server_error=error_msg,
        crash_kind=crash_kind,
        exiting_refusal=exiting_refusal,
        # An error that names no violations keeps the last ones only while
        # it is of the same upload: another upload's refusal is no news of
        # the last one's faces.
        violations=violations if violations else (
            [] if not error_msg or server_upload_id != state.server_upload_id
            else state.violations),
        exemptions=exemptions,
        # While the solver is starting the status itself says which stage
        # it is in (Loading Solver, Initializing), in the artist's language;
        # the server's text for those stages is not repeated over it.
        message="" if solver == Solver.STARTING else (
            info_msg if info_msg else (
                state.message if (is_sim_running or is_building) else ""
            )
        ),
        progress=progress if progress is not None else (
            state.progress if (is_sim_running or is_building) else 0.0
        ),
        frame=frame,
        version_ok=True,
        server_upload_id=server_upload_id,
        server_data_hash=server_data_hash,
        server_param_hash=server_param_hash,
        active_upload_id=new_active_upload_id,
        server_building=server_building,
        starting_poll_guard=starting_poll_guard_after,
        own_upload=own_upload,
        known_upload_id=known_upload_id,
        known_run_id=known_run_id,
        run_param_hash=run_param_hash,
        own_start=own_start,
        start_refusal=start_refusal,
    )
    if fetch_abandoned:
        new_state = replace(
            new_state,
            activity=Activity.IDLE,
            progress=0.0,
            traffic="",
            message="",
            error=fetch_stopped,
        )

    return new_state, effects


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _reset_state(state: AppState, error: str = "") -> AppState:
    """Return a clean offline state, preserving nothing."""
    return AppState(error=error)


def _server_gone(state: AppState) -> AppState:
    """Scrub the per-operation status fields after the server stops
    responding, preserving connection-level fields (remote_root,
    session_id, backend identity, hashes) for recovery when it returns.

    This is the shared field reset for the "server gone" paths
    (ServerLost, ServerStopped, empty-response). Do NOT route through
    _reset_state(): that returns a fresh AppState and would drop the
    fields needed for reconnection.

    ``version_ok`` IS SCRUBBED, because it describes the server that was
    answering and there is no longer one. Leaving it false outlived the
    server it accused: a protocol mismatch stops that server (see the
    ServerPolled branch), every later poll then took the empty-response path
    through here, and ``to_remote_status`` reads ``not version_ok`` ahead of
    the server states, so the panel went on reporting Protocol Version
    Mismatch about a process that was already gone, with ``can_operate``
    false behind it. Only Disconnect cleared it, which is why reconnecting
    appeared to be the fix. ``error`` is deliberately left alone: the
    diagnosis and the two version numbers stay on the panel, now beside a
    status that says the server is not running.
    """
    return replace(
        state,
        server=Server.UNKNOWN,
        solver=Solver.NO_DATA,
        activity=Activity.IDLE,
        progress=0.0,
        traffic="",
        message="",
        active_upload_id="",
        version_ok=True,
        solver_loaded=False,
        busy_project="",
        busy_with="",
        other_solvers=0,
        other_solver_projects=(),
        # What the server last said of a failure is of a server that is gone.
        server_error="",
        crash_kind="",
        exiting_refusal=None,
    )


def _build_answer(state: AppState, answers_build: bool) -> tuple[bool, int]:
    """For a report on a build request (``answers_build``): whether it is the
    one on the build waited on, and the build requests left unresolved.

    Build requests go out in order and are resolved in order, so the report
    is on the latest one only when that is the last still unresolved. Taken
    as the latest, the answer to a build request whose wait an Abort, an
    error or a refusal had ended while it was still queued marked a Build
    clicked after it as answered: a lost server then ended that wait with its
    request still queued. A report on a build request the add-on did not
    send (a debug query) resolves none of its own.
    """
    if not answers_build or state.build_requests == 0:
        return False, state.build_requests
    return state.build_requests == 1, state.build_requests - 1


def _server_lost(
    state: AppState, answers_start: bool, answers_build: bool, command_id: int = 0,
) -> AppState:
    """``_server_gone`` for a server found not answering, except that a run
    whose start request is still unanswered stays starting, its guard up,
    a build whose request is still unanswered stays waited on, and an upload,
    a fetch or a command the worker is still carrying out stays shown.

    The request is queued behind whatever found the server gone, and it
    still goes out: its answer, or its own failure (``answers_start`` here,
    ``answers_build`` when it is the build waited on (see
    ``_build_answer``), or ``ErrorOccurred``), says what came of it.
    Dropped with the rest, the start guard no longer held off the answers the
    server gave before it had the request, so a poll of a server back up read
    the last run's verdict (READY, its frame) as this run's while the start
    was still queued; and a build no longer waited on showed the last build's
    verdict, offering Run over it, while the build request was still queued.
    """
    gone = _server_gone(state)
    if state.activity in (Activity.SENDING, Activity.FETCHING, Activity.APPLYING) \
            or (state.command_id and command_id != state.command_id):
        # An upload or a Fetch All is a job of the worker that ends with its
        # own report, whatever became of the server meanwhile: the upload's
        # landing (which goes on to the build a Transfer owes) or its
        # failure, the fetch's frames or its failure, the pump's last frame.
        # Ended here, the job ran on unseen: an upload that landed on the
        # server back up had its build dropped, and a fetch went on
        # downloading frames the pump applied with the add-on idle, its
        # failure dropped.
        #
        # So is a data send, a data receive or a shell command
        # (``command_id``): the worker carries each to its end, and its
        # report ends it. A status query the user asked for is not kept: it
        # is a poll, and the loss is its answer. A named query (one with a
        # request) is kept until its own loss (``command_id``) or answer.
        gone = replace(gone, activity=state.activity, progress=state.progress,
                       traffic=state.traffic, message=state.message)
    if state.solver == Solver.STARTING and state.starting_poll_guard > 0 \
            and not answers_start:
        return replace(gone, solver=Solver.STARTING)
    if state.activity == Activity.BUILDING and not state.server_building \
            and not answers_build:
        return replace(gone, activity=Activity.BUILDING, solver=Solver.BUILDING)
    return gone
