# File: facade.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Module-level singletons (``engine``, ``runner``) plus the
# ``CommunicatorFacade`` exposed as ``communicator``. Operator and UI code
# call methods on the facade; each method translates the call into an event
# dispatched to the Engine, and property accessors read back from
# ``engine.state``.

from __future__ import annotations

import contextlib

from typing import Any

from ..models.defaults import DEFAULT_SERVER_PORT, DEFAULT_SSH_KEEPALIVE_INTERVAL
from .effect_runner import EffectRunner
from .engine import Engine
from .gpu_devices import AUTOMATIC
from .events import (
    AbortRequested,
    BuildRequested,
    ConnectRequested,
    DisconnectRequested,
    ExecRequested,
    FetchRequested,
    KillServerRequested,
    ProjectSwitched,
    QueryRequested,
    ReceiveDataRequested,
    ResumeRequested,
    RunRequested,
    SaveAndQuitRequested,
    SendDataRequested,
    StartServerRequested,
    StopServerRequested,
    TerminateRequested,
    ViolationsDismissed,
)
from .state import Activity, Phase, Server
from .status import CommunicatorInfo, ConnectionInfo

# ---------------------------------------------------------------------------
# Module-level singletons (survive reloads — created once, reused)
# ---------------------------------------------------------------------------

# Use a hidden attribute on the module to detect reloads.
# On first import, create singletons. On reload, stop old worker
# and create fresh ones so no zombie threads accumulate.
import sys as _sys
_this = _sys.modules[__name__]

if hasattr(_this, '_engine_instance'):
    # Reload: stop old worker before creating new one
    try:
        _this._runner_instance.stop()
    except Exception:
        pass

_this._engine_instance = Engine()
_this._runner_instance = EffectRunner(_this._engine_instance)

engine = _this._engine_instance
runner = _this._runner_instance


# ---------------------------------------------------------------------------
# Facade
# ---------------------------------------------------------------------------

class CommunicatorFacade:
    """Public API used by operators and UI code.

    Every public method translates the call into an ``Event`` dispatched to
    the ``Engine``. Property accessors read from ``engine.state`` and map
    back to ``CommunicatorInfo`` / ``RemoteStatus`` / etc.
    """

    def __init__(self, eng: Engine, rnr: EffectRunner) -> None:
        self._engine = eng
        self._runner = rnr
        # Each Fetch All gets an id no earlier one had, a disconnect
        # included (see ``AppState.fetch_id``).
        self._next_fetch_id = 1
        # And each data send, data receive and shell command (see
        # ``AppState.command_id``).
        self._next_command_id = 1
        self._next_upload_id = 1
        # Counts the connection attempts, so a watcher of one can tell that a
        # later one has taken its place.
        self.connect_serial = 0
        self._keeping_error = False

    # -- project name --

    def set_project_name(self, name: str) -> None:
        self._runner.project_name = name

    @property
    def project_name(self) -> str | None:
        return self._runner.project_name

    def switch_project(self, name: str) -> str:
        """Make the open connection work on project *name*.

        A renamed project needs no reconnect: the server keys every request
        by name, so the connection follows the new name, drops what it held
        for the old project, and asks the server for the new project's
        status. Returns an empty string when the connection now names
        *name*, or why it cannot yet: while a build, run, transfer or fetch
        for the old project is in flight, leaving it would orphan that work,
        and while a command is queued or running (a server start or stop, a
        cancel), it would drop the command or its report.

        The switch is complete when the new project's first status response
        arrives and sets ``connection.remote_root`` again (it is cleared by
        ``ProjectSwitched`` so nothing is uploaded into the old project's
        folder meanwhile); ``project_ready`` says when.
        """
        old = self._runner.project_name
        if not old or old == name:
            # Not connected yet (Connect captures the name), or nothing to do.
            return ""
        # The reports already queued are the old project's, so they are
        # processed first and the switch is decided on the state they leave:
        # one saying its run is going on makes it busy. The runner switches
        # only with none queued, so this repeats until it does.
        while True:
            tick()
            status = self.info.status
            if self.busy() or status.in_progress():
                return (
                    f"Project '{old}' is still busy ({status.value}). Wait for it "
                    f"to finish, or Abort it, before switching to '{name}'."
                )
            # The switch drops every command still queued or running, and
            # some are what the state waits on: a Start or Stop Server ends
            # only by its own report (no poll reports a server it never saw
            # running, so the server stayed shown starting or stopping), and
            # the cancel an Abort queued behind a build request went unsent.
            if self._runner.commands_pending():
                return (
                    f"Requests for project '{old}' are still in flight. Wait for "
                    f"them to finish before switching to '{name}'."
                )
            if self._runner.switch_project(name):
                break
        self._dispatch_and_tick(ProjectSwitched(name=name))
        return ""

    def project_ready(self) -> bool:
        """Whether the server has answered for the project now named: the
        project's folder on the solver host is known."""
        return bool(self._engine.state.remote_root)

    # -- connection --

    def connect_ssh(
        self,
        host,
        port,
        username,
        key_path,
        path,
        container=None,
        server_port=DEFAULT_SERVER_PORT,
        keepalive_interval=DEFAULT_SSH_KEEPALIVE_INTERVAL,
        proxy_jump=None,
        device="GPU",
        gpu_backend="AUTO",
    ):
        """Open an SSH connection, optionally through one or more jump hosts.

        *proxy_jump* is a jump spec in the form ``ssh -J`` takes
        (``[user@]host[:port]``, comma separated for a chain). When it is
        empty the ``ProxyJump`` entry the ssh config gives for *host* is used,
        so an alias that is only reachable from a bastion connects with
        nothing typed into the panel. Raises ValueError on a malformed spec.

        *device* and *gpu_backend* are the same two answers the native connects
        carry, and they ride here for the same reason: they name WHICH BUILD on
        the solver host a run uses, and the launch that applies them happens
        after this call.
        """
        from .ssh_config import resolve_jump_chain, resolve_ssh_config

        config = resolve_ssh_config(host)
        resolved_host = config.hostname
        resolved_port = config.port if port is None else port
        resolved_username = username if username else config.user
        resolved_key_path = key_path if key_path else config.identity_file

        jump_spec = proxy_jump if proxy_jump else config.proxy_jump
        jumps = resolve_jump_chain(jump_spec) if jump_spec else []

        self._dispatch_and_tick(ConnectRequested(
            backend_type="ssh",
            config={
                "host": resolved_host,
                "port": resolved_port,
                "username": resolved_username,
                "key_path": resolved_key_path,
                "path": path,
                "container": container or "",
                "keepalive_interval": keepalive_interval,
                "jumps": [
                    {
                        "host": hop.hostname,
                        "port": hop.port,
                        "username": hop.user,
                        "key_path": hop.identity_file,
                    }
                    for hop in jumps
                ],
                "device": device,
                "gpu_backend": gpu_backend,
            },
            server_port=server_port,
        ))

    def connect_docker(
        self,
        container,
        path,
        server_port=DEFAULT_SERVER_PORT,
        device="GPU",
        gpu_backend="AUTO",
    ):
        # Same contract as `connect_ssh`; see the note there.
        self._dispatch_and_tick(ConnectRequested(
            backend_type="docker",
            config={
                "container": container,
                "path": path,
                "device": device,
                "gpu_backend": gpu_backend,
            },
            server_port=server_port,
        ))

    def connect_win_native(
        self, path, port=DEFAULT_SERVER_PORT, device="GPU", gpu_backend="AUTO"
    ):
        # `device` rides in `config` beside the path because both are answers
        # about WHICH SERVER to start, and the effect runner reads them
        # together. It defaults to GPU so every existing caller, and every
        # `.blend` saved before the property existed, keeps its behavior.
        # `gpu_backend` is the second half of that answer where a root holds
        # more than one GPU build, and defaults to the automatic rule.
        self._dispatch_and_tick(ConnectRequested(
            backend_type="win_native",
            config={"path": path, "device": device, "gpu_backend": gpu_backend},
            server_port=port,
        ))

    def connect_mac_native(self, path, port=DEFAULT_SERVER_PORT, device="GPU"):
        # Same contract as `connect_win_native`; see the note there.
        self._dispatch_and_tick(ConnectRequested(
            backend_type="mac_native",
            config={"path": path, "device": device},
            server_port=port,
        ))

    def connect_linux_native(
        self, path, port=DEFAULT_SERVER_PORT, device="GPU", gpu_backend="AUTO"
    ):
        # Same contract as `connect_win_native`, and it carries the same two
        # answers: a Linux x86_64 distribution ships CUDA and ROCm together.
        self._dispatch_and_tick(ConnectRequested(
            backend_type="linux_native",
            config={"path": path, "device": device, "gpu_backend": gpu_backend},
            server_port=port,
        ))

    def disconnect(self):
        from . import force_field
        force_field.abandon_check("the connection was closed")
        unsent = self._runner.withdraw_queued_start()
        self._dispatch_and_tick(DisconnectRequested(unsent=unsent))

    def is_connected(self) -> bool:
        return self._engine.state.phase == Phase.ONLINE

    def is_connecting(self) -> bool:
        return self._engine.state.phase == Phase.CONNECTING

    def channel_opener(self):
        """The live connection's channel opener, or ``None`` when there is no
        connection. For a short request/answer exchange made on its own thread
        (the force field's Compile and Check), which must not hold the I/O
        worker a connect or a Run is waiting on."""
        backend = self._runner.backend
        return backend.open_channel if backend is not None else None

    def is_server_running(self) -> bool:
        return self._engine.state.server == Server.RUNNING

    def is_server_launching(self) -> bool:
        return self._engine.state.server == Server.LAUNCHING

    def is_server_stopping(self) -> bool:
        return self._engine.state.server == Server.STOPPING

    def is_aborting(self) -> bool:
        return self._engine.state.activity == Activity.ABORTING

    # -- server lifecycle --

    def start_server(
        self, cuda_device=AUTOMATIC, cuda_device_uuid="", device="", gpu_backend="",
        idle_timeout=None,
    ) -> bool:
        # `device` and `gpu_backend` name which BUILD a remote server comes out
        # of. They are read at Start Server rather than held from connect,
        # because that is when the panel's rows have been drawn against the
        # solver host's own listing and the artist has had a chance to move
        # them. Empty keeps whatever the backend holds.
        # `idle_timeout` is the server's `--idle-timeout`, None for its
        # default.
        return bool(self._dispatch_and_tick(StartServerRequested(
            cuda_device=cuda_device,
            cuda_device_uuid=cuda_device_uuid,
            device=device,
            gpu_backend=gpu_backend,
            idle_timeout=idle_timeout,
        )))

    def refresh_solver_host_gpus(self):
        """Re-enumerate the connected solver host's GPUs and solver builds.

        Not an event: it changes no application state, it refills the two
        caches the panel reads, and it has to run on the worker thread that
        owns the connection rather than in the operator that asked for it.

        BOTH ARE REFRESHED BY THE ONE BUTTON, because both answer "what can
        this solver host run" and an artist who just built a backend there, or
        just freed a GPU, means the same thing by pressing it.
        """
        self._runner.probe_solver_host_gpus()
        self._runner.probe_solver_host_builds()

    def stop_server(self) -> bool:
        return bool(self._dispatch_and_tick(StopServerRequested()))

    def kill_server(self):
        """End the server through the live backend, whatever the engine
        believes about it. Leaves the state the way Stop Server does: connected
        to the host, server UNKNOWN, so Start Server is the next step."""
        self._dispatch_and_tick(KillServerRequested())

    @property
    def last_kill_report(self):
        """What the most recent stop or kill found and did, or ``None``."""
        return self._runner.last_kill_report

    def dismiss_violations(self):
        """Take down the violation overlay of the upload the server holds.

        For an edit that moved the geometry the highlights point at. They
        stay down until the next upload, whose violations are its own.
        """
        self._dispatch_and_tick(ViolationsDismissed())

    # -- solver operations --

    def _dispatch_and_tick(self, event):
        """Dispatch an event and immediately process the queue.

        This ensures the state is updated before the calling operator
        checks ``busy()`` or ``is_complete()`` in the same frame.

        Returns the effects the reducer gave *event* (empty for a request it
        refused), or ``None`` if the event was not processed in this tick.
        The events queued ahead of it are processed first, so whether it is
        accepted is known only from here, not from the state read before.
        """
        if isinstance(event, ConnectRequested):
            self.connect_serial += 1
        self._engine.dispatch(event)
        return tick(event)

    # A request returns True when the add-on accepted it. The events queued
    # ahead of it (a lost server, a lost connection) are processed first, so a
    # caller whose own check passed can still be turned down, and says so
    # rather than reporting a request that was never made.

    def build(self) -> bool:
        return bool(self._dispatch_and_tick(BuildRequested()))

    # Run, Resume and Fetch hand the runner its list of fetched frames on the
    # request itself (``RunRequested.fetched``), so a request the engine
    # refuses leaves the runner's list, and a Fetch All reading it, alone.

    def run(self, context=None, on_taken_up=None) -> bool:
        """Request a run; True when the add-on accepted it.

        The new run rewrites every frame, so the scene's record of fetched
        frames is cleared, and ``on_taken_up`` (a callable with no arguments,
        which clears the scene's animation) is called on the main thread,
        once the start is settled and not turned down (``DoRunTakenUp``). A
        Run the add-on refuses (a Fetch All in flight, which applies into
        that record), or one the server refuses or answers busy with another
        project, leaves the scene as it was and never calls the hook.
        """
        # The hook is in place before the request is: the start's answer comes
        # from the worker, and the tick that takes the Run up goes on draining
        # the queue, so an answer queued meanwhile settled the Run within that
        # tick. Installed after it, the scene's animation was not cleared for
        # the new run and the hook stayed for a later one. A Run refused puts
        # back the hook it found (a Run waiting to be settled keeps its own).
        previous = self._runner.on_run_taken_up
        self._runner.on_run_taken_up = on_taken_up
        effects = self._dispatch_and_tick(
            RunRequested(fetched=() if context else None))
        accepted = bool(effects)
        if accepted:
            self._bind_apply_scene(context)
            self._bind_report_scene(context)
        elif self._runner.on_run_taken_up is on_taken_up:
            self._runner.on_run_taken_up = previous
        return accepted

    def resume(self, context=None, from_frame=None) -> bool:
        """Request a resume; True when the add-on accepted it."""
        # Without a frame the solver resumes from its latest checkpoint, the
        # newest of those the last status answer lists (no run goes on to
        # save another while Resume is offered), and overwrites the frames
        # after it just the same.
        #
        # The last answer is read and the Resume queued in ONE step under the
        # lock the worker holds while it records an answer and queues its
        # event (``EffectRunner._report``): every answer the point is read
        # from is then processed before the Resume. Read apart, an answer
        # recorded and not yet queued (a busy one, which lists no
        # checkpoint) named the point of a Resume the reducer then took
        # before that answer, and a Resume the server took up kept the
        # rewritten frames recorded as fetched.
        with self._runner._io_lock:
            point = from_frame
            if point is None:
                point = max(self.saved_state_frames(), default=None)
            fetched = None
            if context:
                from ..models.groups import get_addon_data
                fetched = get_addon_data(context.scene).state.convert_fetched_frames_to_list()
                if point is not None:
                    # Drop locally-cached frames past the resume point: the
                    # solver overwrites the tail from the resume point onward,
                    # so the post-resume fetch must re-pull those frames.
                    fetched = [f for f in fetched if f <= point]
                fetched = tuple(fetched)
            # The scene's record drops them too, once the start is settled
            # and not refused (``AppState.resume_point``): a Fetch All hands
            # the runner that record, so it skipped the overwritten frames
            # and left the earlier run's in place.
            event = ResumeRequested(
                from_frame=from_frame, fetched=fetched,
                point=-1 if point is None or not context else point)
            self._engine.dispatch(event)
        accepted = bool(tick(event))
        if accepted:
            self._bind_apply_scene(context)
            self._bind_report_scene(context)
        return accepted

    def params_changed_since_run(self) -> bool:
        """Whether the server's parameters are no longer those of its latest run."""
        state = self._engine.state
        return bool(state.run_param_hash) and state.run_param_hash != state.server_param_hash

    def saved_state_frames(self) -> list[int]:
        """Resumable checkpoint frames from the latest server response.

        Reads the ``saved_states`` array the server attaches to every
        status response when a root is set (see
        ``response::build_response``). Returns a sorted, de-duplicated
        list of frame indices. Empty when no checkpoint has been saved yet
        (or no response cached). An entry that is not a whole number never
        gets here: the reducer refuses such an answer as a protocol error.
        """
        raw = self._runner._response_cache.get("saved_states", []) or []
        return sorted({int(n) for n in raw})

    def fetch(self, context=None) -> int:
        """Request a Fetch All; returns the fetch's id, or 0 when the add-on
        refused the request."""
        # The scene's record is read with nothing queued ahead of the request,
        # under the lock the worker holds while it records an answer and
        # queues its event (``EffectRunner._report``), and the request queued
        # in that same step: read first, an answer queued ahead of it (a run
        # or an upload from elsewhere, which clears the record) was processed
        # after the read, and the request handed the runner the frames it had
        # just cleared, so the Fetch All downloaded none of the new run's.
        fetch_id = self._next_fetch_id
        self._next_fetch_id += 1
        while True:
            tick()
            with self._runner._io_lock:
                if self._engine.has_pending():
                    continue
                fetched = None
                if context:
                    from ..models.groups import get_addon_data
                    fetched = get_addon_data(context.scene).state.convert_fetched_frames_to_list()
                    # A Resume whose start is not settled yet has its record
                    # still to trim: its frames past the resume point are not
                    # handed over as fetched, or the fetch skipped the frames
                    # the resumed run rewrites. A Run's record is to be
                    # cleared the same way.
                    point = self._engine.state.resume_point
                    if self._engine.state.run_clears_record:
                        fetched = []
                    elif point >= 0:
                        fetched = [f for f in fetched if f <= point]
                    fetched = tuple(fetched)
                # Animation buffer reset runs via DoResetAnimationBuffer
                # emitted by the FetchRequested transition.
                event = FetchRequested(fetch_id=fetch_id, fetched=fetched)
                self._engine.dispatch(event)
                break
        if not tick(event):
            return 0
        self._bind_apply_scene(context)
        return fetch_id

    def _bind_apply_scene(self, context) -> None:
        """The frames the request just made go into *context*'s scene."""
        if context:
            from .client import bind_apply_scene
            bind_apply_scene(context.scene)

    def _bind_report_scene(self, context) -> None:
        """The violations the request just made reports are of *context*'s
        scene."""
        if context:
            from .client import bind_report_scene
            bind_report_scene(context.scene)

    def abort(self) -> bool:
        # Whether a build is cancelled is the reducer's decision, made on the
        # activity the abort meets (see the AbortRequested arm). False when it
        # turned the abort down: an event queued ahead of the click (a fetch
        # that completed, a lost connection) left nothing in flight, and the
        # caller reported the abort done.
        return bool(self._dispatch_and_tick(AbortRequested()))

    def terminate(self) -> bool:
        return bool(self._dispatch_and_tick(TerminateRequested()))

    def save_and_quit(self) -> bool:
        """Ask the run at work to save and quit; True when the add-on accepted
        it. What the server makes of it is reported as an error if it fails."""
        return bool(self._dispatch_and_tick(SaveAndQuitRequested()))

    # -- data transfer --

    def _command_id(self) -> int:
        command_id = self._next_command_id
        self._next_command_id += 1
        return command_id

    def _upload_id(self) -> int:
        upload_id = self._next_upload_id
        self._next_upload_id += 1
        return upload_id

    def data_send(self, remote_path, data, message="") -> bool:
        return bool(self._dispatch_and_tick(SendDataRequested(
            remote_path=remote_path, data=data, message=message,
            command_id=self._command_id(),
        )))

    def build_pipeline(self, data=b"", param=b"",
                       data_hash="", param_hash="", message="",
                       preserve_output=False, on_landed=None) -> bool:
        """Atomic upload + build in a single engine-driven pipeline; True
        when the add-on accepted it.

        Replaces the old modal-orchestrated data_send → param_send →
        build chain. Either payload may be empty (params-only update),
        but at least one must be non-empty. The two ``*_hash`` fields
        are the client's quick fingerprints (see
        ``encoder.mesh.compute_data_hash`` and
        ``encoder.params.compute_param_hash``); pass empty for whichever
        payload is itself empty.

        ``preserve_output=True`` requests a resume-rebuild that keeps the
        ``session/output/`` checkpoints in place so a resume can re-decode
        edited scene input without discarding already-simulated frames;
        the default ``False`` is a fresh build that wipes the output dir.

        A refused request (no connection, the server busy with another
        project, a run at work) sends nothing. ``on_landed`` (a callable with
        no arguments, which records the scene as transferred and drops its
        fetched animation) is called on the main thread once the upload has
        landed on the server (``DoUploadLanded``), also when an Abort or a
        Terminate gave the upload up before its report came: an upload the
        server refuses, or the transport loses, never calls it, and neither
        does a request the add-on refuses.
        """
        from .events import BuildPipelineRequested
        upload_id = self._upload_id()
        return self._upload_with_hook(upload_id, on_landed, BuildPipelineRequested(
            data=data, param=param,
            data_hash=data_hash, param_hash=param_hash, message=message,
            preserve_output=preserve_output, upload_id=upload_id,
        ))

    def _upload_with_hook(self, upload_id: int, on_landed, request) -> bool:
        """Dispatch an upload request with its ``on_landed`` hook in place
        first. The upload runs on the worker, and the tick that takes the
        request up goes on draining the queue: an upload landing within that
        tick found no hook installed after it, so the scene was not recorded
        as transferred and the hook stayed behind. The hook stays for its
        report whatever happens to the request meanwhile; a request the
        add-on refuses takes its hook back."""
        if on_landed is not None:
            self._runner.upload_hooks[upload_id] = on_landed
        accepted = bool(self._dispatch_and_tick(request))
        if not accepted:
            self._runner.upload_hooks.pop(upload_id, None)
        else:
            # The scene shown is the one the payload was encoded from: the
            # staged operators abort on a scene switch.
            import bpy  # pyright: ignore

            self._bind_report_scene(bpy.context)
        return accepted

    def upload_only(self, data=b"", param=b"",
                    data_hash="", param_hash="", message="",
                    on_landed=None) -> bool:
        """Atomic upload of data/param without chaining a build.

        Used by the debug "Transfer without Build" operator that exercises
        the upload path in isolation. Either payload may be empty but at
        least one must be non-empty. ``on_landed`` is ``build_pipeline``'s.
        """
        from .events import UploadOnlyRequested
        upload_id = self._upload_id()
        return self._upload_with_hook(upload_id, on_landed, UploadOnlyRequested(
            data=data, param=param,
            data_hash=data_hash, param_hash=param_hash, message=message,
            upload_id=upload_id,
        ))

    def data_receive(self, remote_path, message="") -> bool:
        return bool(self._dispatch_and_tick(ReceiveDataRequested(
            remote_path=remote_path, message=message,
            command_id=self._command_id(),
        )))

    # -- exec --

    def exec(self, command, shell=False) -> bool:
        return bool(self._dispatch_and_tick(ExecRequested(
            command=command, shell=shell, command_id=self._command_id(),
        )))

    # -- query --

    def query(self, args=None, message="") -> bool:
        return bool(self._dispatch_and_tick(QueryRequested(
            request=args or {}, message=message,
            command_id=self._command_id(),
        )))

    # -- status accessors (backward-compatible) --

    @property
    def info(self) -> CommunicatorInfo:
        s = self._engine.state
        return CommunicatorInfo(
            status=s.to_remote_status(),
            message=s.message,
            error=s.error,
            server_error=s.server_error,
            violations=list(s.violations),
            exemptions=list(s.exemptions),
            response=dict(self._runner._response_cache.last_response),
            progress=s.progress,
            traffic=s.traffic,
        )

    @property
    def connection(self) -> ConnectionInfo:
        """Legacy connection info.  Returns a partially-populated ConnectionInfo."""
        s = self._engine.state
        info = ConnectionInfo()
        if self._runner.backend:
            info.type = self._runner.backend.backend_type
            info.current_directory = self._runner.backend.current_directory
            info.server_port = self._runner.backend.server_port
            info.server_running = s.server == Server.RUNNING
            info.remote_root = s.remote_root
            info.instance = self._runner.backend  # For SSH alive check
            # getattr keeps this safe if a backend lacks the property; it is
            # the authoritative source for docker-over-ssh detection.
            info.container = getattr(self._runner.backend, "container", "")
        return info

    def normalized_remote_root(self) -> str:
        """Remote root with any trailing slash stripped, ``''`` when unset.

        Only the native backends, win_native, mac_native and linux_native,
        normalize the root at connect time; the ssh and docker backends pass
        the raw user-typed path through, so a trailing slash would yield a
        double slash when joined into an f-string. Callers also treat
        ``''`` as "not connected".
        """
        return self.connection.remote_root.rstrip("/")

    @property
    def response(self) -> dict[str, Any]:
        """Most recent raw server response (for UI display only).

        Reads from the runner's ResponseCache, which is treated as
        last-seen with no freshness guarantee.  The authoritative
        interpreted fields live on ``AppState`` (server, solver,
        activity, frame, violations, message, progress) — prefer
        those for logic.
        """
        return dict(self._runner._response_cache.last_response)

    @property
    def message(self) -> str:
        return self._engine.state.message

    @property
    def busy_project(self) -> str:
        """The other project the server is busy with, "" when it is not."""
        return self._engine.state.busy_project

    @property
    def start_unanswered(self) -> bool:
        """Whether a Run or Resume has been asked for and the server has not
        answered it, so ``response`` still holds an earlier run's answer."""
        return self._engine.state.starting_poll_guard > 0

    @property
    def busy_with(self) -> str:
        """What the server does for ``busy_project``: "build" or "run"."""
        return self._engine.state.busy_with

    @property
    def other_solvers(self) -> int:
        """Solvers on the server's host that are not this project's."""
        return self._engine.state.other_solvers

    @property
    def other_solver_projects(self) -> tuple:
        """The projects those solvers belong to, where they say."""
        return self._engine.state.other_solver_projects

    @property
    def error(self) -> str:
        return self._engine.state.error

    @property
    def server_error(self) -> str:
        return self._engine.state.server_error

    @property
    def start_refusal(self) -> str:
        """Why the server took up no run for the latest Run or Resume this
        add-on asked for, "" when it took it up or nothing was refused (see
        ``AppState.start_refusal``)."""
        return self._engine.state.start_refusal

    @property
    def crash_kind(self) -> str:
        """Stable snake_case name of the cause behind ``server_error``.

        Empty when the error is not a solver crash, or when the connected
        server predates the field. The panel uses it to pick a localized
        one-line headline; the full report stays in ``server_error``.
        """
        return self._engine.state.crash_kind

    @property
    def exiting_refusal(self) -> bool | None:
        """Whether ``server_error`` is the server's refusal of a build while
        an ended run's solver still holds the session; None when the
        connected server predates the field."""
        return self._engine.state.exiting_refusal

    @property
    def session_id(self) -> str:
        """Identifier stamped on artifacts produced by this connected run.

        Empty when offline.  Regenerated on every successful connect.
        """
        return self._engine.state.session_id

    def last_saved_session_id(self) -> str:
        """Session id stored in the scene at last save, or empty string.

        Returns '' when no addon data is attached to the active scene.
        Used by reconnect logic to detect orphaned remote sims.
        """
        import bpy  # pyright: ignore
        from ..models.groups import get_addon_data, has_addon_data
        scene = bpy.context.scene
        if not has_addon_data(scene):
            return ""
        return get_addon_data(scene).state.last_session_id or ""

    def connection_type_changed(self):
        if self._keeping_error:
            return
        from .events import ConnectionTypeChanged
        self._engine.dispatch(ConnectionTypeChanged())

    @contextlib.contextmanager
    def error_kept_on_type_change(self):
        """Write connection settings without dropping the standing error.

        For a connect that may be refused: a refused one changes nothing,
        the error of the last connection included, and an accepted one
        clears it in the ConnectRequested arm.
        """
        held = self._keeping_error
        self._keeping_error = True
        try:
            yield
        finally:
            self._keeping_error = held

    def set_error(self, error_msg: str):
        from .events import LocalError
        self._engine.dispatch(LocalError(error=error_msg))

    def busy(self) -> bool:
        return self._engine.state.busy

    def busy_guard(self):
        if self.busy():
            raise RuntimeError("Communicator is busy.")

    # -- animation --

    def take_one_animation_frame(self):
        return self._runner.take_one_animation_frame()

    def take_fluid_frame(self, frame: int):
        """The staged Fluid Simulator air of the frame being applied, or None."""
        return self._runner.take_fluid_frame(frame)

    def has_pending_animation_frames(self) -> bool:
        return self._runner.has_pending_animation_frames()

    def frames_arriving(self) -> bool:
        """Whether frames from the server are on their way onto the objects:
        a Fetch All downloading or applying them, a live fetch of a run
        downloading them (the run's last one goes on after the engine has
        moved on from the run), frames waiting in the frame pump's queue, or
        one the pump has part written (main thread).

        A live fetch counts only while the server is known to run. Once the
        server is gone (killed, crashed, stopped) the fetch on the I/O worker
        can bring nothing, and it ends by itself only after its connection
        attempts have failed: on Windows each one to a closed port takes about
        two seconds, and a fetch makes several. Counted for that long, every
        tool that needs the server answered "fetching or applying frames"
        instead of naming the stopped server. Frames already downloaded (the
        queue, one part written) still count: they are applied whatever
        became of the server."""
        state = self._engine.state
        return bool(
            state.activity in (Activity.FETCHING, Activity.APPLYING)
            or self._runner.has_pending_animation_frames()
            or self._runner.applying
            or (state.server == Server.RUNNING
                and self._runner.live_fetch_pending())
        )

    @property
    def animation_epoch(self) -> int:
        """Changes when the animation being applied is cleared or replaced."""
        return self._runner.animation_epoch

    def carried_epoch(self, epoch: int) -> int:
        """*epoch* followed through the artifact drops of its own frame jobs."""
        return self._runner.carried_epoch(epoch)

    @property
    def applying(self) -> bool:
        """True while the frame pump is part way through writing a frame."""
        return self._runner.applying

    def set_applying(self, applying: bool) -> None:
        self._runner.set_applying(applying)

    def return_animation_frame(self, frame: tuple) -> None:
        self._runner.return_animation_frame(frame)

    def drop_pending_animation(self) -> int:
        """Drop the queued frames and end the animation being applied; the
        number of frames dropped."""
        return self._runner.drop_pending_animation()

    @property
    def animation(self):
        """Legacy animation data accessor."""
        from .status import AnimationData
        with self._runner._anim_lock:
            return AnimationData(
                map=self._runner._anim_map,
                frame=list(self._runner._anim_frames),
                surface_map=self._runner._anim_surface_map,
                total_frames=self._runner._anim_total,
                applied_frames=self._runner._anim_applied,
            )

    @property
    def exec_output(self):
        return self._runner.exec_output

    @property
    def data(self):
        return self._runner.received_data


# ---------------------------------------------------------------------------
# Engine tick — driven by Blender's main-thread timer
# ---------------------------------------------------------------------------

def tick(watch=None):
    """Process all pending events.  Runs on Blender's main thread.

    Returns what ``Engine.tick`` returns for *watch*."""
    return engine.tick(runner, watch)


_persistent_timer_registered = False

# Gate for the persistent tick body. False until register() completes and
# after unregister() starts — protects against Blender firing the timer
# while the addon is mid-unregister (classes partially torn down,
# PropertyGroup RNA invalidated) or during reload, which has caused
# Blender to segfault when the heal pass reads half-freed state.
_addon_ready = False


def mark_addon_ready(ready: bool) -> None:
    global _addon_ready
    _addon_ready = bool(ready)


_last_tick_status = [None]

# Liveness watchdog: tracks (activity, rounded-progress) on each tick so we
# can detect a fetch/apply that has stalled. ``_stuck_since`` is the
# monotonic timestamp when the snapshot last advanced; if it sits longer
# than _WATCHDOG_TIMEOUT_S we dispatch FetchFailed.
_WATCHDOG_TIMEOUT_S = 30.0
_TICK_INTERVAL_S = 0.25  # persistent-timer poll cadence
_last_progress_key: tuple | None = None
_stuck_since: float = 0.0
def _sync_ping_interval() -> None:
    """Copy the scene's Ping Interval to the runner's ping thread, which
    cannot read Blender data itself. The property's own update sets it at
    once; this keeps it right after a file load, which runs no update."""
    try:
        import bpy  # pyright: ignore
        from ..models.groups import get_addon_data

        runner.ping_interval_s = float(get_addon_data(bpy.context.scene).ssh_state.ping_interval)
    except Exception as exc:
        from .timer_failures import report_timer_failure
        report_timer_failure("ping interval sync", exc)
    else:
        from .timer_failures import timer_step_ok
        timer_step_ok("ping interval sync")


def _engine_is_idle() -> bool:
    """True when no work is expected: no queued events, state is idle,
    and the solver is not actively producing frames."""
    if engine.has_pending():
        return False
    s = engine.state
    from .state import Activity, Solver
    if s.activity != Activity.IDLE:
        return False
    if s.solver in (Solver.RUNNING, Solver.STARTING, Solver.SAVING, Solver.BUILDING):
        return False
    return True


# How often an otherwise idle engine asks for the status while it is watching
# for something outside this project to end (``AppState.watching``): the
# server busy with another project, or solvers that are not this project's.
# Slower than the tick, since each answer costs the server a look at every
# process on its host.
_WATCH_INTERVAL_S = 2.0
_last_watch = [0.0]


def _watch_due() -> bool:
    """True when an idle engine that is watching, or has no server answering
    it, is due its next poll."""
    import time as _time
    if not (engine.state.watching or engine.state.unheard):
        return False
    now = _time.monotonic()
    if now - _last_watch[0] < _WATCH_INTERVAL_S:
        return False
    _last_watch[0] = now
    return True


def _watchdog_reset() -> None:
    global _last_progress_key, _stuck_since
    _last_progress_key = None
    _stuck_since = 0.0


def _watchdog_check() -> None:
    """If activity has been FETCHING or APPLYING at the same progress
    value for longer than _WATCHDOG_TIMEOUT_S, dispatch a FetchFailed so
    the state machine can recover instead of hanging indefinitely."""
    import time as _time
    from ..models.console import console
    from .state import Activity
    from .events import FetchFailed
    global _last_progress_key, _stuck_since

    s = engine.state
    if s.activity not in (Activity.FETCHING, Activity.APPLYING):
        _watchdog_reset()
        return

    # The fetch is part of the key: an Abort and a new Fetch All accepted
    # between two ticks leave activity and progress as they were, and the new
    # fetch would inherit the time the old one had been stalled.
    # While downloading, the bytes that arrive are progress too: the bar
    # stands still through the maps and the Fluid Simulator's files.
    beats = runner.fetch_beats if s.activity == Activity.FETCHING else 0
    key = (s.fetch_id, s.activity, round(s.progress, 3), beats)
    now = _time.monotonic()
    from . import client as _client
    if s.activity == Activity.APPLYING and _client.waiting_for_scene:
        # The frames wait for their scene, which another one has replaced in
        # the window: nothing is hung, and failing the fetch cleared them.
        _last_progress_key = key
        _stuck_since = now
        return
    if key != _last_progress_key:
        _last_progress_key = key
        _stuck_since = now
        return
    if now - _stuck_since <= _WATCHDOG_TIMEOUT_S:
        return
    console.write(
        f"[watchdog] fetch stalled: {s.activity.name} "
        f"progress={s.progress:.2f} for {_WATCHDOG_TIMEOUT_S:.0f}s"
    )
    engine.dispatch(FetchFailed(reason="watchdog timeout", fetch_id=s.fetch_id))
    # Reset so we don't spam the event queue if the timeout fires again
    # before FetchFailed is processed by the next tick.
    _stuck_since = now


def _persistent_tick() -> float:
    """Blender persistent timer callback. Returns interval for next call."""
    # If the addon isn't fully registered (startup, unregister, reload
    # crossover), do nothing. Touching PropertyGroup state during an
    # active reload can segfault Blender.
    if not _addon_ready:
        return _TICK_INTERVAL_S
    try:
        # Start the frame-pump modal whenever there is work for it, so
        # apply_animation + MESH_CACHE heal run without user
        # intervention after a file-open or reload teardown cancels it.
        # ensure_modal_running is a no-op while the pump has nothing to
        # do, which is what leaves Blender free to auto-save: Blender
        # skips auto-save for as long as any modal handler is attached.
        try:
            from . import frame_pump
            frame_pump.ensure_modal_running()
        except Exception as exc:
            from .timer_failures import report_timer_failure
            report_timer_failure("frame pump start", exc)
        else:
            from .timer_failures import timer_step_ok
            timer_step_ok("frame pump start")
        # Note: apply_animation() and heal_mesh_caches_if_stale() are NOT
        # called here. Blender 5.x denies ID writes (State PropertyGroup,
        # modifier.cache_format, scene.frame_start) from timer callbacks.
        # Those are driven from PPF_OT_FramePump.modal() instead, whose
        # modal-operator timer events run in a permissive context. This
        # tick only does Python-side engine polling and event dispatch.
        #
        # Keep the SSH panel current. REMOTE_OT_Connect's modal finishes
        # at the end of the handshake rather than holding a modal handler
        # open for the connection's lifetime, which would stop Blender
        # autosaving for the whole session, so this tick owns the refresh
        # afterwards. It only tags a redraw when the watched status
        # actually changed, and runs at the same 0.25s cadence the modal
        # used, so it must sit ahead of the idle early-return below: a
        # connection can come up and go down with the engine idle.
        try:
            from ..ui.main_panel import refresh_ssh_panel
            refresh_ssh_panel()
        except Exception as exc:
            from .timer_failures import report_timer_failure
            report_timer_failure("ssh panel refresh", exc)
        else:
            from .timer_failures import timer_step_ok
            timer_step_ok("ssh panel refresh")
        _sync_ping_interval()
        if _engine_is_idle():
            _watchdog_reset()
            if not _watch_due():
                return _TICK_INTERVAL_S
        from .events import PollTick
        engine.dispatch(PollTick())
        tick()
        _watchdog_check()
        # Auto-redraw when status changes
        s = engine.state
        current = (s.to_remote_status(), s.busy_project, s.other_solvers,
                   s.other_solver_projects)
        if current != _last_tick_status[0]:
            _last_tick_status[0] = current
            from .utils import redraw_all_areas
            import bpy  # pyright: ignore
            redraw_all_areas(bpy.context)
    except Exception as exc:
        from .timer_failures import report_timer_failure
        report_timer_failure("engine tick", exc)
    else:
        from .timer_failures import timer_step_ok
        timer_step_ok("engine tick")
    return _TICK_INTERVAL_S  # Re-run every 0.25s


def ensure_engine_timer() -> None:
    """Register the persistent Blender timer and revive the I/O worker.

    Called on every addon register() (startup and after disable→enable).

    Also calls ``runner.restart()`` because ``cleanup()`` stops the
    worker thread but the module-level singleton init only re-runs on
    a full sys.modules reload — a plain Blender enable cycle leaves the
    singleton cached with a dead worker, so commands queue forever.
    """
    global _persistent_timer_registered
    runner.restart()
    if not _persistent_timer_registered:
        import bpy  # pyright: ignore
        bpy.app.timers.register(_persistent_tick, first_interval=_TICK_INTERVAL_S, persistent=True)
        _persistent_timer_registered = True


def cleanup() -> None:
    """Stop worker threads and deregister timers. Called on addon unregister/reload."""
    global _persistent_timer_registered
    import bpy  # pyright: ignore
    # Flag the body as unsafe FIRST so any in-flight timer tick that
    # sneaks in during teardown early-returns, and deregister the timer
    # so no new ticks fire against the half-torn-down state.
    mark_addon_ready(False)
    if bpy.app.timers.is_registered(_persistent_tick):
        try:
            bpy.app.timers.unregister(_persistent_tick)
        except ValueError:
            pass
    _persistent_timer_registered = False
    runner.stop()


# ---------------------------------------------------------------------------
# Module-level facade singleton
# ---------------------------------------------------------------------------

communicator = CommunicatorFacade(engine, runner)
