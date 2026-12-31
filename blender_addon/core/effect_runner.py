# File: effect_runner.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The impure shell that executes ``Effect`` objects produced by the pure
# ``transition()`` function.
#
# This is the ONLY module that performs real I/O (network, file system,
# ``bpy`` calls).  Background I/O runs on daemon threads; when it completes,
# the thread dispatches a result ``Event`` back into the ``Engine`` queue.
#
# The separation means:
#   - ``transitions.py`` decides what to do (pure, testable)
#   - ``effect_runner.py`` does it (impure, but mechanical)

from __future__ import annotations

import os
import posixpath
import shlex
import threading
import time
from typing import TYPE_CHECKING

import numpy
from ..i18n.text import iface_

from ..models.console import console
from . import remote_shell, solved_frames
from .backends import (
    BUILD_CHECKED_BACKEND_CLASSES, REMOTE_BACKEND_CLASSES, ConnectionBackend,
    create_backend, last_query_closed, last_query_unreachable)
from .connection import NATIVE_BACKENDS, remote_target_dir
from .derived import is_sim_running_from_response
from .gpu_devices import AUTOMATIC, describe_launch, shell_prefix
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
from .events import (
    Connected,
    ConnectionFailed,
    ErrorOccurred,
    LocalError,
    ExecComplete,
    FetchComplete,
    FetchFailed,
    FetchMapComplete,
    ProgressUpdated,
    ReceiveDataComplete,
    SendDataComplete,
    ServerLaunched,
    ServerLost,
    ServerPolled,
    ServerStopped,
    UploadPipelineComplete,
)
from .protocol import DEFAULT_CHUNK_SIZE
from .state import Activity, Phase, Server
from ..models.defaults import DEFAULT_PING_INTERVAL_S
from .server_kill import KillReport, kill_remote_server
from .session import new_session_id

if TYPE_CHECKING:
    from .engine import Engine


def _server_join(backend, *parts: str) -> str:
    # win_native talks to a Windows server (Windows-style paths).
    # Every other backend talks to a POSIX server, so the path must use
    # forward slashes regardless of the client OS, otherwise a Windows
    # client mixes in backslashes that break both shell quoting on the
    # remote and the server's open().
    if backend.backend_type == "win_native":
        return os.path.join(*parts)
    return posixpath.join(*parts)


def _decode_vertex_map_cbor(blob: bytes) -> dict:
    """Decode a ``map.pickle`` CBOR envelope into ``dict[str, ndarray]``.

    Producer is ``frontend/_cbor_bridge_.dumps_envelope("VertexMap", ...)``.
    Numpy arrays cross the wire as nested Python lists; we cast back to int64.
    """
    from .module import get_cbor2

    cbor2 = get_cbor2()
    env = cbor2.loads(blob)
    if not isinstance(env, dict) or env.get("kind") != "VertexMap":
        raise ValueError(
            f"map.pickle envelope kind mismatch: got {env.get('kind') if isinstance(env, dict) else type(env)!r}"
        )
    payload = env.get("payload")
    if not isinstance(payload, dict):
        raise ValueError("VertexMap payload must be a map")
    return {k: numpy.asarray(v, dtype=numpy.int64) for k, v in payload.items()}


def _decode_surface_map_cbor(blob: bytes) -> dict:
    """Decode a ``surface_map.pickle`` CBOR envelope.

    Producer is ``frontend/_cbor_bridge_.dumps_envelope("SurfaceMap", ...)``.
    The inner shape stays ``{"version": 2, "maps": {uuid: (tri, coefs, surf_tri)}}``;
    we just rehydrate the inner numpy arrays.
    """
    from .module import get_cbor2

    cbor2 = get_cbor2()
    env = cbor2.loads(blob)
    if not isinstance(env, dict) or env.get("kind") != "SurfaceMap":
        raise ValueError(
            f"surface_map.pickle envelope kind mismatch: "
            f"got {env.get('kind') if isinstance(env, dict) else type(env)!r}"
        )
    payload = env.get("payload")
    if not isinstance(payload, dict):
        raise ValueError("SurfaceMap payload must be a map")
    maps_in = payload.get("maps", {}) or {}
    rehydrated: dict = {}
    for name, entry in maps_in.items():
        tri_indices, coefs, surf_tri = entry
        rehydrated[name] = (
            numpy.asarray(tri_indices, dtype=numpy.int64),
            numpy.asarray(coefs, dtype=numpy.float64),
            numpy.asarray(surf_tri, dtype=numpy.int64),
        )
    return {"version": payload.get("version"), "maps": rehydrated}


def _decode_display_pin_map_cbor(blob: bytes) -> dict:
    """Decode a ``display_pin_map.pickle`` CBOR envelope.

    Producer is ``frontend/_scene_.py:export_fixed``. The payload is
    ``{"version": 1, "n_total": int, "blocks": [{"uuid", "blender_index",
    "offset"}, ...]}``, with blocks in the order the solver writes them to
    ``display_pin_<N>.bin``. Returns ``{"n_total": int, "blocks": [(uuid,
    blender_index, offset), ...]}``. Anything malformed is refused: placing
    vertices from a misread map would move the wrong ones.
    """
    from .module import get_cbor2

    cbor2 = get_cbor2()
    env = cbor2.loads(blob)
    if not isinstance(env, dict) or env.get("kind") != "DisplayPinMap":
        raise ValueError(
            f"display_pin_map.pickle envelope kind mismatch: "
            f"got {env.get('kind') if isinstance(env, dict) else type(env)!r}"
        )
    payload = env.get("payload")
    if not isinstance(payload, dict) or payload.get("version") != 1:
        raise ValueError(
            "display_pin_map.pickle has an unsupported payload (expected "
            "version 1); the session needs to be re-baked."
        )
    n_total = int(payload["n_total"])
    blocks = []
    offset = 0
    for block in payload["blocks"]:
        index = numpy.asarray(block["blender_index"], dtype=numpy.int64)
        if int(block["offset"]) != offset:
            raise ValueError(
                f"display_pin_map.pickle block for {block['uuid']!r} starts "
                f"at {block['offset']}, expected {offset}"
            )
        blocks.append((str(block["uuid"]), index, offset))
        offset += int(index.size)
    if offset != n_total:
        raise ValueError(
            f"display_pin_map.pickle blocks cover {offset} positions, "
            f"but n_total is {n_total}"
        )
    return {"n_total": n_total, "blocks": blocks}


# How often the ping thread looks at the clock and the connection.
PING_LOOP_TICK_S = 0.25



# The error a request gets from a server that accepted the connection but gave
# no usable answer. That is usually a live server stalled past the channel
# timeout, so the request may be retried; one that is in fact going away
# refuses the next poll's connection, which reports it lost.
_NO_ANSWER = "The server accepted the request but did not answer in time; try again."


class _RunningJob(threading.local):
    """The job the worker thread is running; no other thread has one."""

    interrupt: "threading.Event | None" = None
    # The connection the job was submitted under.
    gen: "int | None" = None


class _PortInUseError(ConnectionError):
    """A remote launch whose server could not bind its port, another process
    holding it. Not the launch's own server to end."""


class EffectRunner:
    """Execute ``Effect`` objects, dispatching result events to the engine.

    Instantiate one ``EffectRunner`` per ``Engine`` and pass it to
    ``engine.tick(runner)`` on every main-thread timer tick.
    """

    def __init__(self, engine: Engine) -> None:
        self._engine = engine
        self._backend: ConnectionBackend | None = None
        self._interrupt = threading.Event()
        self._project_name: str | None = None
        self._chunk_size: int = DEFAULT_CHUNK_SIZE
        # What the most recent ``_do_stop_server`` found and killed. Written
        # on the worker thread, read on the main thread after the stop has
        # settled to ``server=UNKNOWN``, so the two never overlap.
        self.last_kill_report: KillReport | None = None

        # Raw last-seen server response for UI display.  Kept here —
        # NOT in AppState — because it's a cache, not state.  See
        # core/cache.py for the rationale.
        from .cache import ResponseCache
        self._response_cache = ResponseCache()

        # What the last Run this add-on accepted does to the scene once the
        # server takes it up (``DoRunTakenUp``): set by ``facade.run`` on the
        # main thread, read and dropped there.
        self.on_run_taken_up = None

        # What each scene upload does to the scene once it has landed on the
        # server (``DoUploadLanded``), by the request's upload id: set by
        # ``facade.build_pipeline`` or ``upload_only`` on the main thread, read and
        # dropped there. One per request, so a request after an Abort leaves
        # the hook of the upload the Abort gave up in place for its report.
        self.upload_hooks: dict = {}

        # Stacked task I/O: one worker thread, two slots.
        # Commands (data send, build, exec, etc.) queue in order.
        # Polls (status queries) stack — only the latest matters.
        # Each job carries the connection it was submitted under (see
        # ``_conn_gen``): [(fn, args, gen), ...].
        self._cmd_queue: list[tuple] = []
        self._poll_slot: tuple | None = None   # (fn, args, gen, interrupt) or None
        self._io_lock = threading.Lock()       # Protects _cmd_queue + _poll_slot
        self._work_event = threading.Event()   # Wakes the worker
        self._stop_event = threading.Event()   # Stops the worker on cleanup
        # The connection the runner works for: moved on by every disconnect
        # and every adopted connection. A job submitted under an earlier one
        # is not run, and what a job reports is dropped if the connection
        # moved on while it ran (``_report``): its transport is closed, or it
        # is another server's, and the state it would report into is not the
        # one it was started for.
        self._conn_gen: int = 0
        # The generation of the job the worker is running (worker thread).
        self._running_job = _RunningJob()
        # Whether the worker is running a command (not a poll), under
        # ``_io_lock``: set where it takes the job, cleared once the job and
        # its post-command poll are done (``commands_pending``).
        self._cmd_running = False
        # The serial of the worker that serves the queue, and whether the job
        # it runs is a user's command, both under ``_io_lock``: a disconnect
        # leaves a worker held by a command behind (``_leave_command``).
        self._worker_serial = 0
        self._command_held = False
        # Whether the job the worker is running is a live fetch, under
        # ``_io_lock`` (``live_fetch_pending``).
        self._live_fetch_running = False
        # Whether each of the two threads below is still in its loop. A thread
        # decides to leave its loop under ``_life_lock``, and ``restart``
        # decides under the same lock whether one has to be started, so a
        # stop followed by a restart always ends with exactly one of each.
        self._life_lock = threading.Lock()
        self._worker_running = True
        self._pinger_running = True
        self._start_worker()

        # The ping: a status poll every `ping_interval_s` while connected to a
        # running server, which is what keeps that server from stopping
        # itself (`ppf-cts-server --idle-timeout`). It runs on a thread of its
        # own, not on Blender's timer, so a Blender busy on its main thread
        # (opening a file, encoding a Transfer) still pings, and only one that
        # closed, disconnected or lost the network lets the server go. It
        # queues the poll for the worker above like any other, keeping one
        # request at a time. `ping_interval_s` is set from the main thread
        # (`ssh_state.ping_interval`), since this thread cannot read Blender.
        self.ping_interval_s: float = DEFAULT_PING_INTERVAL_S
        self._pinger = threading.Thread(target=self._ping_loop, daemon=True)
        self._pinger.start()

        # Connection attempts: a counter, and the lock that makes taking a
        # ticket and adopting a backend one step. A connect runs on a thread
        # of its own rather than on the worker above (see ``_do_connect``), so
        # more than one attempt can be in flight and exactly one of them may
        # land. The holder of the current ticket is that one.
        self._connect_lock = threading.Lock()
        self._connect_epoch: int = 0
        # The ticket of the attempt whose report was last queued: a stop that
        # follows it at once leaves the add-on CONNECTING with that report
        # still unprocessed, and a restart must not take it for an abandoned
        # attempt.
        self._reported_epoch: int = -1
        # The ticket the last ``stop`` took, or None. While it is still the
        # current one no attempt has started since, and an attempt the stop
        # abandoned is reported failed by ``restart``.
        self._stop_ticket: int | None = None

        # Animation state (thread-safe buffer)
        self._anim_lock = threading.Lock()
        self._anim_map: dict[str, numpy.ndarray] = {}
        self._anim_surface_map: dict = {}
        # ``display_pin_map.pickle`` decoded by _decode_display_pin_map_cbor,
        # or empty when the session writes no display pins.
        self._anim_display_pin_map: dict = {}
        self._anim_statistics_manifest: bytes | None = None
        # The statistics cache generation statistics_0 was fetched for
        # (statistics_cache.generation); None before any.
        self._anim_statistics_zero_generation: int | None = None
        # The upload the three session artifacts above were downloaded
        # for. They are fetched only while unset, so without an identity
        # they outlive the dataset they describe; see
        # ``_drop_stale_session_artifacts``.
        self._anim_upload_id: str | None = None
        # The session's fluid_sim.toml: b"" when the scene has no Fluid
        # Simulator, None before it was asked for.
        self._anim_fluid_scene: bytes | None = None
        # The triangles that block its air (fluid_surface.Surfaces), read once
        # per upload.
        self._anim_fluid_surfaces = None
        # The queued frames' air, by solver frame, already written to files
        # (fluid_cache.stage); taken as the frame is applied.
        self._anim_fluid: dict = {}
        # The folder they go to, for the fetch worker, which cannot read
        # Blender. Set on the main thread as a fetch is queued.
        self._fluid_target: str | None = None
        # (solver frame, vertices, statistics blobs, display pins). The last
        # is ``(active, positions)`` parsed from ``display_pin_<N>.bin``, or
        # None when the session writes no display pins.
        self._anim_frames: list[
            tuple[int, numpy.ndarray, list[bytes], tuple | None]
        ] = []
        self._anim_total: int = 0
        self._anim_applied: int = 0
        # Bumped whenever the animation being applied is cleared or
        # replaced, so an apply the frame pump left half done (it writes a
        # frame over several ticks) can tell that its frame is no longer
        # wanted. Guarded by ``_anim_lock``.
        self._anim_epoch: int = 0
        # Epoch -> the epoch a frame job queued under it moved the animation
        # on to when it dropped the artifacts of an earlier upload itself
        # (``_drop_stale_session_artifacts``). The request that queued the
        # job bound its frames to a scene under the old epoch, and they are
        # still that request's frames. Guarded by ``_anim_lock``.
        self._epoch_carried: dict[int, int] = {}
        # True while the frame pump holds a frame it has taken from the
        # queue and not finished writing (set from the main thread).
        self._applying: bool = False
        # (root, frame_count) of a live fetch held back while a frame was
        # being applied; see set_applying.
        self._live_fetch_waiting = None
        self._fetched: list[int] = []

        # Data result store
        self._data_lock = threading.Lock()
        self._received_data: bytes | None = None
        # Counts what arrives of a fetch's downloads, for its watchdog
        # (``facade._watchdog_check``).
        self.fetch_beats = 0
        self._exec_output: dict | None = None

    # -- public API --

    def stop(self) -> None:
        """Stop the worker thread. Called during addon unregister/reload.

        The queued jobs stay. A disable keeps the engine, its state and the
        connection (an enable imports nothing again), and that state waits on
        their reports: dropped, an upload left SENDING, a build request left
        BUILDING and a query left EXECUTING, with nothing to end them. A
        restart runs them; a reload replaces the runner, and its queue with
        it.
        """
        with self._life_lock:
            self._stop_event.set()
        self._work_event.set()  # Wake it so it exits
        # A connection attempt runs on its own thread, which this cannot join:
        # taking the ticket away is what stops its result from landing in a
        # runner the add-on has already torn down.
        self._stop_ticket = self._take_connect_ticket()

    def close_for_reload(self) -> None:
        """Close the connection before a reload drops this runner.

        A reload removes the add-on's modules and imports them again: the
        next runner starts offline, and nothing reaches this one after it.
        Its backend (an SSH session, a container's exec channel, a native
        server's socket) stayed open for the life of Blender, beside the new
        connection the artist made. The server is left running, as a
        disconnect leaves it. The worker is stopped first, so no job opens a
        channel on the backend being closed."""
        self.stop()
        with self._connect_lock:
            backend, self._backend = self._backend, None
        self._next_connection()
        if backend is not None:
            backend.disconnect()

    def restart(self) -> None:
        """Resume the worker thread after a prior stop().

        Idempotent: no-op while the worker runs. Called from
        ``facade.ensure_engine_timer`` on every addon register() so that
        an addon disable→enable cycle (whose unregister ran ``stop()``)
        still ends up with a live worker. The module-level singleton
        init block in ``facade.py`` only re-runs on a full
        ``sys.modules`` reload, not on a plain Blender enable cycle,
        so without this the runner stays dead forever.

        A WORKER STILL INSIDE A JOB WHEN THE ADD-ON WAS DISABLED IS KEPT, not
        left to exit. Asked "is it alive?", the answer was yes until its job
        ended, so the restart did nothing and left the stop standing; the
        worker then left its loop, and every command after it waited forever.
        """
        abandoned = None
        with self._connect_lock:
            if (self._stop_ticket == self._connect_epoch
                    and self._reported_epoch != self._stop_ticket - 1
                    and self._engine.state.phase == Phase.CONNECTING):
                self._engine.dispatch(ConnectionFailed(
                    error="The add-on was disabled while connecting."))
                abandoned, self._backend = self._backend, None
        if abandoned is not None:
            self._next_connection()
            self._close_abandoned(abandoned)
        with self._life_lock:
            self._stop_event.clear()
            if not self._worker_running:
                self._worker_running = True
                self._start_worker()
            if not self._pinger_running:
                self._pinger_running = True
                self._pinger = threading.Thread(target=self._ping_loop, daemon=True)
                self._pinger.start()
        self._work_event.set()

    def _leaving(self, which: str) -> bool:
        """True when the calling loop (``"worker"`` or ``"pinger"``) is to
        exit, recorded under the lock ``restart`` decides by."""
        with self._life_lock:
            if not self._stop_event.is_set():
                return False
            setattr(self, f"_{which}_running", False)
            return True

    @property
    def backend(self) -> ConnectionBackend | None:
        return self._backend

    @property
    def project_name(self) -> str | None:
        return self._project_name

    @project_name.setter
    def project_name(self, value: str) -> None:
        self._project_name = value

    def execute(self, effect: Effect) -> None:
        """Execute one effect.  Called from ``Engine.tick()`` on the main thread.

        I/O effects go to the worker thread via cmd queue or poll slot.
        UI effects (log, redraw, interrupt, animation) run immediately.
        """

        match effect:
            # -- Connection (commands) --
            case DoConnect(backend_type=bt, config=cfg, server_port=sp):
                cfg_copy = dict(cfg)
                if sp:
                    cfg_copy["server_port"] = sp
                # Mint the fresh session id and read the last-saved id here,
                # on the main thread, so the bpy read happens where it is
                # safe (execute() runs inside Engine.tick() on the main
                # thread) and the Connected transition arm stays pure. The
                # values ride on the Connected event the attempt dispatches.
                sid = new_session_id()
                saved = self._last_saved_session_id()
                saved_run = self._saved_record_run()
                saved_upload = self._saved_record_upload()
                # ON ITS OWN THREAD, NOT ON THE I/O WORKER. See ``_do_connect``
                # for why: a handshake against a host that does not answer
                # would hold the one thread every later operation queues onto.
                epoch = self._take_connect_ticket()
                threading.Thread(
                    target=self._do_connect,
                    args=(bt, cfg_copy, sid, saved, saved_run, saved_upload,
                          epoch),
                    name="ppf-connect-attempt",
                    daemon=True,
                ).start()

            case DoDisconnect():
                self._do_disconnect()

            case DoValidateRemotePath():
                if self._backend:
                    self._submit_cmd(self._do_validate_path)

            # -- Server lifecycle (commands) --
            case DoLaunchServer(
                cuda_device=device,
                cuda_device_uuid=device_uuid,
                device=compute_device,
                gpu_backend=gpu_backend,
                idle_timeout=idle_timeout,
            ):
                self._submit_cmd(
                    self._do_launch_server,
                    device,
                    device_uuid,
                    compute_device,
                    gpu_backend,
                    idle_timeout,
                )

            case DoStopServer():
                self._submit_cmd(self._do_stop_server)

            # -- Queries --
            case DoQuery(request=req, command_id=cid):
                if req:
                    # Command query (build, start, etc.) — never drop
                    self._submit_cmd(self._do_query, req, cid)
                else:
                    # Status poll — latest wins
                    self._submit_poll(self._do_query, req, 0)

            # -- Data transfer (commands) --
            case DoSendData(remote_path=p, data=d, command_id=c):
                self._submit_cmd(self._do_send_data, p, d, c)

            case DoUploadAtomic(project_root=pr, data=d, param=pm,
                                 data_hash=dh, param_hash=ph, upload_id=ui):
                self._submit_cmd(self._do_upload_atomic, pr, d, pm, dh, ph, ui)

            case DoReceiveData(remote_path=p, command_id=c):
                self._submit_cmd(self._do_receive_data, p, c)

            # -- Fetch (commands) --
            case DoFetchMap(root=r, fetch_id=f):
                # The epoch the Fetch All's request bound its scene under,
                # carried if the map job drops an earlier upload's artifacts.
                self._submit_cmd(self._do_fetch_map, r, f, self.animation_epoch)

            case DoFetchFrames(root=r, frame_count=fc, already_fetched=_af,
                               only_latest=ol, fetch_id=f):
                # Always use self._fetched — set by facade.fetch() from
                # Blender-side applied frames. This matches the old
                # Communicator._fetch() which used self._fetched directly.
                self._note_fluid_target()
                self._submit_cmd(self._do_fetch_frames, r, fc, self._fetched, ol, f,
                                 self.animation_epoch)

            # -- Exec (command) --
            case DoExec(command=c, shell=s, command_id=i):
                self._submit_cmd(self._do_exec, c, s, i)

            # -- Immediate (main thread) --
            case DoSetFetchedFrames(frames=frames):
                if frames is not None:
                    self.set_fetched_frames(list(frames))

            case DoSetInterrupt():
                self._interrupt.set()

            case DoClearInterrupt():
                # A raised flag is replaced, not lowered: a job queued before
                # the abort keeps the raised one. Lowered, it ran the aborted
                # job after all once a new transfer was asked for.
                if self._interrupt.is_set():
                    self._interrupt = threading.Event()

            case DoClearAnimation():
                with self._anim_lock:
                    self._anim_epoch += 1
                    self._live_fetch_waiting = None
                    self._anim_frames.clear()
                    self._drop_staged_fluid()
                    # The first live frame carries the statistics' rest
                    # values; cleared before it was applied, they are gone,
                    # and the generation that says they were sent must go
                    # with them or no later fetch sends them again.
                    self._anim_statistics_zero_generation = None
                    self._anim_total = 0
                    self._anim_applied = 0

            case DoClearFetchedRecord():
                self._clear_scene_fetched_record()

            case DoKeepFetchedUpTo(frame=upto, run=run):
                self.set_fetched_frames(self._keep_scene_fetched_up_to(upto, run))

            case DoDropFetchedAfter(frame=upto):
                self._drop_scene_fetched_after(upto)

            case DoRunTakenUp():
                self._clear_scene_fetched_record()
                hook, self.on_run_taken_up = self.on_run_taken_up, None
                if hook is not None:
                    try:
                        hook()
                    except Exception as e:
                        console.write(f"[run taken up] {type(e).__name__}: {e}")

            case DoUploadLanded(upload_id=ui):
                hook = self.upload_hooks.pop(ui, None)
                if hook is not None:
                    try:
                        hook()
                    except Exception as e:
                        console.write(f"[upload landed] {type(e).__name__}: {e}")

            case DoResetAnimationBuffer():
                with self._anim_lock:
                    self._anim_epoch += 1
                    self._live_fetch_waiting = None
                    self._anim_frames.clear()
                    self._drop_staged_fluid()
                    self._anim_total = 0
                    self._anim_applied = 0
                    self._anim_map = {}
                    self._anim_surface_map = {}
                    self._anim_display_pin_map = {}
                    self._anim_statistics_manifest = None
                    self._anim_statistics_zero_generation = None
                    self._anim_fluid_scene = None
                    self._anim_fluid_surfaces = None
                    self._anim_upload_id = None

            # -- Terminate / Save-and-quit (commands) --
            case DoTerminate():
                self._submit_cmd(self._do_terminate)

            case DoSaveAndQuit():
                self._submit_cmd(self._do_save_and_quit)

            # -- UI (immediate) --
            case DoLog(message=m):
                console.write(m)

            case DoRedrawUI():
                self._redraw()

    # -- animation buffer access (called from main thread) --

    @property
    def animation_epoch(self) -> int:
        """Changes whenever the animation being applied is cleared or
        replaced (see ``_anim_epoch``)."""
        with self._anim_lock:
            return self._anim_epoch

    def carried_epoch(self, epoch: int) -> int:
        """The epoch the animation of *epoch* has now, followed through the
        drops its own frame jobs made (``_epoch_carried``); *epoch* itself
        when none did."""
        with self._anim_lock:
            for _ in range(len(self._epoch_carried)):
                if epoch not in self._epoch_carried:
                    break
                epoch = self._epoch_carried[epoch]
            return epoch

    @property
    def applying(self) -> bool:
        """True while the frame pump is part way through writing a frame."""
        return self._applying

    def set_applying(self, applying: bool) -> None:
        """Called on the main thread each time the frame pump has applied
        what its budget allowed. When that leaves nothing queued or half
        written, a live fetch that had to wait goes out at once, so a
        waiting fetch costs the time the apply took and not a whole poll
        interval on top of it."""
        with self._anim_lock:
            self._applying = bool(applying)
            waiting = None
            if not self._applying and not self._anim_frames:
                waiting, self._live_fetch_waiting = self._live_fetch_waiting, None
            epoch = self._anim_epoch
        if waiting is not None:
            root, frame_count = waiting
            self._note_fluid_target()
            self._submit_cmd(
                self._do_fetch_frames, root, frame_count, self._fetched, True,
                0, epoch)

    def has_pending_animation_frames(self) -> bool:
        """True while frames wait to be applied (main thread).

        The frame-pump modal reads this to decide whether it still has
        work: a solve can leave its last frames queued after the state
        machine has already returned to idle, and those frames need a
        modal-operator context to be applied.
        """
        with self._anim_lock:
            return bool(self._anim_frames)

    def take_one_animation_frame(
        self,
    ) -> tuple[tuple | None, dict, dict, dict, bytes | None, int, int]:
        """Pop one pending frame (main thread)."""
        with self._anim_lock:
            frame = self._anim_frames.pop(0) if self._anim_frames else None
            if frame is not None:
                self._anim_applied += 1
            return (
                frame,
                self._anim_map,
                self._anim_surface_map,
                self._anim_display_pin_map,
                self._anim_statistics_manifest,
                self._anim_applied,
                self._anim_total,
            )

    def drop_pending_animation(self) -> int:
        """Drop the queued frames (main thread), for frames that belong to a
        scene that no longer exists. The epoch moves on, so a frame the pump
        is part way through is abandoned as a clear abandons it."""
        with self._anim_lock:
            dropped = len(self._anim_frames)
            self._anim_epoch += 1
            self._live_fetch_waiting = None
            self._anim_frames.clear()
            self._drop_staged_fluid()
            # As DoClearAnimation: a dropped first frame took the rest values.
            self._anim_statistics_zero_generation = None
            self._anim_total = 0
            self._anim_applied = 0
            return dropped

    def _note_fluid_target(self) -> None:
        """Read for the fetch worker, on the main thread, where a frame's air
        goes."""
        from . import fluid_cache
        self._fluid_target = fluid_cache.directory()

    def take_fluid_frame(self, frame: int):
        """The staged air of the solver *frame* being applied (main thread),
        or None when the run has no Fluid Simulator."""
        with self._anim_lock:
            return self._anim_fluid.pop(frame, None)

    def _drop_staged_fluid(self) -> None:
        """Remove the files of the queued frames' air, as the queue is emptied
        (``_anim_lock`` held)."""
        if not self._anim_fluid:
            return
        from . import fluid_cache
        for staged in self._anim_fluid.values():
            fluid_cache.discard(staged)
        self._anim_fluid = {}

    def return_animation_frame(self, frame: tuple) -> None:
        """Put a frame taken and not recorded back to be applied next."""
        with self._anim_lock:
            self._anim_frames.insert(0, frame)
            self._anim_applied -= 1

    @property
    def received_data(self) -> bytes | None:
        with self._data_lock:
            return self._received_data

    @property
    def exec_output(self) -> dict | None:
        with self._data_lock:
            return self._exec_output

    def set_fetched_frames(self, frames: list[int]) -> None:
        """Set the list of already-fetched frame numbers."""
        # Hold ``_anim_lock`` so a concurrent ``_do_fetch_frames`` running
        # on the I/O worker can detect the reassignment via its
        # ``self._fetched is not fetched`` guard and discard a stale
        # live-fetch instead of leaking frames into the new context.
        with self._anim_lock:
            self._anim_epoch += 1
            self._live_fetch_waiting = None
            self._fetched = list(frames)

    def clear_fetched_frames(self) -> None:
        """Clear the fetched frame tracking."""
        with self._anim_lock:
            self._anim_epoch += 1
            self._live_fetch_waiting = None
            self._fetched = []

    # -- background thread helpers --

    def _job_interrupted(self) -> bool:
        """Whether the job running on this thread was aborted. A call made
        outside the worker has no job of its own and reads the current flag."""
        flag = self._running_job.interrupt
        return (self._interrupt if flag is None else flag).is_set()

    def _submit_cmd(self, fn, *args) -> None:
        """Submit a command (never dropped while its connection lasts) to the
        I/O worker."""
        with self._io_lock:
            self._cmd_queue.append((fn, args, self._conn_gen, self._interrupt))
        self._work_event.set()

    def _submit_poll(self, fn, *args) -> None:
        """Submit a poll query (latest wins, stale ones dropped)."""
        with self._io_lock:
            self._poll_slot = (fn, args, self._conn_gen, self._interrupt)
        self._work_event.set()

    def commands_pending(self) -> bool:
        """Whether a command of the current connection is queued or running.

        A project switch drops them all, and the state machine waits on some
        of them for its way out: a Start or Stop Server ends only by its own
        report, and an Abort of a build waited on queues the build's cancel,
        which an earlier answer can leave queued after the abort has ended.
        Polls are not counted: a status answer about the project left is
        meant to be dropped.
        """
        with self._io_lock:
            return self._cmd_running or any(
                job[2] == self._conn_gen for job in self._cmd_queue)

    def _next_connection(self) -> None:
        """The connection has moved on: jobs and reports of the earlier one
        are dropped from here on."""
        with self._io_lock:
            self._conn_gen += 1
        # The reports the hooks wait for are dropped with the connection.
        self.upload_hooks.clear()
        # What the earlier connection's host answered goes with it: the next
        # connection may reach a different machine, where its GPU list or
        # build listing would name devices or directories that are not there,
        # and its compiler may judge a force-field script otherwise. Forgotten
        # here, on every change of connection (a disconnect, a loss, a new
        # backend adopted), and never at a probe's start: a Refresh keeps the
        # earlier answer until its own replaces it.
        from . import force_field, gpu_devices, remote_builds
        gpu_devices.forget_devices()
        remote_builds.forget_builds()
        force_field.forget_verdict()

    def _report(self, event, response: dict | None = None) -> None:
        """Dispatch *event* for the job the worker runs, unless the
        connection that job was submitted under has moved on since.

        With *response*, the answer *event* carries is mirrored into the
        response cache in the same step: whatever reads the cache and queues
        a request under this lock (``facade.resume``) then reads only
        answers queued ahead of that request. The cache would otherwise
        hold another project's, or another server's, last answer, or one
        the reducer has not yet been given.

        Every report of a worker job comes through here. A job that a
        disconnect, or a disconnect and a new connection, overtook would
        otherwise report into the state of the next one: a stalled poll of
        the old server returning after a reconnect put that server's project
        folder in the state, where the next Transfer would upload into it.
        Off the worker (the connect attempt's thread) it dispatches as is;
        that thread has its own ticket.
        """
        gen = getattr(self._running_job, "gen", None)
        with self._io_lock:
            if gen is None or gen == self._conn_gen:
                if response is not None:
                    self._response_cache.record(response)
                    solved_frames.note(self._project_name, response)
                elif isinstance(event, ServerLost):
                    # The last answer of a server that is gone describes
                    # nothing running: kept, one that died mid-run left the
                    # panel showing that run, and Bake, Export and Clear Local
                    # Animation refused for it, until a server answered again.
                    # Stop Server drops it the same way.
                    self._response_cache.clear()
                self._engine.dispatch(event)
                return
        console.write(
            f"Dropped {type(event).__name__} of a job from an earlier connection."
        )

    def should_ping(self) -> bool:
        """Whether the ping goes out now: connected, and the server running."""
        state = self._engine.state
        return (
            self._backend is not None
            and state.phase == Phase.ONLINE
            and state.server == Server.RUNNING
        )

    def _ping_loop(self) -> None:
        """Queue a status poll every `ping_interval_s` while `should_ping`."""
        last = 0.0
        while True:
            self._stop_event.wait(PING_LOOP_TICK_S)
            if self._leaving("pinger"):
                return
            now = time.monotonic()
            if now - last < self.ping_interval_s or not self.should_ping():
                continue
            last = now
            self._submit_poll(self._do_query, {}, 0)

    def _start_worker(self) -> None:
        self._worker = threading.Thread(
            target=self._worker_loop, args=(self._worker_serial,), daemon=True)
        self._worker.start()

    def _leave_command(self) -> None:
        """Stop waiting for a user's command the worker is running, if it is.

        A shell command has no bound: one that never ends (a log being
        followed, a pull waiting for a password) holds the one worker, and
        nothing but the connection closing under it ends the wait, which a
        native or Docker connection's disconnect does not do. Every request
        of the next connection would queue behind it for as long as it runs.
        The worker is left to its command and another takes over the queue;
        what the command reports is dropped with its connection.
        """
        with self._life_lock:
            with self._io_lock:
                if not self._command_held:
                    return
                self._command_held = False
                self._cmd_running = False
                self._worker_serial += 1
            self._start_worker()

    def _pick_job(self) -> tuple | None:
        """Pick next job: commands first, then poll. A job submitted under an
        earlier connection is dropped, not run: on the connection that
        replaced it, a queued build or start request would act on another
        server's project."""
        with self._io_lock:
            while self._cmd_queue:
                job = self._cmd_queue.pop(0)
                if job[2] == self._conn_gen:
                    self._cmd_running = True
                    self._command_held = job[0] == self._do_exec
                    self._live_fetch_running = self._is_live_fetch(job)
                    return job
            if self._poll_slot is not None:
                job = self._poll_slot
                self._poll_slot = None
                if job[2] == self._conn_gen:
                    return job
            return None

    def _is_live_fetch(self, job) -> bool:
        """Whether *job* is a live fetch: a run's frames, ``only_latest``."""
        return job[0] == self._do_fetch_frames and len(job[1]) > 3 and bool(job[1][3])

    def live_fetch_pending(self) -> bool:
        """Whether a live fetch of this connection is queued or downloading.

        A run's frames reach the frame pump's queue only once the live fetch
        that brings them has downloaded them on this worker. The last one is
        sent as the engine moves on from the run, so for as long as it takes
        the engine reads as idle and the queue as empty while the run's last
        frames are on their way; this is what tells them.
        """
        with self._io_lock:
            if self._live_fetch_running:
                return True
            return any(job[2] == self._conn_gen and self._is_live_fetch(job)
                       for job in self._cmd_queue)

    def withdraw_queued_start(self) -> bool:
        """Take a start request still waiting off the queue; True when there
        was one, which is then known never to have left."""
        with self._io_lock:
            return self._withdraw_queued_start_locked()

    def _withdraw_queued_start_locked(self) -> bool:
        """``withdraw_queued_start``, by a caller holding ``_io_lock``."""
        kept = [job for job in self._cmd_queue
                if not (job[0] == self._do_query and job[1] and job[1][0]
                        and job[1][0].get("request") in ("start", "resume"))]
        found = len(kept) != len(self._cmd_queue)
        if found:
            self._cmd_queue.clear()
            self._cmd_queue.extend(kept)
        return found

    def _worker_loop(self, serial: int) -> None:
        """Single I/O worker thread. One SSH operation at a time.

        Commands (data send, build, etc.) execute in order.
        Polls (status queries) stack — only the latest runs.
        After each command, a status poll runs automatically (like the
        old Communicator's _update_status after every task).
        """
        # A worker left behind (``_leave_command``) is not the one whose
        # leaving ``restart`` decides by, so it is asked its serial first.
        while serial == self._worker_serial and not self._leaving("worker"):
            job = self._pick_job()
            if job is None:
                self._work_event.wait(timeout=0.25)
                self._work_event.clear()
                continue
            fn, args, self._running_job.gen, self._running_job.interrupt = job
            is_poll = (fn == self._do_query and (not args or not args[0]))
            is_stop = fn == self._do_stop_server
            try:
                fn(*args)
                # After each command (not poll, not stop), auto-query
                # for fresh status — unless another command was queued
                # during this one. In that case, the pending command
                # will auto-query itself; slipping a status poll in
                # between lets the server's pre-command state race
                # ahead of the command reply and (e.g. for upload →
                # build pipelines) trip the solver-terminal check in
                # the outer ServerPolled handler, snapping activity
                # back to IDLE before the queued command ever runs.
                # Stop is special: ``_do_stop_server`` already
                # dispatched ``ServerStopped`` (server=UNKNOWN), and
                # an auto-poll right after would re-contact the
                # process we just told to die: on a co-located
                # backend the server is often still up (orchestrator
                # owned, or kill not yet propagated), so the poll
                # succeeds and flips server back to RUNNING. Skip the
                # auto-poll on stop.
                if (not is_poll and not is_stop and self._backend
                        and self._project_name and self._running_job.gen == self._conn_gen):
                    with self._io_lock:
                        has_pending_cmd = bool(self._cmd_queue)
                    if not has_pending_cmd:
                        self._do_query({})
            except Exception as e:
                # The handler's own failure (a dead backend that raises on
                # the question, a report that cannot be built) ends here: out
                # of the worker loop it killed the thread, the queue was never
                # drained again and every switch was refused for good.
                try:
                    self._job_failed(fn, args, e)
                except Exception as inner:  # noqa: BLE001
                    console.write(f"[{fn.__name__}] failure handler failed: {inner}")
            finally:
                with self._io_lock:
                    if serial == self._worker_serial:
                        self._cmd_running = False
                        self._command_held = False
                        self._live_fetch_running = False

    def _job_failed(self, fn, args, e: Exception) -> None:
        """What a worker job that raised means to the state machine: the
        connection lost, an aborted transfer ending, or the job's own error."""
        if self._running_job.gen != self._conn_gen:
            # The connection this job was for is gone; its failure is
            # the closed transport's, and reports into nothing.
            console.write(f"[{fn.__name__}] after its connection ended: {e}")
        elif self._backend and not self._backend.is_alive():
            from .events import ConnectionLost
            from . import force_field
            # The queue is the lost connection's only while that
            # connection is still the current one: the test and the
            # clearing are one step under the lock that moves it on.
            # Apart, a Disconnect and a Connect between them had the
            # new connection's queued jobs cleared (an upload or a
            # build request that then never reported, its activity
            # stuck) and its queued start withdrawn.
            with self._io_lock:
                current = self._running_job.gen == self._conn_gen
                if current:
                    unsent = self._withdraw_queued_start_locked()
                    self._cmd_queue.clear()
                    self._poll_slot = None
            if current:
                force_field.abandon_check("the connection was lost")
                console.write(f"Connection lost: {e}")
                self._report(ConnectionLost(cause=str(e), unsent=unsent))
            else:
                console.write(f"[{fn.__name__}] after its connection ended: {e}")
        elif (fn in (self._do_upload_atomic, self._do_send_data,
                     self._do_receive_data)
                and self._job_interrupted()):
            # An aborted transfer ending: the Abort that ended it is
            # done, and its failure is no news (an Abort's wait is on a
            # build, which no transfer's error ends).
            console.write(f"[{fn.__name__}] aborted: {e}")
        else:
            self._report(self._job_error(fn, args, e))

    def _job_error(self, fn, args, e: Exception) -> ErrorOccurred:
        """The error of a worker job that raised, naming the job it is of (as
        its own report would): an error naming none ended whatever the add-on
        showed then, a Transfer queued behind a Terminate losing the build it
        owed to the Terminate's failure."""
        names: dict = {}
        if fn == self._do_query:
            # Every query job is queued with its request and its id.
            request, command_id = args
            names = dict(
                query_failed=True,
                command_id=command_id,
                answers_start=request.get("request") in ("start", "resume"),
                answers_build=request.get("request") == "build",
                answers_cancel=request.get("request") == "cancel_build",
            )
        elif fn == self._do_send_data:
            names = dict(command_id=args[2])
        elif fn == self._do_receive_data:
            names = dict(command_id=args[1])
        elif fn == self._do_exec:
            names = dict(command_id=args[2])
        elif fn == self._do_upload_atomic:
            names = dict(upload_id=args[5])
        elif fn == self._do_fetch_map:
            names = dict(fetch_id=args[1])
        elif fn == self._do_fetch_frames:
            names = dict(fetch_id=args[4])
        elif fn == self._do_terminate:
            # The Terminate is the abort's own request, as its cancel is.
            names = dict(answers_cancel=True)
        return ErrorOccurred(
            error=str(e), source=fn.__name__,
            ends_launch=fn == self._do_launch_server,
            ends_stop=fn == self._do_stop_server,
            **names,
        )

    # -- I/O implementations --

    def _clear_other_scenes_records(self, active) -> None:
        """Clear every other scene's record of this project: the run now
        rewriting its frames makes what they list another run's."""
        import bpy  # pyright: ignore
        from ..models.groups import get_addon_data, has_addon_data
        for scene in bpy.data.scenes:
            if scene == active or not has_addon_data(scene):
                continue
            state = get_addon_data(scene).state
            record = state.fetched_frame
            if record and record[0].project in ("", self._project_name):
                state.clear_fetched_frames()

    def _clear_scene_fetched_record(self) -> None:
        """Clear the active scene's record of fetched frames.

        Reads and writes ``bpy`` state, so it runs on the main thread, from
        ``execute()`` inside ``Engine.tick()``.
        """
        import bpy  # pyright: ignore
        from ..models.groups import get_addon_data, has_addon_data
        scene = bpy.context.scene
        self._clear_other_scenes_records(scene)
        if scene is not None and has_addon_data(scene):
            get_addon_data(scene).state.clear_fetched_frames()
            # The statistics and the air of the frames the record held go
            # with it.
            from .fluid_cache import clear_fluid_cache
            from .statistics_cache import clear_statistics_cache
            clear_statistics_cache()
            clear_fluid_cache()

    def _drop_scene_fetched_after(self, upto: int) -> None:
        """Drop the frames after *upto* from the active scene's record of
        fetched frames.

        Reads and writes ``bpy`` state, so it runs on the main thread, from
        ``execute()`` inside ``Engine.tick()``.
        """
        import bpy  # pyright: ignore
        from ..models.groups import get_addon_data, has_addon_data
        scene = bpy.context.scene
        self._clear_other_scenes_records(scene)
        if scene is None or not has_addon_data(scene):
            return
        record = get_addon_data(scene).state.fetched_frame
        for i in reversed(range(len(record))):
            if record[i].value > upto:
                record.remove(i)
        # The statistics and the air of the frames the record drops go with
        # them.
        from . import fluid_cache, statistics_cache
        statistics_cache.drop_frames_after(upto)
        fluid_cache.drop_frames_after(upto)

    def _keep_scene_fetched_up_to(self, upto: int, run: str) -> list[int]:
        """Drop the frames after *upto* from the active scene's record of
        fetched frames, stamp what it keeps with *run*, and return the frames
        kept. A record of another project reads as empty and is cleared.

        Reads and writes ``bpy`` state, so it runs on the main thread, from
        ``execute()`` inside ``Engine.tick()``.
        """
        import bpy  # pyright: ignore
        from ..models.groups import get_addon_data, has_addon_data
        scene = bpy.context.scene
        self._clear_other_scenes_records(scene)
        if scene is None or not has_addon_data(scene):
            return []
        state = get_addon_data(scene).state
        kept = [f for f in state.convert_fetched_frames_to_list() if f <= upto]
        record = state.fetched_frame
        # The statistics and the air of the frames the record drops go with
        # them.
        from . import fluid_cache, statistics_cache
        statistics_cache.drop_frames_after(upto)
        fluid_cache.drop_frames_after(upto)
        if not kept:
            record.clear()
            return []
        for i in reversed(range(len(record))):
            if record[i].value > upto:
                record.remove(i)
        for item in record:
            item.run = run
        return kept

    def _last_saved_session_id(self) -> str:
        """Session id stored in the active scene at last save, or "".

        Reads ``bpy`` state, so it must run on the main thread (it is
        called from ``execute()`` inside ``Engine.tick()``). Mirrors
        ``facade.last_saved_session_id`` but logs a genuine read failure to
        the console instead of swallowing it silently, so the reconcile
        branch is not skipped without a trace.
        """
        try:
            import bpy  # pyright: ignore
            from ..models.groups import get_addon_data, has_addon_data
            scene = bpy.context.scene
            if scene is None or not has_addon_data(scene):
                return ""
            return get_addon_data(scene).state.last_session_id or ""
        except Exception as e:
            console.write(f"last-saved session id read failed: {e}")
            return ""

    def _saved_record_run(self) -> str:
        """The run the active scene's record of fetched frames is of, or ""."""
        return self._saved_record_stamp("run")

    def _saved_record_upload(self) -> str:
        """The upload that record was taken under, or ""."""
        return self._saved_record_stamp("upload")

    def _saved_record_stamp(self, name: str) -> str:
        """The stamp *name* of the active scene's record of fetched frames, or
        "" when it is empty, belongs to another project, or names none.

        Reads ``bpy`` state on the main thread, as ``_last_saved_session_id``.
        """
        # A read that fails is logged, as the session id's is: raised out of
        # DoConnect, the connect attempt was never ticketed or started and the
        # panel showed Connecting until the artist cancelled.
        try:
            import bpy  # pyright: ignore
            from ..models.groups import get_addon_data, has_addon_data
            scene = bpy.context.scene
            if scene is None or not has_addon_data(scene):
                return ""
            state = get_addon_data(scene).state
            if not state.convert_fetched_frames_to_list():
                return ""
            return getattr(state.fetched_frame[0], name)
        except Exception as e:
            console.write(f"fetched-record {name} read failed: {e}")
            return ""

    # -- connection attempts --

    def _take_connect_ticket(self) -> int:
        """Invalidate every attempt in flight and return the new ticket.

        Every path that starts, cancels or supersedes a connection attempt
        comes through here, so the newest caller always holds the only current
        ticket and an older attempt can tell that it is no longer wanted.
        """
        with self._connect_lock:
            self._connect_epoch += 1
            return self._connect_epoch

    def _adopt_backend(self, backend, epoch: int) -> "int | None":
        """Publish *backend* as the connection, unless the attempt was dropped.

        The test and the assignment are ONE step under the lock, because the
        two orderings against a disconnect have to differ. A disconnect that
        takes the ticket first must find nothing published, so this attempt
        closes what it opened; one that arrives after must find the reference,
        so it closes it. Either way the backend has exactly one owner, and no
        live transport is ever left in a runner the state machine believes is
        offline.

        The generation the connection was given, or None when the attempt was
        dropped: the probes of this attempt are asked of that one, not of
        whichever is current when they begin.
        """
        with self._connect_lock:
            if epoch != self._connect_epoch:
                return None
            self._next_connection()
            self._backend = backend
            return self._conn_gen

    def _report_attempt(self, epoch: int, event) -> bool:
        """Dispatch *event* for the attempt holding *epoch*, if it still does.

        The test and the dispatch are ONE step under the lock, as in
        ``_adopt_backend``. Tested apart, a disconnect could take the ticket
        between them, and a connect clicked after it could start a new
        attempt: the old attempt's report then arrived while the add-on was
        CONNECTING again and was taken as the new attempt's answer, ONLINE
        with the backend the disconnect had closed. Under the lock a report
        is queued before the ticket moves on, so it is processed right after
        the disconnect that took it, while the add-on is still OFFLINE, and
        the reducer ignores it there.
        """
        with self._connect_lock:
            if epoch != self._connect_epoch:
                return False
            self._reported_epoch = epoch
            self._engine.dispatch(event)
            return True

    def _close_abandoned(self, backend) -> None:
        """Close a connection that landed after the user gave up on it."""
        try:
            backend.disconnect()
        except Exception as e:  # noqa: BLE001 - reported, not swallowed
            console.write(f"Canceled connection attempt: close failed: {e}")
        console.write("Closed a connection attempt that was canceled.")

    def _do_connect(
        self,
        backend_type: str,
        config: dict,
        session_id: str,
        saved_session_id: str,
        saved_run_id: str,
        saved_upload_id: str,
        epoch: int,
    ) -> None:
        """Open a connection, on a thread this attempt owns.

        RUNS OFF THE I/O WORKER, unlike every other operation here, and that
        is the whole point. A handshake against a host that is not up blocks
        for as long as its transport takes, and the worker is the one thread
        every later operation queues onto, so a connect submitted there makes
        Cancel followed by a connect somewhere ELSE wait for the host the user
        already gave up on: measured, an SSH attempt to a stopped box held the
        worker while a native connect that needed nothing but a local socket
        sat at "Connecting..." behind it, and the panel looked wedged until
        Blender was restarted. Nothing about the worker's serial discipline
        rests on the connect being queued: while the add-on is offline there
        is no backend for another job to act on, and at most one attempt ever
        publishes one.

        *epoch* is this attempt's ticket, taken when the effect ran. A cancel,
        a disconnect, an add-on teardown or a later attempt takes a new one, so
        an attempt holding a stale ticket is ABANDONED: it closes whatever it
        opened and dispatches nothing. Both halves of that matter. A
        ``Connected`` from an abandoned attempt would put the add-on ONLINE
        against a host the user has walked away from, and a ``ConnectionFailed``
        from one would replace the state of the attempt they started instead,
        reporting the dead host's error over a connection that is already
        succeeding.
        """
        try:
            # The native backends query a server already on the port before
            # attaching to it, and a query names a project the server then
            # selects; naming the add-on's own keeps that query identical to
            # the first status poll.
            config = dict(config, project_name=self._project_name or "")
            backend = create_backend(backend_type, config)
            remote_root = ""
            if hasattr(backend, 'current_directory'):
                remote_root = backend.current_directory
        except Exception as e:
            # Nothing is published until the adoption below, so a failure here
            # leaves no partial backend to reset: what it can leave is a report
            # that does not belong to anyone, which the ticket answers.
            if not self._report_attempt(epoch, ConnectionFailed(error=str(e))):
                console.write(f"Canceled connection attempt failed: {e}")
            return
        adopted_gen = self._adopt_backend(backend, epoch)
        if adopted_gen is None:
            self._close_abandoned(backend)
            return
        self._probe_solver_host_gpus(backend, adopted_gen)
        self._probe_solver_host_builds(backend, adopted_gen)
        # A server already on the port is asked here only when the path holds
        # no build to judge it by, so Connect itself can warn of it.
        if (isinstance(backend, REMOTE_BACKEND_CLASSES) and self._project_name
                and backend.lacks_selected_build()):
            response, alive = backend.query(
                {}, self._project_name, self._chunk_size)
            if alive:
                self._note_foreign_tree(backend, response, adopted_gen)
        if not self._report_attempt(epoch, Connected(
            remote_root=remote_root,
            session_id=session_id,
            saved_session_id=saved_session_id,
            saved_run_id=saved_run_id,
            saved_upload_id=saved_upload_id,
        )):
            # A cancel landed while the solver host was being probed, which is
            # two command round trips long. Reporting a connection now would
            # put the add-on online over a transport ``_do_disconnect`` has
            # already closed, which is the one state nothing recovers from.
            #
            # A stop that took the ticket closes nothing, and the add-on will
            # never be online over this backend: it is unpublished here, or
            # it outlived the attempt that restart reports failed.
            #
            # Whoever takes the reference off the runner closes it, once: this
            # attempt while it is still published (a stop took the ticket,
            # which closes nothing), or the Disconnect or the enable reporting
            # the attempt failed that took it first.
            with self._connect_lock:
                mine = self._backend is backend
                if mine:
                    self._backend = None
            if mine:
                self._close_abandoned(backend)
            console.write("Connection canceled while the solver host was probed.")

    def probe_solver_host_gpus(self) -> None:
        """Re-enumerate the connected solver host's GPUs on the worker thread.

        The Refresh button calls this. It goes straight to the command queue
        rather than through an event, because it changes no application state:
        it refills a cache the panel reads.
        """
        backend = self._backend
        if backend is not None:
            self._submit_cmd(self._probe_solver_host_gpus, backend)

    def probe_solver_host_builds(self) -> None:
        """Re-list the connected solver host's solver builds on the worker thread.

        The same Refresh button, for the same reason as the GPU list: it refills
        a cache the panel reads and changes no application state.
        """
        backend = self._backend
        if backend is not None:
            self._submit_cmd(self._probe_solver_host_builds, backend)

    def _job_generation(self) -> int:
        """The connection the running job was submitted under. Read from the
        runner's current one as the probe began, a probe whose connection was
        replaced before it started took the next connection's generation, and
        its answer (a failure, from the backend that was closed) was written
        into the next connection's caches."""
        gen = self._running_job.gen
        return self._conn_gen if gen is None else gen

    def _install_probe(self, generation, write, *args) -> None:
        """Put a probe's answer in its cache, while the connection it was
        asked of (*generation*, read as the probe began) is still the one. A
        probe of a connection given up on answers late, and wrote its list,
        or its failure, over the next connection's."""
        with self._connect_lock:
            if self._conn_gen == generation:
                write(*args)

    def _probe_solver_host_builds(self, backend, generation: "int | None" = None) -> None:
        """List the solver builds on the machine *backend* will run the server on.

        ONLY A REMOTE BACKEND IS ASKED. A native connection's builds are on this
        machine, where the panel resolves them directly from the filesystem on
        every redraw; asking over the backend would be a slower answer to a
        question already answered.

        A FAILURE IS RECORDED, NEVER RAISED. This runs inside connect, and a
        host that cannot list its builds is still a host worth connecting to:
        the device rows then say why they have nothing to offer, and the launch
        refuses by name if the selection cannot be resolved.
        """
        from . import remote_builds

        # The earlier answer stays until this one replaces it: emptied here,
        # a Start Server during a Refresh found no listing and refused with
        # "holds no solver", and the panel's checks had nothing to check.
        # A new connection begins empty, since ``_do_disconnect`` forgot it.
        if generation is None:
            generation = self._job_generation()
        if backend.backend_type in NATIVE_BACKENDS:
            return
        root = remote_builds.normalize_root(backend.current_directory)
        if not root:
            self._install_probe(generation, remote_builds.record_probe_failure, iface_(
                "The connection names no directory on the solver host, so its "
                "solver builds could not be listed."
            ))
            return
        try:
            result = backend.exec_command(
                remote_builds.probe_command(root),
                shell=True,
                timeout=remote_builds.PROBE_TIMEOUT_SECONDS,
            )
        except Exception as e:  # noqa: BLE001 - recorded, not swallowed
            self._install_probe(generation, remote_builds.record_probe_failure, iface_(
                "Could not list the solver builds on the solver host: {error}"
            ).format(error=e))
            return
        if result.get("exit_code") != 0:
            detail = " ".join(result.get("stderr") or []).strip()
            self._install_probe(generation, remote_builds.record_probe_failure, iface_(
                "Listing the solver builds on the solver host failed: {detail}"
            ).format(detail=detail) if detail else iface_(
                "Listing the solver builds on the solver host failed with no output"
            ))
            return
        # The root goes in WITH the listing: its keys are absolute paths under
        # this root, and a reader that derived its own could resolve against a
        # different one. One probe, one root, one answer.
        self._install_probe(generation, remote_builds.load_builds, result.get("stdout") or [], root)

    def _probe_solver_host_gpus(self, backend, generation: "int | None" = None) -> None:
        """Enumerate the GPUs of the machine *backend* will run the server on.

        One path for every backend: ``exec_command`` reaches the solver host
        whether that is this machine, another one over SSH, or a container, so
        nothing here has to know which. It runs on the worker thread that owns
        the connection, because a panel draw must never issue a backend
        command. The result only fills a cache, so a failure is recorded for
        the panel to show rather than raised: it costs the dropdown its device
        names, not the connection.
        """
        from . import gpu_devices

        # The earlier list stays until this answer replaces it: emptied here,
        # ``validate_selection`` had no list during a Refresh and passed any
        # GPU index to the launch. A new connection begins empty, since
        # ``_do_disconnect`` forgot it.
        if generation is None:
            generation = self._job_generation()
        # The macOS native solver runs on the system default Metal device and
        # offers no way to select another, and macOS carries no nvidia-smi to
        # enumerate with. An empty cache is what the panel reads as "no
        # picker"; recording a probe failure would put a red line under a
        # dropdown that has nothing to offer.
        if backend.backend_type == "mac_native":
            return
        direct = backend.backend_type in ("win_native", "linux_native")
        command = (
            gpu_devices.NVIDIA_SMI_ARGS
            if direct
            else gpu_devices.NVIDIA_SMI_COMMAND
        )
        try:
            result = backend.exec_command(
                command,
                shell=not direct,
                timeout=gpu_devices.PROBE_TIMEOUT_SECONDS,
            )
        except Exception as e:  # noqa: BLE001 - recorded, not swallowed
            self._install_probe(generation, gpu_devices.record_probe_failure,
                iface_("Could not run nvidia-smi on the solver host: {error}").format(error=e)
            )
            return
        if result.get("exit_code") != 0:
            detail = " ".join(result.get("stderr") or []).strip()
            self._install_probe(generation, gpu_devices.record_probe_failure,
                iface_("nvidia-smi failed on the solver host: {detail}").format(detail=detail)
                if detail else iface_("nvidia-smi failed on the solver host with no output")
            )
            return
        self._install_probe(generation, gpu_devices.load_devices, "\n".join(result.get("stdout") or []))

    def _do_disconnect(self) -> None:
        # ABANDON ANY ATTEMPT STILL HANDSHAKING, which is what Cancel is. The
        # attempt runs on its own thread and cannot be interrupted, so taking
        # the ticket is the whole of the cancellation: whatever that thread
        # opens it will close itself, and it reports nothing. This comes FIRST
        # so an attempt that adopts a backend a moment later finds the ticket
        # already gone; see ``_adopt_backend``.
        self._take_connect_ticket()
        # The jobs queued for this connection go with it, and so does what a
        # job still running reports (see ``_report``).
        self._next_connection()
        # A transfer still running for this connection is told to stop: a
        # native or Docker backend's disconnect closes nothing a job reads, so
        # an upload, receive or fetch ran to its end, its report dropped, and
        # held the worker (and the next connection's first query) behind it.
        # The raised flag is replaced, as DoClearInterrupt does, so jobs of
        # the next connection start with a lowered one.
        self._interrupt.set()
        self._interrupt = threading.Event()
        self._leave_command()
        # (``_next_connection`` forgot this connection's GPU and build lists.)
        # Taken off the runner in one step, under the lock an attempt's own
        # close takes it under: each backend has one closer.
        with self._connect_lock:
            backend, self._backend = self._backend, None
        # The rest is the connection's data, forgotten whether or not its
        # transport closed cleanly: a close that raised (SSH lets it) left the
        # old connection's maps, project name and last answers to the next.
        try:
            if backend is not None:
                backend.disconnect()
        finally:
            self._forget_project_data()
            # The last command ran on the host being left; kept, it was read
            # as the answer of the next connection's host.
            with self._data_lock:
                self._exec_output = None
            # Likewise what a stop found there: the report names no host, so
            # the next connection's status would give it as its own.
            self.last_kill_report = None
            # The project_name is bound to the connection, not to the
            # Blender scene; clearing it here makes load-time disconnect
            # truly idempotent so a new scene's first ``set_project_name``
            # is always the one that sticks.
            self._project_name = None

    def switch_project(self, name: str) -> bool:
        """Point the open connection at another project on the same server.

        The server keys every request by project name and keeps each project
        in its own directory, so nothing on the solver host changes: what
        changes is the name this runner sends, and the data it holds for the
        project it is leaving (the last response, which carries that
        project's status and frame, and any animation fetched from it), which
        would otherwise be read as the new project's. The caller refuses a
        switch while anything for the old project is in flight.

        A status poll can still be on the wire for the old project, and its
        answer carries that project's folder: the jobs queued so far, and
        what the one running reports, are dropped as a disconnect drops them.
        Otherwise that answer lands after the switch and puts the old folder
        back, where the next Transfer would upload the new project's data.

        Returns False, and switches nothing, while a report is still queued in
        the engine: the caller processes it and decides again.
        """
        #
        # THE NAME MOVES WITH THE GENERATION, under the lock every job is
        # queued under: set after it, a poll queued in between carried the new
        # generation and ran under the old name, so its answer passed the
        # generation check and put the old project's folder back. The data
        # held is dropped after (its lock is taken before this one when a
        # fetch reports), so an answer of the new project that lands first is
        # dropped with it and only asked again.
        with self._io_lock:
            if self._engine.has_pending():
                return False
            self._project_name = name
            self._conn_gen += 1
        self._forget_project_data()
        return True

    def _forget_project_data(self) -> None:
        """Drop everything held for the current project."""
        with self._anim_lock:
            self._anim_map = {}
            self._anim_surface_map = {}
            self._anim_display_pin_map = {}
            self._anim_statistics_manifest = None
            self._anim_statistics_zero_generation = None
            self._anim_fluid_scene = None
            self._anim_fluid_surfaces = None
            self._anim_upload_id = None
            self._anim_frames.clear()
            self._drop_staged_fluid()
            self._anim_total = 0
            self._anim_applied = 0
            # The frame the pump is part way through writing is the old
            # project's too: left to finish, it recorded that frame in the
            # scene after the switch had cleared the scene's fetched frames.
            self._anim_epoch += 1
            # Inside the lock so a live-fetch in flight on the I/O worker
            # observes the reassigned reference via its stale-context
            # guard and bails instead of appending to the new list.
            self._fetched = []
            # A live fetch held back for the frame pump names this project's
            # folder, and ``set_applying`` would send it under the connection
            # of that moment with the list just replaced, which the fetch
            # then reads as nothing fetched yet: after a switch it fetched
            # the old project's latest frame under the new project's name.
            self._live_fetch_waiting = None
        self._response_cache.clear()

    def _do_validate_path(self) -> None:
        if not self._backend:
            return
        directory = self._backend.current_directory
        # For the three native backends the local filesystem is probed
        # directly, each with the resolver its own connect path uses; for SSH /
        # Docker the check goes through ``exec_command``.
        # SSH/Docker targets are always Linux, so use POSIX joins and no .exe
        # regardless of the client OS.
        #
        # THE REFUSAL HERE IS NOT A MESSAGE BUT A CANCELLATION, which is why
        # each branch probes exactly what its spawn path probes. The
        # `Connected` transition schedules this check, and a caller that starts
        # an upload right after connecting (every `bl_*` scenario does) has its
        # pipeline in flight when an `ErrorOccurred` lands: that transition
        # resets the activity and clears the pending build, the upload then
        # completes into nothing, and the solver sits at NO_BUILD until the
        # caller's wait expires. Measured on the Windows leg of Blender CI,
        # where `build.bat` puts the CUDA server under target/cuda/release and
        # the check looked only under target/release: 23 scenarios failed by
        # timeout with the upload landed and no build request ever sent (runs
        # 35159051178 to 35193244970, and a Windows reproduction whose event
        # trail named `validate_path`).
        if self._backend.backend_type in NATIVE_BACKENDS:
            from .connection import native_path_check
            device = getattr(self._backend, "_device", "GPU")
            gpu_backend = getattr(self._backend, "_gpu_backend", "AUTO")
            error = native_path_check(
                self._backend.backend_type, directory, device, gpu_backend
            )
            if error is not None:
                # Same sentence the launch path raises, so the user is not told
                # two different things about one missing binary.
                self._report(ErrorOccurred(
                    error=error,
                    source="validate_path",
                ))
            return
        # THE REMOTE ROOT IS JUDGED BY THE LISTING CONNECT ALREADY TOOK, not by
        # a second command naming one path. Asking about
        # `target/release/ppf-cts-server` alone refuses a solver host holding a
        # DISTRIBUTION, which ships `target/<backend>/release` and no
        # `target/release`: the message is "Remote path not found" naming a
        # path that host is right not to have. That refusal is a cancellation
        # rather than a message (see the note above), so the artist's first
        # upload lands into nothing.
        #
        # ASKED ONLY WHETHER THE ROOT HOLDS A SOLVER AT ALL, never whether it
        # holds the device currently selected. The device is applied at Start
        # Server, which is where a selection the host cannot serve is refused
        # by name; refusing it here would cancel a pipeline over a choice the
        # artist can still change.
        from . import remote_builds
        from .connection import remote_holds_any_server

        if remote_builds.probe_error():
            self._report(ErrorOccurred(
                error=remote_builds.probe_error(),
                source="validate_path",
            ))
            return
        probed = remote_builds.normalize_root(directory)
        if not remote_holds_any_server(probed, remote_builds.cached_builds()):
            from .connection import remote_not_found_message, remote_path_field
            self._report(ErrorOccurred(
                error=remote_not_found_message(
                    probed, remote_builds.cached_builds(),
                    path_field=remote_path_field(self._backend),
                ),
                source="validate_path",
            ))

    def _note_foreign_tree(
        self, backend, response: dict | None, generation: int
    ) -> None:
        """Keep the warning about the server that gave *response* (None for no
        server), and say it on the console when it is new."""
        from . import remote_builds

        if not isinstance(backend, REMOTE_BACKEND_CLASSES):
            return
        warning = "" if response is None else backend.foreign_tree_warning(response)
        if warning == remote_builds.server_warning():
            return
        self._install_probe(generation, remote_builds.set_server_warning, warning)
        if warning:
            console.write(warning)

    def _do_query(self, request: dict | None = None, command_id: int = 0) -> None:
        if not self._backend or not self._project_name:
            return
        response, alive = self._backend.query(
            request or {}, self._project_name, self._chunk_size
        )
        # THE TRANSPORT IS GONE, not only the server: an SSH session the network
        # or the host closed, a container that stopped. Reported as a server
        # loss alone (or not at all, for a server not known to run), the
        # add-on stayed connected over a dead transport, polling it for ever,
        # and only Disconnect ended it. It is reported whatever the server
        # was, with ``transport_dead``.
        transport_alive = alive or self._backend.is_alive()
        # Whether someone waits on this exchange: a request, or Update Status,
        # whose request is a plain poll (it is shown EXECUTING with no command
        # id, and any answer to a poll ends it).
        state = self._engine.state
        waited = bool(request) or (
            state.activity == Activity.EXECUTING and not state.command_id)
        request = request or {}
        if alive and self._refuse_other_build_answer(
                response, request, command_id, query_failed=waited):
            return
        if alive or not transport_alive or last_query_unreachable():
            self._note_foreign_tree(
                self._backend, response if alive else None,
                self._job_generation())
        if alive:
            # Mirrored into the cache with the event, in one step (see
            # ``_report``).
            self._report(ServerPolled(
                response=response,
                answers_start=request.get("request") in ("start", "resume"),
                answers_build=request.get("request") == "build",
                command_id=command_id,
            ), response=response)
        elif waited and transport_alive and not (last_query_unreachable() or last_query_closed()):
            # A user's request, or Update Status, reached a
            # server that accepted the connection and gave no usable answer,
            # typically a stall past the channel timeout while it finalizes a
            # run. A server that accepts is not known to be gone, so this is
            # the request failing, not the server being lost: end the
            # operation with an error and keep the server state, which the
            # next poll brings up to date (or reports lost, if it refuses).
            # Reporting ServerLost here used to blank a healthy server's
            # panel (server not running, no run shown) until the heartbeat
            # found it again.
            self._report(ErrorOccurred(
                error=_NO_ANSWER, source="query",
                answers_start=request.get("request") in ("start", "resume"),
                answers_build=request.get("request") == "build",
                answers_cancel=request.get("request") == "cancel_build",
                query_failed=True, command_id=command_id,
            ))
        elif (waited or not transport_alive
              or (self._engine.state.server == Server.RUNNING
                  and (last_query_unreachable() or last_query_closed()))):
            # The server could not be reached. A user-initiated query always
            # reports it: without that, ``Activity.EXECUTING`` never clears
            # and the modal hangs on its status message ("Deleting Remote
            # Data...", etc.) until its timeout.
            #
            # A background poll reports it only when the server had answered
            # before (``server`` is RUNNING) AND no connection could be opened
            # at all. A server that has not finished booting must not trip a
            # server-lost reset, so its silence stays quiet; nor may one that
            # accepted the connection and stalled past the channel timeout
            # (it does while finalizing a run), since it is alive and the
            # next poll on a fresh connection is answered. One that refuses
            # the connection is gone (it crashed, stopped itself on its idle
            # timeout, or was killed, or its host is down), and staying silent
            # left the panel showing a run in progress, or a build being
            # waited on, for as long as nobody pressed a button that sends a
            # request. Reporting it returns the server to UNKNOWN, whose
            # heartbeat poll picks the server up again once it answers.
            if not transport_alive:
                # The connection is lost, as the worker's own loss loses it:
                # a script check still running is abandoned with it.
                from . import force_field
                force_field.abandon_check("the connection was lost")
            self._report(ServerLost(
                answers_start=request.get("request") in ("start", "resume"),
                answers_build=request.get("request") == "build",
                unsent=bool(request) and last_query_unreachable(),
                transport_dead=not transport_alive,
                command_id=command_id,
            ))

    def _refuse_other_build_answer(
        self, response: dict, request: dict, command_id: int = 0,
        query_failed: bool = False,
    ) -> bool:
        """True when *response* came from a server of another build, which is
        then not taken for this connection's server.

        A native Connect and Start Server refuse such a server, but the status
        poll also finds one that appears later, or one left on an SSH or Docker
        solver host, and taken, it was shown running
        (erasing Start Server's refusal within a second) and every solve used
        its build. It is reported as no server, with the refusal as the error,
        once: the heartbeat goes on asking and stays quiet while nothing
        changes. A request someone waits on (*query_failed*, Update Status
        included) is answered with it every time.
        """
        if not isinstance(self._backend, BUILD_CHECKED_BACKEND_CLASSES):
            return False
        reason = self._backend.other_build_refusal(response)
        if not reason:
            return False
        state = self._engine.state
        # A stop under way is settled by its own report: an error set here by
        # a poll ahead of it would stand over the server it then ends.
        unsaid = state.server != Server.STOPPING and (
            state.server == Server.RUNNING or state.error != reason)
        if request or query_failed or unsaid:
            asked = request["request"] if request and "request" in request else ""
            self._report(ServerLost(
                answers_start=asked in ("start", "resume"),
                answers_build=asked == "build",
                command_id=command_id,
            ))
            self._report(ErrorOccurred(
                error=reason, source="query",
                answers_start=asked in ("start", "resume"),
                answers_build=asked == "build",
                answers_cancel=asked == "cancel_build",
                query_failed=query_failed, command_id=command_id,
            ))
        return True

    def _launch_device(self, device: str = "") -> str:
        """The Compute Device this launch runs on.

        What Start Server was given, else what the connection was made with.
        One reader, so the binary a launch resolves and the GPU token it writes
        cannot disagree about which device is in play.
        """
        from .connection import DEVICE_GPU

        return device or getattr(self._backend, "_device", DEVICE_GPU)

    def _remote_server_binary(
        self, directory: str, device: str = "", gpu_backend: str = ""
    ) -> str:
        """The server on the solver host this connection's selection names.

        Raises rather than falling back, which is the whole point: a selection
        that cannot be satisfied has to say so at Start Server, naming what the
        host holds, instead of launching another build and reporting success.
        The three refusals `remote_not_found_message` distinguishes are each
        something the artist can act on without changing the path.

        A HOST THAT COULD NOT BE LISTED IS NOT A HOST WITH NO BUILDS. Where the
        probe failed, its reason is what the artist needs, so it is raised
        instead of a refusal derived from an empty listing.
        """
        from . import remote_builds
        from .connection import (
            DEVICE_GPU,
            GPU_BACKEND_AUTO,
            remote_not_found_message,
            remote_path_field,
            remote_server_binary,
        )

        # THE SELECTION THE LAUNCH WAS GIVEN, falling back to the one the
        # connection was made with. The panel's remote rows are drawn only once
        # a connection is up, so the artist's answer arrives with Start Server;
        # reading the backend's connect-time copy alone would leave those rows
        # movable and inert, which is the silent substitution the whole device
        # mechanism exists to prevent.
        device = self._launch_device(device)
        gpu_backend = gpu_backend or getattr(
            self._backend, "_gpu_backend", GPU_BACKEND_AUTO
        )
        # THE ROOT THE LISTING WAS TAKEN UNDER, which is what its keys are
        # joined from. See `remote_builds.normalize_root`.
        directory = remote_builds.normalize_root(directory)
        listing = remote_builds.cached_builds()
        if not listing and remote_builds.probe_error():
            raise FileNotFoundError(remote_builds.probe_error())
        if not remote_builds.has_probed():
            raise FileNotFoundError(
                "The solver host's builds have not been listed on this "
                "connection yet; wait for the listing, or Refresh")
        found = remote_server_binary(directory, listing, device, gpu_backend)
        if found is None:
            raise FileNotFoundError(
                remote_not_found_message(
                    directory, listing, device, gpu_backend,
                    remote_path_field(self._backend))
            )
        return found

    def _do_launch_server(
        self,
        cuda_device: int = -1,
        cuda_device_uuid: str = "",
        device: str = "",
        gpu_backend: str = "",
        idle_timeout: int | None = None,
    ) -> None:
        # BOUND ONCE, for the reason `_do_stop_server` states: a disconnect
        # runs on the main thread and can clear `self._backend` while this
        # method is inside its startup wait loop.
        backend = self._backend
        if not backend:
            return

        # THE THREE NATIVES SPAWN A CHILD PROCESS instead of writing a launch
        # script, because there is no shell on the other side of them. Their
        # launch is one path rather than three: the differences are the name in
        # the message and whether a GPU can be named at all.
        if backend.backend_type in NATIVE_BACKENDS:
            # A NATIVE LAUNCH TAKES NO DEVICE FROM HERE. Its device was settled
            # when the connection was made, because connecting itself refuses a
            # root that holds no build for it, and the backend keeps that answer
            # so a Stop/Start cycle makes the same choice.
            self._launch_native_server(
                backend, cuda_device, cuda_device_uuid, idle_timeout
            )
            return

        port = backend.server_port
        directory = backend.current_directory

        # The published port again, since a container recreated after Connect may
        # publish another. Over SSH only: Docker (Local) has no host shell.
        if backend.backend_type == "ssh" and backend.container:
            from .backends import _require_published_port_over_ssh
            _require_published_port_over_ssh(backend, backend.container, port)

        # Paths constructed here are sent to a Linux remote over SSH/Docker
        # (this branch never runs for a native backend, see the early
        # return above).
        # Use posixpath so a Windows client doesn't emit backslashes into
        # the shell commands.
        server_log = posixpath.join(directory, "server.log")
        progress_file = posixpath.join(directory, "progress.log")

        # Clear progress.log
        backend.exec_command(remote_shell.remove_file(progress_file), shell=True)

        # ppf-cts-server defaults to binding 127.0.0.1. That is what we want
        # for SSH (Direct): paramiko's direct-tcpip channel terminates at the
        # remote's loopback. Inside a container, however,
        # docker -p HOST:CONTAINER forwards traffic to the container's
        # external interface (eth0), not loopback, so we must bind
        # 0.0.0.0 there.
        in_container = bool(getattr(backend, "_container", ""))

        # The Rust ppf-cts-server binary writes ``progress.log`` markers
        # (SERVER_STARTING / SERVER_READY) and serves the same wire
        # protocol the addon speaks; build it with
        # ``cargo build --release -p ppf-cts-server``.
        # An environment assignment in front of the binary is how the GPU
        # choice is delivered to a server started through a shell. It is
        # applied on the solver host, so the index is that host's, which is
        # also where the panel's device list was enumerated.
        #
        # WHICH BUILD DIRECTORY, ASKED OF THE LISTING THE SOLVER HOST GAVE,
        # rather than spelled here. Naming one path would be two defects at
        # once: the artist's Compute Device would reach nothing on a remote
        # connection, and a solver host holding a DISTRIBUTION could not be
        # launched at all, since `build-linux-native/bundle.sh` ships
        # `target/<backend>/release` and no `target/release`.
        rust_bin = self._remote_server_binary(directory, device, gpu_backend)
        # The selection the server is from now held to (``other_build_refusal``),
        # and a server already there is judged by it before one is launched
        # beside it: the port is its, so a launch could only fail.
        is_remote = isinstance(backend, REMOTE_BACKEND_CLASSES)
        if is_remote:
            backend._device = self._launch_device(device)
            backend._gpu_backend = gpu_backend or backend._gpu_backend
        if is_remote and self._project_name:
            response, alive = backend.query(
                {}, self._project_name, self._chunk_size)
            if alive:
                reason = backend.other_build_refusal(response)
                if reason:
                    raise RuntimeError(reason)
                console.write(describe_launch(cuda_device, False, cuda_device_uuid))
                self._report(ServerLaunched())
                return
        # A CPU RUN NAMES NO GPU, and dropping the selection here is not tidiness.
        # `CUDA_VISIBLE_DEVICES` in front of a binary with no CUDA in it changes
        # nothing about the run, and `describe_launch` would then write a console
        # line naming a GPU the solve is not on, which is a record of something
        # that did not happen. The panel already hides the picker for a CPU
        # device; this is the same answer where it is applied.
        from .connection import DEVICE_CPU

        on_cpu = self._launch_device(device) == DEVICE_CPU
        gpu_index = AUTOMATIC if on_cpu else cuda_device
        gpu_uuid = "" if on_cpu else cuda_device_uuid
        from .connection import idle_timeout_args

        server_args = (
            (["--host", "0.0.0.0"] if in_container else [])
            + ["--port", str(port)]
            + idle_timeout_args(idle_timeout)
        )

        # Activate the project venv so the build worker subprocess
        # (spawned by ppf-cts-server) resolves `python3` to one with the
        # runtime deps (cbor2 / psutil). Without this, a non-login SSH
        # shell falls through to the system python, which lacks them and
        # the build fails with a ModuleNotFoundError. The `_ppf_cts_py`
        # cdylib itself is not installed into the venv; `frontend` loads
        # it directly from `target/<profile>/`.
        # Convention: $HOME/.local/share/ppf-cts/venv.
        # Falls through silently when the venv is absent (Docker /
        # win-native paths use embedded Python set up differently).
        venv_activate = '"$HOME/.local/share/ppf-cts/venv/bin/activate"'
        activate_clause = (
            f'[ -f {venv_activate} ] && source {venv_activate}; '
        )
        # THE BUILD DIRECTORY IS NAMED, NOT ONLY THE BINARY, and leaving it out
        # is the split `_apply_target_dir` prevents on the native path. A run
        # takes three things out of a build directory, and the server binary is
        # one: the build worker's Python loads the cdylib from whichever target
        # directory `frontend._target_dirs` finds first, and `frontend`
        # then writes THAT directory into the session's `command.sh` as
        # `SOLVER_PATH`. Launching `target/cpu/release/ppf-cts-server` without
        # naming its target directory therefore starts the CPU server and runs
        # the solve on whatever `<root>/target` holds, with nothing anywhere
        # reporting the split, because each binary answers `--backend` honestly
        # about itself and neither is asked about the other.
        #
        # Every path in the script is one quoted shell word
        # (`remote_shell.server_launch_script`), so a solver root holding a
        # space, a `$` or a quote reaches the server as typed.
        script = remote_shell.server_launch_script(
            directory=directory,
            server_binary=rust_bin,
            server_args=server_args,
            target_dir=remote_target_dir(rust_bin),
            env_prefix=shell_prefix(gpu_index, gpu_uuid),
            activate_clause=activate_clause,
            server_log=server_log,
        )
        # Passed to the shell, not written to a file: one path in /tmp is every
        # user's and every client's on the solver host, and what ran from it
        # could be another's.
        result = backend.exec_command(f"bash -c {shlex.quote(script)}", shell=True)
        if result["exit_code"] != 0:
            raise FileNotFoundError("Failed to launch server")
        console.write(describe_launch(gpu_index, True, gpu_uuid, on_cpu))

        # Monitor startup. We keep looping until the client can actually
        # reach the server through whatever transport the backend uses
        # (direct-tcpip over SSH, docker-proxy, etc.). ``SERVER_READY`` in
        # progress.log only confirms that the server's own ``bind()`` call
        # returned; it says nothing about host-side port forwarding. In
        # setups where the docker port binding is misconfigured, the old
        # break-on-SERVER_READY path would dispatch ServerLaunched even
        # though no subsequent client query could reach the server — the
        # Start Server button would silently flip from "Server Starting..."
        # to a greyed-out "Start Server" (because is_server_running
        # is True) while the connection was actually broken.
        # The server is running from here on. A wait that ends in an error
        # (the port is taken by another, the client cannot reach it, the
        # startup log names a failure) leaves it running with nothing in the
        # panel to say so, and the next Start Server then dies on its port.
        # The native launch ends what it started; so does this one, for the
        # connection the launch was for (a Disconnect and a new Connect in
        # the wait attach to the port, and ending it ends their server).
        launch_gen = self._running_job.gen
        try:
            max_wait = 16
            start = time.time()
            last_lines = 0
            ready_marker_seen = False
            while True:
                elapsed = time.time() - start
                result = backend.exec_command(
                    remote_shell.read_file(progress_file), shell=True,
                )
                lines = result.get("stdout", [])
                if len(lines) > last_lines:
                    last_lines = len(lines)
                    for line in lines:
                        if "ERROR" in line.upper() or "FAILED" in line.upper():
                            raise RuntimeError(f"Server startup failed: {line}")
                    if lines and "SERVER_READY" in lines[-1]:
                        ready_marker_seen = True

                # A failed bind (port already taken) is written to server.log,
                # not progress.log, so SERVER_READY never appears and the loop
                # would otherwise burn the full max_wait and report a generic
                # timeout that leaves the user guessing. Detect the "port in
                # use" case and fail fast, naming the port: on a shared host the
                # holder is usually a stale ppf-cts-server or a Docker container
                # publishing the same port (`-p PORT:PORT`, whose docker-proxy
                # binds the host port even with nothing live inside).
                if not ready_marker_seen:
                    log_tail = backend.exec_command(
                        remote_shell.tail_file(server_log), shell=True,
                    )
                    tail_text = "\n".join(log_tail.get("stdout", []))
                    if "Address already in use" in tail_text or "os error 98" in tail_text:
                        raise _PortInUseError(
                            f"Server port {port} is already in use on the remote "
                            "host, so ppf-cts-server could not bind it. Press Force "
                            "Terminate Process to end a stale ppf-cts-server there, stop "
                            "whatever else holds the port (a Docker container "
                            f"publishing it with `-p {port}:{port}`), or choose a "
                            f"different server port.\n{tail_text}"
                        )

                if elapsed > max_wait:
                    log_result = backend.exec_command(
                        remote_shell.tail_file(server_log, quiet=False), shell=True,
                    )
                    details = "\n".join(log_result.get("stdout", []))
                    if ready_marker_seen:
                        raise ConnectionError(
                            "Server reached SERVER_READY but the client cannot "
                            "reach it. Check that the server port is forwarded "
                            f"to the client (e.g. `docker run -p {port}:{port}`).\n"
                            f"{details}"
                        )
                    raise TimeoutError(f"Server startup timed out.\n{details}")

                # Only try querying after SERVER_READY — before that the
                # listener isn't up yet and every query is guaranteed to fail.
                if ready_marker_seen and self._project_name:
                    response, alive = backend.query(
                        {}, self._project_name, self._chunk_size,
                    )
                    if alive:
                        break

                time.sleep(1)
        except _PortInUseError:
            # The port's holder is not the server this launch started (that
            # one failed to bind and ended): ending "the server on the port"
            # here ended another's, a healthy one that may be mid-run. The
            # error says to press Force Terminate Process if that is what is wanted.
            raise
        except BaseException:
            self._end_failed_remote_launch(backend, launch_gen, port, in_container)
            raise

        self._report(ServerLaunched())

    def _end_failed_remote_launch(self, backend, launch_gen, port, in_container) -> None:
        """End the server a remote launch started when its startup wait failed,
        for the connection the launch was for only: a Disconnect and a new
        Connect in the wait attach to the port, and ending it ends their
        server. Its own failure is written to the console; the launch's error
        is the one raised."""
        with self._io_lock:
            still_ours = (launch_gen == self._conn_gen
                          and self._backend is backend)
        if not still_ours:
            return
        try:
            kill_remote_server(
                backend.exec_command,
                where="the container" if in_container else "the solver host",
                port=port,
            )
        except Exception as cleanup_error:  # noqa: BLE001 - the launch's own error is the one raised
            console.write(f"Cleanup of the failed launch also failed: {cleanup_error}")

    def _launch_native_server(
        self,
        # TAKEN FROM THE CALLER, never re-read. `_do_launch_server` bound it
        # once for the whole launch, and re-reading `self._backend` here would
        # reopen the window that binding closed: a disconnect runs on the main
        # thread and can clear the attribute while this helper is inside its
        # readiness wait.
        backend,
        cuda_device: int = -1,
        cuda_device_uuid: str = "",
        idle_timeout: int | None = None,
    ) -> None:
        """Start the server a native backend owns, and wait for it to answer.

        A FAILURE AFTER A SUCCESSFUL SPAWN STOPS WHAT IT STARTED. Otherwise a
        server that came up and then failed its readiness wait would be left
        holding the port, and the next Connect would meet a squatter it did not
        start rather than the error that actually happened.
        """
        kind = backend.backend_type
        label = NATIVE_BACKENDS[kind]
        launched = False
        try:
            if kind == "mac_native":
                # No device selection accompanies it: the Metal backend opens
                # the system default device and offers no way to name another,
                # so there is nothing for a device argument to carry.
                launched = backend.start_server(idle_timeout)
            else:
                launched = backend.start_server(cuda_device, cuda_device_uuid, idle_timeout)
            self._wait_for_native_server(backend, label)
        except Exception as e:
            cleanup_error = None
            # Only the connection this launch was for is cleaned up after: a
            # Disconnect and a new Connect in the wait attach to the port, and
            # the stop of the old backend ends whatever listens on it, which
            # is then the new connection's server.
            with self._io_lock:
                still_ours = (self._running_job.gen == self._conn_gen
                              and self._backend is backend)
            if launched and still_ours:
                try:
                    backend.stop_server()
                except Exception as stop_error:
                    cleanup_error = stop_error
            detail = str(e)
            if cleanup_error is not None:
                detail += f" Cleanup also failed: {cleanup_error}"
            self._report(ErrorOccurred(
                error=f"Failed to start server: {detail}",
                source="launch_server", ends_launch=True,
            ))
            return
        from .connection import DEVICE_CPU

        on_cpu = backend._device == DEVICE_CPU
        if kind == "mac_native" and not (on_cpu and launched):
            console.write(
                "Solver server started on the system default Metal device."
                if launched else
                "Solver server: attached to one that was already running, so "
                "it keeps the Metal device it started with."
            )
        else:
            console.write(describe_launch(
                cuda_device, launched, cuda_device_uuid, on_cpu))
        self._report(ServerLaunched())

    def _wait_for_native_server(
        self,
        # TAKEN FROM THE CALLER, for the reason the launch path states: this
        # is the LONGEST window of the three, a readiness loop that polls
        # until a deadline, and it re-read `self._backend` on every pass.
        backend,
        label: str,
        timeout: float = 16.0,
    ) -> None:
        """Wait until a native child on this machine answers the solver protocol.

        ONE WAITER FOR THE THREE NATIVES, because what is waited for is
        identical: a child process the add-on spawned, on a loopback port, that
        answers the protocol once it is ready and whose exit is the one thing
        that can end the wait early. Only *label* differs, and it appears in the
        two messages the artist reads.

        A CHILD THAT EXITS IS REPORTED AS AN EXIT rather than waited out, so a
        server that cannot start says so in a second instead of at the timeout,
        with the code it exited with and where to read why.
        """
        from .connection import _probe_ppf_cts_server

        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            if _probe_ppf_cts_server(
                backend.server_port, timeout=min(0.5, remaining)
            ):
                return
            process = getattr(backend, "_process", None)
            if process is not None:
                returncode = process.poll()
                if returncode is not None:
                    raise RuntimeError(
                        f"{label} server exited with code {returncode} before "
                        "becoming ready. Check server.log."
                    )
            time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))
        raise TimeoutError(
            f"{label} server did not become ready within {timeout:g} seconds. "
            "Check server.log."
        )

    def _keep_kill_report(self, report: KillReport | None) -> None:
        """Hold what a stop or kill found, unless a disconnect overtook it."""
        with self._io_lock:
            if self._running_job.gen in (None, self._conn_gen):
                self.last_kill_report = report

    def _report_failed_kill(self, report: KillReport | None) -> bool:
        """Report a kill that could not tell, or left the server running, and
        say so: the stop is then not claimed, and the next poll finds out."""
        if report is None or (report.checked and not report.survivors
                              and not report.error):
            return False
        self._report(ErrorOccurred(
            error=f"Stop Server: {report.describe()}", source="stop_server",
            ends_stop=True))
        return True

    def _do_stop_server(self) -> None:
        # BOUND ONCE, THEN USED, because `self._backend` can be cleared by
        # ANOTHER THREAD while this runs. `DoDisconnect` calls
        # `_do_disconnect` directly on Blender's main thread rather than
        # queueing it on the I/O worker, so a disconnect lands mid-stop: the
        # guard above passes, the wait loop below then re-reads the attribute
        # and raises `'NoneType' object has no attribute 'query'`, which the
        # worker turns into a panel error naming this method. Measured:
        # "Disconnected." and "[_do_stop_server] 'NoneType' object has no
        # attribute 'query'" one second apart.
        #
        # Acting on the backend this stop was DISPATCHED for is also the right
        # answer rather than merely a safe one: it is the server the user asked
        # to stop, and a transport that has since closed reports a transport
        # failure, which is a true statement, instead of an AttributeError.
        backend = self._backend
        # What an earlier stop found is no report of this one: the Force
        # Terminate operator reads the report once this stop settles.
        self._keep_kill_report(None)
        if not backend:
            return
        # The cache is keyed off "what the server last said." Once
        # the server is gone, every cached field (data="READY",
        # frame=N, scene_info, ...) is stale. Leaving them around
        # makes the UI display a Scene Info collapsible and a frame
        # count for a server that no longer holds that state — and,
        # if the user clicks Start again, those stale fields keep
        # showing until a fresh ServerPolled lands.
        # The native backends own the server subprocess directly; their
        # stop_server() handles termination and waiting. SSH/Docker backends
        # drive the same shape via exec_command in their own stop_server
        # overrides.
        #
        # Either branch leaves what it did in ``last_kill_report``, which the
        # Force Terminate Process operator reads once the stop settles; Stop Server on
        # Remote ignores it.
        if backend.backend_type in NATIVE_BACKENDS:
            report = backend.stop_server()
            self._keep_kill_report(report)
            self._response_cache.clear()
            if not self._report_failed_kill(report):
                self._report(ServerStopped())
            return
        # SSH / Docker remote: ``kill_remote_server`` ends the Rust server
        # serving THIS backend's port, through the backend's exec_command,
        # which reaches the host or the container. It is scoped to the port
        # rather than to the process name because a solver host can be
        # shared, and a name-wide sweep would end other people's servers.
        container = getattr(backend, "container", "") or ""
        report = kill_remote_server(
            backend.exec_command,
            where=f"container {container}" if container else "the solver host",
            port=backend.server_port,
        )
        self._keep_kill_report(report)
        if report is not None and not report.checked and not backend.is_alive():
            # The transport itself is gone: the kill never reached the host,
            # and an error that ended the stop left the panel connected over
            # a closed link with nothing polling. The worker takes a raise
            # over a dead transport as the connection lost.
            raise ConnectionError(f"Stop Server: {report.describe()}")
        if self._report_failed_kill(report):
            # An unanswered query is no proof the server died: the link may
            # be what failed.
            self._response_cache.clear()
            return
        # Wait for the server to actually stop.
        alive = True
        for _ in range(5):
            _response, alive = backend.query(
                {}, self._project_name or "", self._chunk_size
            )
            if not alive:
                break
            time.sleep(0.25)
        self._response_cache.clear()
        if alive:
            # Still answering after the grace period. ServerStopped is
            # dispatched anyway so the panel is not left wedged mid-stop, and
            # the next background poll will find the server and correct the
            # state; what must not happen is that the user is told the stop
            # worked when the only evidence available says it did not.
            self._report(ErrorOccurred(
                error=(
                    "Stop Server: the solver is still answering on port "
                    f"{backend.server_port}. Check that the process is "
                    f"reachable from the container or host the add-on is "
                    f"driving."
                ),
                source="stop_server", ends_stop=True,
            ))
        self._report(ServerStopped())

    def _do_send_data(self, remote_path: str, data: bytes, command_id: int = 0) -> None:
        if not self._backend or not self._project_name:
            return

        def progress_cb(p, t):
            self._report(ProgressUpdated(progress=p, traffic=t))

        def interrupt_cb():
            return self._job_interrupted()

        self._backend.send_data(
            remote_path, data, self._project_name,
            chunk_size=self._chunk_size,
            progress_cb=progress_cb, interrupt_cb=interrupt_cb,
        )
        self._report(SendDataComplete(command_id=command_id))

    def _do_upload_atomic(self, project_root: str, data: bytes, param: bytes,
                          data_hash: str, param_hash: str,
                          upload_id: int = 0) -> None:
        """Atomic combined upload of (data.pickle, param.pickle).

        On success dispatches ``UploadPipelineComplete`` so the transition
        can move from SENDING straight into BUILDING. Errors are routed
        via ``ErrorOccurred`` the same way ``_safe_run`` handles
        transport-level failures. ``param_hash`` rides along on the
        wire so the server can store it next to the pickles and echo
        it on every status response.
        """
        if not self._backend or not self._project_name:
            return

        def progress_cb(p, t):
            self._report(ProgressUpdated(progress=p, traffic=t))

        def interrupt_cb():
            return self._job_interrupted()

        self._backend.upload_atomic(
            project_root, data, param, self._project_name,
            data_hash=data_hash, param_hash=param_hash,
            chunk_size=self._chunk_size,
            progress_cb=progress_cb, interrupt_cb=interrupt_cb,
        )
        self._report(UploadPipelineComplete(upload_id=upload_id))

    def _do_receive_data(self, remote_path: str, command_id: int = 0) -> None:
        if not self._backend or not self._project_name:
            return

        def progress_cb(p, t):
            self._report(ProgressUpdated(progress=p, traffic=t))

        def interrupt_cb():
            return self._job_interrupted()

        data = self._backend.receive_data(
            remote_path, self._project_name,
            chunk_size=self._chunk_size,
            progress_cb=progress_cb, interrupt_cb=interrupt_cb,
        )
        # A download a disconnect overtook answers for no command of the
        # connection that is open now: kept, the next connection's reader took
        # it for its own file when its own download failed.
        with self._io_lock:
            if self._running_job.gen not in (None, self._conn_gen):
                return
            with self._data_lock:
                self._received_data = data
        self._report(ReceiveDataComplete(data=data, command_id=command_id))

    def _receive_fetch(self, path: str, interrupt_cb=None, progress_cb=None) -> bytes:
        """Download one file of a fetch, counting each part as it arrives.

        The bar moves only with the frame files, so a map or a Fluid
        Simulator file that took long over a slow link left it standing, and
        the watchdog failed a fetch whose bytes were still arriving.
        """
        def arrived(p, t):
            self.fetch_beats += 1
            if progress_cb:
                progress_cb(p, t)

        return self._backend.receive_data(
            path, self._project_name, chunk_size=self._chunk_size,
            progress_cb=arrived, interrupt_cb=interrupt_cb)

    def _count_remote_frames(self, root: str) -> int:
        """Discover the max frame index from vert_*.bin files on the remote.

        Returns the highest N found in vert_N.bin, which matches the
        server's ``frame`` field semantics (max frame index, not file count).
        vert_0.bin is the rest pose and is excluded from the count.
        """
        if not self._backend or not self._project_name:
            return 0
        # The native backends read the output directory off THIS machine,
        # so glob it rather than shelling out. On Windows the shell-out
        # below is not merely slower but wrong: cmd.exe has no `ls`, so it
        # exits non-zero and this returns 0 frames, which the caller cannot
        # tell apart from a solve that produced none. The fetch then
        # applies nothing, no mesh cache is attached, and the failure
        # surfaces far from its cause. Globbing is also the cheaper of the
        # two on POSIX, where it is what the shell would have done anyway,
        # which is why the other two natives take this branch as well.
        if self._backend.backend_type in NATIVE_BACKENDS:
            import glob
            output_dir = os.path.join(root, "session", "output")
            names = [
                os.path.basename(p)
                for p in glob.glob(os.path.join(output_dir, "vert_*.bin"))
            ]
        else:
            output_dir = posixpath.join(root, "session", "output")
            result = self._backend.exec_command(
                remote_shell.list_frames(output_dir),
                shell=True,
            )
            if result["exit_code"] != 0:
                # Not "no frames": the listing itself failed (the channel,
                # the shell). Read as none, a Fetch All completed with
                # zero frames.
                raise RuntimeError(
                    f"listing the frames of {output_dir} failed "
                    f"(exit {result['exit_code']}): "
                    + " ".join(result["stderr"]).strip()
                )
            names = [line.strip().rsplit("/", 1)[-1] for line in result["stdout"]]
        max_frame = 0
        for name in names:
            if name.startswith("vert_") and name.endswith(".bin"):
                try:
                    idx = int(name[5:-4])
                    if idx > max_frame:
                        max_frame = idx
                except ValueError:
                    continue
        return max_frame

    def _drop_stale_session_artifacts(self, epoch: int | None = None) -> int | None:
        """Drop the cached session artifacts when they describe an earlier upload.

        ``_anim_map``, ``_anim_surface_map`` and
        ``_anim_statistics_manifest`` are downloaded once and reused for
        every frame of a fetch, which is what keeps a live run from
        re-reading them on each poll. They describe ONE uploaded dataset,
        though: a scene whose group set changed produces frames with a
        different object set, and ``decode_frame`` rejects those against
        the previous manifest ("statistics frame object count does not
        match manifest"), so every frame of the new run is dropped.

        Clearing them at the transitions that rebuild a session is what
        the fetch path already does (``DoResetAnimationBuffer``), but
        Transfer and Run emit ``DoClearAnimation``, which drops the queued
        frames and the counters and leaves these three in place. Rather
        than adding this to the list of places that must remember, bind
        the artifacts to the upload they came from: the server mints a
        fresh ``upload_id`` for each upload and echoes it on every status
        response, so any path that lands a new dataset invalidates them,
        including one another client initiated.

        Called at both fetch entry points, before anything reads them.

        The animation is dropped as a clear drops it: the epoch moves on, so
        the frame the pump is part way through writing, drawn against the
        earlier upload, is abandoned rather than finished and recorded
        fetched. A frame job hands in the epoch it was queued under
        (``epoch``) and gets back the one it holds from here: the new one
        when nothing else had moved the animation on since it was queued,
        since it is the job that dropped it, and its own otherwise, so a
        clear in between still ends it.

        The queued frames go with them, under the one lock, because a frame
        was fetched against these artifacts and cannot be applied against
        the next set: ``take_one_animation_frame`` hands the map to the
        main thread, and a frame drawn while the map is empty applies to
        no object at all and writes no PC2, silently. Every other place
        that drops the artifacts (``DoResetAnimationBuffer``,
        ``_do_disconnect``) clears the queue in the same breath for the
        same reason. Both callers set the counters after this returns, so
        zeroing them here cannot race a fetch already in progress.
        """
        upload_id = str(self._response_cache.get("upload_id", "") or "")
        with self._anim_lock:
            # An answer naming no upload (an error-only answer: a busy server's
            # refusal, a scene error) says nothing of which upload the frames
            # come from: read as a new upload, it dropped the artifacts and the
            # frame being applied mid-fetch, and the next answer naming the
            # upload dropped them again.
            if not upload_id or self._anim_upload_id == upload_id:
                return epoch
            current = epoch is not None and epoch == self._anim_epoch
            self._anim_epoch += 1
            if current:
                if len(self._epoch_carried) >= 16:
                    self._epoch_carried.pop(next(iter(self._epoch_carried)))
                self._epoch_carried[epoch] = self._anim_epoch
            self._anim_upload_id = upload_id
            self._anim_map = {}
            self._anim_surface_map = {}
            self._anim_display_pin_map = {}
            self._anim_statistics_manifest = None
            self._anim_statistics_zero_generation = None
            self._anim_fluid_scene = None
            self._anim_fluid_surfaces = None
            self._anim_frames.clear()
            self._drop_staged_fluid()
            self._anim_total = 0
            self._anim_applied = 0
            return self._anim_epoch if current else epoch

    def _ensure_anim_map(self, root: str) -> None:
        """Download animation map if not already loaded. No event dispatched."""
        with self._anim_lock:
            if self._anim_map:
                return
        if not self._backend or not self._project_name:
            return
        map_path = _server_join(self._backend, root, "session", "map.pickle")
        map_data = self._receive_fetch(map_path)
        # CBOR, as ``frontend/_scene_.py:export_fixed`` writes it. These bytes
        # come from the server, so they are never unpickled: unpickling runs
        # whatever code the sender put in them.
        anim_map = _decode_vertex_map_cbor(map_data)

        # The session carries a surface map only when it has a tetrahedralized
        # object (``export_fixed``): "File not found" is the one answer that
        # means there is none, as the server words it over TCP and as the
        # direct-disk read words it (``backends._receive_via_disk``, which
        # names the path); any other failure is an error.
        surface_map = {}
        smap_path = _server_join(self._backend, root, "session", "surface_map.pickle")
        try:
            smap_data = self._receive_fetch(smap_path)
        except Exception as e:
            if str(e) not in ("Server error: File not found",
                              f"File not found: {smap_path}"):
                raise RuntimeError(
                    f"surface_map.pickle could not be read from the session: {e}"
                ) from e
            smap_data = None
        if smap_data is not None:
            payload = _decode_surface_map_cbor(smap_data)
            # Require wire format v2: {"version": 2, "maps": {uuid: (tri_indices, coefs, surf_tri)}}.
            # Anything else is rejected so the client cannot apply the wrong reconstruction math.
            if (
                isinstance(payload, dict)
                and payload.get("version") == 2
                and isinstance(payload.get("maps"), dict)
            ):
                surface_map = payload["maps"]
            else:
                raise RuntimeError(
                    "surface_map.pickle has unsupported format (expected v2 "
                    "frame-embedding envelope); the session needs to be re-baked."
                )

        # Every session this frontend exports carries a display-pin map, empty
        # when it has no exact SOLID pin, so a map that cannot be read is an
        # error to report rather than a feature the session lacks.
        dpin_path = _server_join(
            self._backend, root, "session", "display_pin_map.pickle",
        )
        try:
            dpin_data = self._receive_fetch(dpin_path)
        except Exception as e:
            raise RuntimeError(
                "display_pin_map.pickle could not be read from the session; a "
                f"session built before display pins must be transferred again ({e})"
            ) from e
        display_pins = _decode_display_pin_map_cbor(dpin_data)
        display_pin_map = display_pins if display_pins["blocks"] else {}

        with self._anim_lock:
            self._anim_map = anim_map
            self._anim_surface_map = surface_map
            self._anim_display_pin_map = display_pin_map

    def _receive_scene_file(self, root: str, *name: str) -> bytes | None:
        """The file *name*, by its parts, of the session's ``bin`` folder, or None where the
        session has none."""
        path = _server_join(self._backend, root, "session", "bin", *name)
        try:
            return self._receive_fetch(path)
        except Exception as e:
            # As for surface_map.pickle: this one answer means there is none.
            if str(e) not in ("Server error: File not found",
                              f"File not found: {path}"):
                raise RuntimeError(
                    f"{name[-1]} could not be read from the session: {e}"
                ) from e
            return None

    def _ensure_fluid_surfaces(self, root: str, scene: bytes, fetched: list[int], epoch: int):
        """What blocks the air of the simulators *scene* lists, likewise."""
        from . import fluid_surface

        with self._anim_lock:
            if self._anim_fluid_surfaces is not None:
                return self._anim_fluid_surfaces
        found = fluid_surface.collect(
            scene, lambda *name: self._receive_scene_file(root, *name))
        with self._anim_lock:
            if not self._fetch_context_moved(fetched, epoch):
                self._anim_fluid_surfaces = found
        return found

    def _ensure_fluid_scene(self, root: str, fetched: list[int], epoch: int) -> bytes:
        """The session's ``fluid_sim.toml``, or b"" when the uploaded scene
        has no Fluid Simulator; downloaded once per upload. A job whose frames
        are no longer wanted does not record what it read."""
        with self._anim_lock:
            if self._anim_fluid_scene is not None:
                return self._anim_fluid_scene
        blob = self._receive_scene_file(root, "fluid_sim", "fluid_sim.toml") or b""
        with self._anim_lock:
            if not self._fetch_context_moved(fetched, epoch):
                self._anim_fluid_scene = blob
        return blob

    def _stage_fluid_frame(self, root: str, frame: int, scene: bytes, epoch: int,
                           interrupt_cb, surfaces=None, vert=None):
        """Download the air of *frame* and write its files on this thread; the
        solver writes it before the frame's vertices, so a missing one is an
        error."""
        from . import fluid_cache
        if self._fluid_target is None:
            raise RuntimeError("no folder was chosen for the Fluid Simulator's frames")
        path = _server_join(self._backend, root, "session", "output", f"fluid_{frame}.bin")
        try:
            blob = self._receive_fetch(path, interrupt_cb)
        except Exception as e:
            raise RuntimeError(
                f"fluid_{frame}.bin of the Fluid Simulator could not be read: {e}") from e
        return fluid_cache.stage(
            self._fluid_target, frame, epoch, scene, blob, surfaces, vert)

    def _do_fetch_map(self, root: str, fetch_id: int = 0,
                      epoch: int | None = None) -> None:
        """Download map and dispatch FetchMapComplete. Guarantees a
        terminal event (FetchMapComplete on success, FetchFailed on
        precondition miss or exception) so state never hangs in
        FETCHING. Each names the Fetch All ``fetch_id``."""
        try:
            if not self._backend:
                self._report(FetchFailed(
                    reason="fetch map: no backend", fetch_id=fetch_id))
                return
            if not self._project_name:
                self._report(FetchFailed(
                    reason="fetch map: no project", fetch_id=fetch_id))
                return
            self._drop_stale_session_artifacts(epoch)
            self._ensure_anim_map(root)
            with self._anim_lock:
                anim_map = self._anim_map
                surface_map = self._anim_surface_map
            self._report(FetchMapComplete(
                map_data=anim_map, surface_map=surface_map, fetch_id=fetch_id,
            ))
        except Exception as e:
            console.write(f"_do_fetch_map failed: {e}")
            self._report(FetchFailed(
                reason=f"fetch map: {e}", fetch_id=fetch_id))

    def _do_fetch_frames(
        self, root: str, frame_count: int, fetched: list[int], only_latest: bool,
        fetch_id: int = 0, epoch: int | None = None,
    ) -> None:
        """Download the frame range. Guarantees a terminal event on every
        path (FetchComplete on success, FetchFailed on precondition miss
        or exception) for a Fetch All, naming it by ``fetch_id``; a live
        fetch (``only_latest``) dispatches none. Counter reset
        (_anim_total/_applied/_frames) now happens via
        DoResetAnimationBuffer, not here.

        ``epoch`` is the animation epoch the job was queued under (the
        present one when not given). A fetch is dropped once it has moved
        on: a Transfer, an Abort or a Terminate clears the animation without
        replacing ``fetched``, and the final live fetch of a run, still
        downloading when Transfer was clicked, queued the old run's frame
        for the pump after the Transfer had dropped the animation. A Fetch
        All is no different: the watchdog, or an apply that raised, ends it
        with ``FetchFailed``, which clears the animation and raises no
        interrupt, and the loop went on queuing its frames for the pump
        after the clear, then for one after a Transfer accepted meanwhile;
        a frame whose download finished as an Abort landed was queued after
        the Abort's clear the same way.
        """
        if epoch is None:
            epoch = self.animation_epoch
        try:
            if not self._backend:
                if not only_latest:
                    self._report(FetchFailed(
                        reason="fetch frames: no backend", fetch_id=fetch_id))
                return
            if not self._project_name:
                if not only_latest:
                    self._report(FetchFailed(
                        reason="fetch frames: no project", fetch_id=fetch_id))
                return
            if not only_latest:
                # Always discover actual file count for Fetch All — the
                # status response "frame" field may lag behind the
                # actual output files.
                discovered = self._count_remote_frames(root)
                if discovered > 0:
                    frame_count = discovered
            elif frame_count < 1:
                frame_count = self._count_remote_frames(root)
            if frame_count < 1:
                if not only_latest:
                    self._report(FetchComplete(
                        total_frames=0, fetch_id=fetch_id))
                return
            if (only_latest and is_sim_running_from_response(
                    self._response_cache.last_response)):
                # Not once the run has ended: the fetch its last answer
                # asks for is the one that brings the final frame.
                with self._anim_lock:
                    # A fetch of a context that has moved on (a Transfer, an
                    # Abort or a clear since it was queued) is not kept: sent
                    # later with the present context, it brought the old
                    # run's latest frame into the new animation.
                    if self._fetch_context_moved(fetched, epoch):
                        return
                    behind = self._applying or bool(self._anim_frames)
                    if behind:
                        # Kept, newest request over an older one, and sent
                        # by set_applying the moment the apply is through.
                        self._live_fetch_waiting = (root, frame_count)
                if behind:
                    return

            epoch = self._drop_stale_session_artifacts(epoch)
            self._ensure_anim_map(root)
            if self._anim_statistics_manifest is None:
                manifest_path = _server_join(
                    self._backend,
                    root,
                    "session",
                    "output",
                    "statistics_manifest.cbor",
                )
                try:
                    statistics_manifest = self._receive_fetch(manifest_path)
                except Exception as exc:
                    # Sessions produced before timeline statistics remain
                    # fetchable. Their panel reports that a rerun is required.
                    # "File not found" is the one answer that means there is
                    # none (as for surface_map.pickle). Any other failure (a
                    # timeout, a dropped channel) is an error: read as none, it
                    # turned statistics off for the rest of the upload.
                    if str(exc) not in ("Server error: File not found",
                                        f"File not found: {manifest_path}"):
                        raise RuntimeError(
                            "statistics_manifest.cbor could not be read from "
                            f"the session: {exc}") from exc
                    console.write(
                        "statistics manifest unavailable; this session must be "
                        f"rerun for timeline statistics ({exc})"
                    )
                    statistics_manifest = b""
                with self._anim_lock:
                    if self._fetch_context_moved(fetched, epoch):
                        if not only_latest:
                            self._report(FetchFailed(
                                reason="fetch frames: context reset while "
                                "fetching statistics manifest",
                                fetch_id=fetch_id,
                            ))
                        return
                    self._anim_statistics_manifest = statistics_manifest

            fluid_scene = self._ensure_fluid_scene(root, fetched, epoch)
            fluid_surfaces = None
            if fluid_scene:
                fluid_surfaces = self._ensure_fluid_surfaces(root, fluid_scene, fetched, epoch)

            if only_latest:
                start_frame = max(1, frame_count)
                if fetched and start_frame < max(fetched):
                    # A live fetch that waited for the apply and was
                    # overtaken by a newer one: the picture does not go
                    # back a frame.
                    return
                frames = [start_frame]
            else:
                frames = list(range(1, frame_count + 1))

            def interrupt_cb():
                return self._job_interrupted()

            # Stale-context guard. ``self._fetched`` is reassigned (not
            # mutated) by ``clear_fetched_frames``, ``set_fetched_frames``
            # (``DoSetFetchedFrames``, which an accepted Fetch, Run or Resume
            # emits first) and ``_do_disconnect``. Live-fetches
            # queued under the previous reference must not append into the
            # new context — otherwise frames they fetched leak into the
            # newly-cleared ``_anim_frames`` and into the new ``_fetched``,
            # making a subsequent full fetch under-count ``_anim_total``
            # while ``_anim_applied`` over-counts (the bl_chain_reconnect
            # macOS regression: ``(applied=9, total=7)``).
            if self._fetch_context_moved(fetched, epoch):
                if not only_latest:
                    self._report(FetchFailed(
                        reason="fetch frames: context reset before start",
                        fetch_id=fetch_id))
                return

            # A set: every frame is asked about, and the list holds up to
            # every frame.
            have = set(fetched)
            to_fetch = [i for i in frames if i not in have]
            if not only_latest:
                with self._anim_lock:
                    self._anim_total = len(to_fetch)
                    self._anim_applied = 0

            # The fetch pipeline has two phases, each shown as its own
            # 0→100% bar in the UI (phase is disambiguated by the status
            # label): the download half runs while activity=FETCHING and
            # the apply half while activity=APPLYING. Progress is reset
            # to 0 at the FETCHING→APPLYING transition.
            to_fetch_total = max(1, len(to_fetch))

            fetched_count = 0
            for idx, i in enumerate(to_fetch):
                if interrupt_cb():
                    break

                def inner_progress(p, t, idx=idx):
                    frac = min(1.0, (idx + p) / to_fetch_total)
                    self._report(
                        ProgressUpdated(progress=frac, traffic=t)
                    )

                filename = f"vert_{i}.bin"
                path = _server_join(self._backend, root, "session", "output", filename)
                data = self._receive_fetch(
                    path, interrupt_cb,
                    inner_progress if not only_latest else None)
                vert = numpy.frombuffer(data, dtype=numpy.float32).reshape(-1, 3)
                # The frame's display pins (see _decode_display_pin_map_cbor):
                # one byte per block, set while the block is still pinned,
                # then every scripted position as three float32s.
                with self._anim_lock:
                    display_pin_map = self._anim_display_pin_map
                display_pin_frame = None
                if display_pin_map:
                    n_blocks = len(display_pin_map["blocks"])
                    n_total = display_pin_map["n_total"]
                    dpin_path = _server_join(
                        self._backend, root, "session", "output",
                        f"display_pin_{i}.bin",
                    )
                    dpin_data = self._receive_fetch(dpin_path, interrupt_cb)
                    if len(dpin_data) != n_blocks + 12 * n_total:
                        raise ValueError(
                            f"display_pin_{i}.bin holds {len(dpin_data)} bytes, "
                            f"expected {n_blocks + 12 * n_total} for {n_blocks} "
                            f"blocks and {n_total} positions"
                        )
                    active = numpy.frombuffer(
                        dpin_data, dtype=numpy.uint8, count=n_blocks,
                    ).astype(bool)
                    positions = numpy.frombuffer(
                        dpin_data, dtype="<f4", offset=n_blocks,
                    ).reshape(-1, 3)
                    display_pin_frame = (active, positions)
                statistics_data = []
                includes_statistics_zero = False
                from . import statistics_cache
                zero_generation = statistics_cache.generation()
                if self._anim_statistics_manifest:
                    if self._anim_statistics_zero_generation != zero_generation:
                        zero_path = _server_join(
                            self._backend,
                            root,
                            "session",
                            "output",
                            "statistics_0.cbor",
                        )
                        statistics_data.append(self._receive_fetch(
                            zero_path, interrupt_cb))
                        includes_statistics_zero = True
                    statistics_path = _server_join(
                        self._backend,
                        root,
                        "session",
                        "output",
                        f"statistics_{i}.cbor",
                    )
                    statistics_data.append(self._receive_fetch(
                        statistics_path, interrupt_cb))
                fluid = None
                if fluid_scene:
                    fluid = self._stage_fluid_frame(
                        root, i, fluid_scene, epoch, interrupt_cb, fluid_surfaces, vert)
                # Re-check the context inside the lock that gates every
                # ``_anim_frames`` mutation. ``clear_fetched_frames`` /
                # ``set_fetched_frames`` take the same lock, so once we
                # observe the reference still matches we know no reset
                # can land before the append completes.
                with self._anim_lock:
                    if self._fetch_context_moved(fetched, epoch):
                        if fluid is not None:
                            from . import fluid_cache
                            fluid_cache.discard(fluid)
                        if only_latest:
                            return
                        self._report(FetchFailed(
                            reason="fetch frames: context reset mid-fetch",
                            fetch_id=fetch_id))
                        return
                    self._anim_frames.append(
                        (i, vert, statistics_data, display_pin_frame)
                    )
                    if fluid is not None:
                        self._anim_fluid[i] = fluid
                    if includes_statistics_zero:
                        self._anim_statistics_zero_generation = zero_generation
                    self._fetched.append(i)
                fetched_count += 1
                if not only_latest:
                    self._report(ProgressUpdated(
                        progress=(idx + 1) / to_fetch_total, traffic="",
                    ))

            if not only_latest:
                self._report(FetchComplete(
                    total_frames=fetched_count, fetch_id=fetch_id))
        except Exception as e:
            console.write(f"_do_fetch_frames failed: {e}")
            if not only_latest:
                self._report(FetchFailed(
                    reason=f"fetch frames: {e}", fetch_id=fetch_id))
            else:
                # only_latest is a background poll during live sim — don't
                # tear down state, just log. A stuck state here isn't
                # possible because live sim doesn't transition to FETCHING.
                pass

    def _fetch_context_moved(self, fetched: list[int], epoch: int) -> bool:
        """True when a fetch job's frames are no longer wanted: its
        ``fetched`` list was replaced, or the animation was cleared since
        the job was queued (see ``_do_fetch_frames``)."""
        return self._fetched is not fetched or self._anim_epoch != epoch

    def _do_exec(self, command: str, shell: bool, command_id: int = 0) -> None:
        if not self._backend:
            return
        output = self._backend.exec_command(command, shell=shell)
        # A command a disconnect overtook answers for no command of the
        # connection that is open now.
        with self._io_lock:
            if self._running_job.gen not in (None, self._conn_gen):
                return
            with self._data_lock:
                self._exec_output = output
        if output:
            for line in output.get("stdout", []):
                console.write(line)
            for line in output.get("stderr", []):
                console.write(line)
            if not output.get("stdout") and not output.get("stderr"):
                console.write(f"Command completed with exit code: {output['exit_code']}")
        self._report(ExecComplete(output=output, command_id=command_id))

    def _do_terminate(self) -> None:
        if not self._backend or not self._project_name:
            return
        response, alive = self._backend.query(
            {"request": "terminate"}, self._project_name, self._chunk_size)
        # A terminate the server did not take leaves the run at work, so
        # waiting for it to stop would end in nothing. Its failure is the
        # abort's own request failing, and ends the abort (as its cancel's).
        if not alive and not last_query_unreachable():
            self._report(ErrorOccurred(
                error=f"Terminate was not answered: {_NO_ANSWER}", source="terminate",
                answers_cancel=True))
            return
        if alive and not response.get("status") and response.get("error"):
            self._report(ErrorOccurred(
                error=f"Terminate was refused: {response['error']}", source="terminate",
                answers_cancel=True))
            return
        # A request whose channel did not open never reached the server. When
        # nothing listens any more the polls below say so; when they are
        # answered with the run still at work, the Terminate was lost.
        undelivered = not alive
        # Wait for simulation to stop
        for _ in range(20):
            response, alive = self._backend.query({}, self._project_name, self._chunk_size)
            if not is_sim_running_from_response(response):
                break
            time.sleep(0.25)
        if not alive and not last_query_unreachable():
            # The server accepted the last poll but did not answer it. Its
            # empty response would read as a server that is gone; report the
            # request failing instead and let the next poll show the state.
            self._report(ErrorOccurred(error=_NO_ANSWER, source="terminate",
                                       answers_cancel=True))
            return
        if self._refuse_other_build_answer(response, {"request": "terminate"}):
            return
        if undelivered and alive and is_sim_running_from_response(response):
            self._report(ErrorOccurred(
                error="Terminate was not delivered to the server", source="terminate",
                answers_cancel=True))
            return
        self._report(ServerPolled(response=response), response=response)

    def _do_save_and_quit(self) -> None:
        if not self._backend or not self._project_name:
            return
        response, alive = self._backend.query(
            {"request": "save_and_quit"}, self._project_name, self._chunk_size)
        # Reported without ending anything in flight: the run goes on.
        if not alive:
            self._report(LocalError(error="Save and Quit was not delivered to the server"))
        elif response.get("request_refused"):
            self._report(LocalError(
                error=f"Save and Quit was refused: {response['request_refused']}"))
        elif not response.get("status") and response.get("error"):
            self._report(LocalError(error=f"Save and Quit was refused: {response['error']}"))

    # -- UI helpers --

    @staticmethod
    def _redraw() -> None:
        """Tag Blender viewport areas for redraw."""
        try:
            import bpy  # pyright: ignore
            for window in bpy.context.window_manager.windows:
                for area in window.screen.areas:
                    if area.type == "VIEW_3D":
                        area.tag_redraw()
        except Exception:
            pass
