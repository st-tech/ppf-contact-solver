# File: _session_.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0

"""Public entry point for session lifecycle classes.

This module owns ``SessionManager``, ``Session``, ``FixedSession``,
``SessionInfo``, and the ``fixed_session_to_cbor_dict`` helper. The
dynamic-parameter holder is in ``_session_param_``; the
inspection / export / log / get classes plus formatting helpers are
in ``_session_inspect_``.

Everything is re-exported here for backward compatibility (older code,
tests, and Blender integration import names directly from
``frontend._session_``).
"""

from . import _disk_
import asyncio
import contextlib
import os
import pickle
import platform
import signal
import subprocess
import threading
import time

from typing import TYPE_CHECKING, Any, Optional

import numpy as np
from tqdm.auto import tqdm

from . import _rust  # type: ignore[attr-defined]

from ._contact_gap_ import refuse_unsolvable_scene
from ._fluid_sim_ import strand_notes
from ._preconditioner_ import refuse_unsolvable_preconditioner
from ._resume_locks_ import resume_lock_refusal, resume_vertex_refusal
from ._scene_ import FixedScene
from ._session_inspect_ import (
    CONSOLE_STYLE,
    SessionExport,
    SessionGet,
    SessionLog,
    SessionOutput,
    Zippable,
    display_log,
)
from ._session_param_ import ParamManager
from ._session_values_ import refuse_bad_session_values
from ._utils_ import Utils, get_export_base_path


if TYPE_CHECKING:
    from ._plot_ import Plot


# Shared default cadence (seconds) for the FixedSession UI poll loops
# (preview render, table refresh, terminal log stream).
UI_POLL_INTERVAL_SEC = 0.1

# How often a blocking start() checks the solver it launched (initialized
# yet, finished yet). Each check is a poll() plus a small file read.
_SOLVER_POLL_S = 0.2


# How long a solver gets to exit after SIGTERM before it is killed.
SOLVER_STOP_GRACE_SEC = 10.0


class _DriverSignaled(BaseException):
    """A terminating signal reached the driver while it waited on a solver.

    A BaseException, like KeyboardInterrupt, so no `except Exception` in the
    wait path absorbs it."""

    def __init__(self, signum: int):
        super().__init__(signum)
        self.signum = signum


def _stop_solver_process(process: subprocess.Popen) -> None:
    """Stop a solver this process started, and its shell, and wait for it.

    The solver is launched through a shell in a SESSION OF ITS OWN
    (`start_new_session`), so its process group id is the shell's pid and the
    group holds exactly this run. Signaling the group reaches the solver
    itself, which a signal to the shell alone would not, and reaches nothing
    else: a solver another driver started is in another group.
    """
    if process.poll() is not None:
        return
    if platform.system() == "Windows":
        # CREATE_NEW_PROCESS_GROUP: the tree under the shell is this run.
        subprocess.run(
            ["taskkill", "/T", "/F", "/PID", str(process.pid)],
            capture_output=True,
            check=False,
        )
        process.wait()
        return
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=SOLVER_STOP_GRACE_SEC)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()
    # The shell is gone, which says nothing of what it ran: the signal reaches
    # each member of the group when that member next runs, and a solver under
    # a loaded host (or one that takes its time to wind down) was still alive
    # when this returned, so the next run reported "Solver is already
    # running". Wait for the group to be empty, and kill what outlasts the
    # grace.
    if not _wait_group_gone(process.pid, SOLVER_STOP_GRACE_SEC):
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        _wait_group_gone(process.pid, SOLVER_STOP_GRACE_SEC)


def _wait_group_gone(pgid: int, seconds: float) -> bool:
    """Whether process group `pgid` has no member left within `seconds`."""
    deadline = time.monotonic() + seconds
    while True:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.01)


@contextlib.contextmanager
def _solver_bound_to_caller(process: subprocess.Popen):
    """Tie a solver's lifetime to the blocking call waiting on it.

    A blocking `start` is one call that runs one solve. The solver sits in a
    session of its own (so a notebook's interrupt does not reach it), which
    also means nothing that ends the DRIVER reaches it: unguarded, a Ctrl-C,
    a `timeout` wrapper's SIGTERM or a dropped terminal's SIGHUP kills the
    Python process and leaves the solver running on the GPU with no reader,
    holding the device and making the next run on the host report "Solver is
    already running".

    Inside this context those end the solver too. Any exception leaving the
    wait (KeyboardInterrupt included) stops the solver before propagating.
    SIGTERM and SIGHUP, while their disposition is the default (so a caller's
    own handler, or `nohup`'s ignore, is respected), are turned into an
    exception for the duration; after the solver is stopped the signal is
    delivered again under its default action, so the driver still dies by it
    and its parent sees the same status as before. Handlers can only be
    installed from the main thread, so a wait on another thread gets the
    exception path alone.
    """
    installed: dict[int, Any] = {}
    if threading.current_thread() is threading.main_thread():
        for name in ("SIGTERM", "SIGHUP"):
            signum = getattr(signal, name, None)
            if signum is None or signal.getsignal(signum) != signal.SIG_DFL:
                continue

            def _raise(received, _frame):
                raise _DriverSignaled(received)

            installed[signum] = signal.signal(signum, _raise)
    try:
        yield
    except BaseException as exc:
        _stop_solver_process(process)
        if isinstance(exc, _DriverSignaled):
            for signum, previous in installed.items():
                signal.signal(signum, previous)
            installed.clear()
            os.kill(os.getpid(), exc.signum)
        raise
    finally:
        for signum, previous in installed.items():
            signal.signal(signum, previous)


# How long a solver told to stop has to exit before it is killed.
_RELEASE_GRACE_S = 3.0


def _run_alive(output: str, previous) -> bool:
    """Whether the session writing into ``output`` runs: the process its
    :meth:`FixedSession.start` launched, or a solver naming that directory,
    whoever started it."""
    if previous is not None and previous.poll() is None:
        return True
    return bool(_rust.project_solver_pids(output))


def _signal_run(output: str, previous) -> None:
    """Tell the run of the session writing into ``output`` to stop, and no
    other: its solver, or the launched process whose solver has not started."""
    if _rust.terminate_project_solvers(output):
        return
    if previous is None or previous.poll() is not None:
        return
    if os.name == "posix":
        # start() makes every solver it launches the leader of a session of
        # its own, so its group is it and its shell.
        with contextlib.suppress(ProcessLookupError):
            os.killpg(previous.pid, signal.SIGTERM)
    else:
        previous.terminate()


def _await_released(output: str, previous, say, grace: float = _RELEASE_GRACE_S) -> None:
    """Wait until the run told to stop has exited and nothing holds the
    session's liveness lock (``status.lock``). No time limit: a solver still
    there a grace after it was told is killed (its process group with SIGKILL
    when this session started it, otherwise told to stop again), which
    releases its lock.

    Raises:
        RuntimeError: the lock is held with no solver left to wait for (a
            process that is not a solver holds it), which no wait ends.
    """
    told = time.monotonic()
    announced = False
    while True:
        exited = previous is None or previous.poll() is not None
        held = _rust.build_refusal(output)
        if exited and not held:
            return
        if exited and not _rust.project_solver_pids(output):
            raise RuntimeError(
                f"{os.path.join(output, 'status.lock')} is held by a process "
                f"that is not a solver ({held}); nothing was started. End that process, "
                "then start again."
            )
        if not announced:
            say("Waiting for the previous solver of this session to exit...")
            announced = True
        if time.monotonic() - told >= grace:
            if previous is not None and not exited and os.name == "posix":
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(previous.pid, signal.SIGKILL)
            elif previous is not None and not exited:
                previous.kill()
            else:
                _rust.terminate_project_solvers(output)
            told = time.monotonic()
        time.sleep(0.05)


# [feature] frontend:SessionManager
class SessionManager:
    """Class to manage simulation sessions.

    Example:
        Create a session from a built scene and launch it::

            session = app.session.create(scene)
            session.param.set("frames", 60).set("dt", 0.01)
            session = session.build()
            session.start(blocking=True)
    """

    def __init__(self, app_name: str, app_root: str, proj_root: str, data_dirpath: str):
        """Initialize the SessionManager class.

        Args:
            app_name (str): The name of the application.
            app_root (str): The root directory of the application.
            proj_root (str): The root directory of the project.
            data_dirpath (str): The data directory path.
        """
        app_root = _disk_.output(app_root)
        proj_root = _disk_.user_input(proj_root)
        data_dirpath = _disk_.output(data_dirpath)
        self._app_name = app_name
        self._app_root = app_root
        self._proj_root = proj_root
        self._data_dirpath = data_dirpath
        self._sessions = {}

    # [feature] frontend:SessionManager.list
    def list(self):
        """List all sessions.

        Returns:
            dict: The sessions.

        Example:
            Print the names of every session currently tracked by the app::

                for name in app.session.list():
                    print(name)
        """
        return self._sessions

    # [feature] frontend:SessionManager.select
    def select(self, name: str = "session"):
        """Select an existing session by name.

        Args:
            name (str): The name of the session. Defaults to ``"session"``.

        Returns:
            Session: The selected session.

        Raises:
            ValueError: If no session with the given name exists.

        Example:
            Re-fetch a previously-created session by name::

                app.session.create(scene, name="run-A")
                session = app.session.select("run-A")
        """
        _rust.scene_validate_session_exists(name in self._sessions, name)
        return self._sessions[name]

    # [feature] frontend:SessionManager.multipass
    def multipass(
        self,
        scene,
        passes: int = 3,
        setup=None,
        name: str = "pass",
        max_increase: float = 3.0,
        objects: Optional["list[str]"] = None,
    ) -> "list[FixedSession]":
        """Run a scene several times, each time with finer folds and wrinkles.

        The first pass runs the cloth as it is. Every later one runs it from
        the start again, cut finer where the passes before could not resolve
        its folds (:meth:`Scene.refine`). Each call blocks until all passes are done.

        Args:
            scene (Scene): The scene, not yet built.
            passes (int): How many runs, the first included. Defaults to 3.
            setup (Optional[Callable]): Called with each :class:`Session` before
                it is built, to set its parameters.
            name (str): The sessions are named ``<name>-1``, ``<name>-2``, ...
            max_increase (float): How many times the triangles of the first pass
                the last one may have, all the cloth together: 2 allows twice as
                many. The passes between take equal steps. Defaults to 3.
            objects (Optional[list[str]]): The names of the shells to refine. The
                others keep their mesh in every pass. Defaults to every
                simulated shell.

        Returns:
            list[FixedSession]: The finished runs, coarsest first.

        Raises:
            RuntimeError: A pass ended before its last frame.

        Example:
            Three passes of 100 frames::

                runs = app.session.multipass(
                    scene, passes=3, max_increase=4, setup=lambda s: s.param.set("frames", 100)
                )
                runs[-1].preview()
        """
        from ._multipass_ import run_passes

        return run_passes(self, scene, passes, setup, name, max_increase, objects)

    # [feature] frontend:SessionManager.create
    def create(self, scene: FixedScene, name: str = "") -> "Session":
        """Create a new session.

        If ``name`` is empty, an auto-generated name is used: ``"session"``
        for the first call, then ``"session-1"``, ``"session-2"``, ... for
        subsequent calls.

        Args:
            scene (FixedScene): The scene object.
            name (str): The name of the session. Defaults to ``""``
                (auto-generated).

        Returns:
            Session: The created session.

        Raises:
            Exception: If the scene has violations (self-intersections,
                contact-offset violations, etc.).

        Example:
            Create a session from a built fixed scene and configure it::

                scene = app.scene.create()
                scene.add("sheet").at(0, 0.5, 0)
                scene = scene.build()

                session = app.session.create(scene)
                session.param.set("frames", 60).set("dt", 0.01)
                session = session.build()
        """
        assert isinstance(scene, FixedScene), "Scene must be a FixedScene object"
        if scene.has_violations:
            raise Exception(
                _rust.session_violations_message(scene.get_violation_messages())
            )
        autogenerated = None
        if name == "":
            name, counter = _rust.session_autogenerate_name(
                list(self._sessions.keys()), "session"
            )
            autogenerated = int(counter)
        session = Session(
            self._app_name,
            self._app_root,
            self._proj_root,
            self._data_dirpath,
            name,
            autogenerated,
        )
        self._sessions[name] = session
        return session.init(scene)

    def _terminate_or_raise(self, force: bool, sessions: list):
        """End the runs of ``sessions``, or raise if ``force`` is ``False``.

        Only those sessions' own solvers are looked at and ended: a run of
        another session, notebook or project is left running.

        Args:
            force (bool): If ``True``, end a running solver of these sessions;
                otherwise raise a ``ValueError``.
            sessions (list): The sessions about to be deleted.

        Raises:
            ValueError: If one of them is running and ``force`` is ``False``.
        """
        running = []
        for session in sessions:
            fixed = session.fixed_session
            output = os.path.join(session.app_root, session.name, "output")
            previous = None if fixed is None else fixed._process
            if _run_alive(output, previous):
                running.append((output, fixed, previous))
        if running and not force:
            raise ValueError("Solver is running. Terminate first.")
        for output, fixed, previous in running:
            _signal_run(output, previous)
            _await_released(output, previous, print)
            if fixed is not None:
                fixed._process = None

    # [feature] frontend:SessionManager.delete
    def delete(self, name: str, force: bool = True):
        """Delete a session.

        Args:
            name (str): The name of the session.
            force (bool, optional): Whether to force deletion.

        Example:
            Tear down a named session, terminating the solver if it is
            still running::

                app.session.delete("run-A", force=True)
        """
        if name in self._sessions:
            self._terminate_or_raise(force, [self._sessions[name]])
            self._sessions[name].delete()
            del self._sessions[name]

    # [feature] frontend:SessionManager.clear
    def clear(self, force: bool = True):
        """Clear all sessions.

        Args:
            force (bool, optional): Whether to force clearing.

        Example:
            Remove every session and any running solver before starting
            fresh::

                app.session.clear(force=True)
        """
        self._terminate_or_raise(force, list(self._sessions.values()))
        for session in self._sessions.values():
            session.delete()
        self._sessions = {}


# [feature] frontend:SessionInfo
class SessionInfo:
    """Class to store session information.

    Example:
        Read the on-disk directory path for a built session::

            fixed_session = session.build()
            print(fixed_session.info.name)
            print(fixed_session.info.path)
    """

    def __init__(self, name: str):
        """Initialize the SessionInfo class.

        The session directory path is initialized empty and should be set via
        :meth:`set_path`.

        Args:
            name (str): The name of the session.
        """
        self._name = name
        self._path = ""

    # [feature] frontend:SessionInfo.set_path
    def set_path(self, path: str) -> "SessionInfo":
        """Set the path to the session directory.

        Args:
            path (str): The path to the session directory.

        Returns:
            SessionInfo: This instance, for chaining.

        Example:
            Normally this is called by :class:`SessionManager` during session
            construction. A direct call may be useful when relocating an
            existing session on disk::

                info = SessionInfo("my_run")
                info.set_path("/data/sessions/my_run")
                print(info.path)
        """
        path = _disk_.output(path)
        self._path = path
        return self

    # [feature] frontend:SessionInfo.name
    @property
    def name(self) -> str:
        """Get the name of the session.

        Example:
            Inspect the session name before starting a run::

                session = app.session.create(fixed_scene).build()
                print(session.info.name)
        """
        return self._name

    # [feature] frontend:SessionInfo.path
    @property
    def path(self) -> str:
        """Get the path to the session directory.

        Example:
            Read the on-disk session directory after building::

                session = app.session.create(fixed_scene).build()
                print(session.info.path)
        """
        return self._path


def kept_vertex_order(session_path: str) -> Optional[dict[str, np.ndarray]]:
    """The vertex order the frames kept in a session are written in.

    The solver writes a frame and a checkpoint in its own vertex order, and the
    session's ``map.pickle`` says which vertex each entry is.

    Args:
        session_path (str): The session directory.

    Returns:
        Optional[dict[str, np.ndarray]]: One array of solver indices per
        object; None when the session holds neither frames nor checkpoints.

    Raises:
        RuntimeError: The session holds some and its map cannot be read, so
            nothing says which vertex an entry is.
    """
    from . import _cbor_bridge_ as _cbor

    output = os.path.join(session_path, "output")
    if not _disk_.isdir(output) or not any(
        name.startswith(("vert_", "state_")) for name in _disk_.listdir(output)
    ):
        return None
    try:
        with _disk_.open(os.path.join(session_path, "map.pickle"), "rb") as f:
            return _cbor.loads_vertex_map(f.read())
    except (OSError, ValueError, _cbor.cbor2.CBORDecodeError, _cbor.CborSchemaError) as e:
        raise RuntimeError(
            "The saved frames and checkpoints of this session cannot be kept: its "
            f"map.pickle, which says their vertex order, cannot be read ({e}). "
            "Press Transfer and run again, which discards them (from Python: build "
            "without preserve_output)."
        ) from e


# [feature] frontend:FixedSession
class FixedSession:
    """Class to manage a fixed simulation session.

    Returned by :meth:`Session.build`. Use it to launch the solver, monitor
    it, pull results, and export.

    Example:
        Build a session from a configured :class:`Session` and run it to
        completion, then export::

            fixed_session = session.build()
            fixed_session.start(blocking=True)
            fixed_session.export.animation().zip()
    """

    def __init__(self, session: "Session", preserve_output: bool = False):
        """Initialize the FixedSession from a parent Session.

        Deletes any prior on-disk session directory, exports the fixed
        scene, and writes the solver launcher script.

        Args:
            session (Session): The parent session object.
            preserve_output (bool): When True, keep the solver ``output/``
                subtree (saved checkpoints and the save sentinel) while
                re-exporting the scene input, so a resume can re-decode
                edited animation without wiping the states.

        Raises:
            ValueError: If the parent session has no fixed scene.
            RuntimeError: If a solver runs in the session and the build would
                wipe its output (``preserve_output`` False).
        """
        self._session = session
        self._process: Optional[subprocess.Popen] = None
        self._update_preview_interval = UI_POLL_INTERVAL_SEC
        self._update_terminal_interval = UI_POLL_INTERVAL_SEC
        self._update_table_interval = UI_POLL_INTERVAL_SEC
        self._info = SessionInfo(session.name).set_path(
            os.path.join(session.app_root, session.name)
        )
        self._export = SessionExport(self)
        self._get = SessionGet(self)
        self._output = SessionOutput(self)
        self._param = session.param.copy()
        self._default_opts: dict[str, Any] = {
            "flat_shading": False,
            "wireframe": False,
            "pin": False,
            "stitch": False,
        }
        if self.fixed_scene is not None:
            # A run of this session writes into the output this export is
            # about to wipe: one started since the build began (from a
            # notebook, or command.sh) would go on writing frames and
            # checkpoints past the wipe. The build is refused instead,
            # leaving that run and its output alone. A run starting after
            # this check is not seen. A build that keeps the output
            # (preserve_output) is refused the same way: it still clears the
            # session folder and writes the scene input and command.sh again
            # under that run.
            #
            # A solver holds the lock until its process is gone, also once its
            # run has ended: a crash is reported while the crashed solver may
            # still be exiting. The refusal then says so, rather than naming
            # a run in progress beside a crash.
            refusal = _rust.build_refusal(self.output.path)
            if refusal:
                raise RuntimeError(refusal)
            if preserve_output:
                refusal = resume_lock_refusal(
                    self.output.path,
                    self.fixed_scene._translation_lock,
                    self.fixed_scene._translation_lock_mode,
                    self.fixed_scene._lock_group,
                    self.fixed_scene._dmap_labels,
                ) or resume_vertex_refusal(
                    self.output.path,
                    os.path.join(self.info.path, "info.toml"),
                    len(self.fixed_scene._vert[1]),
                )
                if refusal:
                    raise RuntimeError(refusal)
            # Frames read through the map of another order show scrambled
            # objects, and a checkpoint continues as one, so the two are never
            # left side by side.
            kept = kept_vertex_order(self.info.path) if preserve_output else None
            if kept is not None and not self.fixed_scene._has_vertex_order(kept):
                raise RuntimeError(
                    "The saved frames and checkpoints of this session are in another "
                    "vertex order than the updated scene: the update changed which "
                    "objects are solved, or another version built the session. They can "
                    "be neither shown nor resumed with it. Press Transfer and run again, which discards them (from "
                    "Python: build without preserve_output)."
                )
            # A fluid the scene reads back from this session's files must
            # outlive the directory being cleared, and one that no copy holds
            # any more fails here, before the session is deleted.
            self.fixed_scene._hold_force_field_frames(self.info.path)
            self.delete(preserve_output=preserve_output)
            self.fixed_scene.export_fixed(
                self.info.path, True, preserve_output=preserve_output
            )
        else:
            raise ValueError("Scene and param must be initialized")
        self._cmd_path = self.export.shell_command(self._param)

    def __getstate__(self):
        # The solver's process handle belongs to the Python process that
        # started it and does not pickle; a session read back finds a running
        # solver by the output directory it writes into.
        state = self.__dict__.copy()
        state["_process"] = None
        return state

    # [feature] frontend:FixedSession.info
    @property
    def info(self) -> SessionInfo:
        """Get the session information.

        Example:
            Read the session name and directory path::

                session = app.session.create(fixed_scene).build()
                print(session.info.name, session.info.path)
        """
        return self._info

    # [feature] frontend:FixedSession.export
    @property
    def export(self) -> SessionExport:
        """Get the session export object.

        Example:
            Export the session shell command for reproducible replays::

                session = app.session.create(fixed_scene).build()
                cmd_path = session.export.shell_command(session.session.param)
        """
        return self._export

    # [feature] frontend:FixedSession.get
    @property
    def get(self) -> SessionGet:
        """Get the session get object.

        Example:
            Retrieve solver-emitted log channel names::

                session = session.build().start(blocking=True)
                channels = session.get.log.names()
        """
        return self._get

    # [feature] frontend:FixedSession.output
    @property
    def output(self) -> SessionOutput:
        """Get the session output object.

        Example:
            Locate the solver output directory::

                session = app.session.create(fixed_scene).build()
                print(session.output.path)
        """
        return self._output

    # [feature] frontend:FixedSession.session
    @property
    def session(self) -> "Session":
        """Get the session object.

        Example:
            Reach back to the parent :class:`Session` for its parameters::

                fixed = app.session.create(fixed_scene).build()
                params = fixed.session.param
        """
        return self._session

    # [feature] frontend:FixedSession.print
    def print(self, message):
        """Print a message.

        Args:
            message (str): The message to print.

        Example:
            Emit a status line that renders nicely in Jupyter or stdout::

                session.print("Launching solver...")
        """
        if Utils.in_jupyter_notebook():
            from IPython.display import display

            display(message)
        else:
            print(message)

    # [feature] frontend:FixedSession.is_running
    def is_running(self) -> bool:
        """Check if this session's solver is running.

        The process :meth:`start` launched counts, and so does a solver writing
        into this session's output, whoever started it. Another session's
        solver does not: see :meth:`other_solvers`.

        Returns:
            bool: True if this session's solver is running, False otherwise.

        Example:
            Poll the solver state after launching non-blocking::

                session.start()
                while session.is_running():
                    time.sleep(1)
        """
        # First check the stored process handle (most reliable)
        if self._process is not None:
            try:
                if self._process.poll() is None:
                    return True
                # Process has exited, clear the reference
                self._process = None
            except OSError:
                # Process handle became invalid
                self._process = None

        # One started externally, or before this object was read back.
        return _run_alive(self.output.path, None)

    # [feature] frontend:FixedSession.other_solvers
    def other_solvers(self) -> list[int]:
        """List the solvers running on this host that are not this session's.

        One is there when an earlier notebook or Blender session quit and
        left its run going, or when another project is being simulated. This
        session's own solver is never listed.

        Returns:
            list[int]: Their process ids, empty when there is none.

        Example:
            Look for a solver left behind before starting a run::

                if session.other_solvers():
                    session.terminate_other_solvers()
                session.start()
        """
        return list(_rust.other_solver_pids(self.output.path))

    # [feature] frontend:FixedSession.terminate_other_solvers
    def terminate_other_solvers(self) -> int:
        """Stop the solvers running on this host that are not this session's.

        This session's own solver, if it runs, is left running. Use it to
        clear a run an earlier session left behind; :meth:`start` and
        :meth:`run` do not launch beside one.

        Returns:
            int: How many solvers were told to stop.

        Example:
            Stop a stale solver, then run this session::

                stopped = session.terminate_other_solvers()
                print(f"stopped {stopped} other solver(s)")
                session.run()
        """
        return int(_rust.terminate_solver_pids(self.other_solvers()))

    _RELEASE_GRACE_S = _RELEASE_GRACE_S

    def _await_session_released(self, previous) -> None:
        """:func:`_await_released` for this session's previous solver."""
        _await_released(self.output.path, previous, self.print, self._RELEASE_GRACE_S)

    def _end_own_run(self) -> None:
        """What a forced start does before it launches: end this session's
        solver, and say which solvers it leaves running beside the new one.
        Sessions share nothing but the machine's memory: each locks its own
        output directory."""
        previous = self._process
        _signal_run(self.output.path, previous)
        self._process = None
        # The solver refuses to start while another of the session holds its
        # liveness lock, so the new one is launched only once the old one has
        # let go.
        self._await_session_released(previous)
        others = self.other_solvers()
        if others:
            pids = ", ".join(str(p) for p in others)
            self.print(
                f"Starting beside another solver on this host (pid {pids}), which "
                "is not this session's and is left running; both share its memory."
            )

    def _report_other_solvers(self) -> bool:
        """Say that the solver running is not this session's, and offer to
        stop it. False when every running solver is this session's own."""
        others = self.other_solvers()
        if not others:
            return False
        pids = ", ".join(str(p) for p in others)
        self.print(
            f"Another solver is running on this host (pid {pids}) and is not "
            "this session's: a run left behind by an earlier session, or "
            "another project. This session was not started. Stop it with "
            "session.terminate_other_solvers(), then start again."
        )
        if Utils.in_jupyter_notebook():
            import ipywidgets as widgets
            from IPython.display import display

            def _stop(button):
                button.disabled = True
                n = self.terminate_other_solvers()
                button.description = f"Stopped {n} solver(s)"

            button = widgets.Button(
                description="Stop Other Solvers",
                layout=widgets.Layout(width="auto"),
            )
            button.on_click(_stop)
            display(button)
        return True

    # [feature] frontend:FixedSession.run
    def run(self, blocking: Optional[bool] = None) -> "FixedSession":
        """Idempotent launcher: ensure the solver is running.

        - If a solver is already running (this session's, or another one
          detected via ``Utils.busy()``), return without relaunching.
        - Otherwise, start a fresh simulation from frame 0.

        To pick up a previously-saved state, use :meth:`resume` explicitly,
        since ``run()`` never auto-resumes.

        Args:
            blocking (Optional[bool]): If ``True``, block until the solver
                finishes. If ``None``, defaults to blocking outside Jupyter
                and non-blocking inside Jupyter.

        Returns:
            FixedSession: This session.

        Example:
            Ensure the solver is running without restarting it if it already
            is::

                session.run(blocking=True)
        """
        if self.is_running() or Utils.busy():
            # Not this session's: say so, since returning as if this
            # session ran would leave the caller waiting on another run.
            self._report_other_solvers()
            return self
        # force=True here bypasses start()'s auto-resume branch so we
        # always begin from frame 0. It won't terminate anything because
        # no solver was running just now.
        return self.start(force=True, blocking=blocking)

    def _analyze_solver_error(self, log_lines, err_lines):
        """Analyze log and error files for specific failure patterns.

        Args:
            log_lines (list): Lines from stdout log file
            err_lines (list): Lines from stderr log file

        Returns:
            str or None: Single most critical error message, or None if no specific error found
        """
        return _rust.analyze_solver_error(list(log_lines), list(err_lines))

    # [feature] frontend:FixedSession.delete
    def delete(self, preserve_output: bool = False):
        """Delete the session.

        Args:
            preserve_output (bool): When True, clear every direct child of
                the session directory except the solver ``output/`` subtree
                (saved checkpoints and the save sentinel), so a resume can
                re-decode edited scene input without losing the states.
                When False, remove the whole session directory.

        Example:
            Remove the on-disk session directory before a clean rerun::

                session.delete()
        """
        if preserve_output:
            _rust.delete_session_dir_keep_output(self.info.path)
        else:
            _rust.delete_session_dir(self.info.path)

    def _check_ready(self):
        """Check if the session is ready."""
        if self.fixed_scene is None:
            raise ValueError("Scene must be initialized")

    def _marker_with_stderr(self, marker_name: str) -> bool:
        """Print any stderr lines, then report whether ``marker_name`` exists.

        Args:
            marker_name (str): The marker file name to look for in the output
                directory.

        Returns:
            bool: ``True`` if the marker exists, ``False`` otherwise.
        """
        error = self.get.log.stderr()
        if len(error) > 0:
            for line in error:
                print(line)
        return _rust.marker_exists(self.output.path, marker_name)

    # [feature] frontend:FixedSession.finished
    def finished(self) -> bool:
        """Check if the session has finished.

        Any stderr lines present are printed as a side effect.

        Returns:
            bool: ``True`` if a ``finished.txt`` marker exists in the output
            directory, ``False`` otherwise.

        Example:
            Assert the run completed cleanly in CI::

                if app.ci:
                    assert session.finished()
        """
        return self._marker_with_stderr("finished.txt")

    # [feature] frontend:FixedSession.initialize_finished
    def initialize_finished(self) -> bool:
        """Check if the session initialization has finished.

        Any stderr lines present are printed as a side effect.

        Returns:
            bool: ``True`` if an ``initialize_finish.txt`` marker exists in
            the output directory, ``False`` otherwise.

        Example:
            Wait for solver initialization to complete before continuing::

                while not session.initialize_finished():
                    time.sleep(1)
        """
        return self._marker_with_stderr("initialize_finish.txt")

    # [feature] frontend:FixedSession.resume
    def resume(
        self,
        frame: int = -1,
        force: bool = True,
        blocking: Optional[bool] = None,
    ) -> "FixedSession":
        """Resume the solver from a saved state.

        Args:
            frame (int): The saved frame to resume from. If ``-1``, resumes
                from the most recent saved frame. Defaults to ``-1``.
            force (bool): Forwarded to :meth:`start`. Defaults to ``True``.
            blocking (Optional[bool]): Forwarded to :meth:`start`.

        Returns:
            FixedSession: This session.

        Example:
            Pick up where a previous run left off::

                session.resume()                 # latest saved frame
                session.resume(frame=120)        # specific saved frame
        """
        target = _rust.select_resume_frame(self.get.saved(), int(frame))
        if target is None:
            if frame == -1:
                return self
            print(f"No saved state found: frame: {frame}")
            return self
        return self.start(force, blocking, int(target))

    # [feature] frontend:FixedSession.start
    def start(
        self,
        force: bool = False,
        blocking: Optional[bool] = None,
        load: int = 0,
    ) -> "FixedSession":
        """Start the session.

        Inside a Jupyter notebook the function returns immediately by
        default and the solver runs in the background; outside Jupyter it
        blocks until the solver finishes. Pass ``blocking`` explicitly to
        override this behavior.

        If saved states exist and ``force`` is ``False``, this delegates to
        :meth:`resume` from the latest saved frame.

        Args:
            force (bool, optional): If ``True``, terminate this session's
                running solver and skip the auto-resume branch. Defaults to
                ``False``. A solver that is not this session's is never
                terminated: ``True`` starts beside it and says so, and
                ``False`` does not start.
            blocking (Optional[bool], optional): Whether to block until the
                solver finishes. Defaults to ``None`` (auto-detect based on
                Jupyter).
            load (int, optional): The frame number to load from saved
                states. Defaults to ``0`` (start fresh).

        Returns:
            FixedSession: The started session.

        Example:
            Launch the solver and return immediately for notebook-style
            monitoring::

                session.start().preview()
                session.stream()

            Or block until finished when running as a script::

                session.start(blocking=True)
        """
        Utils.check_gpu()

        from . import get_backend

        if get_backend() == "cuda":
            # Ask the BACKEND THIS RUN USES, not the platform and not the
            # extension module this process loaded, which in a distribution
            # carrying several backends can be another backend's. Gated on the
            # platform, this demands an NVIDIA driver version from a CPU or ROCm
            # build, which has none and needs none, and its error pre-empts the
            # backend's own message, which is the one that carries information:
            # the CPU backend refuses a scene it cannot solve by name and by
            # count at `initialize()`.
            #
            # NVIDIA driver validation and diagnostic dumps apply only to the
            # CUDA backend. Utils.check_gpu() has already asked the resolved
            # solver whether its device is usable. 580 is the oldest driver
            # branch the CUDA 13 runtime the backend links can run on.
            err = _rust.validate_driver_version(
                Utils.get_driver_version(), 580
            )
            if err is not None:
                raise ValueError(err)

            nvidia_smi_dir = os.path.join(self.info.path, "nvidia-smi")
            _disk_.makedirs(nvidia_smi_dir, exist_ok=True)

            def _dump_nvidia_smi(args: list[str], out_filename: str):
                out_path = os.path.join(nvidia_smi_dir, out_filename)
                try:
                    result = subprocess.run(
                        args, capture_output=True, text=True, timeout=10
                    )
                    if result.returncode == 0:
                        with _disk_.open(out_path, "w") as f:
                            f.write(result.stdout)
                except (subprocess.TimeoutExpired, FileNotFoundError) as e:
                    print(
                        f"Warning: Could not export {' '.join(args)} output: {e}"
                    )

            # Diagnostics only (read on demand by the session inspector, which
            # reports a missing file), so they are written beside the solve
            # rather than before it: `nvidia-smi -q` alone can take seconds,
            # Windows above all, and every blocking start() paid both calls
            # before its solver launched. Not a daemon, so an interpreter
            # that exits right after a short solve still finishes the files.
            def _dump_both():
                _dump_nvidia_smi(["nvidia-smi"], "nvidia-smi.txt")
                _dump_nvidia_smi(["nvidia-smi", "-q"], "nvidia-smi-q.txt")

            threading.Thread(
                target=_dump_both, name="nvidia-smi-dump", daemon=False
            ).start()

        if _disk_.exists(self.save_and_quit_file_path()):
            _disk_.remove(self.save_and_quit_file_path())
        # Frame-step control files from an earlier run. A hold this call's
        # own `run_until_frame` just wrote is kept; any other would stop the
        # run at a frame nobody asked for.
        for stale in ("held", "inputs_updated") + (
            () if getattr(self, "_hold_pending", False) else ("hold_at_frame",)
        ):
            stale_path = os.path.join(self.output.path, stale)
            if _disk_.exists(stale_path):
                _disk_.remove(stale_path)
        self._hold_pending = False
        self._check_ready()
        if self.is_running() or Utils.busy():
            if force:
                self._end_own_run()
            elif (
                blocking
                if blocking is not None
                else not Utils.in_jupyter_notebook()
            ):
                # A blocking start that returns means the run is over, so
                # one that did not happen has to raise.
                others = self.other_solvers()
                if others:
                    pids = ", ".join(str(p) for p in others)
                    raise RuntimeError(
                        f"Another solver is running on this host (pid {pids}) "
                        "and is not this session's, so this session was not "
                        "started. Stop it with "
                        "session.terminate_other_solvers(), then start again."
                    )
                raise RuntimeError(
                    "Solver is already running, so it was not started again. "
                    "Terminate it first, or pass force=True."
                )
            else:
                if self._report_other_solvers():
                    return self
                from IPython.display import display

                self.print("Solver is already running. Terminate first.")
                display(self._terminate_button("Terminate Now"))
                return self

        frame = self.get.saved()
        if frame and not force:
            self.print(f"Solver has saved states. Resuming from {max(frame)}")
            return self.resume(max(frame), True, blocking)

        if self._cmd_path:
            if load == 0:
                export_path = _rust.export_base_path_for(
                    get_export_base_path(),
                    self._session.app_name,
                    self.info.name,
                )
                if _disk_.exists(export_path):
                    _disk_.rmtree(export_path)

            log_path, err_path = _rust.stdout_error_log_paths(self.info.path)
            which = Utils.platform_which()
            command, launcher_env = _rust.solver_subprocess_command(
                self._cmd_path, load, which
            )
            with _disk_.open(log_path, "w") as stdout_file, _disk_.open(err_path, "w") as stderr_file:
                if platform.system() == "Windows":  # Windows
                    # The command line starts cmd.exe itself and takes the
                    # script's path from the environment.
                    self._process = subprocess.Popen(
                        command,
                        env={**os.environ, **launcher_env},
                        stdout=stdout_file,
                        stderr=stderr_file,
                        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,  # pyright: ignore[reportAttributeAccessIssue]
                        cwd=self._session.proj_root,
                    )
                else:
                    self._process = subprocess.Popen(
                        command,
                        shell=True,
                        stdout=stdout_file,
                        stderr=stderr_file,
                        start_new_session=True,
                        cwd=self._session.proj_root,
                    )
            process = self._process
            if blocking is None:
                blocking = not Utils.in_jupyter_notebook()
            if not blocking:
                # Wait briefly for process to initialize and verify it's stable
                time.sleep(0.2)  # Give process time to start
                if not self.is_running():
                    # Process exited within 0.2s. Could be a startup crash
                    # (rc != 0) or a legitimately-short run that finished
                    # before the poll (rc == 0). The latter happens in
                    # practice when resuming from a saved frame near the
                    # end of the simulation: load state, run remaining
                    # frame(s), exit cleanly. Without this distinction
                    # the solver wrapper would misclassify a successful
                    # short run as ``"Solver failed to start"``.
                    rc = process.poll() if process is not None else None
                    if rc is None or rc == 0:
                        # Clean exit (or process not yet observable but
                        # is_running() reported false; give it the
                        # benefit of the doubt rather than raise on
                        # stale state).
                        return self
                    err_lines = _rust.read_lines_with_newlines(err_path)
                    log_lines = _rust.read_lines_with_newlines(log_path)
                    error_message = self._analyze_solver_error(log_lines, err_lines)
                    if error_message:
                        raise ValueError(error_message)
                    elif err_lines:
                        raise ValueError(_rust.solver_failed_short_message(err_lines))
                    else:
                        raise ValueError(_rust.solver_failed_to_start_message(rc))
            if blocking:
                with _solver_bound_to_caller(process):
                    self._wait_for_solver(process, log_path, err_path)

            fixed_scene = self.fixed_scene
            vals = (
                [
                    x
                    for x in fixed_scene.tri_param.get("strain-limit", [])
                    if isinstance(x, float)
                ]
                if fixed_scene is not None
                else []
            )
            self._default_opts["max-area"] = 1.0 + _rust.max_strain_limit_default_zero(vals)
        else:
            raise ValueError("Command path is not set. Call build() first.")
        return self

    def _wait_for_solver(
        self, process: subprocess.Popen, log_path: str, err_path: str
    ) -> None:
        """Wait for a solver this session started to finish, and raise if it
        did not finish cleanly. The blocking half of :meth:`start`."""
        if process.poll() is not None:
            log_lines = _rust.read_lines_with_newlines(log_path)
            err_lines = _rust.read_lines_with_newlines(err_path)
            display_log(log_lines)
            display_log(err_lines)

            error_message = self._analyze_solver_error(log_lines, err_lines)
            if error_message:
                raise ValueError(error_message)
            else:
                raise ValueError("Solver failed to start")
        else:
            # Polled at _SOLVER_POLL_S rather than once a second: each check
            # is a poll() and a small file read, and the coarse interval cost
            # every blocking solve up to two idle seconds after the solver
            # had already initialized, and again after it had finished.
            time.sleep(_SOLVER_POLL_S)
            while self.is_running():
                if self.initialize_finished():
                    break
                time.sleep(_SOLVER_POLL_S)
            if not self.initialize_finished():
                log_lines = _rust.read_lines_with_newlines(log_path)
                err_lines = _rust.read_lines_with_newlines(err_path)
                display_log(log_lines)
                display_log(err_lines)

                error_message = self._analyze_solver_error(log_lines, err_lines)
                if error_message:
                    raise ValueError(error_message)
                else:
                    raise ValueError(
                        "Solver initialization failed - check log files for details"
                    )
        print(f">>> Log path: {log_path}")
        print(">>> Waiting for solver to finish...")
        total_frames = self._param.get("frames")
        assert isinstance(total_frames, int)
        # Fast-check mode forces frames=1 in the exported param.toml
        # (see the Rust to_toml_string override), so mirror it here or
        # the progress bar would never reach its configured total.
        if Utils.is_fast_check():
            total_frames = 1
        with tqdm(total=total_frames, desc="progress") as pbar:
            last_frame = 0
            while process.poll() is None:
                frame = self.get.latest_frame()
                if frame > last_frame:
                    pbar.update(frame - last_frame)
                    last_frame = frame
                time.sleep(_SOLVER_POLL_S)
        # The loop above ended because the child exited, so its status
        # is available and it is the authoritative verdict: the solver
        # exits 0 on a clean finish and non-zero on every abort,
        # including a FATAL raised after initialize succeeded. Read it
        # BEFORE anything else can overwrite it.
        returncode = process.poll()
        err_lines = _rust.read_lines_with_newlines(err_path)
        if len(err_lines) > 0:
            print("*** Solver FAILED ***")
        else:
            print("*** Solver finished ***")
        n_logs = 32
        log_lines = _rust.read_lines_with_newlines(log_path)
        print(">>> Log:")
        for line in log_lines[-n_logs:]:
            print(line.rstrip())
        if len(err_lines) > 0:
            print(">>> Error:")
            for line in err_lines:
                print(line.rstrip())
            print(f">>> Error log path: {err_path}")
        # A DEAD SOLVER MUST NOT RETURN A LIVE SESSION. Printing the
        # failure and returning normally leaves the caller to continue
        # into preview, stream and export against a truncated frame set
        # and exit 0, which reports success for a run that aborted. The
        # sibling branch above already raises when the solver dies
        # during initialize; this is the same rule applied to a death
        # after it, which is the case the notebooks meet.
        #
        # The test is the exit status alone. Non-empty stderr decides
        # only what is PRINTED, because the solver writes diagnostics
        # there on runs that go on to finish cleanly, so raising on it
        # would fail a successful run.
        if returncode != 0:
            message = self._analyze_solver_error(log_lines, err_lines)
            if not message:
                message = (
                    "Solver exited with status "
                    f"{returncode}; see {err_path}"
                )
            raise RuntimeError(message)
        # Crash by absence, the second half of the same rule. The solver
        # writes `finished.txt` on every normal return from its run
        # loop, the frames-done and save-and-quit exits included, so a
        # zero status with no marker is a death that did not manage to
        # report itself. This is the check every notebook spells as
        # `if app.ci: assert session.finished()`, which never runs
        # outside CI; making it here covers every caller of a blocking
        # start instead, and needs no environment to be true.
        if not self.finished():
            raise RuntimeError(
                "Solver exited with status 0 but wrote no completion "
                f"marker, so the run did not finish; see {err_path}"
            )

    def _terminate_button(self, description: str = "Terminate Solver"):
        """Create a terminate button.

        Args:
            description (str, optional): The button description.

        Returns:
            Optional[widgets.Button]: The terminate button.
        """
        if Utils.in_jupyter_notebook():
            import ipywidgets as widgets

            async def _terminate_async(button):
                button.disabled = True
                button.description = "Terminating..."
                _signal_run(self.output.path, self._process)
                while _run_alive(self.output.path, self._process):
                    await asyncio.sleep(0.25)
                self._process = None
                button.description = "Terminated"

            def _terminate(button):
                asyncio.ensure_future(_terminate_async(button))

            button = widgets.Button(description=description)
            button.on_click(_terminate)
            return button
        else:
            return None

    # [feature] frontend:FixedSession.save_and_quit_file_path
    def save_and_quit_file_path(self) -> str:
        """Get the flag-file path that signals the solver to save and quit.

        If this file exists, the solver will save the session and quit.
        After the session is saved, the file is removed.

        Example:
            Check for the save-and-quit sentinel file::

                path = session.save_and_quit_file_path()
                print(os.path.exists(path))
        """
        return _rust.save_and_quit_file_path(self.info.path)

    # [feature] frontend:FixedSession.save_and_quit
    def save_and_quit(self):
        """Save the session and quit the solver.

        The solver saves before its next step, and the checkpoint is named
        for the last frame written. A held run (:meth:`run_until_frame`)
        saves its held state, the state at the end of the step that crossed
        the held frame's time, which lies up to one step past it, and a
        resume continues from exactly that state.

        Example:
            Ask a running solver to checkpoint and exit gracefully::

                session.save_and_quit()
                while session.is_running():
                    time.sleep(1)
        """
        _rust.touch_save_and_quit(self.info.path)

    # --- frame stepping ------------------------------------------------
    #
    # A HELD run keeps its process, its device and every buffer alive and
    # waits between two steps; nothing is checkpointed. The solver stops once
    # it has written the frame asked for, writes `output/held`, and continues
    # when the hold grows, is released, or is saved and quit. It writes frame
    # F after the step that crosses F / fps, so the held state is that step's
    # end, up to one step past F / fps. While it is held the caller may
    # rewrite the force field and the scene-wide `dyn()` schedule, and the
    # solver takes both before its next step.

    # [feature] frontend:FixedSession.held_frame
    def held_frame(self) -> Optional[int]:
        """The frame the solver is held at, or ``None`` when it is not held.

        Example:
            ::

                session.run_until_frame(10)
                assert session.held_frame() == 10
        """
        # The solver removes `held` while this poll may be reading it, and
        # writes `hold_at_frame` while `_write_hold` replaces it. Both files
        # go through the extension, never Python's `open` or `os.replace`:
        # on Windows those make the solver's removal fail and the replace
        # refuse ("Access is denied") whenever the other side has the file
        # open. `ppf_cts_formats::hold` has the measurement.
        return _rust.read_held_frame(self.output.path)

    def _write_hold(self, frame: int, timeout: float) -> None:
        _rust.write_hold_at_frame(self.output.path, int(frame), float(timeout))

    # [feature] frontend:FixedSession.run_until_frame
    def run_until_frame(
        self, frame: int, timeout: float = 3600.0, poll: float = 0.05
    ) -> "FixedSession":
        """Run until frame ``frame`` is written, then hold the solver there.

        Starts the solver when it is not running, and continues a held one.
        Returns once the solver is held at ``frame``, or once the run has
        finished when ``frame`` is at or past its last frame.

        The solver writes frame F once a step has crossed its time F / fps,
        interpolating the pose back to that time, and holds between that
        step and the next. The HELD STATE is therefore the end of the step
        that wrote the frame, up to one step (``dt`` of the scene clock) past
        F / fps. Anything given to the held run (:meth:`update_force_field`,
        :meth:`update_params`) applies from the next step, which starts at
        the held state, so frame F + 1 is the first written frame it can
        change. With ``dt`` at the solver's cap, just below 1 / fps (where a
        ``dt`` of a frame or more lands), the held state lies just before
        frame F + 1's time, frame F + 1 is written from it almost unchanged,
        and the change shows from frame F + 2 on.

        Args:
            frame (int): The frame to stop after.
            timeout (float): Seconds the solver waits while held before it
                saves and quits on its own, so an abandoned hold costs a
                checkpoint rather than a GPU held forever. Defaults to one hour.
            poll (float): Seconds between checks of the solver's state.

        Raises:
            RuntimeError: If the solver exits, or ends without reaching
                ``frame``, instead of holding.

        Example:
            Drive a run frame by frame and steer its force field::

                session = app.session.create(fixed).build()
                session.run_until_frame(0)
                for f in range(1, 60):
                    x = session.get.vertex(session.held_frame())[0]
                    scene.force_field.clear().script(make_script(x))
                    session.update_force_field(scene.force_field)
                    session.step_frame()
                session.release()
        """
        frame = int(frame)
        held = self.held_frame()
        if held is not None and frame <= held:
            raise ValueError(
                f"the solver is held at frame {held}; run_until_frame needs a later frame"
            )
        self._write_hold(frame, timeout)
        if not self.is_running():
            self._hold_pending = True
            self.start(blocking=False)
        while True:
            held = self.held_frame()
            if held is not None and held >= frame:
                return self
            if self.finished():
                return self
            if not self.is_running():
                # The marker can land between the two checks above.
                held = self.held_frame()
                if held is not None and held >= frame:
                    return self
                if self.finished():
                    return self
                log_path, err_path = _rust.stdout_error_log_paths(self.info.path)
                tail = ""
                for p in (err_path, log_path):
                    if _disk_.exists(p):
                        with _disk_.open(p, encoding="utf-8", errors="replace") as f:
                            tail += "".join(f.readlines()[-20:])
                raise RuntimeError(
                    f"the solver exited before holding at frame {frame}:\n{tail}"
                )
            time.sleep(poll)

    # [feature] frontend:FixedSession.step_frame
    def step_frame(self, count: int = 1, timeout: float = 3600.0) -> "FixedSession":
        """Advance a held run by ``count`` frames and hold it again.

        Starts the run and holds it at frame ``count`` when it is not running.
        Anything given to the held run in between (:meth:`update_force_field`,
        :meth:`update_params`) applies from the first of these steps on, which
        starts at the held state, up to one step past the held frame's time
        (see :meth:`run_until_frame`).

        Args:
            count (int): How many frames to advance.
            timeout (float): As for :meth:`run_until_frame`.

        Returns:
            FixedSession: This session, held at the new frame (or finished, when
            that frame is at or past the run's last).

        Raises:
            RuntimeError: As for :meth:`run_until_frame`.

        Example:
            ::

                session.run_until_frame(0)
                session.step_frame()     # held at 1
                session.step_frame(5)    # held at 6
        """
        held = self.held_frame()
        base = held if held is not None else max(self.get.latest_frame(), 0)
        return self.run_until_frame(base + int(count), timeout=timeout)

    # [feature] frontend:FixedSession.release
    def release(self, blocking: Optional[bool] = None) -> "FixedSession":
        """Let a held run continue to its last frame.

        Like :meth:`start`, it returns at once inside a Jupyter notebook (the
        run continues in the background, for ``preview`` and ``stream``) and
        otherwise waits for the run to end. Pass ``blocking`` to choose.

        Raises:
            RuntimeError: If a waited-for run ends without finishing.

        Example:
            ::

                session.run_until_frame(30)
                session.release()   # a script waits here for the last frame
        """
        path = os.path.join(self.output.path, "hold_at_frame")
        if _disk_.exists(path):
            _disk_.remove(path)
        if blocking is None:
            blocking = not Utils.in_jupyter_notebook()
        if blocking:
            process = self._process
            with (
                _solver_bound_to_caller(process)
                if process is not None
                else contextlib.nullcontext()
            ):
                while self.is_running():
                    time.sleep(0.2)
            if not self.finished():
                log_path, err_path = _rust.stdout_error_log_paths(self.info.path)
                tail = ""
                for p in (err_path, log_path):
                    if _disk_.exists(p):
                        with _disk_.open(p, encoding="utf-8", errors="replace") as f:
                            tail += "".join(f.readlines()[-20:])
                raise RuntimeError(f"the released run ended without finishing:\n{tail}")
        return self

    def _require_held(self, what: str) -> int:
        held = self.held_frame()
        if held is None or not self.is_running():
            raise RuntimeError(
                f"{what} needs a held run; call run_until_frame() or step_frame() first"
            )
        return held

    def _mark_inputs_updated(self) -> None:
        with _disk_.open(os.path.join(self.output.path, "inputs_updated"), "w") as f:
            f.write("")

    # [feature] frontend:FixedSession.update_force_field
    def update_force_field(self, field) -> "FixedSession":
        """Replace the force field of a held run from the next step on.

        The next step starts at the held state, up to one step past the held
        frame's time (see :meth:`run_until_frame`), so frame ``held + 1`` is
        the first written frame the new field can change, and frame
        ``held + 2`` with ``dt`` at the solver's cap, just below a frame.

        Every source may be replaced: field objects of any kind, a Fluid and
        the implicitly solved kinds included, and scripts alike. A track's
        ``start`` and ``step`` and a :class:`FluidVolume`'s ``start`` are times
        on the run's own clock, which began at frame 0, so a ramp meant to
        begin now takes ``start=`` the held frame's time, ``held / fps``; the
        first step to read it starts up to one step later, at the held
        state. With the default ``start=0`` it would hold its last sample
        from the first step.

        The update steers this run only: the session's saved state, which
        :meth:`App.recover` reads and a rebuild exports, keeps the scene as
        built. When the update replaces files the built scene's fluid was
        read from, that state is saved again, so it can still be rebuilt.

        Args:
            field (ForceField): The field to use, typically ``scene.force_field``
                after editing it. The per-object weights stay as built, and a
                source's ``groups=`` names the groups the scene was built with.

        Returns:
            FixedSession: This session, for chaining.

        Raises:
            RuntimeError: The run is not held.
            ValueError: A source names a group no object is in, or a fluid
                frame (the new field's or the built scene's) read back from
                files has no copy left that holds it; raised before anything
                is replaced.
            FileNotFoundError: Such a frame's every copy is gone.

        Example:
            Swap the script for a steady push, then add a vortex that ramps up
            from the held frame on::

                scene.force_field.clear().script('''
                def eval(x, y, z, t):
                    return (0.0, 5.0, 0.0)
                ''')
                session.update_force_field(scene.force_field)
                session.step_frame()

                # The held frame's time, fps being the session's "fps".
                now = session.held_frame() / fps
                scene.force_field.add("vortex", strength=[0.0, 4.0], start=now,
                                      step=1.0)
                session.update_force_field(scene.force_field)
                session.step_frame()
        """
        from ._force_field_ import FIELD_DIR, hold_fluid_frames, resolve_targets
        from ._force_field_ import write_session as _write_force_field

        self._require_held("update_force_field")
        fixed = self._session.fixed_scene
        n_vert = len(fixed._vert[1])
        # The weights and the group map are the built scene's: the update
        # replaces the sources, and they target the groups the scene was built
        # with.
        context = fixed._force_field_context
        fields, scripts, mask = resolve_targets(field, context["group_vertices"], n_vert)
        weight = context["weight"]
        directory = os.path.join(self.info.path, FIELD_DIR)
        built = fixed._force_field["fields"] if fixed._force_field is not None else []
        # The saved state (fixed_session.pickle) may name the built scene's
        # fluid files here, which the update replaces.
        resave = fixed._force_field_copies_under(directory)
        # A fluid read back from the files about to be removed, the new
        # field's or the built scene's, must outlive them; every frame is
        # checked before anything is removed.
        hold_fluid_frames(list(fields) + list(built), directory)
        if _disk_.isdir(directory):
            _disk_.rmtree(directory)
        _write_force_field(self.info.path, fields, scripts, weight, mask)
        self._mark_inputs_updated()
        if resave:
            # Each built frame now refers to a copy that holds it, or travels
            # in the saved state itself.
            self._session._save_fixed_session(self)
        return self

    # [feature] frontend:FixedSession.update_params
    def update_params(self) -> "FixedSession":
        """Re-export ``session.param`` for a held run, from the next step on.

        Only the ``dyn()`` schedules of the scene-wide keys the solver can
        animate (``gravity``, ``wind``, ``air-density``, ``air-friction``,
        ``isotropic-air-friction``, ``dt``, ``playback``) and the per-object
        velocity schedules take effect; a schedule is a function of absolute
        simulation time, so keys written for times already past change
        nothing. Collision windows cannot change mid-run and are refused.

        Example:
            ::

                session.session.param.dyn("gravity").time(2.0).change([0, 9.8, 0])
                session.update_params()
                session.step_frame()
        """
        self._require_held("update_params")
        self._session.param.export(self.info.path)
        self._mark_inputs_updated()
        return self

    def _save_and_quit_button(self, description: str = "Save and Quit"):
        """Create a save-and-quit button.

        Args:
            description (str, optional): The button description.

        Returns:
            Optional[widgets.Button]: The save-and-quit button.
        """
        if Utils.in_jupyter_notebook():
            import ipywidgets as widgets

            async def _save_and_quit_async(button):
                button.disabled = True
                button.description = "Requesting..."
                self.save_and_quit()
                while self.is_running():
                    await asyncio.sleep(0.25)
                self._process = None
                button.description = "Done"

            def _save_and_quit(button):
                asyncio.ensure_future(_save_and_quit_async(button))

            button = widgets.Button(description=description)
            button.on_click(_save_and_quit)
            return button
        else:
            return None

    # [feature] frontend:FixedSession.update_options
    def update_options(self, options: dict) -> dict:
        """Return a copy of ``options`` with missing defaults filled in.

        Args:
            options (dict): User-supplied render options.

        Returns:
            dict: A new dictionary combining ``options`` with the session's
            default option values.

        Example:
            Add the session's default render flags to a user-provided
            options dict::

                opts = session.update_options({"flat_shading": True})
        """
        options = dict(options)
        for key, value in self._default_opts.items():
            if key not in options:
                options[key] = value
        return options

    # [feature] frontend:FixedSession.preview
    def preview(
        self,
        options: Optional[dict] = None,
        live_update: bool = True,
        engine: str = "threejs",
    ) -> Optional["Plot"]:
        """Live-view the session inside a Jupyter notebook.

        Outside Jupyter this is a no-op and returns ``None``.

        Args:
            options (dict, optional): The render options.
            live_update (bool, optional): Whether to enable live updates.
                Defaults to ``True``.
            engine (str, optional): The rendering engine. Defaults to
                ``"threejs"``.

        Returns:
            Optional[Plot]: The plot object, or ``None`` when not running
            inside a Jupyter notebook.

        Example:
            Kick off a run and watch it in-notebook while tailing stdout::

                session.start().preview()   # live frame playback
                session.stream()            # tail solver stdout
        """
        if options is None:
            options = {}
        options = self.update_options(options)
        if Utils.in_jupyter_notebook():
            import ipywidgets as widgets

            from IPython.display import display

            fixed_scene = self.fixed_scene
            if fixed_scene is None:
                raise ValueError("Scene must be initialized")
            else:
                result = self.get.vertex()
                if result is None:
                    vert, curr_frame = fixed_scene.vertex(True), 0
                else:
                    vert, curr_frame = result
                plot = fixed_scene.preview(
                    vert, options, show_slider=False, engine=engine
                )

            table = widgets.HTML()
            terminate_button = self._terminate_button()
            save_and_quit_button = self._save_and_quit_button()

            if live_update and self.is_running():

                def update_dataframe(table, curr_frame):
                    summary = self.get.log.summary()
                    max_stretch = summary.get("stretch")
                    data = {
                        "Frame": [curr_frame],
                        "Time/Frame": [summary.get("time-per-frame")],
                        "Time/Step": [summary.get("time-per-step")],
                        "#Contact": [summary.get("num-contact")],
                        "#Newton": [summary.get("newton-steps")],
                        "#PCG": [summary.get("pcg-iter")],
                    }
                    if max_stretch is not None:
                        data["Max Stretch"] = [max_stretch]
                    from ._utils_ import dict_to_html_table

                    table.value = dict_to_html_table(
                        data, classes="table table-striped"
                    )

                async def live_preview_async():
                    """Async coroutine for live preview updates.

                    Using async instead of threading allows the event loop to process
                    button events between updates, preventing UI unresponsiveness.
                    """
                    nonlocal plot
                    nonlocal terminate_button
                    nonlocal save_and_quit_button
                    nonlocal table
                    nonlocal options
                    nonlocal curr_frame
                    try:
                        assert plot is not None
                        assert self.fixed_scene is not None
                        while True:
                            last_frame = self.get.latest_frame()
                            if curr_frame != last_frame:
                                curr_frame = last_frame
                                result = self.get.vertex(curr_frame)
                                if result is not None:
                                    vert, _ = result
                                    color = self.fixed_scene.color(vert, options)
                                    update_dataframe(table, curr_frame)
                                    plot.update(vert, color)
                            if not self.is_running():
                                break
                            await asyncio.sleep(self._update_preview_interval)
                        assert terminate_button is not None
                        assert save_and_quit_button is not None
                        terminate_button.disabled = True
                        terminate_button.description = "Terminated"
                        save_and_quit_button.disabled = True
                        await asyncio.sleep(self._update_preview_interval)
                        last_frame = self.get.latest_frame()
                        update_dataframe(table, last_frame)
                        vertex_data = self.get.vertex(last_frame)
                        if vertex_data is not None:
                            vert, _ = vertex_data
                            color = self.fixed_scene.color(vert, options)
                            plot.update(vert, color)
                    except Exception as e:
                        print(f"live_preview error: {e}")

                async def live_table_async():
                    """Async coroutine for table updates."""
                    nonlocal table
                    try:
                        while True:
                            update_dataframe(table, curr_frame)
                            if not self.is_running():
                                break
                            await asyncio.sleep(self._update_table_interval)
                    except Exception as e:
                        print(f"live_table error: {e}")

                # Use async coroutines instead of threads to allow event loop
                # to process button events between updates
                asyncio.ensure_future(live_preview_async())
                asyncio.ensure_future(live_table_async())
                display(widgets.HBox((terminate_button, save_and_quit_button)))

            display(table)
            return plot
        else:
            return None

    # [feature] frontend:FixedSession.animate
    def animate(
        self, options: Optional[dict] = None, engine: str = "threejs",
    ) -> "FixedSession":
        """Show the animation inside a Jupyter notebook.

        Outside Jupyter this is a no-op. Loads all available frames from
        disk and exposes a slider plus a reload button to pull in frames
        produced after the initial load.

        Args:
            options (dict, optional): The render options.
            engine (str, optional): The rendering engine. Defaults to
                ``"threejs"``.

        Returns:
            FixedSession: This session.

        Example:
            Replay frames once the run has finished (or has enough frames
            on disk)::

                session.animate()
        """
        if options is None:
            options = {}
        options = self.update_options(options)

        if Utils.in_jupyter_notebook():
            import ipywidgets as widgets

            from IPython.display import display

            fixed_scene = self.fixed_scene
            if fixed_scene is None:
                raise ValueError("Scene must be initialized")
            else:
                vert0 = fixed_scene.vertex(True)
                plot = fixed_scene.preview(
                    vert0,
                    options,
                    show_slider=False,
                    engine=engine,
                )
                if fixed_scene is not None:
                    # Wait for at least one frame to be ready
                    frame_count = self.get.latest_frame()
                    if frame_count == 0:
                        print(
                            "Waiting for simulation to generate at least one frame..."
                        )
                        while self.get.latest_frame() == 0:
                            if not self.is_running():
                                print(
                                    "Simulation finished but no frames were generated."
                                )
                                return self
                            time.sleep(0.5)
                        frame_count = self.get.latest_frame()
                        print(f"Found {frame_count} frame(s). Loading animation...")

                    vert_list = []
                    for i in tqdm(range(frame_count), desc="loading frames"):
                        result = self.get.vertex(i)
                        if result is not None:
                            vert, _ = result
                            vert_list.append(vert)

                    # Create status label and reload button
                    status_label = widgets.Label(
                        value=f"Loaded {len(vert_list)} frames"
                    )
                    reload_button = widgets.Button(description="Reload")
                    display(widgets.HBox([reload_button, status_label]))

                    def update(frame=1):
                        nonlocal vert_list
                        nonlocal plot
                        assert plot is not None
                        if fixed_scene is not None and frame - 1 < len(vert_list):
                            vert = vert_list[frame - 1]
                            color = fixed_scene.color(vert, options)
                            # Always recompute normals for correct lighting
                            plot.update(vert, color, recompute_normals=True)

                    # Create the interactive slider
                    slider = widgets.IntSlider(
                        min=1, max=frame_count, step=1, value=1, description="frame"
                    )
                    output = widgets.interactive_output(update, {"frame": slider})

                    def _reload(button):
                        self._reload_animation(
                            button, vert_list, slider, status_label
                        )

                    reload_button.on_click(_reload)

                    # Display slider and output
                    display(slider, output)
        return self

    def _reload_animation(self, button, vert_list, slider, status_label) -> None:
        """Pull the frames written since the last load into ``vert_list``.

        A failed read is shown in ``status_label``; the button is released
        either way.
        """
        button.disabled = True
        button.description = "Reloading..."
        try:
            new_frame_count = self.get.latest_frame()
            if new_frame_count > len(vert_list):
                for i in range(len(vert_list), new_frame_count):
                    result = self.get.vertex(i)
                    if result is not None:
                        vert, _ = result
                        vert_list.append(vert)
                slider.max = new_frame_count
                status_label.value = f"Loaded {len(vert_list)} frames"
        except Exception as e:
            status_label.value = f"Reload failed: {e}"
        finally:
            button.description = "Reload"
            button.disabled = False

    # [feature] frontend:FixedSession.stream
    def stream(self, n_lines=40) -> "FixedSession":
        """Stream the tail of the session stdout log inside a Jupyter notebook.

        Outside Jupyter this is a no-op.

        Args:
            n_lines (int, optional): The number of trailing lines to
                display. Defaults to ``40``.

        Returns:
            FixedSession: This session.

        Example:
            Kick off a run and watch both the live preview and stdout tail
            in a notebook cell::

                session.start().preview()
                session.stream()
        """
        if Utils.in_jupyter_notebook():
            import ipywidgets as widgets

            from IPython.display import display

            log_widget = widgets.HTML()
            display(log_widget)
            button = widgets.Button(description="Stop Live Stream")
            terminate_button = self._terminate_button()
            save_and_quit_button = self._save_and_quit_button()
            display(widgets.HBox((button, terminate_button, save_and_quit_button)))

            assert button is not None
            assert terminate_button is not None
            assert save_and_quit_button is not None

            stop = False
            log_path, err_path = _rust.stdout_error_log_paths(self.info.path)
            if _disk_.exists(log_path):

                def live_stream(self):
                    nonlocal stop
                    nonlocal button
                    nonlocal log_widget
                    nonlocal log_path
                    nonlocal err_path
                    nonlocal terminate_button
                    nonlocal save_and_quit_button

                    assert button is not None
                    assert terminate_button is not None
                    assert save_and_quit_button is not None

                    while not stop:
                        # Read last n_lines from log file (cross-platform)
                        # via Rust; the helper handles the missing-file
                        # case and the lines[-n:] + strip() squash.
                        tail_output = _rust.read_log_tail_joined(log_path, n_lines)
                        log_widget.value = (
                            CONSOLE_STYLE
                            + f"<pre style='no-scroll'>{tail_output}</pre>"
                        )
                        if not self.is_running():
                            log_widget.value += "<p style='color: red;'>Terminated.</p>"
                            lines = _rust.read_lines_with_newlines(err_path)
                            if len(lines) > 0:
                                log_widget.value += "<p style='color: red;'>"
                                for line in lines:
                                    log_widget.value += line + "\n"
                                log_widget.value += "</p>"

                            button.disabled = True
                            terminate_button.disabled = True
                            save_and_quit_button.disabled = True
                            break
                        time.sleep(self._update_terminal_interval)

                thread = threading.Thread(target=live_stream, args=(self,))
                thread.start()

                async def toggle_stream_async(b):
                    nonlocal stop
                    nonlocal thread
                    if thread.is_alive():
                        stop = True
                        b.disabled = True
                        b.description = "Stopping..."
                        while thread.is_alive():
                            await asyncio.sleep(0.1)
                        b.disabled = False
                        b.description = "Start Live Stream"
                    else:
                        thread = threading.Thread(target=live_stream, args=(self,))
                        stop = False
                        thread.start()
                        b.description = "Stop Live Stream"

                def toggle_stream(b):
                    asyncio.ensure_future(toggle_stream_async(b))

                button.on_click(toggle_stream)
            else:
                log_widget.value = "No log file found."
                terminate_button.disabled = True
                save_and_quit_button.disabled = True
                button.disabled = True

        return self

    # [feature] frontend:FixedSession.fixed_scene
    @property
    def fixed_scene(self) -> Optional[FixedScene]:
        """Get the fixed scene.

        Example:
            Retrieve the bound scene from a fixed session::

                fixed = app.session.create(scene).build()
                scene_ref = fixed.fixed_scene
        """
        return self._session.fixed_scene


# [feature] frontend:Session
class Session:
    """Class to setup a simulation session.

    Instances are created via :meth:`SessionManager.create`, configured via
    the :attr:`param` manager, then finalized with :meth:`build` to produce
    a :class:`FixedSession`.

    Example:
        Configure a session and build it into a runnable fixed session::

            session = app.session.create(scene)
            session.param.set("frames", 120).set("dt", 0.01)
            fixed_session = session.build()
            fixed_session.start(blocking=True)
    """

    def __init__(
        self,
        app_name: str,
        app_root: str,
        proj_root: str,
        data_dirpath: str,
        name: str,
        autogenerated: Optional[int] = None,
    ):
        """Initialize the Session class.

        Args:
            app_name (str): The name of the application.
            app_root (str): The root directory of the application.
            proj_root (str): The root directory of the project.
            data_dirpath (str): The data directory path.
            name (str): The name of the session.
            autogenerated (Optional[int]): Counter value if autogenerated, None otherwise.
        """
        app_root = _disk_.output(app_root)
        proj_root = _disk_.user_input(proj_root)
        data_dirpath = _disk_.output(data_dirpath)
        self._app_name = app_name
        self._name = name
        self._app_root = app_root
        self._proj_root = proj_root
        self._data_dirpath = data_dirpath
        self._autogenerated = autogenerated
        self._fixed_scene = None
        self._fixed_session = None
        self._param = ParamManager()

    # [feature] frontend:Session.param
    @property
    def param(self) -> ParamManager:
        """Get the session parameter manager.

        Example:
            Configure solver parameters before building the session::

                session = app.session.create(scene)
                session.param.set("frames", 120).set("dt", 0.01)
        """
        return self._param

    # [feature] frontend:Session.fixed_scene
    @property
    def fixed_scene(self) -> Optional[FixedScene]:
        """Get the fixed scene.

        Returns:
            Optional[FixedScene]: The fixed scene object.

        Example:
            Inspect the bound scene before finalizing::

                session = app.session.create(scene)
                print(session.fixed_scene)
        """
        return self._fixed_scene

    # [feature] frontend:Session.fixed_session
    @property
    def fixed_session(self) -> Optional[FixedSession]:
        """Get the fixed session.

        Returns:
            Optional[FixedSession]: The fixed session object, or ``None`` if
            :meth:`build` has not been called yet.

        Example:
            Access the built runnable session after calling :meth:`build`::

                session = app.session.create(scene)
                session.build()
                fixed = session.fixed_session
        """
        return self._fixed_session

    # [feature] frontend:Session.proj_root
    @property
    def proj_root(self) -> str:
        """Get the project root directory.

        Example:
            Print the project root for the current session::

                session = app.session.create(scene)
                print(session.proj_root)
        """
        return self._proj_root

    # [feature] frontend:Session.app_name
    @property
    def app_name(self) -> str:
        """Get the application name.

        Example:
            Read the owning application name::

                session = app.session.create(scene)
                print(session.app_name)
        """
        return self._app_name

    # [feature] frontend:Session.name
    @property
    def name(self) -> str:
        """Get the session name.

        Example:
            Retrieve the session name for logging or display::

                session = app.session.create(scene)
                print(session.name)
        """
        return self._name

    # [feature] frontend:Session.app_root
    @property
    def app_root(self) -> str:
        """Get the application root directory.

        Example:
            Locate the application root on disk::

                session = app.session.create(scene)
                print(session.app_root)
        """
        return self._app_root

    def _check_ready(self):
        """Check if the session is ready."""
        if self._fixed_scene is None:
            raise ValueError("Scene must be initialized")

    # [feature] frontend:Session.delete
    def delete(self):
        """Delete the on-disk session directory.

        The path matches :attr:`FixedSession.info.path`, so this removes the
        same directory whether or not :meth:`build` has run. The rust helper
        tolerates a missing directory, so deleting a never-built session is a
        no-op.

        Example:
            Remove the on-disk session directory before a clean rerun::

                session.delete()
        """
        _rust.delete_session_dir(os.path.join(self._app_root, self._name))

    # [feature] frontend:Session.init
    def init(self, scene: FixedScene) -> "Session":
        """Attach a fixed scene to this session.

        Args:
            scene (FixedScene): The fixed scene.

        Returns:
            Session: This session, for chaining.

        Example:
            :meth:`SessionManager.create` calls this internally, but it can
            also be used to re-bind a scene to an existing session::

                session.init(scene).param.set("frames", 60)
        """
        self._fixed_scene = scene
        return self

    # [feature] frontend:Session.build
    def build(self, preserve_output: bool = False) -> FixedSession:
        """Build and persist a :class:`FixedSession` from this session.

        Pickles the built session into its directory and creates a symlink
        (or a ``.txt`` fallback on Windows without symlink privileges) under
        the data dir for convenient access.

        Args:
            preserve_output (bool): When True, keep the solver ``output/``
                subtree (saved checkpoints) while re-exporting the scene
                input, so a resume can re-decode edited animation without
                wiping the states.

        Returns:
            FixedSession: The newly built fixed session.

        Raises:
            ValueError: The scene cannot be solved under the session's
                parameters, and nothing has been written: its smallest
                contact gap is below what the step size can solve, or
                ``precond`` names no preconditioner, or it names
                ``"multigrid"`` and the scene holds a rigid body.

        Example:
            Finalize a configured session and start it::

                session.param.set("frames", 60).set("dt", 0.01)
                fixed_session = session.build()
                fixed_session.start(blocking=True)
        """
        if self._fixed_scene is not None:
            # Before anything is written: a gap the step cannot solve is a
            # refusal of the session, not a session to be found broken later.
            refuse_bad_session_values(self._param)
            refuse_unsolvable_scene(self._fixed_scene, self._param)
            # The same for a preconditioner the scene cannot be solved with,
            # or one that is not a preconditioner at all.
            refuse_unsolvable_preconditioner(self._fixed_scene, self._param)
            # A rope with a hair's diameter would catch far too much wind, so the
            # log says what each rod in a fluid sim stands for.
            for note in strand_notes(self._fixed_scene._fluid_sim):
                print(note)
        self._fixed_session = FixedSession(self, preserve_output=preserve_output)
        symlink_name = _rust.session_build_symlink_name(
            self._app_name,
            self._name,
            self._autogenerated,
        )
        self._save_fixed_session(self._fixed_session, symlink_name)
        return self._fixed_session

    def _save_fixed_session(
        self, fixed_session: FixedSession, name: Optional[str] = None
    ):
        """Save the fixed session to a recoverable file and create a symlink."""
        from . import _cbor_bridge_ as _cbor

        _, session_path = _rust.session_fixed_dir_layout(
            self._app_root, fixed_session.info.name
        )
        # Native CBOR envelope: structured fields the user can inspect
        # with any CBOR reader, plus a ``pickle_blob`` for the deep
        # ``Session`` / ``ParamHolder`` / ``FixedScene`` graph that
        # has no schema-level CBOR representation today.
        pickled = pickle.dumps(fixed_session)
        payload = fixed_session_to_cbor_dict(fixed_session, pickled)
        with _disk_.open(session_path, "wb") as f:
            f.write(_cbor.dumps_envelope(_cbor.KIND_FIXED_SESSION, payload))

        if name:
            symlink_path = _rust.session_symlink_target_path(self._data_dirpath, name)
            _disk_.makedirs(os.path.dirname(symlink_path), exist_ok=True)

            if _disk_.islink(symlink_path):
                _disk_.unlink(symlink_path)
            elif _disk_.exists(symlink_path):
                _disk_.remove(symlink_path)

            try:
                _disk_.symlink(fixed_session.info.path, symlink_path)
            except OSError:
                # On Windows, symlinks may require elevated privileges
                # Fall back to writing a text file with the path
                with _disk_.open(symlink_path + ".txt", "w") as f:
                    f.write(fixed_session.info.path)


def fixed_session_to_cbor_dict(
    fixed_session: "FixedSession", pickle_blob: bytes
) -> dict:
    """Build the native CBOR map payload for a recoverable fixed session.

    Inspectable metadata (name, on-disk paths, basic param state)
    sits at the top level so a generic CBOR reader can identify a
    saved session without unpickling. ``pickle_blob`` carries the
    full ``Session`` / ``ParamHolder`` / ``FixedScene`` graph for
    rehydration in :meth:`App.recover`, chunked so that reading a
    large session back does not run into the quadratic decode
    described at ``_cbor_bridge_.PICKLE_CHUNK_BYTES``.
    """
    from . import _cbor_bridge_ as _cbor
    params: dict[str, Any] = {}
    for key, val in fixed_session.session.param.items():
        # Only keep CBOR-friendly scalar metadata; complex values
        # (arrays, schedule tuples) survive via ``pickle_blob``.
        if isinstance(val, (bool, int, float, str, type(None))):
            params[str(key)] = val

    info = fixed_session.info
    output_path = fixed_session.output.path

    return {
        "info_name": info.name,
        "info_path": info.path,
        "output_path": output_path,
        "cmd_path": getattr(fixed_session, "_cmd_path", "") or "",
        "params": params,
        "pickle_blob": _cbor.chunk_pickle_blob(pickle_blob),
    }
