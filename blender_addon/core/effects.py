# File: effects.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Typed, frozen effect classes for the event-driven state machine.
# Effects are pure *descriptions* of side-effects to perform -- they carry
# no behavior.  The ``EffectRunner`` (effect_runner.py) is the only place
# where effects are actually executed.
#
# Separating "deciding what to do" (transitions.py) from "doing it"
# (effect_runner.py) is the key architectural principle:
#   - transitions.py is a pure function (testable, no I/O)
#   - effect_runner.py is the impure shell (real I/O, threads)

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class Effect:
    """Base class for all effects."""


# ---------------------------------------------------------------------------
# Connection effects (run on background thread)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DoConnect(Effect):
    """Open a connection to the remote host."""
    backend_type: str = ""       # "ssh" | "docker" | "local" | "win_native" | "mac_native"
    config: dict = field(default_factory=dict)
    server_port: int = 0


@dataclass(frozen=True)
class DoDisconnect(Effect):
    """Close the current connection."""


@dataclass(frozen=True)
class DoValidateRemotePath(Effect):
    """Validate that required paths exist on the remote."""


# ---------------------------------------------------------------------------
# Server lifecycle effects (run on background thread)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DoLaunchServer(Effect):
    """Start the remote solver server process.

    ``cuda_device`` is the display index and ``cuda_device_uuid`` the stable
    launch identity. Automatic uses -1 and an empty UUID.

    ``device`` and ``gpu_backend`` name which BUILD a remote server comes out
    of, empty for "whatever the backend holds". See ``StartServerRequested``.
    """

    cuda_device: int = -1
    cuda_device_uuid: str = ""
    device: str = ""
    gpu_backend: str = ""
    # `--idle-timeout` for the launch; see ``StartServerRequested``.
    idle_timeout: int | None = None


@dataclass(frozen=True)
class DoStopServer(Effect):
    """Stop (pkill) the remote solver server process."""


# ---------------------------------------------------------------------------
# Server query effects (run on background thread)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DoQuery(Effect):
    """Send a JSON query to the solver server and dispatch ServerPolled."""
    request: dict[str, Any] = field(default_factory=dict)
    # The id of the user's query this request is (QueryRequested), carried
    # back on its answer; 0 for any other.
    command_id: int = 0


# ---------------------------------------------------------------------------
# Data transfer effects (run on background thread)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DoSendData(Effect):
    """Send binary data to *remote_path* on the server; the report
    (``SendDataComplete``) carries ``command_id``."""
    remote_path: str = ""
    data: bytes = b""
    command_id: int = 0


@dataclass(frozen=True)
class DoUploadAtomic(Effect):
    """Ship ``data.pickle`` and ``param.pickle`` to the server as one
    atomic transaction; on success dispatches ``UploadPipelineComplete``.

    Either payload may be empty to skip the corresponding file, but at
    least one must be non-empty. ``param_hash`` is the client-computed
    fingerprint of the param payload (see
    ``encoder.params.compute_param_hash``); the server stores it
    alongside ``upload_id.txt`` and echoes it on every status response.
    """
    project_root: str = ""
    data: bytes = b""
    param: bytes = b""
    data_hash: str = ""
    param_hash: str = ""
    # The request's id, and whether it is a Transfer's: the report of the
    # upload carries both (``UploadPipelineComplete``).
    upload_id: int = 0


@dataclass(frozen=True)
class DoReceiveData(Effect):
    """Receive binary data from *remote_path* on the server.

    The result is dispatched as ``ReceiveDataComplete(data=...)``, with
    ``command_id``, so that the caller can pick it up.
    """
    remote_path: str = ""
    command_id: int = 0


# ---------------------------------------------------------------------------
# Fetch / animation effects
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DoFetchMap(Effect):
    """Download map.pickle and surface_map.pickle from the remote, for the
    Fetch All ``fetch_id``."""
    root: str = ""
    fetch_id: int = 0


@dataclass(frozen=True)
class DoFetchFrames(Effect):
    """Download vertex data for a range of frames.

    If *only_latest* is True, only the most recent frame is fetched (used
    during live simulation polling). Otherwise it is the download of the
    Fetch All ``fetch_id``, whose reports carry that id.
    """
    root: str = ""
    frame_count: int = 0
    already_fetched: list[int] = field(default_factory=list)
    only_latest: bool = False
    fetch_id: int = 0


# ---------------------------------------------------------------------------
# Exec effects (run on background thread)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DoExec(Effect):
    """Execute a shell command on the remote; the report (``ExecComplete``)
    carries ``command_id``."""
    command: str = ""
    shell: bool = False
    command_id: int = 0


# ---------------------------------------------------------------------------
# Abort / interrupt effects
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DoSetInterrupt(Effect):
    """Set the interrupt flag so that in-flight I/O operations abort."""


@dataclass(frozen=True)
class DoClearInterrupt(Effect):
    """Clear the interrupt flag."""


# ---------------------------------------------------------------------------
# Animation buffer effects (main thread)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DoSetFetchedFrames(Effect):
    """Give the runner a new list of fetched frames (``frames``), or keep its
    list (``None``). A fetch job queued before it sees the list replaced and
    drops what it would have added."""
    frames: tuple[int, ...] | None = None


@dataclass(frozen=True)
class DoClearAnimation(Effect):
    """Clear the animation frame buffer."""


@dataclass(frozen=True)
class DoClearFetchedRecord(Effect):
    """Clear the scene's record of fetched frames: they came from an upload
    the server no longer holds."""


@dataclass(frozen=True)
class DoKeepFetchedUpTo(Effect):
    """Keep the fetched frames up to ``frame`` and drop those after it, in
    the scene's record (whose entries are then stamped with ``run``) and in
    the runner's list, which becomes what the record keeps: a run resumed
    from the run the frames are of, at ``frame``, rewrites only the frames
    after it."""
    frame: int = 0
    run: str = ""


@dataclass(frozen=True)
class DoDropFetchedAfter(Effect):
    """Drop the frames after ``frame`` from the scene's record of fetched
    frames: the run this add-on resumed from ``frame`` rewrites them. The
    runner's list was handed the frames up to it with the request."""
    frame: int = 0


@dataclass(frozen=True)
class DoRunTakenUp(Effect):
    """The Run this add-on asked for is settled and not turned down: clear
    the scene's record of fetched frames and run the facade's
    ``on_taken_up`` hook of that Run (the scene's animation is cleared
    there), since the new run rewrites every frame."""


@dataclass(frozen=True)
class DoUploadLanded(Effect):
    """A scene upload (a Transfer's, or one with no build after it) reached
    the server and landed:
    run the facade's ``on_landed`` hook of the request ``upload_id`` names
    (the scene records the transfer and clears its fetched animation there).
    The hook runs whether or not an Abort or a Terminate gave the upload up
    before its report came."""
    upload_id: int = 0


@dataclass(frozen=True)
class DoResetAnimationBuffer(Effect):
    """Reset every animation buffer slot to pre-fetch state: drop queued
    frames, zero the applied/total counters, forget the animation map.
    Emitted at the start of a fetch so stale state from a previous
    (possibly aborted) run can't leak through."""


# ---------------------------------------------------------------------------
# Terminate / save-and-quit effects (background thread)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DoTerminate(Effect):
    """Send terminate request to solver and wait for it to stop."""


@dataclass(frozen=True)
class DoSaveAndQuit(Effect):
    """Send save_and_quit request to solver."""


# ---------------------------------------------------------------------------
# UI / logging effects (main thread, immediate)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DoLog(Effect):
    """Write a message to the addon console."""
    message: str = ""


@dataclass(frozen=True)
class DoRedrawUI(Effect):
    """Tag Blender 3D viewport areas for redraw."""
