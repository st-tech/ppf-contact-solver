# File: _utils_.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# Thin Python shim over the Rust `_ppf_cts_py` utility surface
# (process discovery, fast-check flag, cache + CI path arithmetic,
# HTML table rendering). The methods that stay in Python use IPython
# (`Utils.in_jupyter_notebook`) or shell out to `nvidia-smi` via
# subprocess (`Utils.get_gpu_count`, `Utils.get_driver_version`).

import http.client
import os
import random
import socket
import ssl
import subprocess
import time
import urllib.error
import urllib.request

from typing import Optional

import numpy as np

from . import (
    _disk_,
    _rust,  # type: ignore[attr-defined]
)


def _as_c(arr, dtype):
    """Return a C-contiguous view of ``arr`` with the given dtype.

    The Rust kernels take ``PyReadonlyArray`` parameters and re-check
    C-contiguity, so the contiguous copy is load-bearing; the ``dtype``
    keeps the existing silent-cast behavior so callers that build
    indices with the platform-default int width keep working. ``None``
    passes through unchanged for the optional array arguments.
    """
    return None if arr is None else np.ascontiguousarray(arr, dtype=dtype)


def _tree_root() -> str:
    """The root of the tree this frontend was imported from.

    Resolved the same way ``App.get_data_dirpath`` resolves it, from this
    package's own file, because that is the only thing that reliably names the
    tree: the working directory is wherever the user happened to start, and a
    packaged tree keeps its cache and its data inside ITSELF, so handing the
    wrong root would put a distribution's state in the home directory it was
    packaged to stay out of.
    """
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# [feature] frontend:get_cache_dir
def get_cache_dir() -> str:
    """Get the ppf-cts cache directory."""
    path = _rust.get_cache_dir(_tree_root())
    confine(path, "the cache directory")
    return path


# THE ONE PLACE THE FRONTEND DECIDES A LOCATION OUTSIDE THE TREE IS ALLOWED.
# A packaged tree (one carrying the marker ``datamodel::app::is_selfcontained``
# reads) writes only inside itself; a developer checkout is unchanged. The
# rules are the Rust resolver's, reached through ``_rust``, so the server, the
# solver and this frontend cannot disagree about them.


def is_packaged() -> bool:
    """Whether this frontend runs from a packaged distribution."""
    return _rust.is_selfcontained(_tree_root())


def confine(path: str, what: str) -> str:
    """*path*, refused with ``PermissionError`` when it lies outside a
    packaged tree. Unchanged in a developer checkout."""
    if not is_packaged():
        return path
    return _rust.confine_to_tree(_tree_root(), path, what)


def apply_tree_env() -> None:
    """Point every location a library of this process picks for itself inside
    a packaged tree: the temporary directory, matplotlib's and numba's caches,
    the XDG directories and the GPU caches the solvers this process starts
    inherit. Run once, at the frontend's import, before any of those libraries
    has read its variable. Nothing happens in a developer checkout."""
    if not is_packaged():
        return
    import tempfile

    for name, value in _rust.resolve_tree_env(_tree_root()):
        os.environ[name] = value
    # ``tempfile`` caches its directory on first use, which may already have
    # happened in this interpreter.
    tempfile.tempdir = os.environ["TMPDIR"]


# [feature] frontend:fetch_asset
def fetch_asset(
    url: str,
    dest_path: str,
    attempts: int = 4,
    base_delay: float = 2.0,
    timeout: float = 10,
    ssl_context: Optional[ssl.SSLContext] = None,
) -> None:
    """Download ``url`` to ``dest_path``, retrying transient failures.

    A hosted asset (a GitHub release, for instance) sits behind a gateway
    that occasionally answers a request with a 502, 503 or 504 under load,
    and a dropped connection or a timeout is just as transient, so both
    are worth a bounded number of retries with backoff. An HTTP 4xx
    response, most commonly a 404, means the asset genuinely is not at
    this URL, so it is raised immediately instead of retried: retrying it
    would only delay a correct failure by the whole backoff budget. The
    file is written to a temporary path next to ``dest_path`` and moved
    into place only once the download completes, so an interrupted
    attempt can never leave a truncated file where a later run would
    treat it as a cached asset.

    Raises:
        RuntimeError: every attempt failed. The message names the URL,
            the attempt count, and the last error.
    """
    dest_path = _disk_.output(dest_path)
    # Named per process: two notebooks fetching the same asset at once (two
    # kernels, or a suite running scenes side by side) would otherwise write
    # one ``.part`` file together, and the replace below would publish the
    # interleaved bytes of both.
    tmp_path = f"{dest_path}.{os.getpid()}.part"
    last_error = None
    for attempt in range(attempts):
        try:
            with (
                urllib.request.urlopen(
                    url, timeout=timeout, context=ssl_context
                ) as response,
                _disk_.open(tmp_path, "wb") as out_file,
            ):
                out_file.write(response.read())
            _disk_.replace(tmp_path, dest_path)
            return
        except urllib.error.HTTPError as e:
            if e.code < 500:
                raise
            last_error = e
        except (
            urllib.error.URLError,
            # A CONNECTION DROPPED MID-BODY DOES NOT ARRIVE AS A URLError.
            # `urlopen` has already returned by then, so the failure surfaces
            # from `response.read()` as an http.client exception
            # (IncompleteRead, RemoteDisconnected) or an ssl.SSLError. Those are
            # the shape a flaky CDN actually produces, so leaving them out made
            # this retry cover the case that fails least often.
            http.client.HTTPException,
            ssl.SSLError,
            socket.timeout,
            TimeoutError,
            ConnectionError,
            OSError,
        ) as e:
            last_error = e
        if _disk_.exists(tmp_path):
            _disk_.remove(tmp_path)
        if attempt < attempts - 1:
            delay = base_delay * (2**attempt) + random.uniform(0, 0.5)
            print(
                f"fetch of {url} failed ({last_error}), "
                f"retrying in {delay:.1f}s [attempt {attempt + 2}/{attempts}]"
            )
            time.sleep(delay)
    raise RuntimeError(f"failed to fetch {url} after {attempts} attempts: {last_error}")


def get_export_base_path() -> str:
    """Resolve the export base path, honoring fast-check mode."""
    return _rust.get_export_base_path(_tree_root())


def dict_to_html_table(data: dict, classes: str = "table") -> str:
    """Render a column-oriented mapping to an HTML table."""
    columns = [(str(k), [str(x) for x in v]) for k, v in data.items()]
    return _rust.dict_to_html_table(columns, classes)


# [feature] frontend:Utils
class Utils:
    """Utility class for frontend.

    Example:
        Check whether the solver is running and stop it if so before
        kicking off a new simulation::

            from frontend import Utils

            if Utils.busy():
                Utils.terminate()
            print("gpus:", Utils.get_gpu_count())
    """

    # [feature] frontend:Utils.in_jupyter_notebook
    @staticmethod
    def in_jupyter_notebook() -> bool:
        """Determine if the code is running in a Jupyter notebook."""
        dirpath = os.path.dirname(os.path.abspath(__file__))
        if _rust.has_cli_or_ci_marker(dirpath):
            return False
        try:
            from IPython import get_ipython  # type: ignore

            shell = get_ipython().__class__.__name__
            return shell == "ZMQInteractiveShell"
        except (NameError, ImportError):
            return False

    # [feature] frontend:Utils.ci_name
    @staticmethod
    def ci_name() -> Optional[str]:
        """Determine if the code is running in a CI environment."""
        dirpath = os.path.dirname(os.path.abspath(__file__))
        return _rust.ci_name(dirpath)

    # [feature] frontend:Utils.is_fast_check
    @staticmethod
    def is_fast_check() -> bool:
        """Determine if fast check mode is enabled."""
        return _rust.is_fast_check()

    # [feature] frontend:Utils.platform_which
    @staticmethod
    def platform_which() -> str:
        """Return the platform discriminator ('windows' or 'unix') used by the Rust launcher helpers."""
        import platform

        return "windows" if platform.system() == "Windows" else "unix"

    # [feature] frontend:Utils.set_fast_check
    @staticmethod
    def set_fast_check(enabled: bool = True):
        """Set fast check mode."""
        _rust.set_fast_check(enabled)

    # [feature] frontend:Utils.get_ci_root
    @staticmethod
    def get_ci_root() -> str:
        """Get the path to the CI directory."""
        return _rust.get_ci_root(_tree_root())

    # [feature] frontend:Utils.get_ci_dir
    @staticmethod
    def get_ci_dir() -> str:
        """Get the path to the CI local directory."""
        ci_name = Utils.ci_name()
        assert ci_name is not None
        return _rust.get_ci_dir(_tree_root(), ci_name)

    # [feature] frontend:Utils.get_gpu_count
    @staticmethod
    def get_gpu_count() -> int:
        """Number of NVIDIA GPUs visible to nvidia-smi."""
        try:
            result = subprocess.run(
                ["nvidia-smi", "-L"],
                capture_output=True,
                text=True,
                check=True,
                timeout=10,
            )
            lines = [
                l for l in result.stdout.strip().split("\n") if l.startswith("GPU ")
            ]
            return len(lines)
        except subprocess.CalledProcessError as e:
            print("Error occurred while running nvidia-smi:", e)
            return 0
        except (subprocess.TimeoutExpired, FileNotFoundError):
            print("nvidia-smi not found. Is NVIDIA driver installed?")
            return 0

    # [feature] frontend:Utils.get_driver_version
    @staticmethod
    def get_driver_version() -> Optional[int]:
        """Major NVIDIA driver version, or None if nvidia-smi is unavailable."""
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                check=True,
                timeout=10,
            )
            return int(result.stdout.strip().split(".")[0])
        except subprocess.CalledProcessError as e:
            print("Error occurred while running nvidia-smi:", e)
            return None
        except (subprocess.TimeoutExpired, FileNotFoundError):
            print("nvidia-smi not found. Is NVIDIA driver installed?")
            return None

    # [feature] frontend:Utils.check_gpu
    @staticmethod
    def check_gpu():
        """Check that the backend a run uses can run on this machine.

        Asks that backend's own solver (``ppf-contact-solver --probe``), whose
        answer carries the backend's precise refusal, and raises with it.
        """
        from . import _require_usable_backend

        _require_usable_backend()

    terminate = staticmethod(_rust.terminate_solver)
    busy = staticmethod(_rust.solver_busy)
