# File: frontend/tests/_session_release_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# ``start(force=True)`` over a running solver launches the new one only once
# the old one has released the session.
#
# A solver refuses to start while another solver of its session holds the
# session's liveness lock (``status.lock``). ``start(force=True)`` told the
# running solver to stop and launched at once, so the new solver met the old
# one's lock. It now waits until the old one has exited and the lock is free,
# with no time limit: a solver that does not exit a grace after it was told is
# killed. A lock held by a process that is not a solver is an error, since no
# wait ends it.
#
# The old solver here is a Python child holding the lock the way a solver
# does (flock), so the waits are the real ones.

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

pytestmark = pytest.mark.skipif(os.name != "posix", reason="the stand-in solver locks with flock")

# Holds the lock, says so, then exits on its own after `exit_after` seconds,
# or never; SIGTERM ignored when asked to be, as a stuck solver would.
_HOLDER = r"""
import fcntl, signal, sys, time
lock = open(sys.argv[1], "a+")
fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
if sys.argv[3] == "ignore":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
open(sys.argv[2], "w").close()
exit_after = float(sys.argv[4])
time.sleep(exit_after if exit_after >= 0 else 3600)
"""


class _Session:
    """The members ``_await_session_released`` reads, without a built scene."""

    _RELEASE_GRACE_S = 0.5

    def __init__(self, output_dir: Path):
        self.output = SimpleNamespace(path=str(output_dir))
        self.printed: list[str] = []

    def print(self, message: str) -> None:
        self.printed.append(message)


def _bind(session):
    from frontend._session_ import FixedSession

    session._await_session_released = FixedSession._await_session_released.__get__(session)
    return session


@pytest.fixture
def output(tmp_path, monkeypatch):
    # The solver scan sees this process's descendants only: a solver running
    # on the host is not this test's.
    monkeypatch.setenv("PPF_SOLVER_SCAN_DESCENDANTS", "1")
    out = tmp_path / "session" / "output"
    out.mkdir(parents=True)
    return out


def _holder(out: Path, sigterm: str, exit_after: float) -> subprocess.Popen:
    ready = out.parent / "holder-ready"
    proc = subprocess.Popen(
        [sys.executable, "-c", _HOLDER, str(out / "status.lock"), str(ready), sigterm, str(exit_after)],
        start_new_session=True,
    )
    t0 = time.monotonic()
    while not ready.exists():
        assert proc.poll() is None, "the stand-in solver exited before it held the lock"
        assert time.monotonic() - t0 < 30, "the stand-in solver never held the lock"
        time.sleep(0.01)
    return proc


def _held(out: Path) -> bool:
    from frontend import _rust  # type: ignore[attr-defined]

    return bool(_rust.build_refusal(str(out)))


def test_the_new_run_waits_until_the_old_solver_releases_the_session(output):
    old = _holder(output, "default", 1.0)
    session = _bind(_Session(output))
    # A grace past the old solver's own exit: it ends by itself, unkilled.
    session._RELEASE_GRACE_S = 30.0
    session._await_session_released(old)
    assert old.poll() == 0, "returned while the old solver ran, or it was killed"
    assert not _held(output), "returned while the session's lock was held"
    assert session.printed, "the wait was not announced"


def test_an_old_solver_that_does_not_exit_is_killed_and_the_wait_ends(output):
    old = _holder(output, "ignore", -1)
    session = _bind(_Session(output))
    session._await_session_released(old)
    assert old.wait(timeout=10) == -9, "the stuck solver was not killed"
    assert not _held(output)


def test_a_lock_held_by_no_solver_is_an_error(output):
    import fcntl

    lock = open(output / "status.lock", "a+")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        session = _bind(_Session(output))
        with pytest.raises(RuntimeError, match="held by a process that is not a solver"):
            session._await_session_released(None)
    finally:
        lock.close()


def test_a_free_session_is_taken_at_once(output):
    session = _bind(_Session(output))
    session._await_session_released(None)
    assert session.printed == []
