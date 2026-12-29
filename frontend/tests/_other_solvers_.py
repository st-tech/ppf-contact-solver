# File: frontend/tests/_other_solvers_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# A session can list and stop the solvers that are not its own.
#
# A solver left running by a notebook or Blender session that has quit keeps
# every later session from starting: ``start`` and ``run`` do not launch
# beside a solver. ``FixedSession.other_solvers`` is how a session finds one
# and ``terminate_other_solvers`` is how it ends it, and neither may ever
# reach the session's own solver, which is the one whose command line names the
# session's output directory (``--output``).
#
# The solver here is a shell copied under a name the solver scan matches,
# waiting on its standard input. A script would not do: macOS lists one as its
# interpreter.
# The scan is scoped to this process's descendants, so a real solver running
# on the host is neither listed nor signalled by the test.

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

pytestmark = pytest.mark.skipif(
    os.name != "posix" or shutil.which("sh") is None,
    reason="needs a POSIX `sh` to stand in for a solver",
)

# On macOS ``/bin/sh`` runs another shell in its place, which takes the copy's
# name with it.
SHELL = "/bin/bash" if sys.platform == "darwin" else shutil.which("sh")


class _Session:
    """The two members ``other_solvers`` reads, without a built scene."""

    def __init__(self, output_dir: Path, process=None):
        self.output = SimpleNamespace(path=str(output_dir))
        self._process = process


def _bind(session):
    from frontend._session_ import FixedSession

    session.other_solvers = FixedSession.other_solvers.__get__(session)
    session.terminate_other_solvers = FixedSession.terminate_other_solvers.__get__(session)
    return session


@pytest.fixture
def solver(tmp_path, monkeypatch):
    monkeypatch.setenv("PPF_SOLVER_SCAN_DESCENDANTS", "1")
    binary = tmp_path / "ppf-contact-stale"
    # Copied by a child, so this process never holds the file open for
    # writing when it is executed.
    subprocess.run(["cp", SHELL, str(binary)], check=True)
    if sys.platform == "darwin":
        # macOS kills a copy of one of its own programs at once, until it is
        # signed again.
        subprocess.run(["/usr/bin/codesign", "--force", "--sign", "-", str(binary)], check=True)
    procs = []

    def spawn(output=None):
        args = [] if output is None else ["--output", str(output)]
        p = subprocess.Popen(
            [str(binary), "-c", "read _", "solver", *args], stdin=subprocess.PIPE
        )
        procs.append(p)
        return p

    yield spawn
    for spawned in procs:
        if spawned.poll() is None:
            spawned.kill()
        spawned.wait(timeout=10)
        spawned.stdin.close()


def test_a_stale_solver_is_listed_and_stopped(tmp_path, solver):
    stale = solver()
    time.sleep(0.3)
    out = tmp_path / "output"
    out.mkdir()
    session = _bind(_Session(out))

    assert session.other_solvers() == [stale.pid]
    assert session.terminate_other_solvers() == 1
    assert stale.wait(timeout=10) != 0
    assert session.other_solvers() == []
    assert session.terminate_other_solvers() == 0


def _manager_session(app_root: Path, name: str):
    (app_root / name / "output").mkdir(parents=True)
    return SimpleNamespace(app_root=str(app_root), name=name, fixed_session=None)


def test_deleting_a_session_ends_its_own_run_alone(tmp_path, solver):
    from frontend._session_ import SessionManager

    doomed = _manager_session(tmp_path, "a")
    kept = _manager_session(tmp_path, "b")
    own = solver(tmp_path / "a" / "output")
    other = solver(tmp_path / "b" / "output")
    time.sleep(0.3)

    with pytest.raises(ValueError):
        SessionManager._terminate_or_raise(None, False, [doomed])
    assert own.poll() is None
    SessionManager._terminate_or_raise(None, True, [doomed])
    assert own.wait(timeout=10) != 0
    assert other.poll() is None
    # The other session's run does not stand in the way of a deletion.
    SessionManager._terminate_or_raise(None, False, [doomed])
    assert kept.name == "b" and other.poll() is None


def test_a_forced_start_ends_its_own_run_and_leaves_another_alive(tmp_path, solver):
    from frontend._session_ import FixedSession

    out = tmp_path / "output"
    out.mkdir()
    own = solver(out)
    other = solver(tmp_path / "another-output")
    time.sleep(0.3)
    session = _bind(_Session(out, process=own))
    said = []
    session.print = said.append
    session._await_session_released = lambda previous: previous.wait(timeout=10)

    FixedSession._end_own_run(session)
    assert own.poll() is not None and session._process is None
    assert other.poll() is None
    assert any(str(other.pid) in line for line in said)


def test_no_session_path_ends_solvers_by_name():
    source = (Path(__file__).resolve().parents[1] / "_session_.py").read_text(encoding="utf-8")
    assert "Utils.terminate" not in source and "terminate_solver()" not in source


def test_the_sessions_own_solver_is_never_listed_or_stopped(tmp_path, solver):
    # Its command line names the session's output from the moment it starts,
    # so it needs no status record to be told apart. One on another output, or
    # naming none, is another run.
    out = tmp_path / "output"
    out.mkdir()
    own = solver(out)
    elsewhere = solver(tmp_path / "another-output")
    unnamed = solver()
    time.sleep(0.3)
    session = _bind(_Session(out, process=own))

    assert session.other_solvers() == sorted([elsewhere.pid, unnamed.pid])
    assert session.terminate_other_solvers() == 2
    assert elsewhere.wait(timeout=10) != 0
    assert unnamed.wait(timeout=10) != 0
    assert own.poll() is None
