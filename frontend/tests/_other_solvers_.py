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
# reach the session's own solver, which is the one its status record names.
#
# The solver here is ``sleep`` copied under a name the solver scan matches.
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
    os.name != "posix" or shutil.which("sleep") is None,
    reason="needs a POSIX `sleep` to stand in for a solver",
)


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
    subprocess.run(["cp", shutil.which("sleep"), str(binary)], check=True)
    procs = []

    def spawn():
        p = subprocess.Popen([str(binary), "30"])
        procs.append(p)
        return p

    yield spawn
    for spawned in procs:
        if spawned.poll() is None:
            spawned.kill()
        spawned.wait(timeout=10)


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


def test_nothing_is_listed_while_the_sessions_own_solver_is_unnamed(tmp_path, solver):
    # The session has launched a solver that has not written its status
    # record yet. It cannot be told apart from another one, so nothing is
    # listed and nothing is stopped.
    own = solver()
    time.sleep(0.3)
    out = tmp_path / "output"
    out.mkdir()
    session = _bind(_Session(out, process=own))

    assert session.other_solvers() == []
    assert session.terminate_other_solvers() == 0
    assert own.poll() is None
