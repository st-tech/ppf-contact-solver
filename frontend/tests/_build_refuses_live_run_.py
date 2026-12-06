# File: frontend/tests/_build_refuses_live_run_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# A build does not wipe the output of a run in progress.
#
# The server's build looks for a run of its project as it begins, but a run
# started outside since (a notebook, command.sh) writes into the session's
# output, which the build's export then wipes, and the run goes on writing
# frames and checkpoints past it. The export checks again just before it
# wipes, and refuses while a solver holds the output's liveness lock.
#
# A solver holds that lock until its process is gone, also after its run has
# ended: a crashed run is reported failed while its solver may still be
# exiting, and an Update Params right after the crash meets that lock. The
# refusal then says the earlier run has ended and is exiting, not that a run
# is in progress.

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

fcntl = pytest.importorskip("fcntl")


class _Scene:
    """The fixed scene's two calls an export makes, recorded."""

    def __init__(self):
        self.exported = False

    def _hold_force_field_frames(self, path):
        pass

    def export_fixed(self, path, *args, **kwargs):
        self.exported = True


def _session(app_root: Path, scene: _Scene):
    return SimpleNamespace(name="session", app_root=str(app_root), proj_root=str(REPO_ROOT),
                           param=SimpleNamespace(copy=lambda: {}), fixed_scene=scene)


def test_a_build_refuses_to_wipe_the_output_of_a_live_run(tmp_path):
    from frontend._session_ import FixedSession

    out = tmp_path / "session" / "output"
    out.mkdir(parents=True)
    (out / "vert_1.bin").write_bytes(b"frame 1 of the live run")
    # The run holds its liveness lock, as the solver's status writer does.
    held = open(out / "status.lock", "a+")
    fcntl.flock(held.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    scene = _Scene()
    raised = None
    try:
        FixedSession(_session(tmp_path, scene))
    except Exception as e:  # what stops the build is checked below
        raised = e
    finally:
        held.close()
    assert (out / "vert_1.bin").exists(), "the build wiped the live run's output"
    assert not scene.exported
    assert isinstance(raised, RuntimeError), repr(raised)
    assert "A run of this project is in progress" in str(raised)


LIVE_RUN = "A run of this project is in progress; stop it before building."
EXITING_RUN = ("The previous run of this project has ended, but its solver is still "
               "exiting; build again in a moment, or Terminate it if it does not exit.")


def _write_record(out: Path, outcome):
    """The solver's status record (status.cbor), as its status writer
    encodes it: a version-2 envelope around the run's status."""
    cbor2 = pytest.importorskip("cbor2")
    status = {"phase": "ended" if outcome else "running", "frame": 4, "sim_time": 0.1,
              "resumable": True, "outcome": outcome, "seq": 7, "pid": os.getpid(),
              "launch_id": "a1b2c3d4e5f6"}
    (out / "status.cbor").write_bytes(
        cbor2.dumps({"version": 2, "kind": "RunStatus", "payload": status}))


@pytest.mark.parametrize("outcome,message", [
    ({"kind": "crashed", "sub_kind": "ccd", "detail": "the run's failure"}, EXITING_RUN),
    ({"kind": "finished"}, EXITING_RUN),
    (None, LIVE_RUN),
])
def test_the_refusal_says_whether_the_run_has_ended(tmp_path, outcome, message):
    from frontend._session_ import FixedSession

    out = tmp_path / "session" / "output"
    out.mkdir(parents=True)
    (out / "state_2.bin.gz").write_bytes(b"the checkpoint a resume loads")
    _write_record(out, outcome)
    held = open(out / "status.lock", "a+")
    fcntl.flock(held.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    scene = _Scene()
    raised = None
    try:
        FixedSession(_session(tmp_path, scene), preserve_output=True)
    except Exception as e:  # what stops the build is checked below
        raised = e
    finally:
        held.close()
    assert (out / "state_2.bin.gz").exists()
    assert not scene.exported
    assert isinstance(raised, RuntimeError), repr(raised)
    assert str(raised) == message


def test_a_build_wipes_the_output_once_the_run_has_ended(tmp_path):
    from frontend._session_ import FixedSession

    out = tmp_path / "session" / "output"
    out.mkdir(parents=True)
    (out / "vert_1.bin").write_bytes(b"frame 1 of an ended run")
    # The lock file stays behind a run that ended; nobody holds it.
    (out / "status.lock").write_bytes(b"")
    scene = _Scene()
    try:
        FixedSession(_session(tmp_path, scene))
    except Exception:
        # The stand-in scene writes no launcher script; what matters here
        # happened before that.
        pass
    assert not (out / "vert_1.bin").exists()
    assert scene.exported
    assert os.path.isdir(tmp_path)


def test_a_build_that_keeps_the_output_also_refuses_under_a_live_run(tmp_path):
    # preserve_output keeps output/, but the build still clears the session
    # folder and writes the scene input and command.sh again, under the run.
    from frontend._session_ import FixedSession

    session_dir = tmp_path / "session"
    out = session_dir / "output"
    out.mkdir(parents=True)
    (session_dir / "command.sh").write_text("the live run's launcher\n")
    held = open(out / "status.lock", "a+")
    fcntl.flock(held.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    scene = _Scene()
    raised = None
    try:
        FixedSession(_session(tmp_path, scene), preserve_output=True)
    except Exception as e:  # what stops the build is checked below
        raised = e
    finally:
        held.close()
    assert (session_dir / "command.sh").exists(), "the build cleared the live run's session"
    assert not scene.exported
    assert isinstance(raised, RuntimeError), repr(raised)
    assert "A run of this project is in progress" in str(raised)
