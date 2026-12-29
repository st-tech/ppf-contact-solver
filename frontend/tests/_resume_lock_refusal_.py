# File: _resume_lock_refusal_.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0

# A build that keeps the saved states refuses a translation lock they were not
# simulated under, and takes every change the solver can resume.
#
# Run: python -m pytest frontend/tests/_resume_lock_refusal_.py

from __future__ import annotations

import json
import sys
from pathlib import Path

# The solver's side of the check is read through the frontend's own arrays.
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from frontend._resume_locks_ import LOCK_RECORD, resume_lock_refusal  # noqa: E402

X, Y, ZERO = [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]
AXIS, ALL = 0, 1


def _refusal(out: Path, axes, modes, groups=None):
    return resume_lock_refusal(
        str(out),
        None if axes is None else np.array(axes, dtype=np.float32),
        None if modes is None else np.array(modes, dtype=np.uint32),
        None if groups is None else np.array(groups, dtype=np.uint32),
        ["Cloth", "Ball"],
    )


def _ran_under(out: Path, *locks):
    out.mkdir(exist_ok=True)
    (out / "state_3.bin.gz").write_bytes(b"")
    entries = [{"members": m, "mode": mode, "axis": axis} for m, mode, axis in locks]
    (out / LOCK_RECORD).write_text(json.dumps({"locks": entries}))


def test_an_added_lock_is_refused_by_name_only_beside_a_saved_state(tmp_path):
    out = tmp_path / "output"
    lock = ([X, ZERO], [AXIS, AXIS])
    assert _refusal(out, *lock) is None
    _ran_under(out)
    assert "'Cloth'" in _refusal(out, *lock) and "'Ball'" not in _refusal(out, *lock)
    (out / "state_3.bin.gz").unlink()
    assert _refusal(out, *lock) is None


def test_only_a_tightened_lock_is_refused(tmp_path):
    out = tmp_path / "output"
    _ran_under(out, ([0], AXIS, X))
    assert _refusal(out, [X, ZERO], [AXIS, AXIS]) is None
    assert _refusal(out, [[-1.0, 0.0, 0.0], ZERO], [AXIS, AXIS]) is None
    assert _refusal(out, None, None) is None
    assert _refusal(out, [Y, ZERO], [AXIS, AXIS]) is not None
    assert _refusal(out, [ZERO, ZERO], [ALL, AXIS]) is not None
    _ran_under(out, ([0], ALL, ZERO))
    assert _refusal(out, [Y, ZERO], [AXIS, AXIS]) is None


def test_a_lock_group_holds_the_locks_it_joins_but_not_the_ones_it_splits(tmp_path):
    out = tmp_path / "output"
    _ran_under(out, ([0], AXIS, X), ([1], AXIS, X))
    assert _refusal(out, [X, X], [AXIS, AXIS], [0, 0]) is None
    _ran_under(out, ([0, 1], AXIS, X))
    assert _refusal(out, [X, X], [AXIS, AXIS], [0, 0]) is None
    assert _refusal(out, [X, X], [AXIS, AXIS], [0, 1]) is not None
