# File: _resume_locks_.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0

"""Refuse a build whose saved states cannot be resumed under it.

Two changes are refused: a translation lock added or narrowed, and a change in
the number of simulated vertices.

A translation lock holds an object's center of mass on a line, or at a point,
through where the object started. A state saved while the object was free of
that lock is off that line, and the solver never moves it back, so a resume from
it is refused by the solver. A build that keeps the saved states therefore
refuses such a change when it is made, while the previous scene input is still
in place.

The solver writes ``translation_locks.json`` into its output directory: the
locks it last ran under, one entry per lock group (the displacement groups it
covers, its mode and its axis).

A saved state holds one position per simulated vertex. Update Params keeps the
geometry, so what changes their number is a seam welded or unwelded.
"""

import json
import os
import re
from typing import Any, Optional, Sequence

import numpy as np

from . import _disk_

LOCK_RECORD = "translation_locks.json"

_STATE_FILE = re.compile(r"state_\d+\.bin\.gz")

_ALL = 1


def _held(old: dict, new: dict) -> bool:
    """Whether motion that obeyed ``old`` also obeys ``new``, for ``old``'s
    objects."""
    if old["mode"] == _ALL:
        return True
    if new["mode"] == _ALL:
        return False
    return float(np.linalg.norm(np.cross(old["axis"], new["axis"]))) < 1e-6


def _scene_locks(
    axes: Optional[np.ndarray],
    modes: Optional[np.ndarray],
    groups: Optional[np.ndarray],
) -> list[dict[str, Any]]:
    """The lock entries of a fixed scene's tables, as the solver records them."""
    if axes is None or modes is None:
        return []
    group = range(len(modes)) if groups is None else [int(g) for g in groups]
    locks = []
    for r in range(len(modes)):
        if group[r] != r or not (int(modes[r]) == _ALL or np.any(axes[r])):
            continue
        locks.append({
            "members": [m for m in range(len(modes)) if group[m] == r],
            "mode": int(modes[r]),
            "axis": [float(v) for v in axes[r]],
        })
    return locks


def tightened_members(old: list[dict], new: list[dict]) -> list[int]:
    """The displacement groups whose lock in ``new`` was not already held
    under ``old``: added, narrowed, turned, or regrouped."""
    before = {m: lock for lock in old for m in lock["members"]}
    refused = []
    for lock in new:
        members = set(lock["members"])
        for m in lock["members"]:
            prior = before.get(m)
            if prior is None or not set(prior["members"]) <= members or not _held(prior, lock):
                refused.append(m)
    return sorted(refused)


def _has_saved_state(output_dir: str) -> bool:
    return _disk_.exists(output_dir) and any(
        _STATE_FILE.fullmatch(name) for name in _disk_.listdir(output_dir)
    )


def resume_vertex_refusal(
    output_dir: str, info_path: str, n_vert: int
) -> Optional[str]:
    """Why a build keeping ``output_dir`` must not have ``n_vert`` simulated
    vertices, or None. ``info_path`` is the scene input the saved states were
    simulated from, still in place when this is asked."""
    if not _has_saved_state(output_dir) or not _disk_.exists(info_path):
        return None
    with _disk_.open(info_path, "r", encoding="utf-8") as f:
        found = re.search(r"^vert = (\d+)$", f.read(), re.MULTILINE)
    if found is None or int(found.group(1)) == n_vert:
        return None
    return (
        f"The scene now has {n_vert} simulated vertices and the saved states have "
        f"{found.group(1)}, so they cannot be resumed: a seam was welded or unwelded "
        "since. Restore the previous Weld setting to keep resuming, or Transfer again, "
        "which removes the saved states, and Run from the start."
    )


def resume_lock_refusal(
    output_dir: str,
    axes: Optional[np.ndarray],
    modes: Optional[np.ndarray],
    groups: Optional[np.ndarray],
    labels: Sequence[str],
) -> Optional[str]:
    """Why a build keeping ``output_dir`` must not take these lock tables, or
    None. ``labels`` names each displacement group's object.

    An output with no saved state has nothing to resume. One with states and no
    record was written by a solver that kept none, and the solver's own check
    at the resume is what judges it.
    """
    if not _has_saved_state(output_dir):
        return None
    path = os.path.join(output_dir, LOCK_RECORD)
    if not _disk_.exists(path):
        return None
    with _disk_.open(path, "r", encoding="utf-8") as f:
        old = json.load(f)["locks"]
    refused = tightened_members(old, _scene_locks(axes, modes, groups))
    if not refused:
        return None
    names = ", ".join(repr(labels[m]) for m in refused)
    return (
        f"Lock Translation of {names} was added or changed since the saved states were "
        "simulated, and they cannot be resumed under it. Restore the previous lock to keep "
        "resuming, or Transfer again, which removes the saved states, and Run from the start."
    )
