# File: _modal_attach_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Every modal job is attached through core.utils.attach_modal.
#
# `modal_handler_add` raises in a context with no window, which is what the
# rest of a script that loaded a file has. An operator that had started its
# capture, bake or request by then left it started with nothing to run it.

from __future__ import annotations

import re
from pathlib import Path

ADDON = Path(__file__).resolve().parents[1] / "blender_addon"

# Each attaches nothing that was already started: the helper itself, the frame
# pump (the add-on's own tick starts it again), and a button's invoke, which
# looks for the window before it begins.
ALLOWED = {
    "core/utils.py",
    "core/frame_pump.py",
    "mesh_ops/shell_intersection_ops.py",
    # Only an invoke, from a click in the viewport, attaches these two: a
    # window is there, and nothing is started before the handler is on.
    "ui/dynamics/nozzle_view.py",
}


def test_modal_jobs_are_attached_through_the_helper():
    call = re.compile(r"\.modal_handler_add\(")
    found = {
        path.relative_to(ADDON).as_posix()
        for path in ADDON.rglob("*.py")
        if "debug" not in path.relative_to(ADDON).parts
        and call.search(path.read_text(encoding="utf-8"))
    }
    assert found == ALLOWED
