# File: addon_host_tests/_headless_scenarios_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The public Windows CI leg runs the rig with PPF_BLENDER_HEADLESS=1, which is
# Blender --background: no window, no OpenGL context, no event loop. The Linux
# gate runs with a window and cannot catch a scenario that needs one, so the
# scenarios say so in their source:
#
#   * a driver that hands the main thread back to the event loop (it defines
#     DEFERRED) sets NEEDS_EVENT_LOOP = True, which leaves it out of a
#     headless selection;
#   * a scenario that draws a viewport image, runs an OpenGL render or a
#     screen operator, invokes an operator interactively or opens a popup
#     either sets NEEDS_EVENT_LOOP = True, or branches on bpy.app.background
#     in its own source, or carries a ``headless-ok:`` comment that says why
#     it runs without one (it was run headless and passed).
#
#   python -m pytest addon_host_tests/_headless_scenarios_.py

from __future__ import annotations

import re
from pathlib import Path

SCENARIOS = (Path(__file__).resolve().parents[1] / "blender_addon" / "debug"
             / "scenarios")

NEEDS_WINDOW = re.compile(
    r"capture_viewport_image|render\.opengl|bpy\.ops\.screen\.|INVOKE_DEFAULT"
    r"|popup_menu|popup_|invoke_props_dialog"
)
DEFERRED = re.compile(r"^\s*DEFERRED\s*=", re.MULTILINE)


def _sources() -> dict[str, str]:
    return {path.name: path.read_text(encoding="utf-8")
            for path in sorted(SCENARIOS.glob("bl_*.py"))}


def _flagged(text: str) -> bool:
    return re.search(r"^NEEDS_EVENT_LOOP\s*=\s*True", text, re.MULTILINE) is not None


def test_a_driver_that_defers_needs_the_event_loop():
    # A driver that defines DEFERRED only where bpy.app.background is false
    # says so in its own source.
    missing = [name for name, text in _sources().items()
               if DEFERRED.search(text) and not _flagged(text)
               and "bpy.app.background" not in text]
    assert not missing, (
        "these drivers define DEFERRED, which needs Blender's event loop, but "
        f"do not set NEEDS_EVENT_LOOP = True: {missing}")


def test_a_scenario_that_needs_a_window_says_how_it_runs_headless():
    undeclared = []
    for name, text in _sources().items():
        if not NEEDS_WINDOW.search(text) or _flagged(text):
            continue
        if "bpy.app.background" in text or "headless-ok:" in text:
            continue
        undeclared.append(name)
    assert not undeclared, (
        "these scenarios use a viewport capture, OpenGL render, screen "
        "operator, interactive invoke or popup and neither set "
        "NEEDS_EVENT_LOOP = True, branch on bpy.app.background nor carry a "
        f"'headless-ok: <reason>' comment: {undeclared}")



def test_every_scenario_file_is_registered_and_declares_its_backends():
    # check-scenario-declarations.py runs on the both-backends CI leg; run here
    # too, so the gate sees a scenario file REGISTRY leaves out (listed by no
    # run, its checks never made) before a push does.
    import subprocess
    import sys
    from pathlib import Path
    script = (Path(__file__).resolve().parents[1] / ".github" / "workflows" / "scripts"
              / "check-scenario-declarations.py")
    done = subprocess.run([sys.executable, str(script)], capture_output=True,
                          text=True, encoding="utf-8")
    assert done.returncode == 0, done.stdout + done.stderr
