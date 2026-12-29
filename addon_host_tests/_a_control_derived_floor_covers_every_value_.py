# File: addon_host_tests/_a_control_derived_floor_covers_every_value_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# rig_autosave_resume judges a resume against a control run. Noise is a
# property of the backend, so ONE nonzero control (a position or any
# statistic) puts the rounding-step floor under EVERY value; only a run whose
# controls are all zero must match to the bit. The position bound once looked
# at the position control alone, so a backend whose position control happened
# to read zero while a statistic differed failed a correct resume at 1 ulp.
#
#   python -m pytest addon_host_tests/_a_control_derived_floor_covers_every_value_.py

from __future__ import annotations

import re
from pathlib import Path

SCENARIO = (Path(__file__).resolve().parents[1] / "blender_addon" / "debug"
            / "scenarios" / "rig_autosave_resume.py")


def test_noise_is_judged_over_every_control_before_the_position_bound():
    # The case body is a driver string run inside Blender, so it is read as text.
    text = SCENARIO.read_text(encoding="utf-8")
    noisy = re.findall(r"^\s+noisy = (.*)$", text, re.MULTILINE)
    assert len(noisy) == 1
    assert "bound > 0.0" in noisy[0] and "stat_bound" in noisy[0]
    allowed = re.findall(r"^\s+allowed = (.*)$", text, re.MULTILINE)
    assert allowed == ["2.0 * max(bound, step) if noisy else 0.0"]
    assert text.index("    noisy = ") < text.index("    allowed = ")
