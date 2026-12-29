# File: _weld_rule_copies_.py
# Code: Claude Code
# License: GPL-3.0-or-later
#
# `frontend/_weld_rule_.py`, which the build refuses a seam by, and
# `blender_addon/core/weld_rule.py`, which Check Start Pose says it by, are one
# rule held in two places (the add-on ships without the frontend).

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _without_license(path):
    return b"".join(line for line in path.read_bytes().splitlines(keepends=True)
                    if not line.startswith(b"# License: "))


def test_the_two_weld_rules_are_identical():
    assert _without_license(ROOT / "frontend" / "_weld_rule_.py") == _without_license(
        ROOT / "blender_addon" / "core" / "weld_rule.py")
