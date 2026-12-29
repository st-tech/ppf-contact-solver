# File: _contact_gap_copies_.py
# Code: Claude Code
# License: GPL-3.0-or-later
#
# The build refuses a contact gap by `frontend/_contact_gap_.py` and
# `frontend/_contact_gap_limit_.py`, and Check Start Pose says it by the two
# copies in `blender_addon/core/` (the add-on ships without the frontend).

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _without_license(path):
    return b"".join(line for line in path.read_bytes().splitlines(keepends=True)
                    if not line.startswith(b"# License: "))


@pytest.mark.parametrize("name", ["contact_gap", "contact_gap_limit"])
def test_the_addon_copy_is_identical(name):
    assert _without_license(ROOT / "frontend" / f"_{name}_.py") == _without_license(
        ROOT / "blender_addon" / "core" / f"{name}.py")
