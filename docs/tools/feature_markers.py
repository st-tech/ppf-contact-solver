#!/usr/bin/env python3
# File: docs/tools/feature_markers.py
# License: GPL-3.0-or-later
"""The feature-marker tool, which lives in blender_addon/debug/feature_markers.py.

    python3 docs/tools/feature_markers.py check | add-code | add-docs
"""

import runpy
from pathlib import Path

TOOL = Path(__file__).resolve().parents[2] / "blender_addon" / "debug" / "feature_markers.py"

if __name__ == "__main__":
    runpy.run_path(str(TOOL), run_name="__main__")
