# File: core/notebook_path.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later

import ntpath


def notebook_project_name(filepath: str) -> str:
    """The notebook's file name without ``.ipynb``, whichever of "/" and "\\"
    separates its folders (Export takes a path typed on Windows too)."""
    return ntpath.basename(filepath).removesuffix(".ipynb")
