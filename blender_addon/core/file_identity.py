# File: file_identity.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""Whether two paths name one file or folder, and whether one is inside another.

Comparing two spellings of a path does not answer either question on every
system. ``os.path.normcase`` folds case on Windows only, while macOS's default
volume ignores case as well, so ``Case/x.pc2`` and ``case/x.pc2`` are one file
that a ``normcase`` comparison calls two there. ``os.path.realpath`` answers
with the case on disk on Windows but keeps the case it was given on macOS.
``os.path.commonpath`` and ``os.path.relpath`` raise ``ValueError`` for two
Windows drives. So where the file exists the file system is asked
(``os.path.samefile``), and only a path that is not there compares by its
spelling, normalized as this system would.

Nothing here imports Blender, so the host tests load it on a plain
interpreter.
"""

from __future__ import annotations

import os


def same_file(a: str, b: str, path_module=None) -> bool:
    """Whether *a* and *b* name one file or folder on this system.

    Both existing: the file system says so, which sees case-insensitive
    volumes, links and junctions. Otherwise the two spellings are compared
    after ``realpath`` and ``normcase``, which is all there is to go on.
    *path_module* is ``os.path`` unless a test stands another system's in
    (``ntpath``), which then compares by spelling alone.
    """
    mod = path_module or os.path
    if mod is os.path and os.path.exists(a) and os.path.exists(b):
        return os.path.samefile(a, b)
    return mod.normcase(mod.realpath(a)) == mod.normcase(mod.realpath(b))


def is_within(path: str, folder: str) -> bool:
    """Whether *path* is *folder* or lies somewhere under it.

    Each folder above *path* is compared with *folder* by `same_file`, so a
    folder spelled in another case on a case-insensitive volume, reached
    through a link, or on another Windows drive is answered rather than
    missed or raised on.
    """
    current = os.path.abspath(path)
    while True:
        if same_file(current, folder):
            return True
        parent = os.path.dirname(current)
        if parent == current:
            return False
        current = parent
