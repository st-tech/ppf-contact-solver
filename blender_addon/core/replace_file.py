# File: replace_file.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""Write a file the user named without losing the one already there.

A writer given the destination itself empties it before the work that can
fail: a full disk left a truncated profile or table where the old one was, and
Blender's USD exporter deletes an existing file it then cannot write. The
writer is given a path in a folder beside the destination instead, and what it
wrote takes the destination's place only once it is whole.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import stat
import tempfile


@contextlib.contextmanager
def replacing(path: str):
    """Yield the path to write in place of *path*.

    On a clean exit the file written there replaces *path*; a block that
    raises, or writes nothing, leaves *path* as it was. The yielded path keeps
    *path*'s file name, which some formats record inside the file. Whatever
    else the block wrote beside it (the USD exporter's textures folder, which
    the file refers to) is moved beside *path* first.

    Refused with ``OSError``, before anything is written, where writing *path*
    itself would be: a folder or a device is there, or a file that does not
    allow writing. A link is written through, as opening it would.
    """
    target = os.path.realpath(path)
    mode = None
    if os.path.exists(target):
        if os.path.isdir(target):
            raise IsADirectoryError(f"{path} is a folder")
        if not os.path.isfile(target):
            raise OSError(f"{path} is not a regular file")
        mode = stat.S_IMODE(os.stat(target).st_mode)
        if not mode & stat.S_IWUSR or not os.access(target, os.W_OK):
            raise PermissionError(f"{path} is read-only")
    staging = tempfile.mkdtemp(prefix=".ppf-writing-", dir=os.path.dirname(target))
    try:
        staged = os.path.join(staging, os.path.basename(path))
        yield staged
        if os.path.isfile(staged):
            beside = os.path.dirname(os.path.abspath(path))
            for folder, _, names in os.walk(staging):
                for name in names:
                    written = os.path.join(folder, name)
                    if written == staged:
                        continue
                    place = os.path.join(beside, os.path.relpath(written, staging))
                    os.makedirs(os.path.dirname(place), exist_ok=True)
                    shutil.move(written, place)
            if mode is not None:
                os.chmod(staged, mode)
            os.replace(staged, target)
    finally:
        shutil.rmtree(staging)
