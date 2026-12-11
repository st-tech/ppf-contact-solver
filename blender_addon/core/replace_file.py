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
import errno
import os
import shutil
import stat
import tempfile
import uuid


# The staging folder's name, made inside the destination's folder.
_STAGING_PREFIX = ".ppf-writing-"
# The longest paths Windows takes in their ordinary form when the process
# does not declare itself long-path aware, which Blender's executable does
# not: a folder of 247 characters (room left for an 8.3 name), a file of 259.
_WINDOWS_FOLDER_MAX = 247
_WINDOWS_FILE_MAX = 259
# mkdtemp's random part.
_STAGING_RANDOM = 8


def _long_form(folder: str, name: str) -> str:
    """*folder*, the destination's, as the staging steps name it.

    The staged file *name* lies one folder deeper than the destination, so
    on Windows a destination its own ordinary path still reaches can be
    staged past the length that form allows, and the save failed where
    writing the file itself would not. Windows' extended form, the "\\\\?\\"
    prefix, takes any length; it is used only then, so a path the ordinary
    form reaches is handed to the writer unchanged. *folder* comes from
    ``realpath``, absolute and normalized, which that form requires.
    """
    if os.name != "nt" or folder.startswith("\\\\?\\"):
        return folder
    staging = len(folder) + 1 + len(_STAGING_PREFIX) + _STAGING_RANDOM
    if staging <= _WINDOWS_FOLDER_MAX and staging + 1 + len(name) <= _WINDOWS_FILE_MAX:
        return folder
    if folder.startswith("\\\\"):
        return "\\\\?\\UNC\\" + folder[2:]
    return "\\\\?\\" + folder


@contextlib.contextmanager
def replacing(path: str):
    """Yield the path to write in place of *path*.

    On a clean exit the file written there replaces *path*; a block that
    raises, or writes nothing, leaves *path* as it was. The yielded path keeps
    *path*'s file name, which some formats record inside the file. Whatever
    else the block wrote beside it (the USD exporter's textures folder, which
    the file refers to) is moved beside *path* first.

    Refused with ``OSError``, before anything is written, where writing *path*
    itself would be: a folder or a device is there, a file that does not
    allow writing, or no folder to hold it. A link is written through, as
    opening it would.
    """
    target = os.path.realpath(path)
    holder = _long_form(os.path.dirname(target), os.path.basename(path))
    if not os.path.isdir(holder):
        # Said of the folder the caller named. The staging folder made inside
        # it is this module's own, and the error mkdtemp raises names that,
        # which points the reader at a file they never asked for.
        raise FileNotFoundError(
            f"{os.path.dirname(os.path.abspath(path))} does not exist, so "
            f"{os.path.basename(path)} cannot be written there"
        )
    mode = None
    if os.path.exists(target):
        if os.path.isdir(target):
            raise IsADirectoryError(f"{path} is a folder")
        if not os.path.isfile(target):
            raise OSError(f"{path} is not a regular file")
        mode = stat.S_IMODE(os.stat(target).st_mode)
        if not mode & stat.S_IWUSR or not os.access(target, os.W_OK):
            raise PermissionError(f"{path} is read-only")
    staging = tempfile.mkdtemp(prefix=_STAGING_PREFIX, dir=holder)
    try:
        staged = os.path.join(staging, os.path.basename(path))
        yield staged
        if os.path.isfile(staged):
            # Beside the file written, which for a link is where the link
            # points: what the file refers to by a relative path (the USD
            # exporter's textures) must sit beside the file itself.
            beside = holder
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
            os.replace(staged, os.path.join(holder, os.path.basename(target)))
    finally:
        shutil.rmtree(staging)


def rename_without_replacing(source: str, target: str) -> None:
    """Rename the file or folder *source* to *target*, never over another one.

    ``os.rename`` differs by system exactly where this matters: POSIX replaces
    an existing *target* file without a word, Windows refuses it. Here an
    existing *target* is refused with ``FileExistsError`` everywhere.

    A case-insensitive file system (macOS's and Windows' defaults) sees
    ``Scene`` and ``scene`` as one name, so a rename that changes only the
    case finds its *target* already there: it is the source itself. That one
    is carried out, through a name of its own in the same folder, so that no
    file system can take it as a rename onto itself and leave the old case.
    """
    if source == target:
        return
    if os.path.lexists(target):
        if source.casefold() != target.casefold() or not os.path.samefile(source, target):
            raise FileExistsError(errno.EEXIST, "Already exists, not replaced", target)
        step = os.path.join(os.path.dirname(target), f".ppf-renaming-{uuid.uuid4().hex}")
        os.rename(source, step)
        os.rename(step, target)
        return
    os.rename(source, target)

