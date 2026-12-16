# File: unsaved_dir.py
# License: GPL-3.0-or-later
#
# The temporary cache folder of an unsaved .blend.
#
# Two .blend files made from one template carry the same object UUIDs, so two
# Blenders that are both unsaved would write one cache file in one folder. Each
# running Blender therefore holds a folder of its own: the first one "data",
# the next "data-2", and so on. A folder is held by an OS lock on the file
# beside it, which the system drops when the process ends, however it ends, so
# a restart takes the first folder again and finds what was left there.

import os
import sys
import tempfile

# Held on ``sys`` so that reloading the add-on keeps this process's folder.
_HELD = "_ppf_cts_unsaved_dir"
_MAX_SLOTS = 64


def _lock(path: str):
    """The open file holding an exclusive lock on *path*, or None."""
    try:
        handle = open(path, "a+b")
    except OSError:
        return None  # another user's file
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        return None
    return handle


def unsaved_dir() -> str:
    """This process's cache folder for an unsaved .blend."""
    temp = tempfile.gettempdir()
    held = getattr(sys, _HELD, None)
    if held is not None and held[0] == temp:
        return held[1]
    for slot in range(1, _MAX_SLOTS + 1):
        directory = os.path.join(temp, "data" if slot == 1 else f"data-{slot}")
        handle = _lock(directory + ".lock")
        if handle is not None:
            break
    else:
        # No lock to be had: a folder named for the process is still its own.
        directory, handle = os.path.join(temp, f"data-{os.getpid()}"), None
    setattr(sys, _HELD, (temp, directory, handle))
    return directory
