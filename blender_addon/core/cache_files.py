# File: cache_files.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later

"""Cache files kept open for writing while frames stream in.

A run writes each frame to one cache file per object (and one statistics
file per object), on Blender's main thread. Opening and closing every file
for every frame is what that costs: on Windows, closing a file that was
written to has it scanned again, and a frame of a hundred objects was
measured at 182 ms that way against 2 ms with the files left open (and
1.3 s while each write was also synced to disk). So a file written here
stays open until the frames stop coming.

Every write is flushed, so another reader (the Mesh Cache modifier, or a
read through a second handle) sees it at once. What an open handle does
prevent, on Windows, is deleting, replacing or renaming the file: whatever
does one of those calls :func:`release` on that path first, or
:func:`release_all` before it moves a whole directory. The frame pump
calls :func:`release_all` when it stops, and so does an apply that was
asked to finish in one call.

Reading a file for the first time after it was written is slow as well
where an antivirus scans on access: with Windows' real-time protection on,
Blender's Mesh Cache modifiers took 0.9 s to read the hundred files of a
frame just written, inside the frame change, with the interface held; read
once beforehand they took 0.01 s. So the files a frame wrote
(:func:`wrote`) are read once on worker threads (:func:`read_ahead`)
before the scene is moved to that frame, and the main thread is free
meanwhile.
"""

from __future__ import annotations

import io
import os
import threading
from concurrent.futures import ThreadPoolExecutor, wait

_open: dict = {}

# Paths written and not yet read by anything, and the reads going on.
_unread: set = set()
_reading: list = []
_pool = None
_READERS = 8


# The spelling each held file was opened under, by key: a file that is gone
# can no longer be asked who it is, so its handle is found by this.
_names: dict = {}


def _spelling(path: str) -> str:
    return os.path.normcase(os.path.realpath(path))


def _key(path: str):
    """What names the file at *path* in the table of held files.

    The file itself where it is there (device and index, which is what
    ``os.path.samefile`` compares): two spellings of one file are then one
    key, whatever made them two. ``normcase`` folds case on Windows only, so
    a macOS volume that ignores case, a symlink, a Windows junction or an 8.3
    short name each named the file twice, and a ``release`` before a delete
    or a rename in one spelling left the handle the other spelling opened
    holding the file. A path that is not there is its resolved spelling.
    """
    try:
        info = os.stat(path)
    except OSError:
        return _spelling(path)
    if not info.st_ino:
        return _spelling(path)
    return (info.st_dev, info.st_ino)


def writer(path: str):
    """The file at ``path``, open for reading and writing in place.

    Opened on first use and kept. The caller seeks to where it writes,
    writes, and calls ``flush()``; it never closes the file.

    A file is never kept open from its creation: it is created, closed,
    and then opened here. With the handle that created it still open, the
    antivirus measured in this module's docstring scanned the file again
    on every read (a second per frame change for a hundred files), where
    a file closed once after creation is scanned once per write.
    """
    key = _key(path)
    file = _open.get(key)
    if file is None or file.closed:
        file = open(path, "r+b")
        _open[key] = file
        _names[key] = _spelling(path)
    return file


def held_on_main(path: str):
    """The open file for ``path`` when it is held and the caller is on the
    main thread (which does all the writing, so the file position is the
    caller's alone), else None.

    For what is read once per frame: on an artist's Windows machine a
    statistics file being written was measured at 24 ms to open again for
    reading, per object, per frame.
    """
    if not _open or threading.current_thread() is not threading.main_thread():
        return None
    file = _open.get(_key(path))
    if file is None or file.closed:
        return None
    return file


def wrote(path: str) -> None:
    """Note that ``path`` was written and something else will read it."""
    _unread.add(path)


def _read_once(path: str) -> None:
    try:
        # io.open, not this module's ``open``: the first is a read on a
        # worker thread, the second is what the main thread pays for.
        with io.open(path, "rb") as file:
            file.read(1)
    except OSError:
        pass


def read_ahead() -> None:
    """Start reading, on worker threads, every file noted by :func:`wrote`."""
    global _pool
    if not _unread:
        return
    if _pool is None:
        _pool = ThreadPoolExecutor(_READERS, thread_name_prefix="ppf-cache-read")
    paths = list(_unread)
    _unread.clear()
    _reading.extend(_pool.submit(_read_once, path) for path in paths)


def reading() -> bool:
    """True while a read started by :func:`read_ahead` is still going."""
    _reading[:] = [f for f in _reading if not f.done()]
    return bool(_reading)


def wait_read(timeout: "float | None" = None) -> bool:
    """Return once every read started by :func:`read_ahead` is over, or
    *timeout* seconds have gone; True when they are over."""
    if _reading:
        wait(_reading, timeout)
    return not reading()


def release(path: str) -> None:
    """Close ``path`` if it is held open, before it is deleted, replaced,
    renamed or written anew."""
    # A worker reading the file would hold it open as well.
    wait_read()
    _unread.discard(path)
    # Resolving a name asks the system about each folder on the way, which was
    # a fifth of clearing the caches of 2000 objects, none of them held.
    if not _open:
        return
    spelled = _spelling(path)
    keys = {_key(path)}
    keys.update(k for k, name in _names.items() if name == spelled)
    for key in keys:
        _names.pop(key, None)
        file = _open.pop(key, None)
        if file is not None:
            try:
                file.close()
            except OSError:
                pass


def release_all() -> None:
    """Close every file held open."""
    wait_read()
    _unread.clear()
    _names.clear()
    for key in list(_open):
        file = _open.pop(key, None)
        if file is not None:
            try:
                file.close()
            except OSError:
                pass


def held() -> int:
    """How many files are held open."""
    return len(_open)
