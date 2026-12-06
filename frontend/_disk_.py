# File: _disk_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# THE ONE WAY THE FRONTEND TOUCHES THE DISK.
#
# Every file and directory operation in ``frontend`` (the package, its build
# worker and the Jupyter launcher's Python) goes through a function here with
# the name of the call it replaces: ``_disk_.open`` is ``open``,
# ``_disk_.makedirs`` is ``os.makedirs``, ``_disk_.exists`` is
# ``os.path.exists``, ``_disk_.rmtree`` is ``shutil.rmtree``, ``_disk_.np_load``
# is ``numpy.load``. The release workflow's source scan
# (``.github/workflows/scripts/check-bundle-paths.py``) refuses any such call
# anywhere else in ``frontend``. So the rule a packaged distribution lives by is
# stated once, and any later rule on disk access has one place to go.
#
# THE RULE. A packaged distribution (a tree whose root carries the
# ``.ppf-selfcontained`` marker the Rust side reads too) writes only inside its
# own folder: an operation that would create, write, rename or delete anything
# outside it raises ``PermissionError`` naming the path and the folder. READS
# ARE NOT CONFINED here, unlike in the server and the solver: a notebook reads
# the user's own meshes and images from wherever they keep them, and that is
# the user's choice rather than the distribution's; that decision is the one
# switch ``USER_READS_ANYWHERE``, and every public function that reads a path
# its caller names resolves it through ``user_input``, so tightening it is one
# edit. A developer checkout has no marker, and there every function is
# exactly the call it replaces.
#
# THE BACKSTOP. ``install_guard`` adds an audit hook (``sys.addaudithook``) that
# applies the same write rule to EVERYTHING the interpreter does, third-party
# libraries included: every ``open`` for writing, ``os.mkdir``, ``os.remove``,
# ``os.rename``, ``shutil``'s copies, moves and deletes, ``tempfile``'s files.
# An audit hook cannot be removed once added. It runs first thing in every
# Python process of a packaged tree: ``frontend/ppf_disk_guard.pth``, which the
# bundle scripts put in site-packages, loads this file by path and installs it
# at interpreter start (the Jupyter server, kernels, a user's own script), and
# the frontend's import and the build worker install it again, a no-op then,
# for a tree whose interpreter lacks the line.
#
# EVERY REFUSAL IS RECORDED, in ``<root>/cache/ppf-cts/outside-access.log``
# (the file the Rust side records into), because a caller may swallow the
# error (``except OSError: pass``) and a refusal nobody sees is a violation
# nobody fixes. The release workflow's confined run requires that file to be
# absent. That is what catches a write the OS sandbox only sees as a denied
# call some library ignored.

import builtins
import os
import shutil
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MARKER = ".ppf-selfcontained"
OUTSIDE_ACCESS_LOG = os.path.join("cache", "ppf-cts", "outside-access.log")

# Writes outside a packaged tree that are the operating system's devices, not
# anyone's files.
_DEVICES = {"/dev/null", "/dev/stdout", "/dev/stderr", "/dev/tty", "nul", "con"}


def _packaged_root(root=_ROOT):
    return root if os.path.isfile(os.path.join(root, _MARKER)) else None


class _Policy:
    """The write rule for one packaged root."""

    def __init__(self, root):
        self.root = os.path.normcase(os.path.abspath(root))
        self.real = os.path.normcase(os.path.realpath(root))
        self.log = os.path.join(self.real, OUTSIDE_ACCESS_LOG)
        self.shown = os.path.realpath(root)  # as spelled on disk, for messages

    def _under(self, p):
        return any(p == r or p.startswith(r + os.sep) for r in (self.root, self.real))

    def allowed(self, path):
        """Whether *path* may be written. A path spelled under the root is
        accepted without touching the disk; any other spelling is resolved."""
        if isinstance(path, int):
            return True  # an open descriptor: its location was checked at open
        try:
            p = os.fsdecode(os.fspath(path))
        except TypeError:
            return True
        if os.path.normcase(p) in _DEVICES or p.startswith("\\\\.\\"):
            return True
        spelled = os.path.normcase(os.path.abspath(p))
        if self._under(spelled):
            return True
        return self._under(os.path.normcase(os.path.realpath(p)))

    def refuse(self, what, path):
        p = os.path.realpath(os.fsdecode(os.fspath(path)))
        try:
            os.makedirs(os.path.dirname(self.log), exist_ok=True)
            with builtins.open(self.log, "a", encoding="utf-8") as f:
                f.write(f"pid {os.getpid()} python {what} {p}\n")
        except OSError:
            pass
        raise PermissionError(
            f"{what} {p}, which is outside the packaged folder {self.shown}. This "
            f"distribution writes only inside its own folder, so it refuses rather "
            f"than writing there. Name a location inside {self.shown}, or run from a "
            f"developer checkout."
        )

    def check(self, what, path):
        if not self.allowed(path):
            self.refuse(what, path)


_root = _packaged_root()
_policy = _Policy(_root) if _root else None


def is_packaged():
    """Whether this frontend runs from a packaged distribution."""
    return _policy is not None


def root():
    """The tree this frontend belongs to."""
    return _ROOT


def check_write(path, what="a location written is"):
    """Refuse *path* with ``PermissionError`` when a packaged tree may not
    write it. Nothing happens in a developer checkout."""
    if _policy is not None:
        _policy.check(what, path)
    return path


# ---------------------------------------------------------------------------
# Paths the PUBLIC API is handed. Every public function of the frontend that
# takes a location (``App.create(cache_dir=...)``, ``TriMesh.export(path)``,
# ``SessionExport.animation(path)``, ``MeshManager.load_tri(path)``, ...)
# resolves it here FIRST, through exactly one of these two, before anything
# else sees it. ``frontend/tests/_disk_public_api_.py`` walks the names the
# package exports and holds every such function to that.
# ---------------------------------------------------------------------------

# THE READ POLICY for a location the caller names explicitly (their own mesh,
# their own saved scene). A packaged distribution READS it wherever it is: the
# user chose it, and it is their data rather than the distribution's state.
# This is the one place that decision lives; set it False and every public
# read of a path outside the folder is refused the way a write is.
USER_READS_ANYWHERE = True


def output(path, what="a location written is"):
    """Resolve a location a public call was asked to WRITE (a file, or a
    directory it fills). Returns it as a ``str``; ``None`` and ``""`` (the
    callers' "use the default") pass through unchanged. In a packaged tree a
    location outside the folder raises ``PermissionError`` naming it."""
    if path is None or path == "":
        return path
    p = os.fsdecode(os.fspath(path))
    if _policy is not None:
        _policy.check(what, p)
    return p


def user_input(path, what="a location read is"):
    """Resolve a location a public call was asked to READ. Returns it as a
    ``str``; ``None`` and ``""`` pass through. Allowed anywhere while
    :data:`USER_READS_ANYWHERE` holds (see there)."""
    if path is None or path == "":
        return path
    p = os.fsdecode(os.fspath(path))
    if _policy is not None and not USER_READS_ANYWHERE:
        _policy.check(what, p)
    return p


# ---------------------------------------------------------------------------
# The audit hook: the same rule for everything the interpreter does.
# ---------------------------------------------------------------------------

_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND

# event -> indices of the arguments that are locations written
_WRITE_EVENTS = {
    "os.mkdir": (0,),
    "os.remove": (0,),
    "os.rmdir": (0,),
    "os.rename": (0, 1),
    "os.link": (1,),
    "os.symlink": (1,),
    "os.truncate": (0,),
    "os.chmod": (0,),
    "os.chown": (0,),
    "os.utime": (0,),
    "os.mkfifo": (0,),
    "os.mknod": (0,),
    "os.setxattr": (0,),
    "os.removexattr": (0,),
    "shutil.copyfile": (1,),
    "shutil.copymode": (1,),
    "shutil.copystat": (1,),
    "shutil.copytree": (1,),
    "shutil.move": (0, 1),
    "shutil.rmtree": (0,),
    "shutil.make_archive": (0,),
    "shutil.unpack_archive": (1,),
    "tempfile.mkstemp": (0,),
    "tempfile.mkdtemp": (0,),
    "sqlite3.connect": (0,),
}
# Events whose location is relative to a directory descriptor (dir_fd) at
# this argument index; such a call is checked when it names the directory
# itself (shutil.rmtree's walk, for one, deletes through descriptors after the
# rmtree event already checked the top).
_DIR_FD_ARG = {"os.mkdir": 2, "os.remove": 1, "os.rmdir": 1, "os.symlink": 2, "os.chmod": 2,
               "os.chown": 3, "os.utime": 3}


def _hook(event, args):
    if event == "open":
        path, mode, flags = args
        if mode is not None:
            if not any(c in mode for c in "wax+"):
                return
        elif not (flags or 0) & _WRITE_FLAGS:
            return
        if path is None:
            return
        _policy.check(f"open({mode or hex(flags)}) of", path)
        return
    idx = _WRITE_EVENTS.get(event)
    if idx is None:
        return
    fd_arg = _DIR_FD_ARG.get(event)
    if fd_arg is not None and len(args) > fd_arg and isinstance(args[fd_arg], int) and args[fd_arg] >= 0:
        return  # relative to an open directory (the audit passes AT_FDCWD, -100, for none)
    for i in idx:
        if i < len(args) and args[i] is not None and args[i] != "":
            _policy.check(f"{event} of", args[i])


def install_guard():
    """Add the audit hook in a packaged tree, once per interpreter. Nothing
    happens in a developer checkout. The hook cannot be removed."""
    if _policy is None or getattr(sys, "_ppf_disk_guard", False):
        return
    sys._ppf_disk_guard = True
    sys.addaudithook(_hook)


# ---------------------------------------------------------------------------
# The calls, one function each. Writes are checked here as well as by the
# hook, so the rule holds the same way with or without it.
# ---------------------------------------------------------------------------


def open(file, mode="r", *args, **kwargs):  # noqa: A001
    """``open``."""
    if _policy is not None and not isinstance(file, int) and any(c in mode for c in "wax+"):
        _policy.check(f"open({mode}) of", file)
    return builtins.open(file, mode, *args, **kwargs)


def os_open(path, flags, mode=0o777, **kwargs):
    """``os.open``."""
    if _policy is not None and flags & _WRITE_FLAGS:
        _policy.check("os.open of", path)
    return os.open(path, flags, mode, **kwargs)


def makedirs(name, mode=0o777, exist_ok=False):
    """``os.makedirs``."""
    check_write(name, "os.makedirs of")
    os.makedirs(name, mode, exist_ok)


def mkdir(path, mode=0o777):
    """``os.mkdir``."""
    check_write(path, "os.mkdir of")
    os.mkdir(path, mode)


def remove(path):
    """``os.remove``."""
    check_write(path, "os.remove of")
    os.remove(path)


def unlink(path):
    """``os.unlink``."""
    check_write(path, "os.unlink of")
    os.unlink(path)


def rmdir(path):
    """``os.rmdir``."""
    check_write(path, "os.rmdir of")
    os.rmdir(path)


def replace(src, dst):
    """``os.replace``."""
    check_write(src, "os.replace of")
    check_write(dst, "os.replace onto")
    os.replace(src, dst)


def rename(src, dst):
    """``os.rename``."""
    check_write(src, "os.rename of")
    check_write(dst, "os.rename onto")
    os.rename(src, dst)


def symlink(src, dst, target_is_directory=False):
    """``os.symlink``. The link and what it points at must both be inside."""
    target = src if os.path.isabs(src) else os.path.join(os.path.dirname(dst), src)
    check_write(target, "os.symlink to")
    check_write(dst, "os.symlink at")
    os.symlink(src, dst, target_is_directory)


def rmtree(path, ignore_errors=False, onerror=None):
    """``shutil.rmtree``."""
    check_write(path, "shutil.rmtree of")
    if onerror is None:
        shutil.rmtree(path, ignore_errors=ignore_errors)
    else:
        shutil.rmtree(path, ignore_errors=ignore_errors, onerror=onerror)


def copyfile(src, dst):
    """``shutil.copyfile``."""
    check_write(dst, "shutil.copyfile onto")
    return shutil.copyfile(src, dst)


def copy2(src, dst):
    """``shutil.copy2``."""
    check_write(dst, "shutil.copy2 onto")
    return shutil.copy2(src, dst)


def move(src, dst):
    """``shutil.move``."""
    check_write(src, "shutil.move of")
    check_write(dst, "shutil.move onto")
    return shutil.move(src, dst)


def make_archive(base_name, format, *args, **kwargs):  # noqa: A002
    """``shutil.make_archive``."""
    check_write(base_name, "shutil.make_archive of")
    return shutil.make_archive(base_name, format, *args, **kwargs)


# Reads and queries: unconfined (see the header), routed here all the same so
# a later rule has one place to go.


def listdir(path="."):
    """``os.listdir``."""
    return os.listdir(path)


def scandir(path="."):
    """``os.scandir``."""
    return os.scandir(path)


def walk(top, *args, **kwargs):
    """``os.walk``."""
    return os.walk(top, *args, **kwargs)


def stat(path, *args, **kwargs):
    """``os.stat``."""
    return os.stat(path, *args, **kwargs)


def exists(path):
    """``os.path.exists``."""
    return os.path.exists(path)


def isfile(path):
    """``os.path.isfile``."""
    return os.path.isfile(path)


def isdir(path):
    """``os.path.isdir``."""
    return os.path.isdir(path)


def islink(path):
    """``os.path.islink``."""
    return os.path.islink(path)


def getsize(path):
    """``os.path.getsize``."""
    return os.path.getsize(path)


def getmtime(path):
    """``os.path.getmtime``."""
    return os.path.getmtime(path)


def which(cmd, *args, **kwargs):
    """``shutil.which``."""
    return shutil.which(cmd, *args, **kwargs)


def realpath(path):
    """``os.path.realpath``."""
    return os.path.realpath(path)


def readlink(path):
    """``os.readlink``."""
    return os.readlink(path)


# numpy's file formats.


def np_load(file, *args, **kwargs):
    """``numpy.load``."""
    import numpy as np

    return np.load(file, *args, **kwargs)


def np_fromfile(file, *args, **kwargs):
    """``numpy.fromfile``."""
    import numpy as np

    return np.fromfile(file, *args, **kwargs)


def np_loadtxt(fname, *args, **kwargs):
    """``numpy.loadtxt``."""
    import numpy as np

    return np.loadtxt(fname, *args, **kwargs)


def np_save(file, arr, *args, **kwargs):
    """``numpy.save``."""
    import numpy as np

    if not hasattr(file, "write"):
        check_write(file, "numpy.save of")
    np.save(file, arr, *args, **kwargs)


def np_savez(file, *args, **kwargs):
    """``numpy.savez``."""
    import numpy as np

    if not hasattr(file, "write"):
        check_write(file, "numpy.savez of")
    np.savez(file, *args, **kwargs)


def np_savez_compressed(file, *args, **kwargs):
    """``numpy.savez_compressed``."""
    import numpy as np

    if not hasattr(file, "write"):
        check_write(file, "numpy.savez_compressed of")
    np.savez_compressed(file, *args, **kwargs)


def tofile(array, file, sep="", format="%s"):  # noqa: A002
    """``numpy.ndarray.tofile``: ``tofile(a, path)`` is ``a.tofile(path)``."""
    if not hasattr(file, "write"):
        check_write(file, "numpy tofile of")
    array.tofile(file, sep=sep, format=format)


# Scratch files and caches.


def gettempdir():
    """``tempfile.gettempdir``: inside the tree for a packaged distribution,
    whose import points ``TMPDIR``, ``TEMP`` and ``TMP`` there."""
    import tempfile

    return check_write(tempfile.gettempdir(), "the temporary directory is")


def named_temporary_file(*args, **kwargs):
    """``tempfile.NamedTemporaryFile`` in :func:`gettempdir` unless *dir* says
    otherwise."""
    import tempfile

    kwargs.setdefault("dir", gettempdir())
    check_write(kwargs["dir"], "a temporary file's directory is")
    return tempfile.NamedTemporaryFile(*args, **kwargs)


def bundle_path(*parts):
    """A location under this tree, refused if *parts* climb out of it."""
    p = os.path.join(_ROOT, *parts)
    return check_write(p, "a location under the tree is")
