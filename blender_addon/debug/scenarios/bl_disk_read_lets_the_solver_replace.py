# File: scenarios/bl_disk_read_lets_the_solver_replace.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A co-located server's files are read straight off its disk
# (backends._receive_via_disk), the solver's frames among them. On Windows a
# file held by Python's ``open`` cannot be removed or renamed over, and the
# solver, which removes frames past a resume point and renames each frame's
# file into place, stopped with a panic while the add-on was reading one:
# the run was reported crashed.
#
#   A. replaced_while_read: a file held open by the add-on's reader is
#      renamed over and then removed the way the solver does it, and the
#      reader still reads what it opened. On Windows Rust's std::fs::rename
#      renames with POSIX semantics (SetFileInformationByHandle,
#      FileRenameInfoEx), which Python's os.replace (MoveFileEx) does not:
#      the driver makes the same call. Measured on ohio-win-1 with a Rust
#      program: held by Python's open, the rename is denied and the remove
#      refused; held by the add-on's reader, both succeed.
#   B. received_whole: _receive_via_disk returns the file's bytes.
#
# No server, no solver.

from __future__ import annotations

from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import os
import sys
import tempfile
import traceback
result.setdefault("errors", [])
result.setdefault("checks", {})


def check(name, ok, details):
    result["checks"][name] = {"ok": bool(ok), "details": details}


def rename_like_rust(src, dst):
    # std::fs::rename: os.replace elsewhere; on Windows a rename with POSIX
    # semantics, replacing dst, through the source's own handle.
    if sys.platform != "win32":
        os.replace(src, dst)
        return
    import ctypes
    from ctypes import wintypes
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                              wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD,
                              wintypes.HANDLE]
    k.CreateFileW.restype = wintypes.HANDLE
    k.SetFileInformationByHandle.argtypes = [wintypes.HANDLE, ctypes.c_int,
                                             ctypes.c_void_p, wintypes.DWORD]
    k.SetFileInformationByHandle.restype = wintypes.BOOL
    DELETE, SHARE_ALL, OPEN_EXISTING = 0x00010000, 0x7, 3
    h = k.CreateFileW(src, DELETE, SHARE_ALL, None, OPEN_EXISTING, 0x80, None)
    if h is None or h == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        name = ("\\\\?\\" + os.path.abspath(dst)).encode("utf-16-le")
        # FILE_RENAME_INFO_EX: Flags (ULONG, padded to 8), RootDirectory
        # (HANDLE), FileNameLength (DWORD), FileName (WCHAR[]).
        head = (3).to_bytes(4, "little") + bytes(4) + bytes(8) \
            + len(name).to_bytes(4, "little")
        buf = ctypes.create_string_buffer(head + name + bytes(2))
        FILE_RENAME_INFO_EX = 22  # REPLACE_IF_EXISTS | POSIX_SEMANTICS = 3
        if not k.SetFileInformationByHandle(h, FILE_RENAME_INFO_EX, buf, len(buf)):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        k.CloseHandle(h)


try:
    backends = __import__(pkg + ".core.backends", fromlist=["x"])
    folder = tempfile.mkdtemp(prefix="ppf-shared-read-")
    frame = os.path.join(folder, "vert_3.bin")
    newer = frame + ".tmp"
    with open(frame, "wb") as f:
        f.write(b"first")
    with open(newer, "wb") as f:
        f.write(b"second")
    done, why, read = [], "", b""
    held = backends._open_shared_for_read(frame)
    try:
        rename_like_rust(newer, frame)
        done.append("replaced")
        os.remove(frame)
        done.append("removed")
        read = held.read()
    except OSError as e:
        why = repr(e)
    finally:
        held.close()
    check("A_replaced_while_read",
          done == ["replaced", "removed"] and read == b"first",
          {"done": done, "error": why, "read": repr(read)})

    with open(frame, "wb") as f:
        f.write(b"whole")
    got = backends._receive_via_disk(frame, None, None)
    check("B_received_whole", got == b"whole", {"got": repr(got)})
    # The folder is left in the worker's temporary directory, which the rig
    # owns: on Windows a removed file can stay pending while another handle
    # (a virus scan) is open, so removing the folder at once can be refused.
except Exception:
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
