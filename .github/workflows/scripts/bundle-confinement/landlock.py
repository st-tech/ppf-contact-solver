#!/usr/bin/env python3
# File: .github/workflows/scripts/bundle-confinement/landlock.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# Run a command under a Linux Landlock ruleset that DENIES every filesystem
# write outside the directories named with --allow, then exec it. Reads and
# executes are not restricted. The ruleset is inherited by every process the
# command starts and cannot be lifted by any of them, so a distribution's
# server, its build worker and its solver all run under it.
#
#     landlock.py --allow DIR [--allow DIR ...] -- COMMAND [ARGS ...]
#     landlock.py --probe       print the kernel's Landlock ABI, exit 0 if usable
#
# A write outside fails with EACCES where it happens; the caller decides what
# that failure means. When the kernel has no Landlock (ENOSYS, EOPNOTSUPP or
# disabled at boot) this exits 3 without running anything, so the caller can
# say so rather than pass a run that was never confined.

import ctypes
import errno
import os
import sys

SYS_CREATE_RULESET, SYS_ADD_RULE, SYS_RESTRICT_SELF = 444, 445, 446
CREATE_RULESET_VERSION = 1
RULE_PATH_BENEATH = 1
PR_SET_NO_NEW_PRIVS = 38

WRITE_FILE = 1 << 1
REMOVE_DIR = 1 << 4
REMOVE_FILE = 1 << 5
MAKE_CHAR = 1 << 6
MAKE_DIR = 1 << 7
MAKE_REG = 1 << 8
MAKE_SOCK = 1 << 9
MAKE_FIFO = 1 << 10
MAKE_BLOCK = 1 << 11
MAKE_SYM = 1 << 12
REFER = 1 << 13      # ABI 2
TRUNCATE = 1 << 14   # ABI 3

libc = ctypes.CDLL(None, use_errno=True)
libc.syscall.restype = ctypes.c_long


class RulesetAttr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64)]


class PathBeneath(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


def abi_version():
    """The kernel's Landlock ABI, or a negative errno."""
    v = libc.syscall(SYS_CREATE_RULESET, None, ctypes.c_size_t(0), ctypes.c_uint32(CREATE_RULESET_VERSION))
    return v if v >= 0 else -ctypes.get_errno()


def handled_writes(abi):
    access = (WRITE_FILE | REMOVE_DIR | REMOVE_FILE | MAKE_CHAR | MAKE_DIR | MAKE_REG
              | MAKE_SOCK | MAKE_FIFO | MAKE_BLOCK | MAKE_SYM)
    if abi >= 2:
        access |= REFER
    if abi >= 3:
        access |= TRUNCATE
    return access


def confine(allowed_dirs):
    abi = abi_version()
    if abi < 1:
        print(f"landlock: unavailable on this kernel ({errno.errorcode.get(-abi, abi)})", file=sys.stderr)
        sys.exit(3)
    access = handled_writes(abi)
    attr = RulesetAttr(access)
    fd = libc.syscall(SYS_CREATE_RULESET, ctypes.byref(attr), ctypes.c_size_t(ctypes.sizeof(attr)), ctypes.c_uint32(0))
    if fd < 0:
        raise OSError(ctypes.get_errno(), "landlock_create_ruleset")
    for d in allowed_dirs:
        dfd = os.open(d, os.O_PATH | os.O_CLOEXEC)
        rule = PathBeneath(access, dfd)
        if libc.syscall(SYS_ADD_RULE, ctypes.c_int(fd), ctypes.c_int(RULE_PATH_BENEATH), ctypes.byref(rule), ctypes.c_uint32(0)) < 0:
            raise OSError(ctypes.get_errno(), f"landlock_add_rule {d}")
        os.close(dfd)
    if libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_NO_NEW_PRIVS)")
    if libc.syscall(SYS_RESTRICT_SELF, ctypes.c_int(fd), ctypes.c_uint32(0)) < 0:
        raise OSError(ctypes.get_errno(), "landlock_restrict_self")
    os.close(fd)
    return abi


def main(argv):
    if argv[1:] == ["--probe"]:
        abi = abi_version()
        print(f"landlock ABI {abi}" if abi > 0 else f"landlock unavailable ({errno.errorcode.get(-abi, abi)})")
        return 0 if abi > 0 else 3
    allowed, i = [], 1
    while i < len(argv) and argv[i] != "--":
        if argv[i] == "--allow":
            allowed.append(os.path.realpath(argv[i + 1]))
            i += 2
        else:
            print(f"landlock: unknown argument {argv[i]}", file=sys.stderr)
            return 2
    cmd = argv[i + 1:]
    if not cmd or not allowed:
        print("usage: landlock.py --allow DIR [...] -- COMMAND [ARGS...]", file=sys.stderr)
        return 2
    abi = confine(allowed)
    print(f"landlock: ABI {abi}, writes allowed only under: {', '.join(allowed)}", file=sys.stderr, flush=True)
    os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
