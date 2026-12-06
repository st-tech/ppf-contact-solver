#!/usr/bin/env python3
# File: .github/workflows/scripts/bundle-confinement/strace-writes.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# A LOCAL DIAGNOSTIC, not a CI gate: list every path an `strace -f -e
# trace=%file,%desc` log shows a process creating, writing, renaming or
# deleting outside DIST (and outside /dev and /proc). The sandboxed run is what
# gates; this names the call and the process when a sandboxed run fails.
#
#     strace -f -qq -e trace=%file,%desc -o trace.txt <command>
#     strace-writes.py trace.txt DIST

import re
import sys

WRITE_OPEN = re.compile(r'open(?:at2?)?\((?:[A-Z_]+|\d+), "([^"]*)", ([A-Z_|]+)')
WRITE_FLAGS = ("O_WRONLY", "O_RDWR", "O_CREAT", "O_TRUNC")
PATH_CALLS = re.compile(
    r'\b(mkdir|mkdirat|unlink|unlinkat|rmdir|rename|renameat2?|link|linkat|symlink|symlinkat|'
    r'truncate|chmod|fchmodat|chown|fchownat|utimensat|creat)\((?:[A-Z_]+, |\d+, )?"([^"]*)"'
    r'(?:, (?:[A-Z_]+, )?"([^"]*)")?')


def main():
    trace, dist = sys.argv[1], sys.argv[2].rstrip("/")
    allowed = (dist + "/", "/dev/", "/proc/")
    found = {}
    with open(trace, errors="replace") as fh:
        for line in fh:
            if "= -1" in line:
                continue  # refused or absent: nothing was written
            paths = []
            m = WRITE_OPEN.search(line)
            if m and any(f in m.group(2) for f in WRITE_FLAGS):
                paths.append(("open-for-write", m.group(1)))
            m = PATH_CALLS.search(line)
            if m:
                call = m.group(1)
                for p in m.groups()[1:]:
                    if p:
                        paths.append((call, p))
            for call, p in paths:
                if not p.startswith("/") or p == dist or p.startswith(allowed):
                    continue
                found.setdefault(p, (call, line.split()[0]))
    for p, (call, pid) in sorted(found.items()):
        print(f"{call:15s} pid {pid:>8s}  {p}")
    print(f"{len(found)} path(s) written outside {dist}")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
