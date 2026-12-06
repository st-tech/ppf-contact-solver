# File: cargo_wait.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
"""Wait for the backend cargo builds build.bat started in the background, then
print each one's log whole, in the order given, and fail if any failed.

    python cargo_wait.py [--quiet] LOG_DIR BACKEND [BACKEND ...]

scripts\\cargo-backend.bat writes LOG_DIR\\<backend>.log while it builds and
LOG_DIR\\<backend>.exit, holding cargo's exit code, once cargo has returned.

THE LOGS ARE PRINTED AFTER ALL HAVE FINISHED, AND WHOLE, so build.log reads as
the serial builds' did rather than as three interleaved cargo streams, and a
failing backend's own compiler output is there in full. The verdict comes
last: one ERROR line per failed backend, naming its exit code, after every log.

WHILE IT WAITS it prints one line a minute naming the builds still running,
which is what the CI poll of build.log shows as the build's progress.

--quiet waits and prints nothing: build.bat uses it on a failure path that
exits before the Rust step, so no background build outlives the script that
started it.

A BUILD THAT NEVER WRITES ITS EXIT FILE is reported rather than waited for
forever, after WAIT_LIMIT_S: the release build of every backend together is a
few minutes on the CI builder, so the limit is generous.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

WAIT_LIMIT_S = 90 * 60


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("log_dir", type=Path)
    ap.add_argument("backends", nargs="+")
    args = ap.parse_args()

    started = time.time()
    last_note = started
    while True:
        pending = [b for b in args.backends if not (args.log_dir / f"{b}.exit").exists()]
        if not pending:
            break
        now = time.time()
        if now - started > WAIT_LIMIT_S:
            if not args.quiet:
                print(f"ERROR: no exit code from the cargo build of {' '.join(pending)} "
                      f"after {WAIT_LIMIT_S // 60} minutes", flush=True)
            return 1
        if not args.quiet and now - last_note >= 60:
            print(f"  cargo builds still running: {' '.join(pending)} "
                  f"({int(now - started)}s)", flush=True)
            last_note = now
        time.sleep(5)
    if args.quiet:
        return 0

    failed: list[tuple[str, str]] = []
    for backend in args.backends:
        log = args.log_dir / f"{backend}.log"
        print(f"=== cargo build --release --features {backend} (target\\{backend}) ===",
              flush=True)
        # Bytes, not text: the log is cargo's own output, and re-encoding it
        # for a pipe whose code page cannot hold every character would fail
        # here rather than in the build.
        if log.exists():
            sys.stdout.buffer.write(log.read_bytes())
        else:
            sys.stdout.buffer.write(f"(no log at {log})\n".encode())
        sys.stdout.buffer.flush()
        code = (args.log_dir / f"{backend}.exit").read_text(errors="replace").strip()
        if code != "0":
            failed.append((backend, code or "(empty)"))
    print(f"=== {len(args.backends)} cargo builds finished in {int(time.time() - started)}s "
          f"of waiting ===", flush=True)
    for backend, code in failed:
        print(f"ERROR: the {backend} backend's cargo build exited {code}; its log is above, "
              f"under '--features {backend}'", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
