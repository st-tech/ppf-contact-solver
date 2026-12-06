#!/usr/bin/env bash
# File: .github/workflows/scripts/bundle-confinement/run-confined.sh
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# THE OS-ENFORCED CHECK THAT A NATIVE DISTRIBUTION WRITES ONLY INSIDE ITSELF,
# for Linux and macOS (run-confined.ps1 is the Windows one).
#
#     run-confined.sh DIST [--backend cpu] [--frames 3] [--require-sandbox]
#                          [--work DIR] [--strace FILE]
#
# It runs exercise.py (the distribution's own server: upload, build, a few
# solver frames; then the frontend API a notebook uses, with an export) with
#
#   * every location variable a process may read for a place of its own
#     (HOME, TMPDIR, TEMP, TMP, XDG_*, USERPROFILE, APPDATA, LOCALAPPDATA)
#     pointed at a fresh, empty SENTINEL directory outside DIST, and
#   * a sandbox that DENIES every write outside DIST: Landlock on Linux
#     (landlock.py; /dev and /proc stay writable, which the OS needs), and
#     sandbox-exec on macOS (writes allowed under DIST and /dev only).
#
# A write outside DIST therefore fails where it happens, and the run fails with
# it; afterwards every sentinel must still be empty. The sentinels also stand
# in for the sandbox where the kernel has none: then the run says so in its
# output, and --require-sandbox (what CI passes) turns that into a failure
# rather than a quiet pass.
#
# --strace FILE (Linux, local diagnosis only) records every file call, and
# strace-writes.py FILE DIST names the ones outside DIST.
#
# Exit 0 only when the run passed, every sentinel is empty, and the disk
# modules recorded no refusal (<DIST>/cache/ppf-cts/outside-access.log).

set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
if [ "$#" -lt 1 ]; then
    sed -n '9,12p' "${BASH_SOURCE[0]}" >&2
    exit 2
fi
DIST="$(cd "$1" 2>/dev/null && pwd -P)" || { echo "ERROR: no distribution at $1" >&2; exit 2; }
shift
BACKEND=cpu
FRAMES=3
REQUIRE_SANDBOX=0
WORK=""
STRACE=""
while [ "$#" -gt 0 ]; do
    case "$1" in
        --backend) BACKEND="$2"; shift 2 ;;
        --frames) FRAMES="$2"; shift 2 ;;
        --require-sandbox) REQUIRE_SANDBOX=1; shift ;;
        --work) WORK="$2"; shift 2 ;;
        --strace) STRACE="$2"; shift 2 ;;
        *) echo "ERROR: unknown option $1" >&2; exit 2 ;;
    esac
done

PY="$DIST/python/bin/python3"
[ -x "$PY" ] || { echo "ERROR: $PY is not the distribution's interpreter" >&2; exit 2; }

# The sentinels live OUTSIDE the distribution, beside it by default, in a
# directory this run creates fresh.
if [ -z "$WORK" ]; then
    WORK="$(mktemp -d "$(dirname "$DIST")/confined-run.XXXXXX")"
else
    mkdir -p "$WORK"
    WORK="$(cd "$WORK" && pwd -P)"
fi
case "$WORK/" in
    "$DIST"/*) echo "ERROR: the sentinels ($WORK) must be outside $DIST" >&2; exit 2 ;;
esac
SENT="$WORK/sentinels"
NAMES="home tmp xdg-cache xdg-config xdg-data xdg-state appdata localappdata"
for n in $NAMES; do
    mkdir -p "$SENT/$n"
done

ENVS=(
    "HOME=$SENT/home" "USERPROFILE=$SENT/home"
    "TMPDIR=$SENT/tmp" "TEMP=$SENT/tmp" "TMP=$SENT/tmp"
    "XDG_CACHE_HOME=$SENT/xdg-cache" "XDG_CONFIG_HOME=$SENT/xdg-config"
    "XDG_DATA_HOME=$SENT/xdg-data" "XDG_STATE_HOME=$SENT/xdg-state"
    "APPDATA=$SENT/appdata" "LOCALAPPDATA=$SENT/localappdata"
)

SANDBOX=()
SANDBOX_NAME="none"
case "$(uname -s)" in
    Linux)
        # The distribution's own interpreter runs the wrapper, so the check needs
        # nothing from the machine (the glibc 2.28 floor image has no Python).
        if probe="$("$PY" -B "$HERE/landlock.py" --probe 2>&1)"; then
            SANDBOX=("$PY" -B "$HERE/landlock.py" --allow "$DIST" --allow /dev --allow /proc --)
            SANDBOX_NAME="Landlock ($probe)"
        else
            SANDBOX_NAME="UNAVAILABLE: $probe"
        fi
        ;;
    Darwin)
        PROFILE="$WORK/confine.sb"
        # Writes are denied everywhere except under the distribution and
        # /dev. Reads, process creation and networking are left alone.
        cat > "$PROFILE" <<EOF
(version 1)
(allow default)
(deny file-write*
    (require-not
        (require-any
            (subpath "$DIST")
            (subpath "/dev")
            (subpath "/private/dev"))))
EOF
        if sandbox-exec -f "$PROFILE" /usr/bin/true 2>/dev/null; then
            SANDBOX=(sandbox-exec -f "$PROFILE")
            SANDBOX_NAME="sandbox-exec ($PROFILE)"
        else
            SANDBOX_NAME="UNAVAILABLE: sandbox-exec refused the profile"
        fi
        ;;
    *)
        echo "ERROR: run-confined.sh runs on Linux and macOS; use run-confined.ps1 on Windows" >&2
        exit 2 ;;
esac

echo "confined run of $DIST"
echo "  sandbox:   $SANDBOX_NAME"
echo "  sentinels: $SENT ($NAMES)"
if [ "${#SANDBOX[@]}" -eq 0 ]; then
    echo "  NOTE: no sandbox on this machine; only the sentinel directories are checked."
    if [ "$REQUIRE_SANDBOX" -eq 1 ]; then
        echo "ERROR: --require-sandbox was given and this machine has none" >&2
        exit 1
    fi
fi

TRACE=()
if [ -n "$STRACE" ]; then
    TRACE=(strace -f -qq -e trace=%file,%desc -o "$STRACE")
fi

# A record left by an earlier run is not this run's.
rm -f "$DIST/cache/ppf-cts/outside-access.log"

start=$(date +%s)
env "${ENVS[@]}" ${TRACE[@]+"${TRACE[@]}"} ${SANDBOX[@]+"${SANDBOX[@]}"} \
    "$PY" -B "$HERE/exercise.py" "$DIST" --backend "$BACKEND" --frames "$FRAMES"
rc=$?
echo "exercise exit $rc after $(( $(date +%s) - start )) s"

bad=0
for n in $NAMES; do
    found="$(find "$SENT/$n" -mindepth 1 2>/dev/null | head -20)"
    if [ -n "$found" ]; then
        echo "ERROR: written under the sentinel for $n:"
        printf '  %s\n' $found
        bad=1
    fi
done
# Every refusal the disk modules made (crates/ppf-cts-disk, frontend/_disk_.py)
# is recorded here, including one whose caller swallowed the error, which the
# sandbox alone would only have seen as a denied call nobody reported.
REFUSALS="$DIST/cache/ppf-cts/outside-access.log"
if [ -s "$REFUSALS" ]; then
    echo "ERROR: the distribution tried to touch locations outside itself ($REFUSALS):"
    head -40 "$REFUSALS" | sed 's/^/  /'
    bad=1
fi
if [ "$rc" -ne 0 ]; then
    echo "ERROR: the run failed. Under the sandbox, a write outside $DIST fails with"
    echo "       'Permission denied' (EACCES / EPERM) at the call that made it; the"
    echo "       output above names it. Locally, rerun on Linux with --strace FILE and"
    echo "       read strace-writes.py FILE $DIST."
fi
if [ "$rc" -eq 0 ] && [ "$bad" -eq 0 ]; then
    echo "PASS: the distribution built and ran under $SANDBOX_NAME and wrote nothing outside $DIST"
    exit 0
fi
exit 1
