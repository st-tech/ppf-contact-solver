#!/usr/bin/env bash
# File: build-mac-native/build.sh
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# Builds the solver on macOS, the counterpart of build-win-native/build.bat.
# Run warmup.sh once first.
#
# It is safe to run twice: cargo decides what to recompile, and everything
# else here is a check or an overwrite.
#
# THE BUILD IS ONE COMMAND, AND THE FLAG LIST IS EMPTY ON PURPOSE.
# `cargo build --release` with no features selects the real backend for the
# host, which on macOS is Metal (crates/ppf-cts-solver/build.rs). Everything
# this script does around that one command is verifying the host up front and
# verifying the artifacts after.

set -euo pipefail

BUILD_MAC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="$(cd "$BUILD_MAC/.." && pwd)"
LOGFILE="$BUILD_MAC/build.log"

# Re-run under tee so the build is logged. The status has to come out of
# PIPESTATUS, because a pipeline's status is its last command's and tee
# succeeds whatever cargo did.
if [ -z "${PPF_MAC_BUILD_LOGGING:-}" ]; then
    printf 'Logging to %s\n' "$LOGFILE"
    set +e
    PPF_MAC_BUILD_LOGGING=1 "${BASH_SOURCE[0]}" "$@" 2>&1 | tee "$LOGFILE"
    rc=${PIPESTATUS[0]}
    set -e
    exit "$rc"
fi

die() {
    printf 'ERROR: %s\n' "$1" >&2
    shift
    for line in "$@"; do
        printf '       %s\n' "$line" >&2
    done
    exit 1
}

step() { printf '\n============================================================\n%s\n============================================================\n\n' "$1"; }

if [ "$#" -gt 0 ]; then
    die "build.sh takes no arguments, and got: $*" \
        "The backend is chosen by the host, not by a flag. To force one on a" \
        "machine that could serve either, run cargo yourself:" \
        "  cargo build --release --features metal"
fi

printf '============================================================\n'
printf "  ZOZO's Contact Solver, native macOS build\n"
printf '============================================================\n'
printf 'Build directory:  %s\n' "$BUILD_MAC"
printf 'Source directory: %s\n' "$SRC_DIR"

# ---------------------------------------------------------------------------
step "[1/4] Checking the host"
# ---------------------------------------------------------------------------

CLT_HINT="Install the Xcode command line tools:  xcode-select --install"

[ "$(uname -s)" = "Darwin" ] || die "this builds on macOS, and uname reports $(uname -s)"
[ "$(uname -m)" = "arm64" ] || die \
    "this build targets Apple silicon and uname -m reports $(uname -m)"

command -v xcrun >/dev/null 2>&1 || die "xcrun not found on PATH" "$CLT_HINT"
# The backend Makefile shells out to python3 to render the neutral kernels,
# so a build without one fails inside make.
command -v python3 >/dev/null 2>&1 || die \
    "python3 not found on PATH" \
    "crates/ppf-cts-compute/metal/Makefile runs seam/kernelgen.py with it." \
    "$CLT_HINT"
SDK_PATH="$(xcrun --sdk macosx --show-sdk-path 2>/dev/null || true)"
[ -n "$SDK_PATH" ] || die "xcrun could not report a macOS SDK path" "$CLT_HINT"
[ -d "$SDK_PATH/System/Library/Frameworks/Metal.framework" ] || die \
    "the macOS SDK at $SDK_PATH carries no Metal.framework" "$CLT_HINT"

# shellcheck source=build-mac-native/config.sh
. "$BUILD_MAC/config.sh"

RUST_DIR="$BUILD_MAC/rust"
if [ -x "$RUST_DIR/bin/cargo" ]; then
    printf 'Using the Rust in this directory: %s\n' "$RUST_DIR"
    export PATH="$RUST_DIR/bin:$PATH"
    export CARGO_HOME="$RUST_DIR"
    export RUSTUP_HOME="$RUST_DIR/rustup"
elif [ -x "$HOME/.cargo/bin/cargo" ]; then
    export PATH="$HOME/.cargo/bin:$PATH"
fi
command -v cargo >/dev/null 2>&1 || die \
    "cargo not found" \
    "Run warmup.sh first; it installs Rust into $RUST_DIR when the host has none."
printf 'cargo: %s (%s)\n' "$(command -v cargo)" "$(cargo --version)"
printf 'SDK:   %s\n' "$SDK_PATH"

# ---------------------------------------------------------------------------
step "[2/4] Building with cargo"
# ---------------------------------------------------------------------------

cd "$SRC_DIR"
cargo build --release || die \
    "cargo build --release failed" \
    "If it failed inside crates/ppf-cts-compute/metal, the make output" \
    "is above: that Makefile is driven by build.rs and compiles the backend."

# The CPU backend, into its OWN target directory.
#
# TWO BACKENDS CANNOT SHARE ONE DIRECTORY, and `crates/ppf-cts-solver/build.rs`
# refuses rather than letting them try: every backend links the same executable
# name, so `--features cpu` on the directory above would replace the Metal
# solver in place with one that is roughly 30x slower, leaving nothing to say
# it had changed. `CARGO_TARGET_DIR` is the variable that file names in its own
# refusal, and it is what the frontend reads too, so the cdylib lands beside
# the binary it belongs to.
#
# WHY THE DISTRIBUTION CARRIES IT. The add-on offers a GPU/CPU choice, and a
# device is available exactly when a build for it exists under the selected
# root, so without this the choice can never be satisfied by a download: the
# artist is told to run a cargo command, which is the one thing someone running
# an unzipped release cannot do. It is also the only backend a parity or
# determinism run can be compared against on a machine that has no second GPU.
#
# It is EXPORTED for one command rather than set for the file, so nothing below
# this line can pick it up: every later step reads target/release, and a leaked
# value would silently point all of them at the CPU build.
step "[2b/4] Building the CPU backend"
CPU_TARGET="$SRC_DIR/target/cpu"
CARGO_TARGET_DIR="$CPU_TARGET" cargo build --release --features cpu || die \
    "cargo build --release --features cpu failed" \
    "This is the portable Rust backend the distribution ships beside Metal." \
    "It compiles the same neutral kernel bodies through the host C++ compiler," \
    "so a failure here is a compiler or toolchain question rather than a Metal" \
    "one; the Metal build above already succeeded."

# ---------------------------------------------------------------------------
step "[3/4] Verifying the artifacts"
# ---------------------------------------------------------------------------

TARGET_REL="$SRC_DIR/target/release"
SOLVER_BIN="$TARGET_REL/ppf-contact-solver"
SERVER_BIN="$TARGET_REL/ppf-cts-server"
PY_DYLIB="$TARGET_REL/lib_ppf_cts_py.dylib"

for artifact in "$SOLVER_BIN" "$SERVER_BIN" "$PY_DYLIB"; do
    [ -f "$artifact" ] || die \
        "cargo reported success but $artifact is missing" \
        "All three workspace default-members land in target/release; a missing" \
        "one means the build did not produce what the frontend and the addon load."
    printf '  [OK] %s\n' "${artifact#"$SRC_DIR"/}"
done

# The same three from the CPU build. All three are needed, not just the solver:
# the add-on spawns that directory's OWN ppf-cts-server, and the build worker
# it starts loads that directory's OWN cdylib, which is what makes the session
# script name the CPU solver rather than the Metal one.
CPU_REL="$CPU_TARGET/release"
for artifact in \
    "$CPU_REL/ppf-contact-solver" \
    "$CPU_REL/ppf-cts-server" \
    "$CPU_REL/lib_ppf_cts_py.dylib"; do
    [ -f "$artifact" ] || die \
        "cargo reported success but $artifact is missing" \
        "The CPU build writes the same three default-members into its own" \
        "target directory. A missing one means --features cpu did not produce" \
        "what the add-on's CPU device and the frontend load."
    printf '  [OK] %s\n' "${artifact#"$SRC_DIR"/}"
done

# ASK THE ARTIFACT WHAT IT IS RATHER THAN INFERRING IT FROM ITS PATH. Every
# backend links this same executable name, so `target/cpu/release` is a
# convention and this answer is evidence. A directory that held the wrong
# backend would ship a distribution whose CPU device runs Metal, or the
# reverse, with the paths saying otherwise.
for expected_dir_backend in "$TARGET_REL:metal" "$CPU_REL:cpu"; do
    dir="${expected_dir_backend%:*}"
    want="${expected_dir_backend##*:}"
    got="$("$dir/ppf-contact-solver" --backend)" || die \
        "$dir/ppf-contact-solver --backend failed" \
        "A binary that will not run here cannot be packaged."
    [ "$got" = "$want" ] || die \
        "$dir holds the $got backend and this build expects $want" \
        "The two builds each own a target directory and must not be mixed." \
        "Remove target and target/cpu and re-run build.sh."
    printf '  [OK] %s is the %s backend\n' "${dir#"$SRC_DIR"/}" "$got"
done

# The backend is a dylib the solver binary links dynamically, and its path is
# recorded in the binary itself. Read it off the binary rather than globbing
# target/release/build, where several stale build-script output directories
# can coexist and only one of them is the one that is loaded.
command -v otool >/dev/null 2>&1 || die "otool not found on PATH" "$CLT_HINT"
. "$BUILD_MAC/scripts/backend-path.sh"
BACKEND_PATH="$(resolve_backend "$SOLVER_BIN")" || die \
    "could not resolve the Metal backend $SOLVER_BIN loads (see above)" \
    "On macOS build.rs links the Metal backend dynamically. A binary without" \
    "that load command was built against a different backend, so check what" \
    "build.rs selected in the cargo output above. If the load command is there" \
    "but the file is not, re-run build.sh; a cargo clean removes that directory."
printf '  [OK] backend %s\n' "$BACKEND_PATH"

# ---------------------------------------------------------------------------
step "[4/4] Writing the launcher"
# ---------------------------------------------------------------------------

# start.sh needs an interpreter carrying the frontend dependencies. Resolve it
# the same way warmup.sh did, asking warmup.py for the canonical location
# rather than writing that path down a second time, and bake the answer into
# the generated launcher. The launcher still honors an override at run time.
if [ -z "${PPF_CTS_VENV:-}" ]; then
    command -v python3 >/dev/null 2>&1 || die \
        "python3 not found, so the venv location cannot be resolved" "$CLT_HINT"
    PPF_CTS_VENV="$(python3 - "$SRC_DIR/warmup.py" <<'PY'
import runpy
import sys

ns = runpy.run_path(sys.argv[1])
print(ns["get_venv_path"]())
PY
)"
fi
[ -n "$PPF_CTS_VENV" ] || die "could not determine a venv path"

if [ ! -x "$PPF_CTS_VENV/bin/python" ]; then
    printf 'WARNING: no interpreter at %s/bin/python.\n' "$PPF_CTS_VENV" >&2
    printf '         The build is fine, but start.sh and every example need\n' >&2
    printf '         the frontend dependencies. Run warmup.sh.\n' >&2
fi

START="$BUILD_MAC/start.sh"
cat > "$START" <<EOF
#!/usr/bin/env bash
# Generated by build-mac-native/build.sh. Edits are lost on the next build;
# change build.sh instead. Port and environment come from config.sh.
set -euo pipefail

BUILD_MAC="\$(cd "\$(dirname "\${BASH_SOURCE[0]}")" && pwd)"
SRC="\$(cd "\$BUILD_MAC/.." && pwd)"

# shellcheck source=/dev/null
. "\$BUILD_MAC/config.sh"

PPF_CTS_VENV="\${PPF_CTS_VENV:-$PPF_CTS_VENV}"
VENV_PY="\$PPF_CTS_VENV/bin/python"
if [ ! -x "\$VENV_PY" ]; then
    printf 'ERROR: no interpreter at %s. Run warmup.sh.\n' "\$VENV_PY" >&2
    exit 1
fi

# frontend/__init__.py resolves the tree root from its own __file__ and loads
# \$SRC/target/release/lib_ppf_cts_py.dylib by absolute path, so PYTHONPATH is
# all it needs to find this tree's build.
export PYTHONPATH="\$SRC\${PYTHONPATH:+:\$PYTHONPATH}"

# Keep Jupyter's state inside this directory rather than in the user profile.
export JUPYTER_CONFIG_DIR="\$BUILD_MAC/jupyter/config"
export JUPYTER_DATA_DIR="\$BUILD_MAC/jupyter/data"
export IPYTHONDIR="\$BUILD_MAC/jupyter/ipython"

exec "\$VENV_PY" -m jupyterlab --no-browser --port="\$PORT" \\
    --ServerApp.token="" --notebook-dir="\$SRC/examples"
EOF
chmod +x "$START"
printf '  [OK] %s\n' "$START"

# ---------------------------------------------------------------------------
step "BUILD COMPLETE"
# ---------------------------------------------------------------------------
printf 'JupyterLab:   %s   (port %s, from config.sh)\n' "$START" "$PORT"
printf 'Solver:       %s\n' "$SOLVER_BIN"
printf 'Server:       %s\n' "$SERVER_BIN"
printf 'Backend:      %s\n' "$BACKEND_PATH"
printf '\nTo package a distributable, run %s/bundle.sh\n' "$BUILD_MAC"
