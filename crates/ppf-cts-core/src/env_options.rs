// File: crates/ppf-cts-core/src/env_options.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

//! Every environment variable this crate reads, in one place.
//!
//! No other file of this crate calls `std::env::var` or `var_os`
//! (`.github/workflows/scripts/check-env-reads.py` enforces it). A variable
//! that no script, workflow, test, tool or doc sets does not belong here:
//! delete the read and the branch behind it.
//!
//! This is also where a location outside a packaged tree can enter the
//! crate from the environment (`HOME` and the `TREE_ENV_DIRS` names), so it
//! is the crate's chokepoint for `check-bundle-paths.py`'s "env" rule.
//! `datamodel::app` is the only reader of those two, and a packaged tree
//! never consults `HOME` at all.
//!
//! The build-time variables are read by `build.rs`, not by the library.
//!
//! | variable | meaning |
//! |---|---|
//! | `HOME` | the user's home directory, under which an unpackaged checkout keeps its data and cache |
//! | `CUDA_VISIBLE_DEVICES` | the CUDA device the solver will run on, as the driver selects it |
//! | `PPF_SOLVER_SCAN_DESCENDANTS` | set when this process is one worker among several, so a solver scan sees only its own descendants |
//! | `ComSpec` | the Windows command interpreter, copied by a test as a stand-in solver binary |
//! | `ROCM_PATH` | build time: the ROCm SDK root the ROCm probe compiles against |
//! | `HIP_PATH` | build time: the same root under its Windows name, when `ROCM_PATH` is unset |
//! | `HIP_PLATFORM` | build time: `nvidia` compiles the ROCm probe for HIP's NVIDIA platform |
//! | `CUDA_PATH` | build time: the CUDA toolkit HIP's NVIDIA platform compiles through |
//!
//! And each name of [`TREE_ENV_DIRS`], read by `apply_tree_env`.

use std::ffi::OsString;

/// The variables through which a process or a library it loads picks a
/// location of its own, each with the directory a packaged tree gives it under
/// its cache directory.
///
/// Every one of them would otherwise land under the home directory or the
/// system temporary directory: the temporary directory itself (`TMPDIR` on
/// Linux and macOS, `TEMP` and `TMP` on Windows), the NVIDIA driver's compute
/// cache (`~/.nv/ComputeCache`, `%APPDATA%\NVIDIA\ComputeCache`), matplotlib's configuration and font
/// cache, numba's function cache, and whatever honours the XDG base
/// directories.
pub const TREE_ENV_DIRS: &[(&str, &str)] = &[
    ("TMPDIR", "tmp"),
    ("TEMP", "tmp"),
    ("TMP", "tmp"),
    ("CUDA_CACHE_PATH", "nv-compute-cache"),
    ("MPLCONFIGDIR", "matplotlib"),
    ("NUMBA_CACHE_DIR", "numba"),
    ("XDG_CACHE_HOME", "xdg/cache"),
    ("XDG_CONFIG_HOME", "xdg/config"),
    ("XDG_DATA_HOME", "xdg/data"),
    ("XDG_STATE_HOME", "xdg/state"),
];

/// `HOME`, as set.
pub(crate) fn home() -> Option<OsString> {
    std::env::var_os("HOME")
}

/// The current value of `name`, one of the [`TREE_ENV_DIRS`] names.
pub(crate) fn tree_dir(name: &str) -> Option<OsString> {
    std::env::var_os(name)
}

/// `CUDA_VISIBLE_DEVICES`, when set to valid Unicode.
pub(crate) fn cuda_visible_devices() -> Option<String> {
    std::env::var("CUDA_VISIBLE_DEVICES").ok()
}

/// `PPF_SOLVER_SCAN_DESCENDANTS`: presence is the signal.
pub(crate) fn solver_scan_descendants() -> bool {
    std::env::var_os("PPF_SOLVER_SCAN_DESCENDANTS").is_some()
}

/// `ComSpec`, which Windows sets for every process.
#[cfg(all(test, windows))]
pub(crate) fn comspec() -> OsString {
    std::env::var_os("ComSpec").expect("ComSpec is set on Windows")
}
