// File: crates/ppf-cts-solver/src/env_options.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0

//! Every environment variable the solver binary reads, in one place.
//!
//! No other file of this crate calls `std::env::var` or `var_os` for an
//! option (`.github/workflows/scripts/check-env-reads.py` enforces it). A
//! variable that no script, workflow, test, tool or doc sets does not belong
//! here: delete the read and the branch behind it.
//!
//! The build-time variables (`PPF_HOST_BASELINE`, `PPF_CUDA_ROOT` and the
//! toolkit paths) are read by `build.rs`, not by the binary.
//!
//! | variable | meaning |
//! |---|---|
//! | `RUST_LOG` | log level, `error` to `trace`; default `info` |
//! | `PPF_RESUMED_FROM_LAUNCH` | the launch id the server passes to a resumed run |
//! | `PPF_PRECOND` | overrides the `precond` parameter |
//! | `PPF_SAND_NO_ROLL` | pins every sand grain's omega at zero |
//! | `PPF_STEP_DELAY_MS` | sleeps this long after each step, so a rig can observe a run |
//! | `PPF_LOCK_PROBE` | measures the lock projector's leftover in the locked solve |
//! | `PPF_DUMP_MG_ON_BREAKDOWN` | dumps the multigrid arrays of a preconditioner breakdown |
//! | `PPF_DUMP_DIR` | directory the dumps go to; default the working directory |
//! | `PPF_HOST_BASELINE` | the ISA baseline `build.rs` built for; a test reads it to tell an override |

/// `RUST_LOG`, as set.
pub fn rust_log() -> Result<String, std::env::VarError> {
    std::env::var("RUST_LOG")
}

/// `PPF_RESUMED_FROM_LAUNCH`, the name being [`ppf_cts_formats::status::RESUMED_FROM_ENV`].
pub fn resumed_from_launch() -> Result<String, std::env::VarError> {
    std::env::var(ppf_cts_formats::status::RESUMED_FROM_ENV)
}

/// `PPF_PRECOND` when set to a non-empty text, else `None`. An empty value is
/// an unset one, as a shell that exports the name with no value means it.
pub fn precond() -> Option<String> {
    match std::env::var("PPF_PRECOND") {
        Ok(name) if !name.is_empty() => Some(name),
        _ => None,
    }
}

/// `PPF_SAND_NO_ROLL`: presence is the signal.
pub fn sand_no_roll() -> bool {
    std::env::var_os("PPF_SAND_NO_ROLL").is_some()
}

/// `PPF_STEP_DELAY_MS`, unparsed.
pub fn step_delay_ms() -> Option<String> {
    std::env::var("PPF_STEP_DELAY_MS").ok()
}

/// `PPF_LOCK_PROBE`: presence is the signal.
pub fn lock_probe() -> bool {
    std::env::var_os("PPF_LOCK_PROBE").is_some()
}

/// `PPF_DUMP_MG_ON_BREAKDOWN`: presence is the signal.
pub fn dump_mg_on_breakdown() -> bool {
    std::env::var_os("PPF_DUMP_MG_ON_BREAKDOWN").is_some()
}

/// `PPF_DUMP_DIR`, default `.`.
pub fn dump_dir() -> String {
    std::env::var("PPF_DUMP_DIR").unwrap_or_else(|_| ".".to_string())
}

/// Whether `PPF_HOST_BASELINE` was set when the test binary ran, for the test
/// that asserts the default ISA baseline (`build.rs` reads the variable).
#[cfg(all(test, target_arch = "x86_64"))]
pub fn host_baseline_overridden() -> bool {
    std::env::var_os("PPF_HOST_BASELINE").is_some()
}
