// File: crates/ppf-cts-core/src/effects.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// Typed effect enum for the server state machine. Historically ported
// from the now-removed server/effects.py (Rust is now authoritative).
// Effects describe side-effects to perform; they carry no behavior.
// The executor (in ppf-cts-server) is the only place they're actually
// run.

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Effect {
    // ---- Build effects ----
    /// Spawn the background build task. `preserve_output` flows to the
    /// build worker as `--preserve-output`, keeping `session/output/`
    /// checkpoints in place for a resume-rebuild.
    DoSpawnBuild { preserve_output: bool },
    /// Signal the build task to stop (via CancellationToken).
    DoCancelBuild,

    // ---- Solver effects ----
    /// Start the solver subprocess.
    /// `resume_from = None` for fresh start, `Some(-1)` for latest
    /// checkpoint (matching the Python `int | None` semantics).
    DoLaunchSolver { resume_from: Option<i32> },
    /// A Start or Resume the state does not take up: no solver is launched,
    /// and the answer to the request says so, with `reason`. Its answer would
    /// otherwise be the state's, which over a run already at work reads as
    /// the run the request asked for.
    DoRefuseLaunch { reason: String },
    /// Terminate the solver of the project at `root`: the one this server
    /// launched there, or one started outside that holds the project's lock.
    /// A solver of another project is left running.
    DoKillSolver {
        root: String,
    },
    /// Terminate every solver that is not the one of the project at `root`.
    /// With no solver of that project running, that is every solver.
    DoKillOtherSolvers {
        root: String,
    },
    /// Create the `save_and_quit` flag file the solver polls for, in the
    /// session of the project at `root`.
    DoRequestSaveAndQuit {
        root: String,
    },

    // ---- Disk I/O effects ----
    /// Deserialize app_state from disk.
    DoLoadApp {
        name: String,
        root: String,
    },
    /// Delete the entire project directory.
    DoDeleteProjectData { root: String },

    // ---- Logging ----
    /// Write a message to the server log.
    DoLog { message: String },
}
