// File: crates/ppf-cts-core/src/state.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// Frozen `ServerState` + orthogonal phase enums. The struct is replaced
// atomically inside `crate::transitions::transition`; nothing else
// constructs or mutates it.
//
// Equality and Clone are derived so engine code can compare states in
// tests and snapshot states under a lock without duplicating logic.
// PartialEq (not Eq) because `build_progress: f64` carries NaN risk.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[derive(Default)]
pub enum Data {
    /// Either data.pickle or param.pickle is missing.
    #[default]
    Empty,
    /// Both files present on disk; data is "uploaded".
    Uploaded,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[derive(Default)]
pub enum Build {
    /// Never built or just deleted.
    #[default]
    None,
    /// Build thread is running.
    Building,
    /// App ready to launch the solver.
    Built,
    /// Build error.
    Failed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[derive(Default)]
pub enum Solver {
    /// Not running.
    #[default]
    Idle,
    /// Subprocess active.
    Running,
    /// `save_and_quit` flag file written, waiting for solver to drain.
    Saving,
    /// Crashed.
    Failed,
}


/// Complete, immutable snapshot of the server state.
///
/// New states are produced from old ones via Rust's struct update
/// syntax inside the transition function:
/// ```ignore
/// ServerState { build: Build::Building, ..state }
/// ```
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ServerState {
    /// Project identity.
    pub name: String,
    pub root: String,

    /// Orthogonal phases.
    pub data: Data,
    pub build: Build,
    pub solver: Solver,

    /// 12-char hex upload identity. Generated when data.pickle /
    /// param.pickle land; cleared when the project is deleted.
    /// Persisted to upload_id.txt alongside the data files so it
    /// survives server restarts as long as the files do.
    pub upload_id: String,

    /// Quick fingerprints of the last uploaded `data.pickle` and
    /// `param.pickle`. Producer-side (addon) computes them; the server
    /// echoes them on every status response so the client can detect
    /// drift between live scene and what's on the server.
    pub data_hash: String,
    pub param_hash: String,

    /// Extra context.
    pub resumable: bool,
    pub frame: i32,
    /// The launch id (`RunStatus::launch_id`) of the status record the state
    /// was last told of: the run its frame and its verdict speak of, empty
    /// for none. A record of another launch is news, however the state got
    /// here (a run that started and ended outside between two looks of the
    /// monitor leaves no other trace). Set with the frame
    /// (`SolverFrameUpdated`), and by a selection to the record whose crash
    /// it rebuilds; a selection that rebuilds none clears it, so the record
    /// on disk is told to the state it leaves.
    #[serde(default)]
    pub run_id: String,
    /// The frame the run `run_id` names started from, as its status record
    /// says (`RunStatus::start_frame`): 0 for a fresh start, the checkpoint
    /// a resume loads. Set and cleared with `run_id`, so it is always that
    /// run's; `None` when there is no run or its record does not say.
    #[serde(default)]
    pub run_start_frame: Option<i32>,
    /// The launch id of the run whose output the run `run_id` names resumed
    /// from, as its status record says (`RunStatus::parent_launch_id`): the
    /// run whose frames at or below `run_start_frame` it kept. Empty when
    /// there is no run, when that run started at frame 0, or when its record
    /// does not say. Set and cleared with `run_id`, so it is always that
    /// run's.
    #[serde(default)]
    pub run_parent_id: String,
    /// True once the running solver has finished its in-process
    /// `initialize()` call and written `<output>/initialize_finish.txt`.
    /// The legacy `solver = RUNNING if frame >= 1 else STARTING`
    /// heuristic kept the addon's status pinned at "Initializing"
    /// through the entire first step (which can run for several seconds
    /// under heavy contact load). Once `initialized` is true, the addon
    /// flips to "Running" immediately even with `frame == 0`. Reset on
    /// every Start/Resume/Terminate/SolverFinished/SolverCrashed so a
    /// re-run starts uninitialized again.
    pub initialized: bool,
    /// The launched solver program is up: it has written the first status
    /// record of this launch (`SolverLoaded`). False from a Start or Resume
    /// until then, which is the time the program takes to load; true and
    /// not `initialized` while it sets the scene up. Reset wherever
    /// `initialized` is.
    pub loaded: bool,
    /// The launch a Start or Resume asked for has been carried out
    /// (`SolverLaunched`). False from the request until then: the executor
    /// is still dealing with what runs on the host and scrubbing the
    /// previous run's files, and the status record on disk is not this
    /// run's. The monitor judges a run only once this is true. Reset
    /// wherever `initialized` is.
    pub launched: bool,
    pub build_progress: f64,
    pub build_info: String,
    pub error: String,

    /// Stable snake_case name of the crash cause behind `error`
    /// (`ppf_cts_formats::status::CrashKind::tag`), or empty when `error` is
    /// not a solver crash. The addon maps it to a localized one-line headline
    /// and keeps `error` for the full report. Cleared wherever `error` is
    /// cleared, so a stale tag can never outlive the message it names.
    pub crash_kind: String,

    /// Whether `error` is a build's refusal over the solver of a run that has
    /// ended and is still exiting. A Terminate ends that solver, and the
    /// refusal with it. Set by the refused `BuildFailed` alone, and cleared
    /// wherever `error` is set or cleared, so it never marks another error.
    #[serde(default)]
    pub exiting_refusal: bool,

    /// Total frames in the current build's param set, captured by the
    /// build worker and reported back via `Event::BuildMetadata`. The
    /// response builder uses this to publish solver progress
    /// (`frame / total_frames`) while the solver is `Running`.
    /// Zero when not yet known (pre-build or build worker too old).
    pub total_frames: i32,

    /// Opaque per-event violation payload, inspected by the response
    /// generator only, not by transitions.
    pub violations: Vec<String>,

    /// Allow Existing Intersections: the pairs the latest successful build
    /// exempted from contact because the scene started tangled there, in the
    /// same opaque record shape as `violations`. Set by `BuildCompleted`,
    /// cleared when a build starts, fails or is canceled, and read back from
    /// disk when a built project is re-selected, so the add-on can keep
    /// drawing what was exempted across a reconnect.
    pub exemptions: Vec<String>,
}

impl ServerState {
    /// Whether a build or a run of the selected project is in flight. The
    /// server tracks one project, so while it is busy it stays on that
    /// project: a request or upload naming another one is refused.
    pub fn is_busy(&self) -> bool {
        self.build == Build::Building || matches!(self.solver, Solver::Running | Solver::Saving)
    }

    /// Status string sent to clients on every poll. Branch order
    /// is significant: preserve it.
    pub fn status_string(&self) -> &'static str {
        if self.build == Build::Building {
            return "BUILDING";
        }
        if self.solver == Solver::Running {
            return "BUSY";
        }
        if self.solver == Solver::Saving {
            return "SAVE_AND_QUIT";
        }
        if self.data == Data::Empty {
            return "NO_DATA";
        }
        if matches!(self.build, Build::None | Build::Failed) {
            return "NO_BUILD";
        }
        if self.solver == Solver::Failed {
            return "FAILED";
        }
        if !self.error.is_empty() {
            return "FAILED";
        }
        if self.resumable {
            return "RESUMABLE";
        }
        "READY"
    }

    /// Protocol-level data availability string.
    pub fn data_string(&self) -> &'static str {
        if self.data == Data::Uploaded {
            "READY"
        } else {
            "NO_DATA"
        }
    }
}
