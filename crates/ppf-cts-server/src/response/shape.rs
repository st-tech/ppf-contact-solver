// File: crates/ppf-cts-server/src/response/shape.rs
// Code: Claude Code
// Review: Ryoichi Ando (ryoichi.ando@zozo.com)
// License: Apache v2.0
//
// Pure JSON layout for the status response. No I/O: every value is
// derived from `ServerState` + `EngineConfig` directly.

use serde_json::{json, Map, Value};

use crate::config::EngineConfig;
use crate::PROTOCOL_VERSION;
use ppf_cts_core::state::{Build, ServerState, Solver};

/// Build the always-present base fields: status, data, frame, run_id,
/// run_start_frame, initialized, error, crash_kind, exiting_refusal, violations, exemptions, root,
/// upload_id, hashes,
/// protocol_version, hardware, solver_target_dir, solver_backend,
/// idle_timeout_s.
pub fn base_map(state: &ServerState, config: &EngineConfig) -> Map<String, Value> {
    let mut m: Map<String, Value> = Map::new();
    m.insert("status".into(), Value::String(state.status_string().into()));
    m.insert("data".into(), Value::String(state.data_string().into()));
    m.insert("frame".into(), json!(state.frame));
    // The launch id of the run `frame` and the verdict speak of (the status
    // record's `launch_id`), empty for none. It changes when another launch
    // is told: a run this server started, or one started outside it.
    m.insert("run_id".into(), Value::String(state.run_id.clone()));
    // The frame that run started from (0 fresh, the checkpoint a resume
    // loads); null when there is no run or its record does not say.
    m.insert("run_start_frame".into(), json!(state.run_start_frame));
    // The run that run resumed from, whose frames at or below its start it
    // kept; empty for none, a fresh start, or a record that does not say.
    m.insert("run_parent_id".into(), json!(state.run_parent_id));
    m.insert("initialized".into(), json!(state.initialized));
    m.insert("loaded".into(), json!(state.loaded));
    m.insert("error".into(), Value::String(state.error.clone()));
    // Stable snake_case name of the crash cause behind `error`, empty when
    // `error` is not a solver crash. The addon localizes the tag into a
    // one-line headline; `error` stays the full report.
    m.insert("crash_kind".into(), Value::String(state.crash_kind.clone()));
    // Whether `error` is a build's refusal over the solver of a run that has
    // ended and is still exiting, which a Terminate ends (and clears this
    // with it). A client offers Terminate on this flag, not on the text.
    m.insert("exiting_refusal".into(), json!(state.exiting_refusal));
    m.insert(
        "violations".into(),
        Value::Array(violations_to_json(&state.violations)),
    );
    // Allow Existing Intersections: what the latest build exempted, in the
    // violation record shape, for the add-on's overlay.
    m.insert(
        "exemptions".into(),
        Value::Array(violations_to_json(&state.exemptions)),
    );
    m.insert("root".into(), Value::String(state.root.clone()));
    m.insert("upload_id".into(), Value::String(state.upload_id.clone()));
    m.insert("data_hash".into(), Value::String(state.data_hash.clone()));
    m.insert("param_hash".into(), Value::String(state.param_hash.clone()));
    insert_identity(&mut m, config);
    m
}

/// The fields that say which server answers: protocol version, hardware,
/// the solver build it runs, and its idle timeout. Every status
/// response carries them, and so does a refusal a client must still be able
/// to recognize the server by (the reconnect check compares the build).
pub fn insert_identity(m: &mut Map<String, Value>, config: &EngineConfig) {
    m.insert(
        "protocol_version".into(),
        Value::String(PROTOCOL_VERSION.into()),
    );
    m.insert(
        "hardware".into(),
        serde_json::to_value(&config.hardware).unwrap_or(Value::Null),
    );
    // Which build this server's runs use. An add-on attaching to a server it
    // did not start compares this against the build its own device selection
    // resolves to, because nothing else it can observe says which solver a
    // run on this server will execute.
    m.insert(
        "solver_target_dir".into(),
        Value::String(config.solver_target_dir.clone()),
    );
    m.insert(
        "solver_backend".into(),
        Value::String(config.solver_backend.clone()),
    );
    // How long this server waits, with no request and nothing running,
    // before stopping itself; 0 when it never does.
    m.insert("idle_timeout_s".into(), json!(config.idle_timeout_s));
}

/// Insert `progress` + `info` when the build is running, or when the
/// solver is producing frames with a known `total_frames`. The build
/// worker forwards `total_frames` once after `make()`; until then we
/// leave both fields out so the addon falls back to its default
/// "Simulation Running" label without a stale 0% bar.
pub fn insert_progress(m: &mut Map<String, Value>, state: &ServerState) {
    if state.build == Build::Building {
        m.insert("progress".into(), json!(state.build_progress));
        m.insert("info".into(), Value::String(state.build_info.clone()));
        return;
    }
    if !matches!(state.solver, Solver::Running | Solver::Saving) {
        return;
    }
    // What the launched solver is doing, in the order it does it: the
    // program loads, sets the scene up in its initialize(), then steps
    // frames. The frame count means something only in the last, so the
    // first two say what they are and show no progress.
    if state.solver == Solver::Running && !state.initialized {
        let info = if state.loaded { INFO_INITIALIZING } else { INFO_LOADING };
        m.insert("progress".into(), json!(0.0));
        m.insert("info".into(), Value::String(info.into()));
    } else if state.total_frames > 0 {
        let frame = state.frame.max(0).min(state.total_frames);
        let progress = (frame as f64) / (state.total_frames as f64);
        let what = if state.solver == Solver::Saving { "Saving" } else { "Simulation Running" };
        m.insert("progress".into(), json!(progress));
        m.insert(
            "info".into(),
            Value::String(format!("{what}, frame {}/{}", frame, state.total_frames)),
        );
    }
}

/// `info` while the solver program is loading (no status record yet).
pub const INFO_LOADING: &str = "Loading Solver...";
/// `info` while the solver sets the scene up (its initialize()).
pub const INFO_INITIALIZING: &str = "Initializing...";

/// `state.violations` is `Vec<String>` by design (opaque payload).
/// When entries are valid JSON strings (the monitor encodes them that
/// way), parse them so the response re-serializes as nested values.
/// Plain strings pass through as-is.
fn violations_to_json(items: &[String]) -> Vec<Value> {
    items
        .iter()
        .map(|s| serde_json::from_str::<Value>(s).unwrap_or_else(|_| Value::String(s.clone())))
        .collect()
}
